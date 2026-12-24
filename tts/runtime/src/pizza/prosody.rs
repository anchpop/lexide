//! Conditional codec, word predictor (one reading, or one drawn from noise), corrector.
use super::{Input, Weights, nn::*};

const WIDTH: usize = 256;
struct Context {
    tokens: Vec<f32>,
    owners: Vec<usize>,
    counts: Vec<usize>,
}

fn condition(w: &Weights, input: &Input, h: &[f32], speaker: usize, features: &[f32]) -> Context {
    // BOS belongs to word zero. A pause or punctuation belongs to the
    // previous word for codec pooling, but isn't a phone for timing.
    let mut counts = vec![0; input.words.len()];
    let mut owner = 0;
    let owners: Vec<_> = input
        .seq
        .iter()
        .map(|t| {
            if t[1] >= 0 {
                owner = t[1] as usize;
            }
            counts[owner] += 1;
            owner
        })
        .collect();
    let mut rank = 0;
    let mut pos = Vec::new();
    for (i, t) in input.seq.iter().enumerate() {
        if i == 0 || owners[i] != owners[i - 1] {
            rank = 0;
        }
        rank += 1;
        let n = counts[owners[i]];
        pos.extend([
            f32::from(t[1] >= 0),
            rank as f32 / n as f32,
            rank as f32 / 6.,
            (n - rank) as f32 / 6.,
            f32::from(t[0] == 1),
        ]);
    }
    let mut tokens = w.normalized("codec.text", h);
    let style = w.normalized("codec.style", &w.row("style.weight", speaker)[..16]);
    let bert = w.normalized("codec.bert", features);
    let pos = w.project("codec.pos", &pos);
    for (i, x) in tokens.chunks_exact_mut(WIDTH).enumerate() {
        add(x, &style);
        add(x, &pos[i * WIDTH..][..WIDTH]);
        add(x, &bert[owners[i] * WIDTH..][..WIDTH]);
    }
    Context {
        tokens,
        owners,
        counts,
    }
}

/// A residual of the prior for each word, from 32 noise numbers for the sentence and 32 for each word.
fn student(w: &Weights, mut x: Vec<f32>, seed: u32) -> Vec<f32> {
    let d = w.get("prior.norm.bias").len();
    let mut noise = super::render::normals(seed, (1 + x.len() / d) * 32);
    let gain = w.manifest["prosodyGain"].as_f64().unwrap() as f32;
    for v in &mut noise {
        *v *= gain;
    }
    let (sentence, words) = noise.split_at(32);
    add(&mut x, &w.project("prior.noise", words));
    let mut cond = w.project("prior.cond.0", sentence);
    silu(&mut cond);
    let mut cond = w.project("prior.cond.2", &cond);
    silu(&mut cond);
    for i in 0..4 {
        let p = format!("prior.blocks.{i}");
        let film = w.project(&format!("{p}.film"), &cond);
        let film: Vec<_> = film.chunks_exact(d).collect();
        let modulated = |x: &[f32], gain: &[f32], bias: &[f32]| {
            let mut y = x.to_vec();
            standardize(&mut y, d, 1e-5);
            for row in y.chunks_exact_mut(d) {
                for ((v, g), b) in row.iter_mut().zip(gain).zip(bias) {
                    *v = *v * (1. + g) + b;
                }
            }
            y
        };
        let qkv = w.project(&format!("{p}.qkv"), &modulated(&x, film[0], film[1]));
        add(
            &mut x,
            &w.project(&format!("{p}.out"), &attention(&qkv, d, d / 48)),
        );
        let mut y = w.project(&format!("{p}.ff.0"), &modulated(&x, film[2], film[3]));
        gelu(&mut y);
        add(&mut x, &w.project(&format!("{p}.ff.2"), &y));
    }
    w.norm("prior.norm", &mut x, 1e-5);
    let mut z = w.project("prior.head", &x);
    let gate = w.get("prior.gate");
    for ((v, e), g) in z.iter_mut().zip(words).zip(gate.iter().cycle()) {
        *v += e * g;
    }
    z
}

fn predict(w: &Weights, c: &Context, features: &[f32], seed: u32) -> Vec<f32> {
    let mut pooled = vec![0.; c.counts.len() * WIDTH];
    let mut text = Vec::new();
    let mut at = 0;
    for (row, &n) in pooled.chunks_exact_mut(WIDTH).zip(&c.counts) {
        let root = (n as f32).sqrt();
        for _ in 0..n {
            for (dst, src) in row.iter_mut().zip(&c.tokens[at..]) {
                *dst += src * root.recip();
            }
            at += WIDTH;
        }
        text.extend(row.iter().map(|a| a / root));
        text.extend_from_slice(&c.tokens[at - WIDTH..at]);
    }
    let mut hidden = w.normalized("codec.predict", &pooled);
    silu(&mut hidden);
    let mut stats = w.project("codec.predict.3", &hidden);
    let mut local = Vec::new();
    for (s, &n) in stats.chunks_exact_mut(64).zip(&c.counts) {
        for v in &mut s[32..] {
            *v = v.clamp(-8., 6.);
        }
        local.push(n as f32 / 6.);
        local.extend_from_slice(s);
    }
    let mut x = w.normalized("prior.text", &text);
    add(&mut x, &w.project("prior.local", &local));
    add(&mut x, &w.normalized("prior.bert", features));
    positioned(&mut x, w.get("prior.local.bias").len());
    let mut z = if w.tensors.contains_key("prior.gate") {
        student(w, x, seed)
    } else {
        for i in 0..4 {
            w.pre_block(&format!("prior.blocks.{i}"), &mut x, 192);
        }
        w.normalized("prior.head", &x)
    };
    for (row, s) in z.chunks_exact_mut(32).zip(stats.chunks_exact(64)) {
        for j in 0..32 {
            row[j] = s[j] + (0.5 * s[j + 32]).exp() * row[j];
        }
    }
    z
}

fn decode(w: &Weights, c: Context, z: &[f32]) -> Vec<f32> {
    let mut x = c.tokens;
    let offsets = w.project("codec.expand", z);
    for (row, word) in x.chunks_exact_mut(WIDTH).zip(c.owners) {
        add(row, &offsets[word * WIDTH..][..WIDTH]);
    }
    for i in 0..9 {
        let p = format!("codec.dec.{i}");
        let mut y = x.clone();
        w.norm(&format!("{p}.norm"), &mut y, 1e-5);
        let gates = w.project(&format!("{p}.conv"), &y);
        for (row, g) in y.chunks_exact_mut(WIDTH).zip(gates.chunks_exact(2 * WIDTH)) {
            for j in 0..WIDTH {
                row[j] = g[j] / (1. + (-g[WIDTH + j]).exp());
            }
        }
        add(&mut x, &w.project(&format!("{p}.out"), &y));
    }
    w.normalized("codec.head", &x)
}

/// 32 endpoint-aligned slots per token. Short tokens snap to their nearest
/// slots; a single-frame token uses the lower middle slot.
fn unwarp(
    w: &Weights,
    seq: &[[i64; 8]],
    grid: &[f32],
    limit: usize,
) -> Result<(Vec<usize>, Vec<f32>), String> {
    let mut durations = Vec::new();
    let mut controls = Vec::new();
    let mean = w.get("codec.mean");
    let scale = w.get("codec.scale");
    for (row, t) in grid.chunks_exact(129).zip(seq) {
        let phone = t[1] >= 0;
        let logd = if phone {
            row[0] * 0.52 + 2.22
        } else {
            row[0] * 1.5 + 1.5
        };
        let n = (logd.clamp(0., 5.15).exp_m1().round_ties_even() as usize).max(phone as usize);
        if controls.len() / 4 + n > limit {
            return Err("utterance exceeds the voice frame limit".into());
        }
        durations.push(n);
        for f in 0..n {
            let u = if n == 1 {
                15.
            } else {
                let u = (f * 31) as f32 / (n - 1) as f32;
                if n <= 32 { u.round_ties_even() } else { u }
            };
            let v = |j: usize| {
                let a = row[1 + u.floor() as usize * 4 + j];
                let b = row[1 + u.ceil() as usize * 4 + j];
                (a + (b - a) * u.fract()) * scale[j] + mean[j]
            };
            controls.extend([
                v(0).clamp(-2.07944, 1.60944),
                v(1).clamp(0., 1.),
                v(2).clamp(-5., 4.),
                v(3).clamp(0., 3.58352).exp_m1() / 100.,
            ]);
        }
    }
    if controls.is_empty() {
        return Err("utterance has no frames".into());
    }
    Ok((durations, controls))
}

fn correct(w: &Weights, seq: &[[i64; 8]], speaker: usize, dur: &[usize], controls: &mut [f32]) {
    let frames = controls.len() / 4;
    let mut x = Vec::with_capacity(frames * 96);
    let mut continuous = Vec::with_capacity(frames * 9);
    let voice = w.row("fix.speaker.weight", speaker);
    let mut at = 0;
    for (t, &n) in seq.iter().zip(dur) {
        let phone = w.row("fix.phone.weight", t[0] as usize);
        for i in 0..n {
            x.extend(phone.iter().zip(voice).map(|(a, b)| a + b));
            continuous.extend([
                (i as f32 + 0.5) / n as f32,
                (i as f32).ln_1p(),
                ((n - i - 1) as f32).ln_1p(),
                (n as f32).ln_1p(),
                (at as f32 + 0.5) / frames as f32,
            ]);
            continuous.extend_from_slice(&controls[at * 4..][..4]);
            at += 1;
        }
    }
    add(&mut x, &w.project("fix.continuous", &continuous));
    let y = w.project("fix.local", &x);
    add(&mut x, &y);
    for i in 0..3 {
        w.pre_block(&format!("fix.layers.{i}"), &mut x, 96);
    }
    let delta = w.normalized("fix.output", &x);
    for (c, r) in controls.chunks_exact_mut(4).zip(delta.chunks_exact(2)) {
        c[1] = (c[1] + r[0]).clamp(0., 1.);
        c[2] = (c[2] + r[1]).clamp(-5., 4.);
    }
}

pub(super) fn infer(
    w: &Weights,
    input: &Input,
    h: &[f32],
    features: &[f32],
    speaker: usize,
    seed: u32,
    limit: usize,
) -> Result<(Vec<usize>, Vec<f32>), String> {
    let c = condition(w, input, h, speaker, features);
    let z = predict(w, &c, features, seed);
    let grid = decode(w, c, &z);
    let (durations, mut controls) = unwarp(w, &input.seq, &grid, limit)?;
    correct(w, &input.seq, speaker, &durations, &mut controls);
    Ok((durations, controls))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    #[derive(Deserialize)]
    struct Case {
        #[serde(flatten)]
        input: Input,
        grams: Vec<crate::Gram>,
        speaker: usize,
        features: Vec<f32>,
        z: Vec<f32>,
        durations: Vec<usize>,
        base: Vec<f32>,
        controls: Vec<f32>,
        #[serde(default)]
        wave: Vec<f32>,
    }
    fn error(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                assert!(x.is_finite());
                (x - y).abs()
            })
            .fold(0., f32::max)
    }
    #[test]
    #[ignore = "requires exported weights and PyTorch parity fixtures"]
    fn parity() {
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let voice = crate::pizza::PizzaVoice::load(&read("PIZZA_WEIGHTS")).unwrap();
        voice.warmup().unwrap();
        let w = &voice.weights;
        let cases: Vec<Case> = serde_json::from_slice(&read("PIZZA_PARITY")).unwrap();
        assert!(!cases.is_empty());
        for case in cases {
            let parsed = voice.frontend.prepare(&case.grams).unwrap();
            assert_eq!(parsed.seq, case.input.seq);
            assert_eq!(parsed.words, case.input.words);
            assert_eq!(parsed.piece_ids, case.input.piece_ids);
            assert_eq!(parsed.piece_owners, case.input.piece_owners);
            let input = &parsed;
            let features = crate::pizza::bert::features(w, input);
            let h = crate::pizza::encoder::text(w, &input.seq, &input.words, &features);
            let c = condition(w, input, &h, case.speaker, &features);
            let z = predict(w, &c, &features, 0);
            let grid = decode(w, c, &z);
            let (dur, mut controls) = unwarp(w, &input.seq, &grid, 3000).unwrap();
            let bert = error(&features, &case.features);
            let latent = error(&z, &case.z);
            eprintln!("{}: BERT {bert}, z {latent}", input.words.join(" "));
            assert_eq!(dur, case.durations);
            let base = error(&controls, &case.base);
            correct(w, &input.seq, case.speaker, &dur, &mut controls);
            let corrected = error(&controls, &case.controls);
            eprintln!("base {base}, corrected {corrected}");
            assert!(bert < 0.005 && latent < 0.001 && base < 0.001 && corrected < 0.001);
            if case.wave.is_empty() {
                continue;
            }
            let options = crate::pizza::PizzaOptions {
                speaker: Some(voice.speakers[case.speaker].clone()),
                seed: 0,
            };
            let audio = voice.speak(&case.grams, &options).unwrap();
            assert_eq!(audio.samples.len(), case.wave.len());
            let power = |x: f32| f64::from(x).powi(2);
            let noise: f64 = audio
                .samples
                .iter()
                .zip(&case.wave)
                .map(|(a, b)| power(a - b))
                .sum();
            let relative = (noise / case.wave.iter().map(|&v| power(v)).sum::<f64>()).sqrt();
            eprintln!("waveform relative RMS error {relative}");
            assert!(relative < 0.01);
        }
    }
}
