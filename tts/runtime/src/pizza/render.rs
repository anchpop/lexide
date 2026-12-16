//! Frozen Pizza v20 decoder. Time-major features; excitation is generated at
//! 24 kHz with the same phase and noise streams as CPU inference in PyTorch.
use super::Weights;
use std::f32::consts::{FRAC_1_SQRT_2, PI, TAU};

const HOP: usize = 256;
const GEN: &str = "render.decoder.generator";

pub(super) fn render(
    w: &Weights,
    seq: &[[i64; 8]],
    words: &[String],
    speaker: usize,
    durations: &[usize],
    controls: &[f32],
    seed: u32,
) -> Vec<f32> {
    let hidden = super::encode(w, "render", seq, words, speaker);
    let text = frame_text(w, seq, &hidden, durations);
    let trunk = features(w, speaker, &text, controls);
    let (a, b) = filters(w, &trunk);
    let src = excitation(controls, seed);
    synthesize(w, &a, &b, &src)
}

fn frame_text(w: &Weights, seq: &[[i64; 8]], hidden: &[f32], durations: &[usize]) -> Vec<f32> {
    let phone = w.get("render.phone_tokens");
    let mut place = Vec::with_capacity(durations.iter().sum::<usize>() * 2);
    for (tok, &n) in seq.iter().zip(durations) {
        let mask = phone[tok[0] as usize];
        for j in 0..n {
            place.push(mask * (2. * ((j as f32 + 0.5) / n as f32) - 1.));
            place.push(mask * (n as f32).ln_1p() / 4.);
        }
    }
    let mut text = w.project("render.frame_place", &place);
    let mut rows = text.chunks_exact_mut(192);
    for (h, &n) in hidden.chunks_exact(192).zip(durations) {
        for row in rows.by_ref().take(n) {
            super::nn::add(row, h);
        }
    }
    text
}

fn features(w: &Weights, speaker: usize, text: &[f32], ctrl: &[f32]) -> Vec<f32> {
    let frames = ctrl.len() / 4;
    let f0: Vec<_> = ctrl.chunks_exact(4).map(|r| r[0].exp() * r[1]).collect();
    let energy: Vec<_> = ctrl.chunks_exact(4).map(|r| r[2]).collect();
    let f0 = w.project("render.decoder.F0_conv", &f0);
    let energy = w.project("render.decoder.N_conv", &energy);
    let residual = w.project("render.decoder.asr_res", text);
    let mut x = text.to_vec();
    for block in ["encode", "decode.0", "decode.1", "decode.2", "decode.3"] {
        let name = format!("render.decoder.{block}");
        let mut y = Vec::with_capacity(x.len() + 66 * frames);
        for (t, row) in x.chunks_exact(x.len() / frames).enumerate() {
            y.extend_from_slice(row);
            if block != "encode" {
                y.extend_from_slice(&residual[64 * t..][..64]);
            }
            y.extend([f0[t], energy[t]]);
        }
        let skip = w.project(&format!("{name}.conv1x1"), &y);
        for layer in 1..=2 {
            // The affine for each style was folded at export time. No instance normalization.
            let style = w.row(&format!("{name}.norm{layer}.fc"), speaker);
            let (gain, bias) = style.split_at(style.len() / 2);
            for row in y.chunks_exact_mut(gain.len()) {
                for ((v, &g), &b) in row.iter_mut().zip(gain).zip(bias) {
                    let z = *v * (1. + g) + b;
                    *v = if z >= 0. { z } else { 0.2 * z };
                }
            }
            y = w.project(&format!("{name}.conv{layer}"), &y);
        }
        for (v, s) in y.iter_mut().zip(skip) {
            *v = (*v + s) * FRAC_1_SQRT_2;
        }
        x = y;
    }
    x
}

/// Two main subframes and four transient subframes per decoder frame.
fn filters(w: &Weights, trunk: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut x = w.project(&format!("{GEN}.input"), trunk);
    w.norm(&format!("{GEN}.blocks.0"), &mut x, 1e-5);
    for i in 1..=4 {
        let name = format!("{GEN}.blocks.{i}");
        let kernel = w.get(&format!("{name}.temporal.weight"));
        let bias = w.get(&format!("{name}.temporal.bias"));
        let d = bias.len();
        let mut y = vec![0.; x.len()];
        for (t, row) in y.chunks_exact_mut(d).enumerate() {
            row.copy_from_slice(bias);
            for k in 0..7 {
                if let Some(start) = (t + k).checked_sub(3).filter(|&j| j < x.len() / d) {
                    for (c, z) in row.iter_mut().enumerate() {
                        *z += kernel[7 * c + k] * x[d * start + c];
                    }
                }
            }
        }
        let mut y = w.normalized(&format!("{name}.mix"), &y);
        crate::math::gelu(&mut y);
        let y = w.project(&format!("{name}.mix.3"), &y);
        let scale = w.get(&format!("{name}.scale"));
        for ((dst, &src), &s) in x.iter_mut().zip(&y).zip(scale.iter().cycle()) {
            *dst += src * s;
        }
    }
    w.norm(&format!("{GEN}.blocks.5"), &mut x, 1e-5);
    let mut a = w.project(&format!("{GEN}.controls"), &x);
    for row in a.chunks_exact_mut(641) {
        row[640] *= 0.025;
    }
    (a, w.project(&format!("{GEN}.short"), &x))
}

/// MT19937 low 24 bits, then Box-Muller on groups of eight pairs, matching
/// torch.randn_like on a contiguous CPU f32 tensor of length divisible by 16.
fn normals(seed: u32, n: usize) -> Vec<f32> {
    let mut state = [0u32; 624];
    state[0] = seed;
    for i in 1..624 {
        let s = state[i - 1];
        state[i] = 1812433253u32
            .wrapping_mul(s ^ (s >> 30))
            .wrapping_add(i as u32);
    }
    let mut out = vec![0.; n];
    for (i, v) in out.iter_mut().enumerate() {
        let j = i % 624;
        let pair = (state[j] & 0x80000000) | (state[(j + 1) % 624] & 0x7fffffff);
        let mut s = state[(j + 397) % 624] ^ (pair >> 1) ^ ((pair & 1) * 0x9908b0df);
        state[j] = s;
        s ^= s >> 11;
        s ^= (s << 7) & 0x9d2c5680;
        s ^= (s << 15) & 0xefc60000;
        s ^= s >> 18;
        *v = (s & 0xffffff) as f32 / 16777216.;
    }
    for group in out.chunks_exact_mut(16) {
        for i in 0..8 {
            let r = (-2. * (1. - group[i]).ln()).sqrt();
            let (s, c) = (TAU * group[i + 8]).sin_cos();
            group[i] = r * c;
            group[i + 8] = r * s;
        }
    }
    out
}

fn sinc(x: f32) -> f32 {
    if x == 0. {
        1.
    } else {
        (PI * x).sin() / (PI * x)
    }
}

fn excitation(ctrl: &[f32], seed: u32) -> Vec<f32> {
    let size = ctrl.len() / 4 * HOP;
    let mut src = vec![0.; size * 7];
    let noise = normals(seed, 2 * size);
    src[size..2 * size].copy_from_slice(&noise[..size]);
    src[6 * size..].copy_from_slice(&noise[size..]);
    let frames: Vec<_> = ctrl
        .chunks_exact(4)
        .map(|r| {
            [
                (200. * r[0].exp()).clamp(25., 1000.).ln(),
                r[1],
                (r[3] / 0.05).clamp(0., 1.),
            ]
        })
        .collect();
    let mut position = 0.5f64;
    let mut prior = u32::MAX;
    let (mut peak, mut amp) = (0.5, 1.);
    for i in 0..size {
        // align_corners=false linear interpolation, with replicated endpoints.
        let j = (i + HOP / 2) / HOP;
        let f = ((i + HOP / 2) % HOP) as f32 / HOP as f32 + 0.5 / HOP as f32;
        let up = |k: usize| {
            frames[j.saturating_sub(1)][k] * (1. - f) + frames[j.min(frames.len() - 1)][k] * f
        };
        let hz = up(0).exp();
        let cell = position as u32;
        // Latch irregularity at the cycle boundary, never midway through a pulse.
        if cell != prior {
            prior = cell;
            let mut mix = cell.wrapping_add(seed) & 0x7fffffff;
            for _ in 0..2 {
                mix = (mix ^ (mix >> 16)).wrapping_mul(0x45d9f3b) & 0x7fffffff;
            }
            let depth = ctrl[i / HOP * 4 + 3].clamp(0., 0.35);
            peak = 0.5 + ((mix & 32767) as f32 / 16384. - 1.) * depth;
            amp = 1. + (((mix >> 15) & 32767) as f32 / 16384. - 1.) * depth;
        }
        let frac = position.fract() as f32;
        position += hz as f64 / 24000.;
        let speed = 0.5 / if frac < peak { peak } else { 1. - peak };
        let phase = (frac - peak) * speed;
        let n = (12000. / (hz * speed)).floor().max(1.);
        let bank = n * sinc(n * phase) / sinc(phase) * ((n + 1.) * phase * PI).sin();
        let voice = up(1).clamp(0., 1.);
        let floor = 0.015 + 0.135 * up(2);
        src[i] = bank * (2. / n).sqrt() * amp * (floor + (1. - floor) * voice);
        let locked = noise[i] * voice;
        for h in 1..=2 {
            let (s, c) = (phase * TAU * h as f32).sin_cos();
            src[h * 2 * size + i] = locked * c;
            src[(h * 2 + 1) * size + i] = locked * s;
        }
    }
    src
}

#[derive(Default, Copy, Clone)]
struct Complex(f32, f32);
impl Complex {
    fn conj(self) -> Self {
        Self(self.0, -self.1)
    }
    fn scale(self, x: f32) -> Self {
        Self(self.0 * x, self.1 * x)
    }
    fn mul(self, z: Self) -> Self {
        Self(self.0 * z.0 - self.1 * z.1, self.1 * z.0 + self.0 * z.1)
    }
    fn plus(self, z: Self) -> Self {
        Self(self.0 + z.0, self.1 + z.1)
    }
    fn cis(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self(c, s)
    }
}

/// Half-hop centered analysis/synthesis grid. Reuse bit reversal, twiddles
/// and the two nonzero mel interpolation coefficients at each frequency.
struct Grid<'a> {
    win: &'a [f32],
    hop: usize,
    pad: usize,
    reverse: Vec<usize>,
    roots: Vec<Complex>,
    bands: Vec<[(usize, f32); 2]>,
}
impl<'a> Grid<'a> {
    fn new(w: &'a Weights, name: &str, hop: usize) -> Self {
        let win = w.get(&format!("{GEN}.{name}.win"));
        let n = win.len();
        let expand = w.get(&format!("{GEN}.{name}.expand"));
        let bins = n / 2 + 1;
        let mut bands = vec![[(0, 0.); 2]; bins];
        for (i, row) in expand.chunks_exact(bins).enumerate() {
            for (bin, &weight) in row.iter().enumerate() {
                if weight > 0. {
                    let pair = &mut bands[bin];
                    pair[1] = pair[0];
                    pair[0] = (i, weight);
                }
            }
        }
        let reverse = (0..n)
            .map(|i| i.reverse_bits() >> (usize::BITS - n.ilog2()))
            .collect();
        let roots = (0..n / 2)
            .map(|k| Complex::cis(-TAU * k as f32 / n as f32))
            .collect();
        Self {
            win,
            hop,
            pad: (n - hop) / 2,
            reverse,
            roots,
            bands,
        }
    }
    fn interp(&self, bin: usize, x: &[f32]) -> f32 {
        let [(i, a), (j, b)] = self.bands[bin];
        x[i] * a + x[j] * b
    }
    /// Forward radix-2 DFT. Both callers supply bit-reversed input.
    fn fft(&self, x: &mut [Complex]) {
        let mut half = 1;
        while half < x.len() {
            let step = x.len() / (2 * half);
            for group in x.chunks_exact_mut(half * 2) {
                let (left, right) = group.split_at_mut(half);
                for i in 0..half {
                    let a = left[i];
                    let b = right[i].mul(self.roots[i * step]);
                    left[i] = a.plus(b);
                    right[i] = Complex(a.0 - b.0, a.1 - b.1);
                }
            }
            half *= 2;
        }
    }
    fn analyze(&self, input: &[f32], start: usize, buf: &mut [Complex]) {
        for (j, &r) in self.reverse.iter().enumerate() {
            let i = (start + j).wrapping_sub(self.pad);
            buf[r] = Complex(input.get(i).copied().unwrap_or(0.) * self.win[j], 0.);
        }
        self.fft(buf);
    }
    /// Invert the conjugate-symmetric spectrum and normalize the overlap-add
    /// by the actual window coverage, including both zero-padded edges.
    fn inverse(&self, count: usize, mut fill: impl FnMut(usize, &mut [Complex])) -> Vec<f32> {
        let n = self.win.len();
        let mut out = vec![0.; count * self.hop + 2 * self.pad];
        let mut norm = vec![0.; out.len()];
        let mut buf = vec![Complex::default(); n];
        let mut bins = vec![Complex::default(); n / 2 + 1];
        for t in 0..count {
            fill(t, &mut bins);
            for k in 0..=n / 2 {
                let z = bins[k];
                buf[self.reverse[k]] = z.conj();
                if k > 0 && k < n / 2 {
                    buf[self.reverse[n - k]] = z;
                }
            }
            self.fft(&mut buf);
            for (j, &win) in self.win.iter().enumerate() {
                let i = t * self.hop + j;
                out[i] += buf[j].0 * win;
                norm[i] += win * win;
            }
        }
        (self.pad..self.pad + count * self.hop)
            .map(|i| out[i] / (n as f32 * norm[i]))
            .collect()
    }
}

fn synthesize(w: &Weights, a: &[f32], b: &[f32], src: &[f32]) -> Vec<f32> {
    let size = src.len() / 7;
    let grid = Grid::new(w, "main", 128);
    let tilt = w.get(&format!("{GEN}.angle"));
    let mut spec = vec![vec![Complex::default(); 512]; 6];
    let mut out = grid.inverse(size / 128, |t, bins| {
        for (x, buf) in src.chunks_exact(size).zip(&mut spec) {
            grid.analyze(x, t * 128, buf);
        }
        let row = &a[t * 641..][..641];
        let delay = row[640].tanh();
        for (k, bin) in bins.iter_mut().enumerate() {
            let param = |j: usize| grid.interp(k, &row[j * 80..]);
            let phase = Complex(param(1), param(2));
            let mag = (phase.0 * phase.0 + phase.1 * phase.1).sqrt().max(0.01);
            let harmonic = spec[0][k]
                .mul(phase.scale(1. / mag))
                .mul(Complex::cis(delay * tilt[k]).scale(param(0).min(5.).exp()));
            let mut noise = spec[1][k];
            for j in 0..4 {
                noise = noise.plus(spec[j + 2][k].scale(param(4 + j)));
            }
            *bin = harmonic.plus(noise.scale(param(3).min(5.).exp()));
        }
    });
    let grid = Grid::new(w, "burst", 64);
    let mut buf = vec![Complex::default(); 128];
    let burst = grid.inverse(size / 64, |t, bins| {
        grid.analyze(&src[6 * size..], t * 64, &mut buf);
        for (k, bin) in bins.iter_mut().enumerate() {
            *bin = buf[k].scale(grid.interp(k, &b[t * 24..]).min(5.).exp());
        }
    });
    super::nn::add(&mut out, &burst);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torch_noise_stream() {
        let noise = normals(0, 16);
        for (actual, expected) in
            noise
                .iter()
                .zip([-1.1258398, -1.1523602, -0.25057858, -0.4338788])
        {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    /// Point PIZZA_RENDER_DIR at the output of export_pizza_renderer.py --parity.
    #[test]
    #[ignore = "requires v20 checkpoint export and PyTorch reference"]
    fn renderer_parity() {
        let dir = std::path::PathBuf::from(std::env::var_os("PIZZA_RENDER_DIR").unwrap());
        let load = |file: &str| Weights::load(&std::fs::read(dir.join(file)).unwrap()).unwrap();
        let w = load("render.safetensors");
        let reference = load("render-parity.safetensors");
        let check = |name: &str, x: &[f32], tol: f64| {
            let y = reference.get(name);
            assert_eq!(x.len(), y.len());
            let norm = |x: f32| f64::from(x).powi(2);
            let err = (x.iter().zip(y).map(|(a, b)| norm(a - b)).sum::<f64>()
                / y.iter().map(|v| norm(*v)).sum::<f64>())
            .sqrt();
            eprintln!("{name} relative RMS error: {err}");
            assert!(err < tol, "{name} relative RMS error: {err}");
        };
        let seq: Vec<[i64; 8]> = reference
            .get("seq")
            .chunks_exact(8)
            .map(|r| std::array::from_fn(|j| r[j] as i64))
            .collect();
        let d: Vec<_> = reference
            .get("durations")
            .iter()
            .map(|v| *v as usize)
            .collect();
        let c = reference.get("controls");
        let sp = reference.get("speaker")[0] as usize;
        let hidden = super::super::encode(&w, "render", &seq, &[], sp);
        check("hidden", &hidden, 1e-4);
        let text = frame_text(&w, &seq, &hidden, &d);
        check("text", &text, 1e-4);
        let trunk = features(&w, sp, &text, c);
        check("trunk", &trunk, 1e-4);
        let (a, b) = filters(&w, &trunk);
        check("a", &a, 1e-4);
        check("b", &b, 1e-4);
        let src = excitation(c, 0);
        check("src", &src, 1e-3);
        check("wave", &synthesize(&w, &a, &b, &src), 1e-3);
    }
}
