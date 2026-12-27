//! Pizza v32 and later. A single utterance per call, with no implicit padding,
//! hand-written pronunciation rules or post-hoc prosody repair.
mod bert;
mod encoder;
mod heteronyms;
mod nn;
mod prosody;
mod render;
mod tokenize;
use encoder::encode;
use serde::Deserialize;
use serde_json::Value;
use std::{collections::HashMap, sync::OnceLock};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Input {
    seq: Vec<[i64; 8]>,
    words: Vec<String>,
    piece_ids: Vec<usize>,
    piece_owners: Vec<i64>,
}

struct Weight {
    shape: Vec<usize>,
    data: Vec<f32>,
    packed: OnceLock<Vec<f32>>,
}
struct Weights {
    manifest: Value,
    tensors: HashMap<String, Weight>,
}
impl Weights {
    /// Safetensors subset emitted by the Pizza exporter (little-endian F32 or block I8).
    fn load(bytes: &[u8]) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Header {
            dtype: String,
            shape: Vec<usize>,
            data_offsets: [usize; 2],
        }
        let (size, rest) = bytes.split_at_checked(8).ok_or("missing tensor header")?;
        let size = usize::try_from(u64::from_le_bytes(size.try_into().unwrap()))
            .map_err(|_| "header too large")?;
        let (json, data) = rest
            .split_at_checked(size)
            .ok_or("truncated tensor header")?;
        let mut headers: HashMap<String, Value> =
            serde_json::from_slice(json).map_err(|e| e.to_string())?;
        let meta = headers.remove("__metadata__").ok_or("missing metadata")?;
        let manifest =
            serde_json::from_str(meta["manifest"].as_str().ok_or("missing Pizza manifest")?)
                .map_err(|e| e.to_string())?;
        let mut tensors = HashMap::<String, Weight>::new();
        let mut ranges = Vec::new();
        for (name, item) in headers {
            let Header {
                dtype,
                shape,
                data_offsets: [start, end],
            } = serde_json::from_value(item).map_err(|e| e.to_string())?;
            let slice = data.get(start..end).ok_or("invalid tensor extent")?;
            let width = match dtype.as_str() {
                "F32" => 4usize,
                "I8" => 1,
                _ => return Err(format!("unsupported dtype for {name}")),
            };
            if shape.iter().copied().try_fold(width, usize::checked_mul) != Some(slice.len()) {
                return Err(format!("invalid tensor {name}"));
            }
            ranges.push((start, end, name, shape, width));
        }
        ranges.sort_unstable();
        let mut at = 0;
        for &(start, end, ..) in &ranges {
            if start != at {
                return Err("invalid tensor layout".into());
            }
            at = end;
        }
        if at != data.len() {
            return Err("unexpected data after tensors".into());
        }
        // Load scales before their associated I8 tensors, regardless of file order.
        ranges.sort_unstable_by_key(|r| std::cmp::Reverse(r.4));
        for (start, end, name, shape, width) in ranges {
            let bytes = &data[start..end];
            let data = if width == 4 {
                bytes
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                    .collect()
            } else {
                let scale = tensors
                    .remove(&format!("{name}.scale64"))
                    .ok_or_else(|| format!("missing scale for {name}"))?;
                if bytes.len() % 64 != 0
                    || scale.shape != [bytes.len() / 64]
                    || scale.data.iter().any(|s| !s.is_finite() || *s <= 0.)
                {
                    return Err(format!("invalid scale for {name}"));
                }
                let mut values = Vec::with_capacity(bytes.len());
                for (block, factor) in bytes.chunks_exact(64).zip(scale.data) {
                    values.extend(block.iter().map(|&v| (v as i8) as f32 * factor));
                }
                values
            };
            tensors.insert(
                name,
                Weight {
                    data,
                    shape,
                    packed: OnceLock::new(),
                },
            );
        }
        Ok(Self { manifest, tensors })
    }
    fn get(&self, name: &str) -> &[f32] {
        &self.tensors[name].data
    }
    fn shape(&self, name: &str) -> &[usize] {
        &self.tensors[name].shape
    }
}

/// One language's Pizza weights, tokenizers and performance model.
pub struct PizzaVoice {
    pub sample_rate: u32,
    pub speakers: Vec<String>,
    /// How to read espeak-ng's phones, for languages whose text it handles.
    pub espeak: Option<crate::Espeak>,
    frontend: tokenize::Frontend,
    heads: Option<heteronyms::Heads>,
    weights: Weights,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PizzaOptions {
    pub speaker: Option<String>,
    /// Excitation noise and, for voices that vary their delivery, the reading.
    pub seed: u32,
}

impl PizzaVoice {
    pub fn load(bundle: &[u8]) -> Result<Self, String> {
        let mut weights = Weights::load(bundle)?;
        let heads = weights.manifest["heteronyms"].take();
        let m = &weights.manifest;
        if m["sampleRate"] != 24000
            || m["hop"] != 256
            || m["maxTokens"] != 512
            || m["maxFrames"] != 3000
            || m["bertVocab"].as_array().map(Vec::len)
                != weights
                    .tensors
                    .get("bert.embeddings.word_embeddings.weight")
                    .map(|t| t.shape[0])
        {
            return Err("unsupported Pizza voice".into());
        }
        let speakers: Vec<String> =
            serde_json::from_value(m["speakers"].clone()).map_err(|e| e.to_string())?;
        let shared = m["sharedEncoder"] == true;
        if speakers.len() != 6
            || (shared
                && (!weights.tensors.contains_key("encoder.tiny.weight")
                    || !weights.tensors.contains_key("render.bridge.1.weight")))
            || (!shared && !weights.tensors.contains_key("render.tokens.weight"))
            || !weights.tensors.contains_key("fix.phone.weight")
        {
            return Err("incomplete Pizza voice".into());
        }
        for (key, width) in [("encoder.tiny.weight", 128), ("render.tiny.weight", 192)] {
            if let Some(weight) = weights.tensors.get(key)
                && weight.shape != [width, weights.bert_width()]
            {
                return Err(format!("invalid BERT projection {key}"));
            }
        }
        let frontend = tokenize::Frontend::new(
            m,
            weights.shape("bert.embeddings.position_embeddings.weight")[0],
        )?;
        let espeak = serde_json::from_value::<Option<_>>(m["espeak"].clone())
            .map_err(|e| e.to_string())?
            .map(|spec| crate::Espeak::new(spec, frontend.phones()));
        Ok(Self {
            sample_rate: 24000,
            speakers,
            espeak,
            heads: if heads.is_null() {
                None
            } else {
                Some(heteronyms::Heads::load(
                    heads,
                    m["frontend"]["language"].as_str().unwrap_or_default(),
                    &frontend,
                    weights.bert_width(),
                )?)
            },
            frontend,
            weights,
        })
    }
    pub fn speak(
        &self,
        grams: &[crate::Gram],
        options: &PizzaOptions,
    ) -> Result<crate::Audio, String> {
        let input = self.frontend.prepare(grams)?;
        let features = bert::features(&self.weights, &input);
        self.synthesize(input, &features, options)
    }
    fn synthesize(
        &self,
        input: Input,
        features: &[f32],
        options: &PizzaOptions,
    ) -> Result<crate::Audio, String> {
        let speaker = match &options.speaker {
            None => 0,
            Some(name) => self
                .speakers
                .iter()
                .position(|s| s == name)
                .ok_or_else(|| format!("no speaker {name}"))?,
        };

        if input.seq.len() > 512 {
            return Err("utterance exceeds the voice token limit".into());
        }
        let hidden = encoder::text(&self.weights, &input.seq, &input.words, features);
        let (durations, controls) = prosody::infer(
            &self.weights,
            &input,
            &hidden,
            features,
            speaker,
            options.seed,
            3000,
        )?;
        // v33 trains only a small acoustic bridge on the same frozen speech states.
        let acoustic = if self.weights.manifest["sharedEncoder"] == true {
            let mut acoustic = self.weights.normalized("render.bridge", &hidden);
            // The shared states blur some phones, so newer voices also name each one.
            if self.weights.tensors.contains_key("render.phone.weight") {
                for (row, token) in acoustic.chunks_exact_mut(192).zip(&input.seq) {
                    nn::add(
                        row,
                        self.weights.row("render.phone.weight", token[0] as usize),
                    );
                }
            }
            acoustic
        } else {
            encode(&self.weights, "render", &input.seq, features, speaker)
        };
        let samples = render::render(
            &self.weights,
            &input.seq,
            &acoustic,
            speaker,
            &durations,
            &controls,
            options.seed,
        );
        if samples.iter().any(|s| !s.is_finite()) {
            return Err("non-finite audio".into());
        }
        Ok(crate::Audio {
            samples,
            sample_rate: self.sample_rate,
        })
    }
    pub fn warmup(&self) -> Result<(), String> {
        let gram = crate::Gram {
            words: vec!["x".into()],
            pos: vec!["X".into()],
            count: 1.,
            phonemes: self.frontend.phones()[0].clone(),
        };
        self.speak(&[gram], &PizzaOptions::default()).map(drop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_blocks() {
        let header = serde_json::json!({
            "__metadata__": {"manifest":"{}"},
            "w": {"dtype":"I8", "shape":[2,64], "data_offsets":[0,128]},
            "w.scale64": {"dtype":"F32", "shape":[2], "data_offsets":[128,136]},
        })
        .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[255; 64]);
        bytes.extend_from_slice(&[127; 64]);
        bytes.extend_from_slice(&0.5f32.to_le_bytes());
        bytes.extend_from_slice(&2f32.to_le_bytes());
        let w = Weights::load(&bytes).unwrap();
        assert_eq!(w.tensors.len(), 1);
        assert_eq!(w.shape("w"), [2, 64]);
        assert_eq!(w.get("w")[..64], [-0.5; 64]);
        assert_eq!(w.get("w")[64..], [254.; 64]);
        bytes.truncate(bytes.len() - 4);
        bytes.extend_from_slice(&f32::NAN.to_le_bytes());
        assert!(Weights::load(&bytes).is_err());
    }

    #[test]
    fn reject_bad_bundles() {
        for bytes in [&[][..], &[0xff; 8], &[8, 0, 0, 0, 0, 0, 0, 0, 0]] {
            assert!(PizzaVoice::load(bytes).is_err());
        }
    }

    #[test]
    #[ignore = "requires exported bundle and corresponding PyTorch reference"]
    fn waveform_parity() {
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let voice = PizzaVoice::load(&read("PIZZA_WEIGHTS")).unwrap();
        let cases: Vec<Value> = serde_json::from_slice(&read("PIZZA_PARITY")).unwrap();
        let grams: Vec<crate::Gram> = serde_json::from_value(cases[0]["grams"].clone()).unwrap();
        let dir = std::path::PathBuf::from(std::env::var_os("PIZZA_RENDER_DIR").unwrap());
        let reference =
            Weights::load(&std::fs::read(dir.join("render-parity.safetensors")).unwrap()).unwrap();
        let wave = reference.get("wave");
        let audio = voice.speak(&grams, &PizzaOptions::default()).unwrap();
        assert_eq!(audio.sample_rate, 24000);
        assert_eq!(audio.samples.len(), wave.len());
        let error = audio
            .samples
            .iter()
            .zip(wave)
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum::<f64>();
        let power = wave.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>();
        let relative = (error / power).sqrt();
        eprintln!("grams to waveform relative RMS error: {relative}");
        assert!(relative < 0.01);
    }
}
