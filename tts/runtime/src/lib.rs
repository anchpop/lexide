//! The Pizza engine: load a voice's SafeTensors bundle with
//! [`pizza::PizzaVoice`] and speak annotated grams, or text through espeak-ng.

mod espeak;
mod frontend;
mod gemm;
mod math;
pub mod pizza;
mod simd;
#[cfg(feature = "web")]
mod web;

pub use espeak::{Espeak, Spec as EspeakSpec};
pub use frontend::{Gram, Spec as FrontendSpec, Tokenizer, Tokens};

/// Mono PCM.
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}
