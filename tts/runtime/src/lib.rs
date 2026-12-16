//! The lexide-speech engine. For English v32, load a verified SafeTensors
//! bundle with [`pizza::PizzaVoice`]. The direct Rust inference path shares
//! packed matrix kernels and text processing with the legacy runtime.
//!
//! [`Voice`] plays the published pre-v18 `.voca` ONNX bundles. Their exporter
//! (`scripts/export_onnx.py`, `bundle_voice.py`) was removed at the v18
//! consolidation; see commit 869186f1.

mod espeak;
mod frontend;
mod fusion;
mod gemm;
mod graph;
mod math;
mod ops;
pub mod pizza;
mod proto;
mod sampler;
mod simd;
mod tensor;
mod voice;
#[cfg(feature = "web")]
mod web;

pub use espeak::{Espeak, Spec as EspeakSpec};
pub use frontend::{Gram, Spec as FrontendSpec, Tokenizer, Tokens};
pub use graph::{Graph, Values};
pub use sampler::normal;
pub use tensor::{Data, Tensor};
pub use voice::{Audio, Options, STAGES, Synthesis, Trace, Voice};
