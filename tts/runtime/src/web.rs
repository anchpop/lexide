//! wasm-bindgen surface for the lexide-speech worker. Grams and options cross as JSON, samples as a Float32Array.

use crate::{Audio, Gram, pizza::PizzaVoice};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(js_name = Voice)]
pub struct WebVoice(PizzaVoice);

fn samples(audio: Result<Audio, String>) -> Result<Vec<f32>, JsError> {
    Ok(audio.map_err(|e| JsError::new(&e))?.samples)
}

#[wasm_bindgen(js_class = Voice)]
impl WebVoice {
    #[wasm_bindgen(constructor)]
    pub fn new(bundle: &[u8]) -> Result<WebVoice, JsError> {
        Ok(Self(
            PizzaVoice::load(bundle).map_err(|e| JsError::new(&e))?,
        ))
    }
    #[wasm_bindgen(getter)]
    pub fn speakers(&self) -> Vec<String> {
        self.0.speakers.clone()
    }
    #[wasm_bindgen(getter, js_name = sampleRate)]
    pub fn sample_rate(&self) -> u32 {
        self.0.sample_rate
    }
    /// The espeak voice name, for languages whose text espeak-ng reads.
    #[wasm_bindgen(getter)]
    pub fn espeak(&self) -> Option<String> {
        self.0.espeak.as_ref().map(|e| e.spec.voice.clone())
    }
    /// The stretches of `text` to phonemize for `speak_text`.
    pub fn chunks(&self, text: &str) -> Result<Vec<String>, JsError> {
        let espeak = self.0.espeak.as_ref();
        Ok(espeak
            .ok_or_else(|| JsError::new("this voice does not read espeak's phones"))?
            .chunks(text))
    }
    pub fn speak(&self, grams: &str, options: &str) -> Result<Vec<f32>, JsError> {
        let grams: Vec<Gram> = serde_json::from_str(grams)?;
        samples(self.0.speak(&grams, &serde_json::from_str(options)?))
    }
    /// Speaks a text front end's grams.
    #[wasm_bindgen(js_name = speakFrontEnd)]
    pub fn speak_front_end(&self, grams: &str, options: &str) -> Result<Vec<f32>, JsError> {
        let grams = serde_json::from_str(grams)?;
        samples(
            self.0
                .speak_front_end(grams, &serde_json::from_str(options)?),
        )
    }
    /// Speaks text given espeak's output for each of its `chunks`.
    #[wasm_bindgen(js_name = speakText)]
    pub fn speak_text(
        &self,
        text: &str,
        ipa: Vec<String>,
        options: &str,
    ) -> Result<Vec<f32>, JsError> {
        samples(
            self.0
                .speak_text(text, &ipa, &serde_json::from_str(options)?),
        )
    }
    pub fn warmup(&self) -> Result<(), JsError> {
        self.0.warmup().map_err(|e| JsError::new(&e))
    }
}
