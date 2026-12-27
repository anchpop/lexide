//! JSONL: {text} asks for the chunks to phonemize, {text, ipa} reads them, {text, grams} reads a front end's grams and
//! {grams} alone keeps their readings.
use lexide_tts::pizza::PizzaVoice;
use serde_json::{Value, json};
use std::io::{self, BufRead};
fn handle(voice: &PizzaVoice, line: &str, features: bool) -> Result<Value, String> {
    let mut row: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let (typed, read) = (!row["text"].is_null(), !row["grams"].is_null());
    if let Some(text) = row["text"].as_str().filter(|_| !read) {
        let espeak = voice.espeak.as_ref().ok_or("not an espeak voice")?;
        if row["ipa"].is_null() {
            return Ok(json!({"chunks":espeak.chunks(text)}));
        }
        let ipa: Vec<String> =
            serde_json::from_value(row["ipa"].clone()).map_err(|e| e.to_string())?;
        voice.analyze_frontend(espeak.grams(text, &ipa)?, true, features)
    } else {
        voice.analyze_frontend(
            serde_json::from_value(row["grams"].take()).map_err(|e| e.to_string())?,
            typed,
            features,
        )
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut voice = PizzaVoice::load(&std::fs::read(args.next().ok_or("expected voice file")?)?)?;
    let mut features = true;
    for arg in args {
        if arg == "--no-features" {
            features = false;
        } else {
            voice.set_heteronyms(serde_json::from_slice(&std::fs::read(arg)?)?)?;
        }
    }
    if std::env::var_os("PIZZA_GREET").is_some() {
        println!(
            "{}",
            json!({"voice":voice.espeak.as_ref().map(|e| &e.spec.voice)})
        );
    }
    for line in io::stdin().lock().lines() {
        println!(
            "{}",
            handle(&voice, &line?, features).unwrap_or_else(|error| json!({"error":error}))
        );
    }
    Ok(())
}
