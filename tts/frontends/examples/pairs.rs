//! Read JSONL with a text field from stdin. Discard any existing annotations.
use std::io::{self, BufRead, Write};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let language = std::env::args().nth(1).ok_or("expected a language")?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let row: serde_json::Value = serde_json::from_str(&line?)?;
        let text = row["text"].as_str().ok_or("expected text")?;
        let grams = match pizza_frontend::grams(&language, text) {
            Ok(grams) => grams,
            Err(error) => {
                writeln!(
                    out,
                    "{}",
                    serde_json::json!({"text": text, "error": error.to_string()})
                )?;
                continue;
            }
        };
        let mut grams = serde_json::to_value(grams)?;
        // Python buckets corpus counts as integers. Runtime grams also accept fractional counts.
        for gram in grams.as_array_mut().unwrap() {
            gram["count"] = 0.into();
        }
        serde_json::to_writer(&mut out, &serde_json::json!({"text": text, "grams": grams}))?;
        writeln!(out)?;
    }
    Ok(())
}
