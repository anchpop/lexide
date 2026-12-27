//! With espeak-ng on PATH: cargo run --release --example pizza -- \
//!   voice.safetensors achernar 'Hello there!' [SEED] | ffplay -f f32le -ar 24000 -ac 1 -
use lexide_tts::pizza::{PizzaOptions, PizzaVoice};
use std::{io::Write, process::Command};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let file = args.next().ok_or("expected voice file")?;
    let speaker = args.next().ok_or("expected speaker")?;
    let text = args.next().ok_or("expected text")?;
    let seed = args.next().map_or(Ok(0), |s| s.parse())?;
    let voice = PizzaVoice::load(&std::fs::read(file)?)?;
    let espeak = voice.espeak.as_ref().ok_or("not an espeak voice")?;
    let mut ipa = Vec::new();
    for chunk in espeak.chunks(&text) {
        let output = Command::new("espeak-ng")
            .args([
                "-v",
                &espeak.spec.voice,
                "-q",
                "--ipa",
                "--sep=_",
                "--",
                &chunk,
            ])
            .output()?;
        if !output.status.success() {
            return Err(String::from_utf8_lossy(&output.stderr).into_owned().into());
        }
        ipa.push(String::from_utf8(output.stdout)?);
    }
    let start = std::time::Instant::now();
    let audio = voice.speak_text(
        &text,
        &ipa,
        &PizzaOptions {
            speaker: Some(speaker),
            seed,
        },
    )?;
    eprintln!("{} samples in {:?}", audio.samples.len(), start.elapsed());
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for sample in audio.samples {
        out.write_all(&sample.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}
