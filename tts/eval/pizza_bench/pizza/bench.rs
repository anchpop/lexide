use lexide_tts::pizza::{PizzaOptions, PizzaVoice};
use std::{process::Command, time::Instant};
// Linux CLOCK_PROCESS_CPUTIME_ID. As for the Python adapters, this is
// diagnostic only: the measured wall time includes child processes too.
fn cpu_seconds() -> f64 {
    unsafe extern "C" {
        fn clock_gettime(id: i32, ts: *mut [i64; 2]) -> i32;
    }
    let mut ts = [0i64; 2];
    // SAFETY: Linux x86_64 timespec has two 64-bit longs and ts is writable.
    assert_eq!(unsafe { clock_gettime(2, &mut ts) }, 0);
    ts[0] as f64 + ts[1] as f64 * 1e-9
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let voice = PizzaVoice::load(&std::fs::read(args.next().unwrap())?)?;
    let options = PizzaOptions {
        speaker: Some("achernar".to_owned()),
        seed: 0,
    };
    let text = std::fs::read_to_string(args.next().unwrap())?;
    let prompts: Vec<_> = text.lines().collect();
    assert_eq!(prompts.len(), 5);
    let espeak = voice.espeak.as_ref().ok_or("not an espeak voice")?;
    let synth = |text: &str| -> Result<_, Box<dyn std::error::Error>> {
        let mut ipa = vec![];
        for chunk in espeak.chunks(text) {
            let r = Command::new("espeak-ng")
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
            assert!(r.status.success());
            ipa.push(String::from_utf8(r.stdout)?);
        }
        let grams = voice.espeak.grams(text, &ipa)?;
        Ok(voice.speak(&grams, &options)?)
    };
    synth(prompts[0])?;
    let mut speeds = vec![];
    for i in 0..3 {
        let mut time = 0.0;
        let mut samples = 0;
        for (j, prompt) in prompts.iter().enumerate() {
            let cpu = cpu_seconds();
            let start = Instant::now();
            let audio = synth(prompt)?;
            let elapsed = start.elapsed().as_secs_f64();
            let cpu = cpu_seconds() - cpu;
            assert_eq!(audio.sample_rate, 24000);
            assert!(audio.samples.iter().any(|v| v.abs() > 0.01));
            println!(
                "{i} {j} {} {elapsed:.9} {cpu:.9} {prompt}",
                audio.samples.len()
            );
            time += elapsed;
            samples += audio.samples.len();
        }
        let duration = samples as f64 / 24000.;
        let speed = duration / time;
        println!("pass {i}: {duration:.9} audio s / {time:.9} wall s = {speed:.9}x");
        speeds.push(speed);
    }
    speeds.sort_by(f64::total_cmp);
    println!("median {}", speeds[1]);
    Ok(())
}
