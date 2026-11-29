//! Time the v16 coefficient head from tests/export_wavehead.py on CI's CPU runners.
use lexide_tts::{Graph, Tensor, Values};
use std::{fs, path::PathBuf, time::Instant};

fn main() {
    let path = PathBuf::from(std::env::args().nth(1).expect("path to head.onnx"));
    let graph = Graph::load(&fs::read(&path).unwrap()).unwrap();
    for frames in [94, 281] {
        let inputs: Values = [("cond", 144), ("real", 257), ("imag", 257)]
            .into_iter()
            .enumerate()
            .map(|(k, (name, c))| {
                let v = (0..c * frames)
                    .map(|i| (((i + 31 * k) % 97) as f32 - 48.) / 32.)
                    .collect::<Vec<_>>();
                (name.into(), Tensor::new(vec![1, c, frames], v))
            })
            .collect();
        let mut blocks = 0;
        let output = graph.run_with(&inputs, &mut |op, run| {
            blocks += usize::from(op == "WavePointwise");
            run();
        });
        assert_eq!(blocks, 8, "v16 blocks fused");
        let got = &output["spectrum"];
        assert_eq!(got.shape, [1, 2, 257, frames]);
        let bytes = fs::read(path.with_extension(format!("{frames}.f32"))).unwrap();
        assert_eq!(bytes.len(), 4 * got.len());
        let (mut error, mut power) = (0., 0.);
        for (a, b) in got.f32().iter().zip(bytes.chunks_exact(4)) {
            let b = f32::from_le_bytes(b.try_into().unwrap()) as f64;
            error += (*a as f64 - b).powi(2);
            power += b * b;
        }
        let l2 = (error / power).sqrt();
        assert!(l2 < 0.001, "relative L2 vs ORT: {l2}");
        for _ in 0..3 {
            std::hint::black_box(graph.run(&inputs));
        }
        let mut times = [0.; 7];
        for time in &mut times {
            let start = Instant::now();
            std::hint::black_box(graph.run(&inputs));
            *time = start.elapsed().as_secs_f64() * 1000.;
        }
        times.sort_by(f64::total_cmp);
        println!(
            "Wavehax {frames} frames: {:.1} ms/audio s, relative L2 vs ORT {l2:.2e}",
            times[3] * 24000. / (frames * 256) as f64
        );
    }
}
