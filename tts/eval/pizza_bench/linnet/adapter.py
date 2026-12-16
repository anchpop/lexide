from bench import measure
import linnet_tts

model = linnet_tts.Model('local/linnet-en-35m.fp16.safetensors', 'local/tokenizer.model')
model.set_threads(1)
assert model.threads == 1
voice = model.load_voice('local/linnet-en-f1.npy')


def synth(text):
    return model.synthesize(text, voice, temp=0.3, seed=0, threads=1), model.sample_rate


if __name__ == '__main__':
    measure('linnet', synth, dict(voice='linnet-en-f1', runtime='linnet-tts 0.3.0 (official Rust wheel)',
            weights='linnet-en-35m weights-v2 fp16', threads=1, temp=0.3, seed=0,
            cfg=model.default_cfg, eos_threshold=model.default_eos_threshold))
