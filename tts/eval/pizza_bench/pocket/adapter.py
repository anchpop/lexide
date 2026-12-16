"""Benchmark the four official English Kyutai Pocket TTS models."""
import argparse
import subprocess
from pathlib import Path
import importlib.metadata

import torch
from pocket_tts import TTSModel

from bench import measure

MODELS = {
    'pocket-2m': 'english_2m_2026-10',
    'pocket-7m': 'english_7m_2026-10',
    'pocket-18m': 'english_18m_2026-10',
    'pocket': 'english',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--clip', type=Path, help='MP3 output file, untimed')
    args = parser.parse_args()
    language = MODELS[args.model]
    model = TTSModel.load_model(language=language)
    state = model.get_state_for_audio_prompt('alba')
    if args.prepare:
        return
    assert torch.get_num_threads() == 1
    torch.manual_seed(42)

    def synth(text):
        return model.generate_audio(state, text).numpy(), model.sample_rate

    if args.clip:
        text = ("Unfortunately the universe doesn't agree with me. "
                "We'll see which one of us is still standing when this is over.")
        wav, sr = synth(text)
        args.clip.parent.mkdir(exist_ok=True, parents=True)
        subprocess.run([
            'ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(sr),
            '-ac', '1', '-i', '-', '-ar', '24000', '-ac', '1', '-c:a', 'libmp3lame',
            '-b:a', '48k', str(args.clip),
        ], input=wav.astype('<f4').tobytes(), check=True)
        return

    measure(args.model, synth, dict(
        voice='alba', language=language, runtime='Kyutai Pocket TTS Python API',
        package=importlib.metadata.version('pocket-tts'), torch=torch.__version__,
        seed=42, quantize=False, sampler_decode_steps=1,
        source='kyutai/pocket-tts-without-voice-cloning',
        revision='a7056f505a4a8ca72d8b5fb1440071d6f1a35739',
    ))


if __name__ == '__main__':
    main()
