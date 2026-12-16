import torch
from matcha.cli import load_matcha, load_vocoder, text_to_sequence, intersperse, to_waveform
from bench import measure

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(0)
device = torch.device('cpu')
model = load_matcha('matcha_ljspeech', 'assets/matcha_ljspeech.ckpt', device)
vocoder, denoiser = load_vocoder('hifigan_T2_v1', 'assets/generator_v1', device)


@torch.inference_mode()
def synth(text):
    # matcha.cli.process_text minus logging and the phone pretty-printer.
    ids = intersperse(text_to_sequence(text.strip(), ['english_cleaners2'])[0], 0)
    x = torch.tensor(ids, dtype=torch.long)[None]
    lengths = torch.tensor([x.shape[-1]], dtype=torch.long)
    out = model.synthesise(x, lengths, n_timesteps=10, temperature=0.667,
                           spks=None, length_scale=0.95)
    return to_waveform(out['mel'], vocoder, denoiser, 0.00025).numpy(), 22050


measure('matcha', synth, dict(voice='matcha_ljspeech', runtime=f'PyTorch {torch.__version__} CPU',
        model='shivammehta25/Matcha-TTS@bd4d90d93214b37f7a159cf205ae85762c2c10aa',
        settings='CLI unbatched defaults: 10 ODE steps, temperature 0.667, length_scale 0.95, HiFi-GAN T2 v1, denoiser 0.00025; seed 0'))

from sample_mp import sample
sample("matcha", synth)
