"""Direct fit of one clip: audio → per-frame mouth, lung pressure and glottis.

Free harmonic and noise envelopes are first fitted through the renderer alone.
The tract and source are fitted to those envelopes, then refined on the
waveform. No phone information enters. Given a mouth space
(`fit.py out/mouth/mouth-16.pt`) the mouth is `Mouth`: real mouths' shapes,
held to move the way real mouths do. This is the best direct fit. Without
one it is `Maeda`, with a movement prior if given (`fit.py out/prior/prior.pt`).
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from maeda import NAMES, _tables, geometry
from objective import AudioLoss, BandLoss, mel_bank
from prior import Denoiser, Movement
from synth import FFT, SR, Synth, effort, effort_weights, levels, smoothness

OUT = Path(__file__).parent / 'out'
SMOOTHNESS, EFFORT = 1e-4, .1
PRIOR = .5  # Mouth fits then move at the speed of real mouths; Maeda needs 0.6
BAND = 1.  # weight of the band-level loss beside the STFT loss
KNOT = 20  # frames per lung-pressure knot: it moves slowly


class Maeda(nn.Module):
    """Seven factors and velum per frame; pharynx and oral scale for the clip."""
    junction = 16

    def __init__(self, frames, movement=None):
        super().__init__()
        self.movement = movement
        raw = torch.zeros(frames, len(NAMES))
        raw[:, -1] = -2.
        self.raw = nn.Parameter(raw)
        self.scale = nn.Parameter(torch.zeros(2))

    def anatomy(self):
        return .8 + .4*self.scale.sigmoid()

    def forward(self):
        return geometry(self.raw, self.anatomy(), True)[:3]

    def penalty(self, weights):
        value = SMOOTHNESS*smoothness(self.raw) + EFFORT*effort(self.raw, weights)
        return value + PRIOR*self.movement(self.raw) if self.movement else value

    def saved(self):
        return dict(articulation=self.raw.detach(), scale=self.anatomy().detach())


class Mouth(nn.Module):
    """A mouth as MRI outlines show one, moving the way real mouths do.

    A mouth is 73 numbers in cm (mri_tract.measure): 36 gaps between wall and
    tongue from glottis to lips, the 36 section lengths, and how far the
    velum is off the pharynx wall. The lip gap is less 1 mm, which a 2.4 mm
    pixel leaves between shut lips. space holds `centre`, the mean mouth;
    `anatomy`, the ways speakers' mean mouths differ; `basis`, the main
    components of real movement about a speaker's mean, then the port, each
    one sd; and `model`, a prior.Denoiser trained on real movement in those
    coordinates. It is built from research-only data and stays in out/.
    Per frame the fit has the coordinates x, per clip the speaker.
    """
    junction = 17  # the velar bridge: 14 gridlines of pharynx come first

    def __init__(self, frames, space):
        super().__init__()
        for name in ('centre', 'anatomy', 'basis'):
            self.register_buffer(name, space[name])
        self.denoiser = Denoiser(len(self.basis))
        self.denoiser.load_state_dict(space['model'])
        self.denoiser.requires_grad_(False)
        # Maeda's sagittal distance → area along the tongue; the last section is the lips.
        along = F.interpolate(_tables('cpu', torch.float32)[-1].T[None], size=35, mode='linear', align_corners=True)[0]
        self.register_buffer('alpha', torch.cat((1.4*along[0], torch.tensor([2.]))))
        self.register_buffer('beta', torch.cat((along[1], torch.tensor([1.5]))))
        self.x = nn.Parameter(torch.zeros(frames, len(self.basis)))
        self.x.data[:, -1] = -self.centre[72]/self.basis[-1, 72]  # the velum starts on the wall
        self.speaker = nn.Parameter(torch.zeros(len(self.anatomy)))

    def mouth(self):
        return self.centre + self.speaker @ self.anatomy + self.x @ self.basis

    def tube(self, mouth):
        """Mouths [frames, 73] → areas (cm²), section lengths (m), nasal coupling (cm²)."""
        areas = self.alpha * F.softplus(mouth[:, :36], beta=100).pow(self.beta)
        # The outlines never show the pharynx shut (near the larynx they are noise), and English never shuts it.
        areas = torch.cat((.1 + F.softplus(areas[:, :self.junction] - .1, beta=100), areas[:, self.junction:]), 1)
        # A slot 1.5 cm wide, shut until the velum is 1 mm off the wall.
        return (.001 + F.softplus(areas - .001, beta=5000), mouth[:, 36:72].clamp_min(.05)/100,
                1e-6 + 1.5*F.softplus(mouth[:, 72] - .1, beta=100))  # a floor that keeps the audio's gradient

    def forward(self):
        return self.tube(self.mouth())

    def penalty(self, weights):
        # As for Maeda, taking a control's range as five sd.
        value = (SMOOTHNESS*(20*self.x.diff(dim=0)).square().mean() + EFFORT*((self.x/5).square().mean(-1)*weights).mean()
                 + self.speaker.square().sum()/self.x.numel())
        return value + PRIOR*self.denoiser.energy(self.x).mean() if PRIOR else value

    def saved(self):
        return dict(x=self.x.detach(), speaker=self.speaker.detach(), mouth=self.mouth().detach())


def vocode(synth, audio, f0, noise, steps=600):
    """Free per-frame harmonic and noise envelopes through the renderer: what any tract could at best say."""
    bank = mel_bank(FFT, audio.device)
    unmel = bank / bank.sum(0).clamp_min(1e-8)
    envelopes = nn.Parameter(torch.full((len(f0), 2, 80), -4., device=audio.device))
    optimizer = torch.optim.Adam([envelopes], lr=.05)
    objective = AudioLoss(audio)
    for _ in range(steps):
        harmonic, aperiodic = (envelopes @ unmel).exp().unbind(1)
        loss = objective(synth.render(synth.at_harmonics(harmonic, f0), aperiodic[None], f0, len(audio), noise))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return harmonic.detach(), aperiodic.detach()


def fit(audio, f0, voiced, tract=None, steps=(400, 1000), log=None):
    """Returns the tract, raw source [frames, 2], speaker colour and the waveform."""
    frames = len(f0)
    synth = Synth(closures=True).to(audio.device)
    tract = (tract or Maeda(frames)).to(audio.device)
    noise = torch.randn(1, len(audio), device=audio.device)
    lung = nn.Parameter(torch.zeros(frames//KNOT + 2, device=audio.device))
    # The folds start together where there is pitch and apart elsewhere.
    glottis = nn.Parameter(2 - 4*voiced.round())
    colour = nn.Parameter(torch.zeros(3, 8, device=audio.device))
    parameters = [*tract.parameters(), lung, glottis, colour]
    targets = vocode(synth, audio, f0, noise)
    bank = mel_bank(FFT, audio.device)
    objective, bands, weights = AudioLoss(audio), BandLoss(audio), effort_weights(audio)
    number = (synth.frequencies / f0[:, None]).clamp_min(1.)

    def source():
        # Recording level is unknown, so the clip's peak pressure is 8 cmH2O by definition.
        return torch.stack((F.interpolate((lung-lung.max())[None, None], size=frames, mode='linear', align_corners=True)[0, 0],
                            glottis), -1)

    for count, waveform in zip(steps, (False, True)):
        optimizer = torch.optim.Adam(parameters, lr=.03)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, count, .003)
        for step in range(count):
            if waveform:
                output = synth.sound(*tract(), source(), f0, voiced, len(audio), noise, colour, tract.junction)
                sizes = (128, 256) if step < 100 else (256, 512, 1024)
                loss = objective(output, sizes) + BAND*bands(output, sizes)
            else:
                harmonic, aperiodic, tilt = synth.spectra(*tract(), source(), colour, tract.junction)
                loss = sum((((model @ bank.T).clamp_min(1e-5).log() - (target @ bank.T).clamp_min(1e-5).log()).abs().mean(-1)
                            * weight).mean() for model, target, weight in (
                                (harmonic / number**tilt[:, None], targets[0], voiced), (aperiodic, targets[1], 1.)))
            if log and step % 100 == 0:
                print(log, 'waveform' if waveform else 'envelope', step, round(float(loss.detach()), 4), flush=True)
            # Blowing is effort too, where nothing at all is heard.
            loss = (loss + tract.penalty(weights) + SMOOTHNESS*smoothness(glottis)
                    + 20*EFFORT*((weights > 19)*source()[:, 0].sigmoid().square()).mean())
            assert torch.isfinite(loss), step
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 10.)
            optimizer.step()
            schedule.step()
    with torch.no_grad():
        return tract, source(), colour.detach(), synth.sound(*tract(), source(), f0, voiced, len(audio), noise, colour, tract.junction)


def main():
    destination = OUT / 'fit'
    destination.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    for row in json.loads((OUT / 'ablation-data/clips.json').read_text()):
        stem = Path(row['file']).stem
        data = np.load(OUT / 'ablation-data' / (stem+'.npz'))
        audio, f0, voiced = [torch.tensor(data[k], device='cuda') for k in ('audio', 'f0', 'voiced')]
        state = torch.load(sys.argv[1]) if sys.argv[1:] else {}
        tract = Mouth(len(f0), state) if 'basis' in state else Maeda(len(f0), Movement(state) if state else None)
        tract, source, colour, output = fit(audio, f0, voiced, tract, log=stem)
        sf.write(destination / f'{stem}-fit.wav', output.cpu().numpy(), SR, subtype='FLOAT')
        sf.write(destination / f'{stem}-original.wav', data['audio'], SR, subtype='FLOAT')
        with torch.no_grad():
            areas, _, coupling = tract()
            np.savez(destination / f'{stem}-fit.npz', **{k: v.cpu().numpy() for k, v in tract.saved().items()},
                     source=levels(areas, coupling, source, tract.junction).cpu().numpy(), lung_glottis=source.cpu().numpy(),
                     colour=colour.cpu().numpy(), f0=data['f0'],
                     voiced=data['voiced'], phone=data['phone'], relative=data['relative'],
                     phonemes=data['phonemes'], boundaries=data['boundaries'], sentence=row['sentence'],
                     samples=len(audio), sample_rate=SR, control_hz=100, closures=True)


if __name__ == '__main__':
    main()
