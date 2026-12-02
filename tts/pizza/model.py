"""The speech model: text encoder, timing and melody predictor, and waveform decoder.

A sentence's reading is eight numbers, the mean log phone length and the mean log pitch of four overlapping regions
(``regions``). Training reads them from the recording (``pizza.data.reading``); synthesis draws them from a flow conditioned on
the text and the voice (``Regional``), seeded by the take. With the reading, the voice style and each phone's
prominence, a convolutional head predicts phone lengths and pause presence, and a style-conditioned LSTM predicts
pitch, voicing, energy and cycle jitter per 256-sample frame. The decoder renders 24 kHz audio from the text
encoder's phone states and those controls.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F

from .encoder import TextEncoder
from .styletts import AdainResBlk1d, Decoder
from .text import PHONE_IDS, SYMBOL_TO_ID, SYMBOLS

PHONE_TABLE = torch.zeros(len(SYMBOLS), dtype=torch.bool)
PHONE_TABLE[sorted(PHONE_IDS)] = True
# Punctuation that gets an inference-time minimum pause: 1 phrase-internal, 2 sentence end.
PAUSE_KIND = torch.zeros(len(SYMBOLS), dtype=torch.long)
PAUSE_KIND[[SYMBOL_TO_ID[p] for p in (",", ";", ":", "—")]] = 1
PAUSE_KIND[[SYMBOL_TO_ID[p] for p in (".", "?", "!", "…")]] = 2
PITCH_LIMITS = (math.log(25 / 200), math.log(1000 / 200))      # log(F0 / 200 Hz)
STYLE_HEAD = 16      # the style channels the predictor reads
REGIONS = 4
UNKNOWN = 4          # pizza.labels state of frames whose pitch no tracker confirmed


class UtteranceTooLong(ValueError):
    """The utterance needs more frames than ``max_frames``: split the input."""


def regions(phones):
    """[B, N] the tokens that are word phones -> [B, N, REGIONS] triangular windows on spoken-phone rank."""
    rank = phones.long().cumsum(1) - 1
    pos = rank.clamp_min(0) * (REGIONS - 1) / (phones.sum(1, keepdim=True) - 1).clamp_min(1)
    return (1 - (pos[..., None] - torch.arange(REGIONS, device=phones.device)).abs()).clamp_min(0)


def pool(weights, values):
    w = weights.transpose(1, 2)
    return (w @ values) / w.sum(-1, keepdim=True).clamp_min(1e-6)


def gather(x, index):
    return x[torch.arange(len(x), device=x.device)[:, None], index]


def word_owner(tokens):
    """Each token's word occurrence as ``pizza.text.tokenize`` numbers them (maximal runs of phones), -1 for other tokens."""
    phone = PHONE_TABLE.to(tokens.device)[tokens]
    start = phone & ~F.pad(phone[..., :-1], (1, 0))
    return torch.where(phone, start.long().cumsum(-1) - 1, -1)


class Head(nn.Module):
    def __init__(self, inputs, width, outputs):
        super().__init__()
        self.input = nn.Linear(inputs, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Conv1d(width, width, 3, padding=1), nn.SiLU(),
                                                  nn.Conv1d(width, width, 3, padding=1)) for _ in range(2))
        self.out = nn.Linear(width, outputs)

    def forward(self, x, keep):
        h = self.input(x).transpose(1, 2) * keep[:, None]
        for block in self.blocks:
            h = (h + block(h)) * keep[:, None]
        return self.out(h.transpose(1, 2))


class Regional(nn.Module):
    """A flow (12 Euler steps) over the normalized reading, conditioned on the text pooled over the four regions and the
    voice. ``mean`` and ``scale`` normalize the training set's readings."""

    def __init__(self, width, speakers):
        super().__init__()
        self.voice = nn.Embedding(speakers, 16)
        self.text = nn.Sequential(nn.Linear(width, 24), nn.SiLU())
        self.velocity = nn.Sequential(nn.Linear(REGIONS * 24 + 16 + 2 * REGIONS + 3, 128), nn.SiLU(),
                                      nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2 * REGIONS))
        self.register_buffer("mean", torch.zeros(2 * REGIONS))
        self.register_buffer("scale", torch.ones(2 * REGIONS))

    def condition(self, context, speaker):
        return torch.cat((self.text(context).flatten(1), self.voice(speaker)), 1)

    def forward(self, condition, x, t):
        phase = math.pi * t
        return self.velocity(torch.cat((condition, x, t, phase.sin(), phase.cos()), 1))

    def normalize(self, reading):
        return ((reading - self.mean) / self.scale).clamp(-4, 4)

    def loss(self, condition, target):
        noise = torch.randn_like(target)
        t = torch.rand_like(target[:, :1])
        return (self(condition, noise.lerp(target, t), t) - (target - noise)).square().mean()

    def sample(self, condition, take=None):
        """A normalized reading: from the seeded noise of ``take``, or the central one (from zero) without."""
        x = torch.zeros(len(condition), 2 * REGIONS, device=condition.device)
        if take is not None:
            generator = torch.Generator(device=condition.device).manual_seed(take)
            x = torch.randn(x.shape, device=condition.device, generator=generator)
        for step in range(12):
            x = x + self(condition, x, torch.full_like(x[:, :1], step / 12)) / 12
        return x.clamp(-4, 4)


class Melody(nn.Module):
    """StyleTTS 2's F0/energy branches on a shared bidirectional LSTM: frame inputs -> [B, F, 4] raw pitch, voicing
    logit, energy and jitter."""

    def __init__(self, c, inputs):
        super().__init__()
        d = c.style_prosody_channels
        self.shared = nn.LSTM(inputs, d // 2, batch_first=True, bidirectional=True)

        def branch():
            return nn.ModuleList(AdainResBlk1d(i, o, STYLE_HEAD, c.dropout) for i, o in ((d, d), (d, d // 2), (d // 2, d // 2)))
        self.F0, self.N = branch(), branch()
        self.F0_proj = nn.Conv1d(d // 2, 2, 1)
        self.N_proj = nn.Conv1d(d // 2, 2, 1)

    def forward(self, frames, style):
        x = self.shared(frames)[0].transpose(1, 2)
        f0, n = x, x
        for block in self.F0:
            f0 = block(f0, style)
        for block in self.N:
            n = block(n, style)
        return torch.cat((self.F0_proj(f0), self.N_proj(n)), dim=1).transpose(1, 2)


class Pizza(nn.Module):
    """Inputs per sentence: tokens [B, N], owner [B, N] (``word_owner``), lexical [B, N, len(LEXICAL)], spelling
    [B, W, SPELLING] (``pizza.encoder.word_bytes`` of each word occurrence) and speakers [B]."""

    def __init__(self, config):
        super().__init__()
        self.config = c = config
        code = 4     # per phone: its regions' reading (two values and two zeros) plus its word's prominence
        self.encoder = TextEncoder(c.vocab_size, c.channels)
        self.style = nn.Embedding(len(c.speakers), c.style_dim)
        self.duration = Head(c.channels + STYLE_HEAD + code, c.channels, 2)
        self.prominence = nn.Sequential(nn.Linear(c.channels + code, 48), nn.SiLU(), nn.Linear(48, 1))
        self.prominence_gain = nn.Linear(1, code, bias=False)
        nn.init.zeros_(self.prominence_gain.weight)
        self.melody = Melody(c, c.channels + STYLE_HEAD + code + 4)
        self.regional = Regional(c.channels, len(c.speakers))
        self.decoder = Decoder(c)
        self.register_buffer("phone_tokens", PHONE_TABLE.clone(), persistent=False)
        self.register_buffer("pause_kind", PAUSE_KIND.clone(), persistent=False)

    def context(self, tokens, owner, lexical, spelling, speakers):
        """-> phone states [B, N, C], region weights [B, N, REGIONS], voice styles [B, S], the reading flow's condition."""
        h = self.encoder(tokens, lexical, owner, spelling)
        phones = owner >= 0
        weights = regions(phones)
        return h, weights, self.style(speakers), self.regional.condition(pool(weights * phones[..., None], h), speakers)

    def phones(self, h, weights, style, reading, tokens, owner):
        """A normalized reading [B, 2 * REGIONS] -> duration outputs [B, N, 2] (log(1 + frames), pause presence logit)
        and the predictor's phone inputs."""
        code = weights @ F.pad(reading.reshape(-1, REGIONS, 2), (0, 2))
        # Pool the phones of each word (slot 0 collects the other tokens) and add the word's prominence.
        slot = owner + 1
        inputs = torch.cat((h, code), 2)
        words = torch.zeros_like(inputs).scatter_add(1, slot[:, :, None].expand_as(inputs), inputs)
        counts = torch.zeros_like(slot).scatter_add(1, slot, torch.ones_like(slot)).clamp_min(1)
        salience = self.prominence(words / counts[:, :, None])
        code = code + self.prominence_gain(gather(salience, slot)) * (owner >= 0)[:, :, None]
        x = torch.cat((h, style[:, None, :STYLE_HEAD].expand(-1, h.size(1), -1), code), 2)
        return self.duration(x, tokens != 0), x

    def frames(self, x, owner, durations, frame, style):
        """Frames [B, F] of utterances with these durations -> the decoder's text [B, F, C] and controls [B, F, 4]:
        log(F0 / 200 Hz), voicing, energy and jitter."""
        end = durations.cumsum(1)
        index = torch.searchsorted(end.contiguous(), frame.contiguous(), right=True).clamp_max(durations.size(1) - 1)
        length = durations.gather(1, index)
        place = ((frame - (end - durations).gather(1, index) + 0.5) / length.clamp_min(1)).clamp(0, 1)
        timing = torch.stack((place, (torch.pi * place).sin(), length.log1p(), (owner >= 0).gather(1, index).float()), 2)
        hidden = gather(x, index)
        raw = self.melody(torch.cat((hidden, timing), 2), style[:, :STYLE_HEAD])
        controls = torch.stack((raw[:, :, 0].clamp(*PITCH_LIMITS), raw[:, :, 1].sigmoid(), raw[:, :, 2].clamp(-5, 4),
                                0.35 * raw[:, :, 3].sigmoid()), 2)
        return hidden[:, :, :self.config.channels], controls

    @staticmethod
    def recorded(labels, state, predicted):
        """Label controls [B, F, 4] for the decoder: where no tracker could tell whether a frame is voiced (unknown
        state, voicing 0.5), the predicted pitch and voicing."""
        unknown = ((state == UNKNOWN) & (labels[..., 1] == 0.5))[..., None]
        return torch.cat((torch.where(unknown, predicted[..., :2], labels[..., :2]), labels[..., 2:]), -1)

    def frequency(self, pitch):
        return (self.config.pitch_reference_hz * pitch.float().exp()).clamp(25, self.config.f0_max)

    def render(self, text, controls, style, seed=0, white=None):
        """Whole utterances: text [B, F, C], controls [B, F, 4] -> wave [B, F * hop], and the decoder's features and source."""
        g = self.decoder.generator
        features = self.decoder.features(text, controls[..., :3], style)
        source = g.excitation(self.frequency(controls[..., 0]), controls[..., 1], features, controls[..., 3], seed=seed, white=white)
        return g.render(features, style, source), features, source

    def durations(self, outputs, tokens, speed, comma_pause, stop_pause):
        """Frames per token: every phone at least one, a pause where its logit says so, minimum pauses at punctuation."""
        phone = self.phone_tokens[tokens]
        frames = (outputs[..., 0].clamp(0, 5).expm1() / speed).round().long().maximum(phone.long())
        frames = frames * (phone | (outputs[..., 1] > 0))
        return self.pause_floors(frames, tokens, comma_pause, stop_pause)

    def pause_floors(self, durations, tokens, comma_pause, stop_pause):
        """Minimum pauses (seconds) at punctuation inside the utterance. The
        teacher barely pauses at commas, and learners need the phrasing. A run of marks (``?!``, ``--``) shares
        one minimum, on its first mark; the marks before EOS get none: trailing silence is just latency. A dash
        gets one only where the model pauses there: the same mark joins words (``pimple-faced``)."""
        mask = tokens != 0
        kind = self.pause_kind[tokens]
        kind = torch.where((tokens == SYMBOL_TO_ID["—"]) & (durations == 0), 0, kind) * mask
        marked = kind > 0
        first = marked & ~F.pad(marked[:, :-1], (1, 0))
        run = first.long().cumsum(1) - 1
        size = tokens.shape[1]
        slot = torch.where(marked, run, size)     # tokens that are no mark: a slot of their own
        total = torch.zeros(len(tokens), size + 1, device=tokens.device, dtype=durations.dtype).scatter_add(1, slot, durations)
        stops = torch.zeros_like(total).scatter_add(1, slot, (kind == 2).long())
        seconds = torch.where(stops > 0, stop_pause, comma_pause)
        minimum = torch.ceil(seconds * self.config.sample_rate / self.config.hop).long()
        position = torch.arange(size, device=tokens.device)
        last_phone = torch.where(mask & self.phone_tokens[tokens], position, -1).amax(1)
        final = position > last_phone[:, None]
        deficit = (minimum - total).clamp_min(0).gather(1, slot)
        return durations + torch.where(first & ~final, deficit, 0).to(durations.dtype)

    @torch.inference_mode()
    def prepare(self, tokens, owner, lexical, spelling, speakers, take=None, pitch_range=1.0, speed=1.0,
                comma_pause=0.15, stop_pause=0.3):
        """One sentence's reading (``take``: its seed; None, the central one) -> text, controls, style and durations.
        ``pitch_range`` scales the pitch movement around the voiced mean."""
        h, weights, style, condition = self.context(tokens, owner, lexical, spelling, speakers)
        outputs, x = self.phones(h, weights, style, self.regional.sample(condition, take), tokens, owner)
        durations = self.durations(outputs, tokens, speed, comma_pause, stop_pause)
        n = int(durations.sum())
        if n > self.config.max_frames:
            raise UtteranceTooLong("utterance exceeds max_frames; split the input")
        text, controls = self.frames(x, owner, durations, torch.arange(n, device=tokens.device)[None], style)
        voice = controls[:, :, 1]
        mean = (controls[:, :, 0] * voice).sum() / voice.sum().clamp_min(1e-5)
        controls[:, :, 0] = (mean + (controls[:, :, 0] - mean) * pitch_range).clamp(*PITCH_LIMITS)
        return text, controls, style, durations

    @torch.inference_mode()
    def chunks(self, text, controls, style, seed=0, first=16, chunk=64):
        """PCM [1, samples] pieces of one utterance: ``first`` frames, then ``chunk`` at a time. The spectral head sees
        up to 12 frames either side; the trunk runs with its own halo, including gain interpolation for the source.
        The noise comes in fixed-size seeded blocks, so the audio does not depend on the chunk sizes."""
        n = text.shape[1]
        g = self.decoder.generator
        hop = g.hop
        generator = torch.Generator(device=text.device).manual_seed(seed)
        white = text.new_empty(1, 1, 0)
        source = text.new_empty(1, 0)
        state = None
        white_lo = src_lo = src_hi = out = 0
        while out < n:
            end = min(n, out + (first if out == 0 else chunk))
            lo, hi = max(0, out - 24), min(n, end + 24)
            a, b = max(0, lo - 18), min(n, hi + 18)
            x = self.decoder.features(text[:, a:b], controls[:, a:b, :3], style)
            if hi > src_hi:
                while white_lo + white.size(-1) // hop < b:
                    white = torch.cat((white, torch.randn(1, 1, 64 * hop, generator=generator, device=text.device)), 2)
                segment = controls[:, a:b]
                extra, state = g.excitation_chunk(self.frequency(segment[:, :, 0]), segment[:, :, 1], x, segment[:, :, 3],
                                                  seed=seed, state=state, white=white[:, :, (a - white_lo) * hop:(b - white_lo) * hop],
                                                  lo=src_hi - a, hi=hi - a)
                source = torch.cat((source, extra), 1)
                src_hi = hi
            pcm = g.render(x[:, :, lo - a:hi - a], style, source[:, (lo - src_lo) * hop:(hi - src_lo) * hop])
            yield pcm[:, (out - lo) * hop:(end - lo) * hop]
            out = end
            new_lo = max(0, out - 24)
            source = source[:, (new_lo - src_lo) * hop:].contiguous()
            src_lo = new_lo
            new_white = max(0, new_lo - 18)
            white = white[:, :, (new_white - white_lo) * hop:].contiguous()
            white_lo = new_white
