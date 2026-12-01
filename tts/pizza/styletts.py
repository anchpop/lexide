"""Style-conditioned text, prosody and waveform decoder. See LICENSE-styletts2."""

import math
import warnings
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm, weight_norm
from .config import Config
from .data import SHAPES
from .model import Voca, length_mask, position_in_token

DURATION_ENCODER_DROPOUT, DURATION_DROPOUT = 0.2, 0.5     # StyleTTS 2's, in training only: between the encoder's LSTMs, before the lengths
WORD_SEMITONES = 6.0                     # the word head's pitch outputs are in units of this many semitones
WORD_FEATURES = 1 + len(SHAPES) + 2      # word_features: prominence, shape probabilities, excursion, final movement

# run_lstm passes each direction's weights separately; compacting these small tensors per call is cheap.
warnings.filterwarnings("ignore", message="RNN module weights are not part of single contiguous chunk")

def run_lstm(lstm, x, lengths):
    """One-layer bidirectional ``lstm`` over [B, T, C] that stops at each row's
    length, as over a packed sequence: the backward direction reads every row
    from its own last step, and padded steps come out zero. Unlike packing it
    needs no host-side lengths and no length-dependent shapes (CUDA graphs)."""
    if lstm.num_layers != 1 or not lstm.bidirectional or not lstm.batch_first or lstm.proj_size:
        raise ValueError("run_lstm expects a one-layer, batch-first, bidirectional LSTM")
    if lengths is None:  # one unpadded utterance
        return lstm(x)[0]
    step = torch.arange(x.shape[1], device=x.device)
    valid = step < lengths.to(x.device)[:, None]
    backwards = torch.where(valid, lengths.to(x.device)[:, None] - 1 - step, step)   # reverses each row's valid part

    def reverse(v):
        return v.gather(1, backwards[..., None].expand_as(v))

    def direction(v, suffix):
        weights = [getattr(lstm, f"{name}_l0{suffix}") for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]
        h = v.new_zeros(1, v.shape[0], lstm.hidden_size)
        return torch.lstm(v, (h, h), weights, True, 1, 0.0, lstm.training, False, True)[0]
    return torch.cat((direction(x, ""), reverse(direction(reverse(x), "_reverse"))), dim=-1) * valid[..., None]


def frames_of(values, index):
    """values [B, N, C] per token, index [B, F] owning token -> [B, F, C] (``t_en @ alignment``)."""
    return values.gather(1, index[..., None].expand(-1, -1, values.shape[-1]))


class AdaIN1d(nn.Module):
    def __init__(self, style_dim, channels):
        super().__init__()
        self.norm = nn.InstanceNorm1d(channels, affine=False)
        self.fc = nn.Linear(style_dim, channels * 2)

    def forward(self, x, s, mask=None):
        """``mask`` [B, 1, T]: normalize over those frames only and zero the others, as if each row came unpadded."""
        gamma, beta = self.fc(s)[..., None].chunk(2, dim=1)
        if mask is None:
            return (1 + gamma) * self.norm(x) + beta
        x, count = x.float(), mask.sum(-1, keepdim=True).clamp_min(1)
        mean = (x * mask).sum(-1, keepdim=True) / count
        variance = ((x - mean).square() * mask).sum(-1, keepdim=True) / count
        return ((1 + gamma) * ((x - mean) / (variance + self.norm.eps).sqrt()) + beta) * mask


class StyleModulation(nn.Module):
    def __init__(self, style_dim, channels):
        super().__init__()
        self.fc = nn.Linear(style_dim, 2 * channels)

    def forward(self, x, style, mask=None):
        scale, bias = self.fc(style)[..., None].chunk(2, dim=1)
        y = x * (1 + scale) + bias
        return y if mask is None else y * mask


class AdaLayerNorm(nn.Module):
    """Layer norm over channels of [B, T, C] with a style-predicted scale and shift."""

    def __init__(self, style_dim, channels):
        super().__init__()
        self.fc = nn.Linear(style_dim, channels * 2)

    def forward(self, x, s):
        gamma, beta = self.fc(s)[:, None].chunk(2, dim=-1)
        return (1 + gamma) * F.layer_norm(x, (self.fc.out_features // 2,)) + beta


class AdainResBlk1d(nn.Module):
    """StyleTTS 2's decoder / F0 / energy block (without its x2 upsampling option)."""

    def __init__(self, dim_in, dim_out, style_dim, dropout=0.0, *, decoder=False):
        super().__init__()
        conv = nn.Conv1d if decoder else lambda *args, **kw: weight_norm(nn.Conv1d(*args, **kw))
        modulation = StyleModulation if decoder else AdaIN1d
        self.conv1 = conv(dim_in, dim_out, 3, 1, 1)
        self.conv2 = conv(dim_out, dim_out, 3, 1, 1)
        self.norm1, self.norm2 = modulation(style_dim, dim_in), modulation(style_dim, dim_out)
        self.conv1x1 = conv(dim_in, dim_out, 1, 1, 0, bias=False) if dim_in != dim_out else None
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, s, mask=None):
        y = self.conv1(self.dropout(F.leaky_relu(self.norm1(x, s, mask), 0.2)))
        y = self.conv2(self.dropout(F.leaky_relu(self.norm2(y, s, mask), 0.2)))
        return (y + (x if self.conv1x1 is None else self.conv1x1(x))) * math.sqrt(0.5)


class DurationEncoder(nn.Module):
    """LSTMs over tokens, each followed by AdaLayerNorm; the style is appended to every layer's input."""

    def __init__(self, style_dim, channels, layers):
        super().__init__()
        self.lstms = nn.ModuleList(nn.LSTM(channels + style_dim, channels // 2, batch_first=True, bidirectional=True) for _ in range(layers))
        self.norms = nn.ModuleList(AdaLayerNorm(style_dim, channels) for _ in range(layers))

    def forward(self, x, style, lengths, mask):
        s = style[:, None].expand(-1, x.shape[1], -1)
        x = torch.cat((x, s), dim=-1) * mask[..., None]
        for lstm, norm in zip(self.lstms, self.norms):
            x = F.dropout(run_lstm(lstm, x, lengths), DURATION_ENCODER_DROPOUT, self.training)
            x = torch.cat((norm(x, style), s), dim=-1) * mask[..., None]
        return x


class WordProsody(nn.Module):
    """Per word occurrence: a prominence score (ranked within its phrase),
    contour-shape logits (``pizza.data.SHAPES``), pitch excursion and phrase-final
    movement (both in ``WORD_SEMITONES``), from the token states pooled over the
    word and a convolution across neighbouring words. Its outputs, as
    ``word_features``, condition the durations and the F0/energy branches."""

    OUTPUTS = 1 + len(SHAPES) + 2

    def __init__(self, inputs, channels=48):
        super().__init__()
        self.input = nn.Linear(inputs, channels)
        self.context = nn.Conv1d(channels, channels, 5, padding=2)
        self.output = nn.Linear(channels, self.OUTPUTS)

    def forward(self, x, words):
        """x [B, N, inputs] per token -> [B, W, OUTPUTS]."""
        keep = words.mask[..., None].to(x.dtype)
        h = F.gelu(self.input(words.pool(x))) * keep
        h = h + F.gelu(self.context(h.transpose(1, 2)).transpose(1, 2)) * keep
        return self.output(h) * keep


def word_features(outputs, words):
    """``WordProsody`` outputs -> the [B, W, WORD_FEATURES] the predictor is conditioned on:
    prominence standardized within the phrase, shape probabilities, excursion, and
    the final movement on phrase-final words (0 elsewhere)."""
    outputs = outputs.float()
    return torch.cat((words.standardize(outputs[..., 0])[..., None], outputs[..., 1:-2].softmax(-1) * words.mask[..., None],
                      outputs[..., -2:-1], outputs[..., -1:] * words.final[..., None]), dim=-1)


def target_features(targets, words):
    """``pizza.data.word_prosody`` targets [B, W, 4] -> the same features and where they were measured, ([B, W, F], [B, W, F])."""
    valid = torch.isfinite(targets) & words.mask[..., None]
    t = targets.nan_to_num()
    shape = F.one_hot(t[..., 1].long().clamp(0, len(SHAPES) - 1), len(SHAPES)).float()
    values = torch.cat((t[..., :1], shape, t[..., 2:] / WORD_SEMITONES), dim=-1)
    return values, torch.cat((valid[..., :1], valid[..., 1:2].expand_as(shape), valid[..., 2:]), dim=-1)


class ProsodyPredictor(nn.Module):
    """StyleTTS 2's prosody predictor. Durations: ``max_duration`` sigmoid bins
    (frames = their sum) plus our pause-presence logit. Per frame: log(F0 /
    reference), voicing logit (F0 branch) and normalized log energy (N branch).

    Ours: a word-level head (``WordProsody``) reads the text and the duration
    encoder's states; its features (or, while training, the recording's) are
    spread back to the word's tokens and from there to its frames, and every
    frame also gets its position inside its phone (``position_in_token``)."""

    def __init__(self, c):
        super().__init__()
        d, s = c.style_prosody_channels, c.style_dim
        self.text_encoder = DurationEncoder(s, d, c.style_prosody_layers)
        self.words = WordProsody(d + d + s)
        self.lstm = nn.LSTM(d + s + WORD_FEATURES, d // 2, batch_first=True, bidirectional=True)
        self.duration_proj = nn.Linear(d, c.style_max_duration + 1)
        self.shared = nn.LSTM(d + s + WORD_FEATURES + 3, d // 2, batch_first=True, bidirectional=True)
        self.F0 = nn.ModuleList([AdainResBlk1d(d, d, s, c.dropout), AdainResBlk1d(d, d // 2, s, c.dropout), AdainResBlk1d(d // 2, d // 2, s, c.dropout)])
        self.N = nn.ModuleList([AdainResBlk1d(d, d, s, c.dropout), AdainResBlk1d(d, d // 2, s, c.dropout), AdainResBlk1d(d // 2, d // 2, s, c.dropout)])
        self.F0_proj = nn.Conv1d(d // 2, 2, 1)
        self.N_proj = nn.Conv1d(d // 2, 1, 1)

    def forward(self, text, style, lengths, mask, words, teacher=None):
        """text [B, N, d] -> token states [B, N, d + s + WORD_FEATURES] (to be repeated per frame), duration
        logits [B, N, bins + 1], word outputs [B, W, WordProsody.OUTPUTS]. ``teacher``: (``pizza.data.word_prosody``
        targets [B, W, 4], [B] whether to use them): where measured, the recording's word features replace the predicted ones."""
        d = self.text_encoder(text, style, lengths, mask)
        outputs = self.words(torch.cat((text, d), dim=-1), words)
        features = word_features(outputs.detach(), words)    # the word head learns only from its own targets
        if teacher is not None:
            values, measured = target_features(teacher[0], words)
            features = torch.where(measured & teacher[1][:, None, None], values, features)
        states = torch.cat((d, words.spread(features).to(d.dtype)), dim=-1)
        timing = F.dropout(run_lstm(self.lstm, states, lengths), DURATION_DROPOUT, self.training)
        return states, self.duration_proj(timing), outputs

    def F0Ntrain(self, frames, style, lengths):
        """Repeated token states with positions [B, F, d + s + WORD_FEATURES + 3] -> [B, F, 3] pitch, voicing
        logit, energy. Each row's are the same whatever it is padded to."""
        x = run_lstm(self.shared, frames, lengths).transpose(1, 2)
        mask = None if lengths is None else length_mask(lengths, frames.shape[1])[:, None].float()
        f0, n = x, x
        for block in self.F0:
            f0 = block(f0, style, mask)
        for block in self.N:
            n = block(n, style, mask)
        return torch.cat((self.F0_proj(f0), self.N_proj(n)), dim=1).transpose(1, 2)


def delayed(wave, delay):
    """wave [B, S] moved ``delay`` samples later (earlier if negative; a [1] tensor), the edge sample repeated."""
    index = (torch.arange(wave.shape[-1], device=wave.device) - delay).clamp(0, wave.shape[-1] - 1)
    return wave[:, index]


class Decoder(nn.Module):
    """StyleTTS 2's AdaIN decoder: text features with F0 and energy, re-injected before every block."""

    def __init__(self, c):
        super().__init__()
        h, s = c.decoder_channels, c.style_dim
        self.reference = c.pitch_reference_hz
        self.encode = AdainResBlk1d(c.channels + 2, h, s, decoder=True)
        self.decode = nn.ModuleList([AdainResBlk1d(h + 2 + 64, h, s, decoder=True) for _ in range(3)] + [AdainResBlk1d(h + 2 + 64, c.generator_channels, s, decoder=True)])
        self.F0_conv = nn.Conv1d(1, 1, 3, padding=1)
        self.N_conv = nn.Conv1d(1, 1, 3, padding=1)
        self.asr_res = nn.Conv1d(c.channels, 64, 1)
        from .wavehax import Wavehax
        self.generator = Wavehax(c)

    def features(self, text, condition, style):
        """text [B, F, C], condition [B, F, 3] (log pitch, voiced, energy) -> generator input [B, G, F]."""
        f0 = self.F0_conv((torch.exp(condition[..., 0]) * condition[..., 1])[:, None])
        n = self.N_conv(condition[:, None, :, 2])
        asr = text.transpose(1, 2)
        x = self.encode(torch.cat((asr, f0, n), dim=1), style)
        residual = self.asr_res(asr)
        for block in self.decode:
            x = block(torch.cat((x, residual, f0, n), dim=1), style)
        return x



class ResBlk(nn.Module):
    """StyleTTS 2's 2-D residual block with 'half' downsampling (style encoder)."""

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.conv1 = spectral_norm(nn.Conv2d(dim_in, dim_in, 3, 1, 1))
        self.conv2 = spectral_norm(nn.Conv2d(dim_in, dim_out, 3, 1, 1))
        self.downsample_res = spectral_norm(nn.Conv2d(dim_in, dim_in, 3, 2, 1, groups=dim_in))
        self.conv1x1 = spectral_norm(nn.Conv2d(dim_in, dim_out, 1, 1, 0, bias=False)) if dim_in != dim_out else None

    def forward(self, x):
        shortcut = x if self.conv1x1 is None else self.conv1x1(x)
        if shortcut.shape[-1] % 2:
            shortcut = torch.cat((shortcut, shortcut[..., -1:]), dim=-1)
        residual = self.conv2(F.leaky_relu(self.downsample_res(self.conv1(F.leaky_relu(x, 0.2))), 0.2))
        return (F.avg_pool2d(shortcut, 2) + residual) * math.sqrt(0.5)


class StyleEncoder(nn.Module):
    """StyleTTS 2's style encoder: a normalized mel [B, 1, mels, frames] (>= 80
    frames) -> style vector. Training-only here."""

    def __init__(self, c):
        super().__init__()
        dim = c.style_encoder_channels
        blocks = [spectral_norm(nn.Conv2d(1, dim, 3, 1, 1))]
        for _ in range(4):
            out = min(dim * 2, c.style_encoder_max)
            blocks.append(ResBlk(dim, out))
            dim = out
        blocks += [nn.LeakyReLU(0.2), spectral_norm(nn.Conv2d(dim, dim, 5, 1, 0)), nn.AdaptiveAvgPool2d(1), nn.LeakyReLU(0.2)]
        self.shared = nn.Sequential(*blocks)
        self.unshared = nn.Linear(dim, c.style_dim)

    def forward(self, mel):
        return self.unshared(self.shared(mel).flatten(1))


class Reading(nn.Module):
    """A distribution over a sentence's delivery: token features [B, N, inputs] and the voice -> mean and log standard deviation [B, Delivery.SIZE]."""

    def __init__(self, inputs, voices, channels=96):
        super().__init__()
        self.input, self.voices = nn.Linear(inputs, channels), nn.Embedding(voices, channels)
        self.convs = nn.ModuleList(nn.Conv1d(channels, channels, 5, padding=2 * d, dilation=d) for d in (1, 2, 4))
        self.attention, self.output = nn.Linear(channels, 1), nn.Linear(channels, 2 * Delivery.SIZE)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, speakers, mask):
        keep = mask[:, None]
        x = (self.input(x) + self.voices(speakers)[:, None]).transpose(1, 2) * keep
        for conv in self.convs:
            x = (x + F.gelu(conv(x))) * keep
        share = self.attention(x.transpose(1, 2)).float().masked_fill(~mask[..., None], -torch.inf).softmax(1).to(x.dtype)
        mean, spread = self.output((x * share.transpose(1, 2)).sum(-1)).float().chunk(2, dim=-1)
        return mean, 2 * torch.tanh(spread / 2)


class Delivery(nn.Module):
    """How a sentence is said beyond its words: a vector drawn anew for every sentence, which the whole prosody
    predictor reads (StyleTTS 2's prosodic style, ours drawn by a conditional VAE instead of diffusion). Ships:
    the ``prior``, what deliveries suit a text in a voice, and the projection to the predictor's style. Training draws
    from the posterior, which has heard the recording (``StyleTrainingSystem.heard``): one text has several
    valid deliveries, and a predictor that has to guess among them learns their average."""

    SIZE = 16

    def __init__(self, c):
        super().__init__()
        self.prior = Reading(c.style_prosody_channels, len(c.speakers))
        self.voices = nn.Embedding(len(c.speakers), c.style_dim)
        self.project = nn.Sequential(nn.Linear(self.SIZE + c.style_dim, c.style_dim), nn.GELU(), nn.Linear(c.style_dim, c.style_dim))

    def style(self, z, speakers):
        return self.project(torch.cat((z.to(self.voices.weight.dtype), self.voices(speakers)), dim=-1))

    @staticmethod
    def draw(reading, variety=1.0, generator=None):
        mean, spread = reading
        return mean + variety * spread.exp() * torch.randn(mean.shape, generator=generator, device=mean.device)


def reading_divergence(posterior, prior):
    """KL(posterior || prior) of two diagonal Gaussians (mean, log standard deviation), in nats per sentence [B]."""
    (a, s), (b, t) = posterior, prior
    return (t - s + ((2 * s).exp() + (a - b).square()) / (2 * (2 * t).exp()) - 0.5).sum(-1)


def recorded_delivery(durations, prosody, index, frame_mask):
    """[B, N, 5] per token, how a recording says it: log length, whether it is said at all, the mean and slope of
    its log pitch and its mean energy, from prosody [B, F, 3] (log pitch, voicing, energy)."""
    relative = position_in_token(durations, index, torch.arange(index.shape[1], device=index.device)[None])[..., 0] - 0.5
    weight = frame_mask.float()

    def tokens(value):
        return torch.zeros(durations.shape, device=value.device).scatter_add(1, index, value * weight)
    count = tokens(torch.ones_like(weight)).clamp_min(1)
    mean = tokens(prosody[..., 0]) / count
    slope = tokens(relative * (prosody[..., 0] - frames_of(mean[..., None], index)[..., 0])) / tokens(relative.square()).clamp_min(1e-2)
    return torch.stack((torch.log1p(durations.float()), (durations > 0).float(), 4 * mean, slope, tokens(prosody[..., 2]) / count), dim=-1)


class StyleVoca(Voca):
    PARAMETER_BUDGET = 30_000_000

    def __init__(self, config=Config()):
        """With ``phoneme_encoder_layers`` set, a phoneme encoder pretrained on text
        (pizza.phonebert) feeds the prosody predictor through ``bert_encoder``, as in
        Kokoro; without one, the predictor reads the text encoder."""
        super().__init__(config)
        c = config
        self.bert = None
        if c.phoneme_encoder_layers:
            from .phonebert import PhoneEncoder, encoder_config
            self.bert = PhoneEncoder(encoder_config(c.phoneme_encoder_width, c.phoneme_encoder_heads, c.phoneme_encoder_feedforward,
                                                    c.dropout), c.phoneme_encoder_layers, front=c.front_layers)
        self.bert_encoder = nn.Linear(c.phoneme_encoder_width if self.bert else c.channels, c.style_prosody_channels)
        self.predictor = ProsodyPredictor(c)
        self.decoder = Decoder(c)
        self.delivery = Delivery(c)
        # How far each frame is through its phone, and how long the phone is: what the decoder must know to place a
        # closure, its release and the rest, and cannot see in a code repeated on every frame. Starts at zero.
        self.frame_place = nn.Linear(2, c.channels, bias=False)
        nn.init.zeros_(self.frame_place.weight)
        # Per voice: the mean acoustic style of the training clips, what inference uses.
        self.register_buffer("style", torch.zeros(len(c.speakers), c.style_dim))

    def prosody_text(self, hidden, tokens, lexical, mask):
        """What the prosody predictor reads of the text."""
        return self.bert_encoder(hidden if self.bert is None else self.bert(tokens, lexical, mask))

    def decoder_text(self, hidden, tokens, durations, index, frame):
        """The text a frame speaks, [B, F, C]: its token's state and, for phones, where in it the frame is
        (``position_in_token``: 0 its start, 1 its end) and the phone's log length. ``index`` [B, F] is each frame's
        token, ``frame`` [B, F] its number in the whole utterance, so that a training window gets the places it has at synthesis."""
        place = position_in_token(durations, index, frame)
        place = torch.stack((2 * place[..., 0] - 1, place[..., 2]), dim=-1) * self.phone_tokens[tokens].gather(1, index)[..., None]
        return frames_of(hidden, index) + self.frame_place(place.to(self.frame_place.weight.dtype))

    def melody(self, states, durations, index, style, lengths):
        """Token states already repeated over whole utterances (``frames_of``) -> [B, F, 3] pitch, voicing logit, energy."""
        frame = torch.arange(index.shape[1], device=index.device)[None]
        frames = torch.cat((states, position_in_token(durations, index, frame).to(states.dtype)), dim=-1)
        return self.predictor.F0Ntrain(frames, style, lengths).float()

    @torch.no_grad()
    def observe_style(self, style, speakers, momentum=0.01):
        """Running mean of the training clips' styles (exponential, like batch norm's)."""
        total = torch.zeros_like(self.style).index_add_(0, speakers, style.float())
        count = torch.zeros(len(self.style), device=style.device).index_add_(0, speakers, torch.ones_like(speakers, dtype=torch.float))
        seen = (count > 0)[:, None]
        self.style.copy_(torch.where(seen, self.style.lerp(total / count.clamp_min(1)[:, None], momentum), self.style))

    def predict_durations(self, logits, tokens, mask, speed=1.0):
        frames = torch.round(torch.sigmoid(logits[..., :-1].float()).sum(-1) / speed).long()
        return self.gate_pauses(frames, logits[..., -1], tokens, mask)

    def predict_reading(self, text, speakers, draw, words, lengths, mask, tokens, speed, comma_pause, stop_pause):
        style = self.delivery.style(draw, speakers)
        states, logits, _ = self.predictor(text, style, lengths, mask, words)
        durations = self.pause_floors(self.predict_durations(logits, tokens, mask, speed), tokens,
                                      mask.sum(1), mask, comma_pause, stop_pause)
        return style, states, durations

    def reading_prosody(self, states, durations, index, style, lengths, tokens, mask, voiced_vowels, pitch_range):
        raw = self.melody(frames_of(states, index), durations, index, style, lengths)
        clean = self.remove_pitch_spikes(raw, tokens, index)
        voiced_vowels = torch.as_tensor(voiced_vowels, device=tokens.device)
        clean = torch.where(voiced_vowels, self.voice_vowels(clean, tokens, index, mask), clean)
        return self.widen_pitch(clean, mask, pitch_range)

    @torch.inference_mode()
    def synthesize(self, tokens, lexical, lengths, speakers, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, pitch_jitter=0.0,
                   voiced_vowels=True, comma_pause=0.0, stop_pause=0.0, take=0, variety=1.0):
        """Free-running synthesis with the stored mean acoustic style and a delivery drawn with the seed ``take`` (``variety``
        times as far from the text's most typical one). One utterance per call."""
        self.check_controls(speed, pitch_shift, pitch_range)
        if len(lengths) != 1:
            raise ValueError("StyleVoca synthesizes one utterance at a time")
        hidden, mask = self.encode(tokens, lexical, lengths, speakers)
        acoustic_style = self.style[speakers]
        text = self.prosody_text(hidden, tokens, lexical, mask)
        generator = torch.Generator(tokens.device).manual_seed(take)
        prior = self.delivery.prior(text, speakers, mask)
        words = self.words(tokens, mask)

        draw = self.delivery.draw(prior, variety, generator)
        style, states, durations = self.predict_reading(text, speakers, draw, words, lengths, mask, tokens,
                                                        speed, comma_pause, stop_pause)
        index, frame_mask, frame_lengths = self.align(durations, mask)
        prosody = self.reading_prosody(states, durations, index, style, frame_lengths, tokens, frame_mask,
                                      voiced_vowels, pitch_range)
        condition = self.prosody_condition(prosody)
        pitch = condition[..., 0] + pitch_shift
        if pitch_jitter > 0:
            pitch = pitch + self.pitch_wobble(pitch.shape, pitch_jitter, seed, pitch.device)
        condition = torch.cat((pitch[..., None], condition[..., 1:]), dim=-1)
        text = self.decoder_text(hidden, tokens, durations, index, torch.arange(index.shape[1], device=index.device)[None])
        features = self.decoder.features(text, condition, acoustic_style)
        with torch.random.fork_rng(devices=[tokens.device] if tokens.device.type == "cuda" else []):
            torch.manual_seed(seed)     # the source draws its noise
            source = self.decoder.generator.excitation(self.frequency(pitch), condition[..., 1], features, seed=seed)
        wave = self.decoder.generator.render(features, acoustic_style, source)
        return wave, frame_lengths * self.config.hop, {"durations": durations, "prosody": prosody, "frame_mask": frame_mask,
                                                       "frame_lengths": frame_lengths,
                                                       "generator": (features, acoustic_style, source)}   # pizza.evaluate re-renders it
