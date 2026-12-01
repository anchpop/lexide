"""Text encoding, alignment and synthesis controls."""

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .text import ALWAYS_VOICED, LEXICAL, PHONE_IDS, PHRASE_BREAKS, SYMBOL_TO_ID, SYMBOLS


class UtteranceTooLong(ValueError):
    """The utterance needs more frames than ``max_frames``: split the input."""


def add_lexical_embeddings(module, channels):
    """One embedding per parallel token feature (``pizza.text.LEXICAL``) on ``module``.
    Every feature but stress embeds "none" as zero, so a token without it (a
    language without tone, a pause without a part of speech, a masked word)
    gets nothing added."""
    for name, size in LEXICAL.items():
        setattr(module, name, nn.Embedding(size, channels, padding_idx=None if name == "stress" else 0))


def embed_tokens(module, tokens, lexical):
    """tokens [B, N], lexical [B, N, len(LEXICAL)] -> [B, N, C]."""
    return module.tokens(tokens) + sum(getattr(module, name)(lexical[..., i]) for i, name in enumerate(LEXICAL))


PHONE_TABLE = torch.zeros(len(SYMBOLS), dtype=torch.bool)
PHONE_TABLE[sorted(PHONE_IDS)] = True
BREAK_TABLE = torch.zeros(len(SYMBOLS), dtype=torch.bool)
BREAK_TABLE[[SYMBOL_TO_ID[p] for p in PHRASE_BREAKS]] = True


@dataclass
class Words:
    """The word occurrences of a padded batch, with room for one per token (W = N)."""
    index: torch.Tensor     # [B, N] each token's word, -1 for tokens that are not phones
    members: torch.Tensor   # [B, W, N] 1 where token n belongs to word w (pooling and broadcasting are matrix products)
    mask: torch.Tensor      # [B, W] real words
    phrase: torch.Tensor    # [B, W] the phrase-break tokens before the word: equal within an intonation phrase
    final: torch.Tensor     # [B, W] the last word of its phrase
    same: torch.Tensor      # [B, W, W] two real words of the same phrase

    def pool(self, x):
        """[B, N, C] per token -> [B, W, C] the mean over each word's phones."""
        return (self.members.to(x.dtype) @ x) / self.members.sum(-1, keepdim=True).clamp_min(1).to(x.dtype)

    def spread(self, x):
        """[B, W, C] per word -> [B, N, C] on each word's phones, 0 on other tokens."""
        return self.members.transpose(1, 2).to(x.dtype) @ x

    def standardize(self, x):
        """[B, W] -> z-scores within each phrase (0 for a word alone in its phrase)."""
        same = self.same.to(x.dtype)
        count = same.sum(-1).clamp_min(1)
        mean = (same @ x[..., None])[..., 0] / count
        variance = (same @ (x - mean).square()[..., None])[..., 0] / count
        return (x - mean) * torch.rsqrt(variance + 1e-4) * self.mask


def word_layout(tokens, mask, phones=PHONE_TABLE, breaks=BREAK_TABLE):
    """Word occurrences from the tokens alone, as ``pizza.text.tokenize`` numbers
    them: a word is a maximal run of phones, because break tokens always
    separate words. Phrases end at ``PHRASE_BREAKS`` punctuation. ``phones`` and
    ``breaks`` are per-symbol tables on the tokens' device."""
    phone = phones[tokens] & mask
    start = phone & ~F.pad(phone[:, :-1], (1, 0))
    index = torch.where(phone, start.long().cumsum(1) - 1, -1)
    size = tokens.shape[1]
    members = index[:, None, :] == torch.arange(size, device=tokens.device)[None, :, None]
    words = members.any(-1)
    before = (breaks[tokens] & mask).long().cumsum(1)
    phrase = torch.where(members, before[:, None, :], -1).amax(-1)
    following = F.pad(phrase[:, 1:], (0, 1), value=-1)
    same = (phrase[:, :, None] == phrase[:, None, :]) & words[:, :, None] & words[:, None, :]
    return Words(index, members, words, phrase, words & (following != phrase), same)


def position_in_token(durations, index, frame):
    """[B, F, 3] for frames ``frame`` [B, F] owned by tokens ``index`` [B, F]: where
    the frame's centre sits inside its token (and 1 minus that) and the token's log length."""
    owned = durations.gather(1, index).clamp_min(1)
    start = durations.cumsum(1).gather(1, index) - durations.gather(1, index)
    relative = (frame - start + 0.5) / owned
    return torch.stack((relative, 1 - relative, torch.log1p(owned.float()) / 4), dim=-1)


def length_mask(lengths, size=None):
    size = int(lengths.max()) if size is None else size
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


def rotary_table(size, width, device):
    inverse = 1.0 / (10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width))
    angle = torch.arange(size, device=device, dtype=torch.float32)[:, None] * inverse[None]
    return angle.cos(), angle.sin()


def rotate(x, table):
    cos, sin = table[0].to(x.dtype), table[1].to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    """Self-attention with rotary (relative) positions: no absolute position
    table, so utterances longer than those seen in training stay in range."""

    def __init__(self, channels, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out = nn.Linear(channels, channels)

    def forward(self, x, mask, table):
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rotate(q, table), rotate(k, table), v, attn_mask=mask[:, None, None, :],
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(b, t, c))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.channels)
        self.attention = Attention(c.channels, c.heads, c.dropout)
        self.norm2 = nn.LayerNorm(c.channels)
        self.depthwise = nn.Conv1d(c.channels, c.channels, c.kernel, padding=c.kernel // 2, groups=c.channels)
        self.expand = nn.Linear(c.channels, c.feedforward)
        self.project = nn.Linear(c.feedforward, c.channels)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, mask, table):
        keep = mask[..., None]
        x = (x + self.dropout(self.attention(self.norm1(x), mask, table))) * keep
        # Mask before the convolution so padded positions cannot leak back in.
        y = self.depthwise((self.norm2(x) * keep).transpose(1, 2)).transpose(1, 2)
        y = self.project(self.dropout(F.gelu(self.expand(y))))
        return (x + self.dropout(y)) * keep


class Stack(nn.Module):
    def __init__(self, c, layers):
        super().__init__()
        self.blocks = nn.ModuleList(Block(c) for _ in range(layers))
        self.norm = nn.LayerNorm(c.channels)
        self.width = c.channels // c.heads

    def forward(self, x, mask):
        table = rotary_table(x.shape[1], self.width, x.device)
        for block in self.blocks:
            x = block(x, mask, table)
        return self.norm(x) * mask[..., None]


class Front(nn.Module):
    """``layers`` blocks before a text encoder, added to its input through a projection that starts at zero, so a model
    with a front starts as the one without. The phonemes-only model learns there what yap's hints told the original
    (pizza.distill)."""

    def __init__(self, c, layers):
        super().__init__()
        self.stack = Stack(c, layers)
        self.out = nn.Linear(c.channels, c.channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, mask):
        return x + self.out(self.stack(x, mask)) * mask[..., None]


class Voca(nn.Module):
    """Phoneme, lexical-feature and voice
    embeddings, the transformer text encoder, the token tables, and the
    synthesis-time rules (pause gating and floors, voiced vowels, pitch range and wobble)."""

    def __init__(self, config):
        super().__init__()
        self.config = c = config
        self.tokens = nn.Embedding(c.vocab_size, c.channels, padding_idx=0)
        add_lexical_embeddings(self, c.channels)
        self.voices = nn.Embedding(len(c.speakers), c.channels)
        self.front = Front(c, c.front_layers) if c.front_layers else None
        self.encoder = Stack(c, c.encoder_layers)
        self.register_buffer("phone_tokens", PHONE_TABLE.clone(), persistent=False)
        self.register_buffer("phrase_breaks", BREAK_TABLE.clone(), persistent=False)
        voiced = torch.zeros(c.vocab_size, dtype=torch.bool)
        voiced[[SYMBOL_TO_ID[v] for v in ALWAYS_VOICED]] = True
        self.register_buffer("voiced_tokens", voiced, persistent=False)
        # Punctuation that gets an inference-time minimum pause: 1 phrase-internal, 2 sentence end.
        kind = torch.zeros(c.vocab_size, dtype=torch.long)
        kind[[SYMBOL_TO_ID[p] for p in (",", ";", ":", "—")]] = 1
        kind[[SYMBOL_TO_ID[p] for p in (".", "?", "!", "…")]] = 2
        self.register_buffer("pause_kind", kind, persistent=False)

    def encode(self, tokens, lexical, lengths, speakers):
        if (tokens.ndim != 2 or lexical.shape != (*tokens.shape, len(LEXICAL)) or lengths.shape != (tokens.shape[0],)
                or speakers.shape != lengths.shape):
            raise ValueError(f"expected tokens[B,N], lexical[B,N,{len(LEXICAL)}], lengths[B], speakers[B]")
        # Value checks wait for the GPU; training data was validated when it was loaded.
        if tokens.shape[1] > self.config.max_tokens or not self.training and bool(((lengths < 1) | (lengths > tokens.shape[1])).any()):
            raise ValueError("invalid token length")
        mask = length_mask(lengths, tokens.shape[1])
        x = (embed_tokens(self, tokens, lexical) + self.voices(speakers)[:, None]) * mask[..., None]
        if self.front is not None:
            x = self.front(x, mask)
        return self.encoder(x, mask), mask

    def words(self, tokens, mask):
        return word_layout(tokens, mask, self.phone_tokens, self.phrase_breaks)

    def align(self, durations, token_mask, frames=None):
        """Integer durations (zero is allowed for pause tokens) -> the token each
        frame belongs to [B, F], the frame mask and the frame counts. ``frames``:
        the longest utterance's frame count when the caller knows it (no GPU wait)."""
        if durations.shape != token_mask.shape:
            raise ValueError("invalid durations")
        lengths = durations.sum(1)
        if not self.training:
            if bool((durations < 0).any()) or bool((durations[~token_mask] != 0).any()):
                raise ValueError("invalid durations")
            if bool((lengths < 1).any()):
                raise ValueError("utterance has no frames")
            if bool((lengths > self.config.max_frames).any()):
                raise UtteranceTooLong("utterance exceeds max_frames; split the input")
        size = int(lengths.max()) if frames is None else frames
        frame = torch.arange(size, device=durations.device)[None].expand(durations.shape[0], size).contiguous()
        index = torch.searchsorted(durations.cumsum(1), frame, right=True).clamp(max=durations.shape[1] - 1)
        return index, frame < lengths[:, None], lengths

    def gate_pauses(self, frames, presence, tokens, mask):
        """Every phoneme is audible for at least one frame. A pause-capable token
        (edge, punctuation, word boundary) lasts its predicted length when the
        presence logit says there is a pause, and vanishes otherwise."""
        present = self.phone_tokens[tokens] | (presence > 0)
        return torch.where(present, frames.clamp_min(1), torch.zeros_like(frames)) * mask

    def pause_floors(self, durations, tokens, lengths, mask, comma_pause, stop_pause):
        """Minimum pauses (seconds) at punctuation inside the utterance. The
        teacher barely pauses at commas, and learners need the phrasing. A run of marks (``?!``, ``--``) shares
        one minimum, on its first mark; the marks before EOS get none: trailing silence is just latency. A dash
        gets one only where the model pauses there: the same mark joins words (``pimple-faced``)."""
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

    def voice_vowels(self, prosody, tokens, owner, frame_mask):
        """The pitch tracker missed creaky vowels in the recordings, and the
        voicing predictor learned to drop whole vowels (heard as a whispered
        word). Frames of the inventory's always-voiced phones (in English, every
        vowel; a language's choice, see scripts/build_inventory.py) are kept voiced."""
        vowel = self.voiced_tokens[tokens].gather(1, owner) & frame_mask
        return torch.cat((prosody[..., :1], torch.where(vowel, prosody[..., 1].clamp_min(4.0), prosody[..., 1])[..., None],
                          prosody[..., 2:]), dim=-1)

    def remove_pitch_spikes(self, prosody, tokens, owner):
        """Replace isolated peaks above 9 semitones, or 3 within one always-voiced phone."""
        p = prosody[..., 0]
        left, mid, right = p[:, :-2], p[:, 1:-1], p[:, 2:]
        vowel = self.voiced_tokens[tokens].gather(1, owner)[:, 1:-1]
        inside = vowel & (owner[:, :-2] == owner[:, 2:])
        limit = torch.where(inside, 3., 9.) * (math.log(2) / 12)
        spike = (mid - left > limit) & (mid - right > limit)
        correction = F.pad(torch.where(spike, (left + right) / 2 - mid, 0.), (1, 1))
        return torch.cat(((p + correction[:, :p.shape[1]])[..., None], prosody[..., 1:]), dim=-1)

    @staticmethod
    def check_controls(speed, pitch_shift, pitch_range):
        if not math.isfinite(speed) or not 0.25 <= speed <= 4 or not math.isfinite(pitch_shift) or not 0 <= pitch_range <= 3:
            raise ValueError("speed must be between 0.25 and 4, pitch_shift finite and pitch_range between 0 and 3")

    @staticmethod
    def prosody_condition(prediction):
        """What the decoder (and the source's voicing) is conditioned on when it is not teacher-forced.
        Voicing is the probability, not a decision: where the predictor is unsure (voiced
        consonants, vowel-fricative boundaries) the source crossfades harmonics and noise
        instead of cutting the harmonics and raising the noise 30 dB within a frame."""
        return torch.stack((prediction[..., 0].clamp(-2.0, 1.5), torch.sigmoid(prediction[..., 1]),
                            prediction[..., 2].clamp(-4.5, 3.0)), dim=-1)

    def frequency(self, log_f0):
        c = self.config
        return (c.pitch_reference_hz * torch.exp(log_f0.float())).clamp(25., c.f0_max)

    @staticmethod
    def widen_pitch(prosody, frame_mask, pitch_range):
        """Scale the predicted pitch movement around each utterance's voiced mean.
        Regression predicts a flatter contour than the recordings; values above 1
        restore range (1.0 leaves the prediction untouched)."""
        if isinstance(pitch_range, (int, float)) and pitch_range == 1.0:
            return prosody
        voiced = ((prosody[..., 1] > 0) & frame_mask).to(prosody.dtype)
        mean = (prosody[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
        pitch = prosody[..., 0] + (prosody[..., 0] - mean) * (pitch_range - 1)
        return torch.cat((pitch[..., None], prosody[..., 1:]), dim=-1) * frame_mask[..., None]

    @staticmethod
    def pitch_wobble(shape, semitones, seed, device):
        """Small random pitch movement for the oscillator only (log-F0 units).
        Recorded pitch has cycle-to-cycle irregularity that a predicted contour
        lacks; two thirds of the wobble is slow drift, one third frame-level."""
        generator = torch.Generator().manual_seed(seed + 7919)
        fast = torch.randn(shape, generator=generator)
        slow = F.avg_pool1d(torch.randn(shape[0], 1, shape[1] + 16, generator=generator), 17, stride=1)[:, 0]
        slow = slow / slow.std().clamp_min(1e-6)
        return ((2 * slow + fast) / 5 ** 0.5 * semitones * math.log(2) / 12).to(device)


def build_model(config):
    from .styletts import StyleVoca
    return StyleVoca(config)
