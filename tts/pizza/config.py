from dataclasses import asdict, dataclass, field
import hashlib
import json

CHECKPOINT_FORMAT = 14


def check_format(state, what):
    """Refuse a checkpoint written by another model format."""
    if state.get("format_version") != CHECKPOINT_FORMAT:
        raise ValueError(f"{what} is format {state.get('format_version')}, this code reads format {CHECKPOINT_FORMAT} "
                         "(see pizza.config.CHECKPOINT_FORMAT); retrain it")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Config:
    # Acoustic features (see ``acoustic_config`` for their version).
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 50.0
    feature_version: int = 4
    f0_max: float = 1000.0
    speakers: tuple[str, ...] = ("achernar",)
    hints: bool = True      # reads what only yap knows of the text (``pizza.text.HINTS``), not just phonemes and punctuation
    front_layers: int = 0   # layers in front of both text encoders (``model.Front``): the phonemes-only model's, distilled from a hinted one (pizza.distill)
    # Size of pizza.text.SYMBOLS, which comes from the inventory file.
    vocab_size: int = field(default_factory=lambda: len(__import__("pizza.text", fromlist=["SYMBOLS"]).SYMBOLS))
    # Text encoder and frame-level transformer.
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    encoder_layers: int = 4
    dropout: float = 0.1
    style_dim: int = 128                  # each of the acoustic and the prosodic half
    style_prosody_channels: int = 192
    style_prosody_layers: int = 3
    style_max_duration: int = 64          # frames; duration = sum of this many sigmoids
    decoder_channels: int = 256
    generator_channels: int = 144
    style_encoder_channels: int = 64      # training-only style encoders
    style_encoder_max: int = 512
    crop_frames: int = 256                # training window for the decoder (StyleTTS 2 trains on crops)
    # A pretrained phoneme encoder (pizza.phonebert) feeding the prosody predictor;
    # 0 layers: none. pizza.train --phoneme-encoder fills these from its checkpoint.
    phoneme_encoder_layers: int = 0
    phoneme_encoder_width: int = 256
    phoneme_encoder_heads: int = 4
    phoneme_encoder_feedforward: int = 1024
    max_tokens: int = 512
    max_frames: int = 3000
    mel_mean: float = -5.0
    mel_scale: float = 5.0
    energy_mean: float = -4.0
    energy_scale: float = 2.0
    pitch_reference_hz: float = 200.0

    def __post_init__(self):
        from .text import SYMBOLS
        if self.vocab_size != len(SYMBOLS):
            raise ValueError(f"vocab_size must equal the phoneme inventory size {len(SYMBOLS)}")
        if self.channels % self.heads or (self.channels // self.heads) % 2:
            raise ValueError("channels must be divisible by heads with an even head width")
        if not self.speakers or len(set(self.speakers)) != len(self.speakers):
            raise ValueError("speaker names must be unique and nonempty")
        if min(self.mel_scale, self.energy_scale, self.kernel) <= 0:
            raise ValueError("normalization scales and kernel must be positive")
        if self.hop != 256 or self.kernel % 2 == 0 or self.encoder_layers < 1:
            raise ValueError("expected a 256-sample hop, odd kernel and positive encoder depth")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**{key: tuple(v) if isinstance(v, list) else v for key, v in value.items()})

    @property
    def fingerprint(self):
        return _digest(self.to_dict())

    @property
    def acoustic_config(self):
        """Settings that determine stored wave/mel/prosody tensors. Tokens and
        durations are versioned separately by the annotation layer.
        Feature version 3 added ``pitch_check``, a second pitch tracker's track."""
        fields = ("sample_rate", "hop", "n_fft", "n_mels", "f0_min", "f0_max")
        return {**{key: getattr(self, key) for key in fields}, "feature_version": self.feature_version,
                "pitch_reference_hz": 200, "log_floor": 1e-5}

    @property
    def acoustic_fingerprint(self):
        return _digest(self.acoustic_config)
