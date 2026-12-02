from dataclasses import asdict, dataclass, field
import hashlib
import json

CHECKPOINT_FORMAT = 15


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
    # Size of pizza.text.SYMBOLS, which comes from the inventory file.
    vocab_size: int = field(default_factory=lambda: len(__import__("pizza.text", fromlist=["SYMBOLS"]).SYMBOLS))
    channels: int = 192                   # text encoder output: what the predictor and the decoder read per phone
    dropout: float = 0.1                  # in the melody's style blocks, training only
    style_dim: int = 128                  # each voice's style; the predictor reads its first 16 channels
    style_prosody_channels: int = 192     # the melody's LSTM and style blocks
    decoder_channels: int = 256
    generator_channels: int = 144
    max_tokens: int = 512
    max_frames: int = 3000
    energy_mean: float = -4.0
    energy_scale: float = 2.0
    pitch_reference_hz: float = 200.0

    def __post_init__(self):
        from .text import SYMBOLS
        if self.vocab_size != len(SYMBOLS):
            raise ValueError(f"vocab_size must equal the phoneme inventory size {len(SYMBOLS)}")
        if not self.speakers or len(set(self.speakers)) != len(self.speakers):
            raise ValueError("speaker names must be unique and nonempty")
        if self.energy_scale <= 0:
            raise ValueError("the energy scale must be positive")
        if self.hop != 256:
            raise ValueError("expected a 256-sample hop")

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
