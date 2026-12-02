"""Cycle phase of the oscillator on sample-rate F0 and jitter depth (``cycles.c``, built on first use)."""

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

_library = None


def library():
    global _library
    if _library is None:
        source = Path(__file__).with_name("cycles.c")
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "pizza"
        built = cache / f"cycles-{hashlib.sha256(source.read_bytes()).hexdigest()[:16]}.so"
        if not built.exists():
            cache.mkdir(parents=True, exist_ok=True)
            partial = built.with_suffix(f".{os.getpid()}.tmp")
            subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(source), "-o", str(partial)], check=True)
            partial.replace(built)
        _library = ctypes.CDLL(str(built))
        _library.cycles.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_uint32,
                                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    return _library


def cycle_phase(hz, depth, rate, seed=0, state=None):
    """hz, depth [B, S] -> per sample the phase in [-0.5, 0.5) of the current cycle and its speed (nominal cycles per
    cycle), and the state [B, 3] that continues the next chunk. ``seed``: an int or one per row."""
    h, d = (v.detach().float().cpu().contiguous().numpy() for v in (hz, depth))
    phase, speed = np.empty_like(h), np.empty_like(h)
    state = np.tile([1.0, 1.0, 0.0], (len(h), 1)) if state is None else state.copy()
    seeds = torch.as_tensor(seed).expand(len(h), 1).flatten().tolist()
    for i in range(len(h)):
        library().cycles(h.shape[1], h[i].ctypes.data, d[i].ctypes.data, rate, int(seeds[i]) & 0xFFFFFFFF,
                         state[i].ctypes.data, phase[i].ctypes.data, speed[i].ctypes.data)
    return torch.from_numpy(phase).to(hz.device), torch.from_numpy(speed).to(hz.device), state
