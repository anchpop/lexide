"""Export the untrained v16 coefficient head for the per-runner CPU benchmark."""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from voca.config import Config
from voca.wavehax import Wavehax


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Wavehax(Config(generator_channels=144))

    def forward(self, cond, real, imag):
        m = self.model
        return m.head(torch.stack([real, imag, m.prior(real), m.prior(imag), m.condition(cond)], 1))


if __name__ == "__main__":
    torch.manual_seed(16)
    torch.set_num_threads(1)
    head = Head().eval()
    with torch.no_grad():   # channel-varying norm gains, biases and residual scales, as in a trained head
        for p in head.parameters():
            p += 0.1 * torch.randn_like(p)
    inputs = [torch.randn(1, c, 94) for c in [144, 257, 257]]
    names = ["cond", "real", "imag"]
    torch.onnx.export(head, tuple(inputs), sys.argv[1], opset_version=18, dynamo=False,
                      input_names=names, output_names=["spectrum"],
                      dynamic_axes={name: {2: "frames"} for name in names} | {"spectrum": {3: "frames"}})

    # The Rust benchmark reads the same deterministic inputs and checks its output before timing.
    import numpy as np
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(sys.argv[1], options, providers=["CPUExecutionProvider"])
    for frames in [94, 281]:
        # A different sequence per input, so swapped inputs fail the check.
        feed = {name: ((np.arange(channels * frames) + 31 * k) % 97 - 48).astype(np.float32).reshape(1, channels, frames) / 32
                for k, (name, channels) in enumerate(zip(names, [144, 257, 257]))}
        session.run(None, feed)[0].astype("<f4").tofile(Path(sys.argv[1]).with_suffix(f".{frames}.f32"))
