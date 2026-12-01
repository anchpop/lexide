"""Split at 3 kHz. The upper 192 bins form 48 groups of four."""
import torch
from torch import nn


class HighBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.depthwise = nn.Conv2d(128, 128, 3, groups=128, padding=1, padding_mode='reflect', bias=False)
        self.expand = nn.Conv2d(128, 256, 1, groups=4)
        self.contract = nn.Conv2d(256, 128, 1, groups=4)
        self.scale = nn.Parameter(torch.full((1, 128, 1, 1), .125))

    def forward(self, x):
        return x + self.contract(self.expand(self.depthwise(x)).relu()) * self.scale.to(x.dtype)


class SplitHead(nn.Module):
    def __init__(self, low):
        super().__init__()
        self.low = low
        self.high = nn.Sequential(nn.Conv2d(20, 128, 1), *(HighBlock() for _ in range(6)), nn.Conv2d(128, 8, 1))

    def forward(self, planes):
        low = self.low(planes[:, :, :65].contiguous(memory_format=torch.channels_last))
        b, _, _, t = planes.shape
        high = planes[:, :, 65:].reshape(b, 5, 48, 4, t).permute(0, 3, 1, 2, 4).reshape(b, 20, 48, t)
        high = self.high(high.contiguous(memory_format=torch.channels_last))
        high = high.reshape(b, 4, 2, 48, t).permute(0, 2, 3, 1, 4).reshape(b, 2, 192, t)
        return torch.cat((low, high), dim=2)
