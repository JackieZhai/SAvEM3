"""Optional prompt-conditioned residual correction in the native EM image grid."""

import torch
from torch import nn
from torch.nn import functional as F


def conv(n, m, stride=1):
    return nn.Sequential(
        nn.Conv2d(n, m, 3, stride=stride, padding=1, bias=False), nn.GroupNorm(4, m), nn.SiLU()
    )


class NativeRefiner(nn.Module):
    """Residual correction at native XY resolution. The output starts as an exact identity."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(5, 12), conv(12, 12))
        self.pool = nn.Sequential(conv(12, 24, 2), conv(24, 24), conv(24, 24))
        self.end = nn.Sequential(conv(36, 12), conv(12, 12), nn.Conv2d(12, 1, 1))
        nn.init.zeros_(self.end[-1].weight)
        nn.init.zeros_(self.end[-1].bias)

    def forward(self, raw, sam, hq, mem, valid=None):
        combined = sam + hq
        x = raw.float()
        support = torch.ones_like(x) if valid is None else valid.float()
        count = support.sum((-2, -1), keepdim=True).clamp(min=1)
        mean = (x * support).sum((-2, -1), keepdim=True) / count
        x = (x - mean) * support
        std = (x.square().sum((-2, -1), keepdim=True) / count).clamp(min=64).sqrt()
        raw_channel = (x / std).clamp(-4, 4)[:, None].expand_as(combined)
        signals = torch.stack(
            (
                raw_channel,
                torch.tanh(sam / 4),
                torch.tanh(hq / 4),
                torch.tanh(mem / 4),
                torch.tanh(combined / 4),
            ),
            2,
        ).flatten(0, 1)
        x = self.stem(signals.contiguous(memory_format=torch.channels_last))
        y = F.interpolate(self.pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return combined + self.end(torch.cat((x, y), 1)).float().reshape_as(combined)
