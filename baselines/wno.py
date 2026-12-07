"""Wavelet neural operator baseline with fixed Haar wavelets."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _haar_fwd(x: torch.Tensor) -> torch.Tensor:
    """2-D Haar wavelet decomposition.

    x  : (B, C, H, W), with H and W even.
    out: (B, 4C, H/2, W/2), subbands [LL, LH, HL, HH] stacked along channels.
    """
    x = x.contiguous()
    a = x[:, :, 0::2, 0::2]   # even-row, even-col
    b = x[:, :, 1::2, 0::2]   # odd-row,  even-col
    c = x[:, :, 0::2, 1::2]   # even-row, odd-col
    d = x[:, :, 1::2, 1::2]   # odd-row,  odd-col
    ll = (a + b + c + d) * 0.25
    lh = (a + b - c - d) * 0.25
    hl = (a - b + c - d) * 0.25
    hh = (a - b - c + d) * 0.25
    return torch.cat([ll, lh, hl, hh], dim=1)


def _haar_inv(sub: torch.Tensor) -> torch.Tensor:
    """2-D Haar wavelet reconstruction (exact inverse of _haar_fwd).

    sub: (B, 4C, H/2, W/2), subbands [LL, LH, HL, HH] stacked along channels.
    out: (B, C, H, W)
    """
    ll, lh, hl, hh = sub.chunk(4, dim=1)
    B, C, Hh, Wh = ll.shape
    out = torch.empty(B, C, Hh * 2, Wh * 2, device=sub.device, dtype=sub.dtype)
    out[:, :, 0::2, 0::2] = ll + lh + hl + hh
    out[:, :, 1::2, 0::2] = ll + lh - hl - hh
    out[:, :, 0::2, 1::2] = ll - lh + hl - hh
    out[:, :, 1::2, 1::2] = ll - lh - hl + hh
    return out


class _WNOBlock(nn.Module):
    """Single WNO layer: wavelet-domain mixing + full-resolution bypass."""

    def __init__(self, ch: int):
        super().__init__()
        # Learned 1x1 conv that mixes all four wavelet subbands jointly
        self.wave_mix = nn.Conv2d(4 * ch, 4 * ch, 1)
        # Full-resolution bypass (local spatial context)
        self.bypass = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.gn = nn.GroupNorm(8, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sub   = _haar_fwd(x)                          # (B, 4C, H/2, W/2)
        sub   = F.gelu(self.wave_mix(sub))             # mix in wavelet domain
        wave  = _haar_inv(sub)                         # (B, C, H, W)
        return F.gelu(self.gn(wave + self.bypass(x)))


class WNOBaseline(nn.Module):
    """Wavelet Neural Operator baseline using fixed 2-D Haar wavelets (pure PyTorch).

    The wavelet decomposition and reconstruction use fixed coefficients; only the subband mixing weights and bypass convolutions
    are learnable.

    All three stage slots return the same prediction (residual on low-fidelity input).
    """

    def __init__(self, in_ch: int = 9, width: int = 96, n_blocks: int = 11):
        super().__init__()
        self.lift = nn.Sequential(
            nn.Conv2d(in_ch, width, 1),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[_WNOBlock(width) for _ in range(n_blocks)])
        self.head = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self, x: torch.Tensor, max_stage: int = 3
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        low  = x[:, 0:1]
        feat = self.lift(x.contiguous())
        feat = self.blocks(feat)
        pred = low + self.head(feat)
        return pred, pred, pred
