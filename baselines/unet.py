"""U-Net baseline."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_ch + skip_ch, out_ch, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        if diff_x != 0 or diff_y != 0:
            x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNetBaseline(nn.Module):
    """
    Standard U-Net-style baseline with stage-wise cumulative outputs.

    Input:
        x: (B, 9, H, W) shared baseline input; channel 0 is the normalised
        low-fidelity map.

    Output:
        stage-wise cumulative predictions (b1, b2, b3)

    Stage interpretation:
        - B1 head from deeper decoder feature (coarser/global structure)
        - B2 head from mid decoder feature
        - B3 head from final full-resolution decoder feature
    """

    def __init__(self, in_ch: int = 9, base_ch: int = 48, dropout: float = 0.0):
        super().__init__()
        c1 = base_ch
        c2 = base_ch * 2
        c3 = base_ch * 4
        c4 = base_ch * 8

        self.inc = DoubleConv(in_ch, c1, dropout=dropout)
        self.down1 = DownBlock(c1, c2, dropout=dropout)
        self.down2 = DownBlock(c2, c3, dropout=dropout)
        self.down3 = DownBlock(c3, c4, dropout=dropout)

        self.up1 = UpBlock(c4, c3, c3, dropout=dropout)
        self.up2 = UpBlock(c3, c2, c2, dropout=dropout)
        self.up3 = UpBlock(c2, c1, c1, dropout=dropout)

        self.head_b1 = nn.Conv2d(c3, 1, kernel_size=1)
        self.head_b2 = nn.Conv2d(c2, 1, kernel_size=1)
        self.head_b3 = nn.Conv2d(c1, 1, kernel_size=1)

        nn.init.zeros_(self.head_b1.weight)
        nn.init.zeros_(self.head_b1.bias)
        nn.init.zeros_(self.head_b2.weight)
        nn.init.zeros_(self.head_b2.bias)
        nn.init.zeros_(self.head_b3.weight)
        nn.init.zeros_(self.head_b3.bias)

    def forward(self, x: torch.Tensor, max_stage: int = 3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        low = x[:, 0:1]
        height, width = low.shape[-2:]
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        d3 = self.up1(x4, x3)
        b1_delta = F.interpolate(self.head_b1(d3), size=(height, width), mode="bilinear", align_corners=False)
        out_b1 = low + b1_delta
        if max_stage == 1:
            return out_b1, out_b1, out_b1

        d2 = self.up2(d3, x2)
        b2_delta = F.interpolate(self.head_b2(d2), size=(height, width), mode="bilinear", align_corners=False)
        out_b2 = out_b1 + b2_delta
        if max_stage == 2:
            return out_b1, out_b2, out_b2

        d1 = self.up3(d2, x1)
        b3_delta = self.head_b3(d1)
        out_b3 = out_b2 + b3_delta
        return out_b1, out_b2, out_b3
