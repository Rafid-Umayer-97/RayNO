"""Fourier neural operator baseline (pure PyTorch)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP2d(nn.Module):
    def __init__(self, in_ch: int, hidden_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden_ch, kernel_size=1),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(hidden_ch, out_ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpectralConv2d(nn.Module):
    """
    Standard 2D Fourier layer:
    - rFFT on spatial dims
    - learn low-frequency complex modes
    - inverse rFFT back to spatial domain
    """

    def __init__(self, in_channels: int, out_channels: int, modes_x: int, modes_y: int):
        super().__init__()
        self.out_channels = out_channels
        self.modes_x = modes_x
        self.modes_y = modes_y
        scale = 1.0 / (in_channels * out_channels)
        self.weight_pos = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes_x, modes_y, dtype=torch.cfloat)
        )
        self.weight_neg = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes_x, modes_y, dtype=torch.cfloat)
        )

    def compl_mul2d(self, input_ft: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", input_ft, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        orig_dtype = x.dtype
        batch_size, _, height, width = x.shape
        x_ft = torch.fft.rfft2(x.float(), dim=(-2, -1), norm="ortho")
        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )

        modes_x = min(self.modes_x, height)
        modes_y = min(self.modes_y, width // 2 + 1)
        out_ft[:, :, :modes_x, :modes_y] = self.compl_mul2d(
            x_ft[:, :, :modes_x, :modes_y], self.weight_pos[:, :, :modes_x, :modes_y]
        )
        out_ft[:, :, -modes_x:, :modes_y] = self.compl_mul2d(
            x_ft[:, :, -modes_x:, :modes_y], self.weight_neg[:, :, :modes_x, :modes_y]
        )
        x_out = torch.fft.irfft2(out_ft, s=(height, width), dim=(-2, -1), norm="ortho")
        return x_out.to(dtype=orig_dtype)


class FNOBlock2d(nn.Module):
    def __init__(self, width: int, modes_x: int, modes_y: int, mlp_ratio: int = 2, dropout: float = 0.0):
        super().__init__()
        hidden = width * mlp_ratio
        self.spec = SpectralConv2d(width, width, modes_x, modes_y)
        self.w = nn.Conv2d(width, width, kernel_size=1)
        self.norm = nn.BatchNorm2d(width)
        self.mlp = MLP2d(width, hidden, width, dropout=dropout)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.spec(x) + self.w(x)
        y = self.norm(y)
        y = F.gelu(y)
        z = self.mlp(y)
        z = self.drop(z)
        return x + z


class FNOStage(nn.Module):
    def __init__(self, width: int, modes_x: int, modes_y: int, n_blocks: int, mlp_ratio: int = 2, dropout: float = 0.0):
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                FNOBlock2d(width=width, modes_x=modes_x, modes_y=modes_y, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(n_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class FNOBaseline(nn.Module):
    """
    FNO baseline with the same stage-wise interface as the CNN baseline.

    Input:
        x: (B, 9, H, W) shared baseline input; channel 0 is the normalised
        low-fidelity map.

    Output:
        stage-wise cumulative predictions (b1, b2, b3)
    """

    def __init__(
        self,
        in_ch: int = 9,
        width: int = 32,
        modes_x: int = 16,
        modes_y: int = 16,
        stem_mlp_ratio: int = 2,
        stage_blocks: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        stem_hidden = width * stem_mlp_ratio
        self.lift = nn.Sequential(
            nn.Conv2d(in_ch, stem_hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(stem_hidden, width, kernel_size=1),
        )
        self.stage1 = FNOStage(width=width, modes_x=modes_x, modes_y=modes_y, n_blocks=stage_blocks, dropout=dropout)
        self.stage2 = FNOStage(width=width, modes_x=modes_x, modes_y=modes_y, n_blocks=stage_blocks, dropout=dropout)
        self.stage3 = FNOStage(width=width, modes_x=modes_x, modes_y=modes_y, n_blocks=stage_blocks, dropout=dropout)
        self.head_b1 = nn.Conv2d(width, 1, kernel_size=1)
        self.head_b2 = nn.Conv2d(width, 1, kernel_size=1)
        self.head_b3 = nn.Conv2d(width, 1, kernel_size=1)

        nn.init.zeros_(self.head_b1.weight)
        nn.init.zeros_(self.head_b1.bias)
        nn.init.zeros_(self.head_b2.weight)
        nn.init.zeros_(self.head_b2.bias)
        nn.init.zeros_(self.head_b3.weight)
        nn.init.zeros_(self.head_b3.bias)

    def forward(self, x: torch.Tensor, max_stage: int = 3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        low = x[:, 0:1]
        f0 = self.lift(x)
        f1 = self.stage1(f0)
        out_b1 = low + self.head_b1(f1)
        if max_stage == 1:
            return out_b1, out_b1, out_b1

        f2 = self.stage2(f1)
        out_b2 = out_b1 + self.head_b2(f2)
        if max_stage == 2:
            return out_b1, out_b2, out_b2

        f3 = self.stage3(f2)
        out_b3 = out_b2 + self.head_b3(f3)
        return out_b1, out_b2, out_b3
