"""RayNO model: geometry features, physics stages and the full network."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    BASE_WIDTH, DB_MAX, DIFF_INNER_WIDTH, DIFF_NUM_DIRS, FLOOR_DB, GEOM_HARD_CH,
    GRAPH_TOPK, GRAPH_WIDTH, MAT_EMBED_DIM, NUM_MATERIALS, RAY_FEAT_CH,
    RESIDUAL_HEAD_BOTTLENECK, SEM_CTX_WIDTH, SEM_HARD_CH, STAGE1_FACTOR_HIDDEN_MODES,
    STAGE1_FUSE_HIDDEN, STAGE1_WAVELET_BOTTLENECK, STAGE2_FUSE_HIDDEN, TRANSPORT_WIDTH,
)
from .data import denorm_db


# ---------------------------------------------------------------------------
# Fixed smoothing kernel (registered as a buffer where it is used)
# ---------------------------------------------------------------------------


def _make_gaussian_kernel(kernel_size: int = 5, sigma: float = 1.0) -> torch.Tensor:
    coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, kernel_size, kernel_size)


_GAUSS5 = _make_gaussian_kernel(5, 1.0)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def pick_gn_groups(channels: int) -> int:
    for g in [8, 4, 2, 1]:
        if channels % g == 0:
            return g
    return 1


def init_small_residual_conv(conv: nn.Conv2d, std: float = 1e-3) -> None:
    nn.init.normal_(conv.weight, mean=0.0, std=std)
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)


# ---------------------------------------------------------------------------
# Geometry transport feature extractor
# ---------------------------------------------------------------------------

class TransportGeometryExtractor(nn.Module):
    """
    Extracts 16 physics-informed geometry channels from SDF + distance map.

    Output channels (0-indexed):
      0  sdf_scaled      8  tan_y
      1  nx_w            9  curvature_w
      2  ny_w           10  wedge_score
      3  tx_dir_x       11  radial_align
      4  tx_dir_y       12  tangential_align
      5  refl_x         13  isb_score
      6  refl_y         14  rsb_score
      7  tan_x          15  corner_fan
    """

    def __init__(self, sdf_clip: float = 3.0, prox_scale: float = 2.0):
        super().__init__()
        sx = torch.tensor([[[[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]]])
        sy = torch.tensor([[[[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]]])
        self.register_buffer("sx", sx)
        self.register_buffer("sy", sy)
        self.sdf_clip   = sdf_clip
        self.prox_scale = prox_scale

    def forward(self, sdf: torch.Tensor, dist_raw: torch.Tensor) -> torch.Tensor:
        sx = self.sx.to(device=sdf.device, dtype=sdf.dtype)
        sy = self.sy.to(device=sdf.device, dtype=sdf.dtype)

        sdf       = torch.clamp(sdf, min=-self.sdf_clip, max=self.sdf_clip)
        sdf_scaled = sdf / self.sdf_clip
        wall_prox  = torch.exp(-self.prox_scale * torch.abs(sdf))

        gx    = F.conv2d(sdf, sx, padding=1)
        gy    = F.conv2d(sdf, sy, padding=1)
        mag_n = torch.sqrt(gx**2 + gy**2 + 1e-8)
        nx, ny = gx / mag_n, gy / mag_n

        tx_dx  = F.conv2d(dist_raw, sx.to(dtype=dist_raw.dtype), padding=1)
        tx_dy  = F.conv2d(dist_raw, sy.to(dtype=dist_raw.dtype), padding=1)
        mag_t  = torch.sqrt(tx_dx**2 + tx_dy**2 + 1e-8)
        tx_x, tx_y = tx_dx / mag_t, tx_dy / mag_t

        dot_tn = tx_x * nx + tx_y * ny
        refl_x = (tx_x - 2.0 * dot_tn * nx) * wall_prox
        refl_y = (tx_y - 2.0 * dot_tn * ny) * wall_prox

        tan_x = -ny * wall_prox
        tan_y =  nx * wall_prox

        kxx       = F.conv2d(nx, sx, padding=1)
        kyy       = F.conv2d(ny, sy, padding=1)
        curvature = torch.tanh(0.5 * (kxx + kyy))
        curvature_w  = curvature * wall_prox
        wedge_score  = torch.abs(curvature_w)

        radial_align     = wall_prox * torch.abs(dot_tn)
        tangential_align = wall_prox * torch.abs(nx * tx_y - ny * tx_x)

        isb_gx  = F.conv2d(tangential_align, sx, padding=1)
        isb_gy  = F.conv2d(tangential_align, sy, padding=1)
        isb_score = torch.sqrt(isb_gx**2 + isb_gy**2 + 1e-8) * wall_prox

        rsb_gx  = F.conv2d(radial_align, sx, padding=1)
        rsb_gy  = F.conv2d(radial_align, sy, padding=1)
        rsb_score = torch.sqrt(rsb_gx**2 + rsb_gy**2 + 1e-8) * wall_prox

        corner_fan = wedge_score * (0.5 * radial_align + 0.5 * tangential_align)

        out = torch.cat([
            sdf_scaled,
            nx * wall_prox,
            ny * wall_prox,
            tx_x, tx_y,
            refl_x, refl_y,
            tan_x, tan_y,
            curvature_w,
            wedge_score,
            radial_align,
            tangential_align,
            isb_score,
            rsb_score,
            corner_fan,
        ], dim=1)

        return out.contiguous(memory_format=torch.channels_last)


# ---------------------------------------------------------------------------
# Coordinates and Fourier features
# ---------------------------------------------------------------------------

class ContinuousCoords(nn.Module):
    """Produces a 4-channel coordinate tensor: [x, y, tx_z_norm, rx_z_norm].

    The spatial grid is generated dynamically from the input tensor shape so
    the module works at any resolution without recompilation.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, tx_z: torch.Tensor, rx_z: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        yy = torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype)
        xx = torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype)
        Y, X = torch.meshgrid(yy, xx, indexing="ij")
        coords  = torch.stack([X, Y], dim=0).unsqueeze(0).expand(B, -1, -1, -1)
        tx_norm = ((tx_z - 2.15) / 0.65).view(B, 1, 1, 1).expand(B, 1, H, W)
        rx_norm = ((rx_z - 1.00) / 0.40).view(B, 1, 1, 1).expand(B, 1, H, W)
        return torch.cat([coords, tx_norm, rx_norm], dim=1)


class FourierFeatures(nn.Module):
    """Lifts C-channel input to C + 2*C*num_bands channels via sinusoidal encoding."""

    def __init__(self, num_bands: int = 8):
        super().__init__()
        self.num_bands = num_bands
        self.register_buffer(
            "freqs", math.pi * (2.0 ** torch.arange(num_bands, dtype=torch.float32))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        angles = x.unsqueeze(-1) * self.freqs
        angles = angles.permute(0, 1, 4, 2, 3).reshape(B, C * self.num_bands, H, W)
        return torch.cat([x, torch.sin(angles), torch.cos(angles)], dim=1)


# ---------------------------------------------------------------------------
# FiLM conditioning
# ---------------------------------------------------------------------------

class GeometryFiLM(nn.Module):
    def __init__(self, feat_channels: int, cond_channels: int):
        super().__init__()
        self.to_affine = nn.Conv2d(cond_channels, 2 * feat_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.to_affine(cond).chunk(2, dim=1)
        gamma = 0.10 * torch.tanh(gamma)
        beta  = 0.10 * torch.tanh(beta)
        return x * (1.0 + gamma) + beta


class MaterialAwareFiLM(nn.Module):
    def __init__(self, feat_channels: int, cond_channels: int):
        super().__init__()
        self.to_affine = nn.Conv2d(cond_channels, 2 * feat_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.to_affine(cond).chunk(2, dim=1)
        gamma = 0.08 * torch.tanh(gamma)
        beta  = 0.08 * torch.tanh(beta)
        return x * (1.0 + gamma) + beta


class GeometryAwareGate(nn.Module):
    def __init__(self, dist_in_channels: int = 9, geom_in_channels: int = GEOM_HARD_CH, hidden: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(dist_in_channels + geom_in_channels, hidden, 1)
        self.conv2 = nn.Conv2d(hidden, 1, 1)

        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(self.conv1.bias)
        nn.init.kaiming_normal_(self.conv2.weight, mode="fan_in", nonlinearity="linear")
        nn.init.constant_(self.conv2.bias, -2.0)

    def forward(self, residual: torch.Tensor, dist_feat: torch.Tensor, geom_hard: torch.Tensor) -> torch.Tensor:
        g = F.gelu(self.conv1(torch.cat([dist_feat, geom_hard], dim=1)))
        g = torch.sigmoid(self.conv2(g))
        return residual * g


# ---------------------------------------------------------------------------
# Spectral / wavelet layers
# ---------------------------------------------------------------------------

class SteerableDirectionalPyramid(nn.Module):
    """Steerable pyramid whose frequency masks are built on-demand and cached.

    Masks are recomputed only when the spatial resolution (H, W) changes,
    so the module works at any resolution without re-instantiation.
    """

    def __init__(self, num_scales: int = 3, num_directions: int = 6):
        super().__init__()
        self.num_scales     = num_scales
        self.num_directions = num_directions

        # Lazy cache – populated by _get_masks on first forward call.
        self._cached_hw        = None
        self._cached_lp_mask   = None
        self._cached_dir_masks = None

    def _build_masks(self, H: int, W: int):
        yy = torch.linspace(-1.0, 1.0, H)
        xx = torch.linspace(-1.0, 1.0, W)
        Y, X = torch.meshgrid(yy, xx, indexing="ij")
        R     = torch.sqrt(X**2 + Y**2) + 1e-8
        Theta = torch.atan2(Y, X)

        masks_raw = []
        for j in range(self.num_scales):
            r_lo = 0.5 ** (j + 1)
            r_hi = 0.5 ** j
            bw   = 0.3 * (r_hi - r_lo) + 1e-8

            radial = (
                0.25 * (1 + torch.cos(math.pi * torch.clamp((r_lo - R) / bw, -1, 0) + math.pi))
                * 0.25 * (1 + torch.cos(math.pi * torch.clamp((R - r_hi) / bw, -1, 0) + math.pi))
            )

            for d in range(self.num_directions):
                center = d * math.pi / self.num_directions
                hw     = math.pi / self.num_directions

                diff1 = torch.abs(torch.atan2(torch.sin(Theta - center), torch.cos(Theta - center)))
                diff2 = torch.abs(torch.atan2(torch.sin(Theta - center - math.pi), torch.cos(Theta - center - math.pi)))

                angular = (
                    0.5 * (1 + torch.cos(math.pi * torch.clamp(diff1 / hw, 0, 1)))
                    + 0.5 * (1 + torch.cos(math.pi * torch.clamp(diff2 / hw, 0, 1)))
                )

                m = radial * angular
                m = (m + torch.flip(m, dims=[0, 1])) / 2.0
                masks_raw.append(m)

        r_lp      = 0.5 ** self.num_scales
        lp_radial = 0.5 * (1 + torch.cos(math.pi * torch.clamp((R - r_lp) / (0.3 * r_lp + 1e-8), 0, 1)))

        total = lp_radial.clone()
        for m in masks_raw:
            total = total + m
        total = torch.clamp(total, min=1e-8)

        lp_mask   = torch.sqrt(lp_radial / total).view(1, 1, H, W)
        dir_masks = torch.stack([torch.sqrt(m / total) for m in masks_raw], dim=0).unsqueeze(0).unsqueeze(2)
        return lp_mask.to(torch.float32), dir_masks.to(torch.float32)

    def _get_masks(self, H: int, W: int, device: torch.device, dtype: torch.dtype):
        """Return (lp_mask, dir_masks) for the given resolution, using the cache."""
        if self._cached_hw != (H, W):
            lp_mask, dir_masks = self._build_masks(H, W)
            self._cached_lp_mask   = lp_mask.to(device=device, dtype=torch.float32)
            self._cached_dir_masks = dir_masks.to(device=device, dtype=torch.float32)
            self._cached_hw        = (H, W)
        return (
            self._cached_lp_mask.to(device=device, dtype=dtype),
            self._cached_dir_masks.to(device=device, dtype=dtype),
        )

    def forward_transform(self, x: torch.Tensor):
        orig_dtype = x.dtype
        B, C, H, W = x.shape
        lp_mask, dir_masks = self._get_masks(H, W, x.device, torch.float32)
        X_freq = torch.fft.fftshift(torch.fft.fft2(x.to(torch.complex64)), dim=(-2, -1))
        lp   = torch.real(torch.fft.ifft2(torch.fft.ifftshift(X_freq * lp_mask, dim=(-2, -1))))
        dirs = torch.real(torch.fft.ifft2(torch.fft.ifftshift(X_freq.unsqueeze(1) * dir_masks, dim=(-2, -1))))
        return lp.to(orig_dtype), dirs.to(orig_dtype)

    def inverse_transform(self, lp: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
        orig_dtype = lp.dtype
        B, C, H, W = lp.shape
        lp_mask, dir_masks = self._get_masks(H, W, lp.device, torch.float32)
        lp_freq   = torch.fft.fftshift(torch.fft.fft2(lp.to(torch.complex64)), dim=(-2, -1)) * lp_mask
        dirs_freq = torch.fft.fftshift(torch.fft.fft2(dirs.to(torch.complex64)), dim=(-2, -1)) * dir_masks
        out = torch.real(torch.fft.ifft2(torch.fft.ifftshift(lp_freq + dirs_freq.sum(dim=1), dim=(-2, -1))))
        return out.to(orig_dtype)


class SpectralConv2dMasked(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: int = 16, hidden_modes: int = 32, pad: int = 12):
        super().__init__()
        self.modes = modes
        self.pad   = pad

        self.proj_in  = nn.Conv2d(in_channels,   hidden_modes, 1)
        self.proj_out = nn.Conv2d(hidden_modes, out_channels,  1)

        scale = 1.0 / (hidden_modes ** 2)
        self.weights1 = nn.Parameter(scale * torch.randn(hidden_modes, hidden_modes, modes, modes, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.randn(hidden_modes, hidden_modes, modes, modes, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor, domain_mask=None) -> torch.Tensor:
        x = self.proj_in(x)

        if domain_mask is not None:
            x = x * domain_mask

        orig_dtype = x.dtype
        x_pad = F.pad(x.to(torch.float32), (self.pad, self.pad, self.pad, self.pad), mode="replicate")
        B, C, H, W = x_pad.shape

        x_ft   = torch.fft.rfft2(x_pad)
        out_ft = x_ft.new_zeros(B, C, H, W // 2 + 1)

        out_ft[:, :, :self.modes, :self.modes] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, :self.modes, :self.modes], self.weights1
        )
        out_ft[:, :, -self.modes:, :self.modes] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, -self.modes:, :self.modes], self.weights2
        )

        out = torch.fft.irfft2(out_ft, s=(H, W))[..., self.pad:-self.pad, self.pad:-self.pad]
        out = self.proj_out(out.to(orig_dtype))

        if domain_mask is not None:
            out = out * domain_mask

        return out


class FactorizedSpectralConv2d(nn.Module):
    """Factorized 2D Fourier layer.

    Alternative to SpectralConv2dMasked that replaces the joint 2D
    spectral mixing (weights shape [C,C,M,M] complex) with two independent
    1-D passes:

      X-pass: rfft1d along W → mix channels with wx[i,o,kW] → irfft1d
      Y-pass: rfft1d along H → mix channels with wy[i,o,kH] → irfft1d
      output = X-pass + Y-pass

    Same proj_in / proj_out projections, same padding, same domain_mask
    handling as SpectralConv2dMasked.

    Parameter count: 2 × hidden_modes² × modes (complex) vs
                     2 × hidden_modes² × modes² (standard).
    """

    def __init__(self, in_channels: int, out_channels: int, modes: int = 16, hidden_modes: int = 32, pad: int = 12):
        super().__init__()
        self.modes = modes
        self.pad   = pad

        self.proj_in  = nn.Conv2d(in_channels,  hidden_modes, 1)
        self.proj_out = nn.Conv2d(hidden_modes, out_channels, 1)

        scale = 1.0 / (hidden_modes ** 2)
        # X-axis: mix W-frequency modes, shared across all H positions [C_in, C_out, modes]
        self.wx = nn.Parameter(scale * torch.randn(hidden_modes, hidden_modes, modes, dtype=torch.cfloat))
        # Y-axis: mix H-frequency modes, shared across all W positions [C_in, C_out, modes]
        self.wy = nn.Parameter(scale * torch.randn(hidden_modes, hidden_modes, modes, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor, domain_mask=None) -> torch.Tensor:
        x = self.proj_in(x)

        if domain_mask is not None:
            x = x * domain_mask

        orig_dtype = x.dtype
        x_pad = F.pad(x.to(torch.float32), (self.pad, self.pad, self.pad, self.pad), mode="replicate")
        B, C, H, W = x_pad.shape
        m = min(self.modes, H // 2 + 1, W // 2 + 1)

        # ---- X-pass: rfft along W (dim=-1), H is kept spatial ----
        xft = torch.fft.rfft(x_pad, dim=-1)          # [B, C, H, W//2+1]
        out_xft = xft.new_zeros(B, C, H, W // 2 + 1)
        out_xft[:, :, :, :m] = torch.einsum(
            "bihk,iok->bohk", xft[:, :, :, :m], self.wx[:, :, :m]
        )
        x_pass = torch.fft.irfft(out_xft, n=W, dim=-1)   # [B, C, H, W]

        # ---- Y-pass: rfft along H (dim=-2), W is kept spatial ----
        yft = torch.fft.rfft(x_pad, dim=-2)          # [B, C, H//2+1, W]
        out_yft = yft.new_zeros(B, C, H // 2 + 1, W)
        out_yft[:, :, :m, :] = torch.einsum(
            "bikw,iok->bokw", yft[:, :, :m, :], self.wy[:, :, :m]
        )
        y_pass = torch.fft.irfft(out_yft, n=H, dim=-2)   # [B, C, H, W]

        # Crop padding and project back to out_channels
        out = (x_pass + y_pass)[..., self.pad:-self.pad, self.pad:-self.pad]
        out = self.proj_out(out.to(orig_dtype))

        if domain_mask is not None:
            out = out * domain_mask

        return out


def _make_spectral_conv(
    in_channels: int,
    out_channels: int,
    modes: int,
    hidden_modes: int,
    pad: int,
    spectral_impl: str,
) -> nn.Module:
    """Factory: returns SpectralConv2dMasked or FactorizedSpectralConv2d."""
    if spectral_impl == "factorized":
        return FactorizedSpectralConv2d(in_channels, out_channels, modes=modes, hidden_modes=hidden_modes, pad=pad)
    elif spectral_impl == "fno":
        return SpectralConv2dMasked(in_channels, out_channels, modes=modes, hidden_modes=hidden_modes, pad=pad)
    else:
        raise ValueError(f"Unknown spectral_impl={spectral_impl!r}. Choose 'fno' or 'factorized'.")


class LocalWaveletPath(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(2)
        self.process   = nn.Conv2d(channels * 4, channels * 4, 3, padding=1, groups=4)
        self.shuffle   = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shuffle(self.process(self.unshuffle(x)))


class BottleneckWaveletPath(nn.Module):
    """Parameter-efficient multiscale local path.

    Keeps the same pixel-unshuffle/shuffle interface as LocalWaveletPath but
    compresses the shuffled channels before the spatial mixing step.
    """

    def __init__(self, channels: int, bottleneck_channels: int):
        super().__init__()
        g = pick_gn_groups(bottleneck_channels)
        self.unshuffle = nn.PixelUnshuffle(2)
        self.reduce = nn.Sequential(
            nn.Conv2d(channels * 4, bottleneck_channels, 1, bias=False),
            nn.GroupNorm(g, bottleneck_channels),
            nn.GELU(),
        )
        self.process = nn.Sequential(
            nn.Conv2d(
                bottleneck_channels,
                bottleneck_channels,
                3,
                padding=1,
                groups=bottleneck_channels,
                bias=False,
            ),
            nn.GroupNorm(g, bottleneck_channels),
            nn.GELU(),
        )
        self.expand = nn.Conv2d(bottleneck_channels, channels * 4, 1, bias=False)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.unshuffle(x)
        x = self.reduce(x)
        x = self.process(x)
        x = self.expand(x)
        return self.shuffle(x)


class BottleneckFuseBlock(nn.Module):
    """Dense spatial fusion with a reduced hidden width."""

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int):
        super().__init__()
        g_hidden = pick_gn_groups(hidden_channels)
        g_out = pick_gn_groups(out_channels)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(g_hidden, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(g_out, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LightweightResidualHead(nn.Module):
    """Parameter-efficient residual projection that preserves input/output width."""

    def __init__(self, channels: int, bottleneck_channels: int):
        super().__init__()
        g = pick_gn_groups(bottleneck_channels)
        self.net = nn.Sequential(
            nn.Conv2d(channels, bottleneck_channels, 1, bias=False),
            nn.GroupNorm(g, bottleneck_channels),
            nn.GELU(),
            nn.Conv2d(
                bottleneck_channels,
                bottleneck_channels,
                3,
                padding=1,
                groups=bottleneck_channels,
                bias=False,
            ),
            nn.GroupNorm(g, bottleneck_channels),
            nn.GELU(),
            nn.Conv2d(bottleneck_channels, channels, 1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FWNOBlockMasked(nn.Module):
    def __init__(
        self,
        width: int,
        modes: int = 16,
        spectral_impl: str = "fno",
        hidden_modes: int = 32,
        wavelet_bottleneck_channels: int | None = None,
    ):
        super().__init__()
        g = pick_gn_groups(width)
        self.fno     = _make_spectral_conv(
            width,
            width,
            modes=modes,
            hidden_modes=hidden_modes,
            pad=12,
            spectral_impl=spectral_impl,
        )
        if wavelet_bottleneck_channels is None:
            self.wavelet = LocalWaveletPath(width)
        else:
            self.wavelet = BottleneckWaveletPath(width, wavelet_bottleneck_channels)
        self.conv    = nn.Conv2d(width, width, 1)
        self.norm    = nn.GroupNorm(g, width)

    def forward(self, x: torch.Tensor, domain_mask=None) -> torch.Tensor:
        y = self.fno(x, domain_mask=domain_mask) + self.wavelet(x) + self.conv(x)
        return F.gelu(self.norm(y))


# ---------------------------------------------------------------------------
# Oriented filter bank
# ---------------------------------------------------------------------------

class EfficientOrientedBank(nn.Module):
    def __init__(self, channels: int, num_angles: int = 8, kernel_size: int = 13):
        super().__init__()
        self.channels   = channels
        self.num_angles = num_angles

        weight = torch.zeros(channels * num_angles, 1, kernel_size, kernel_size)
        nn.init.kaiming_normal_(weight, mode="fan_in", nonlinearity="linear")
        self.weight = nn.Parameter(weight)

        yy = torch.linspace(-(kernel_size // 2), kernel_size // 2, kernel_size)
        xx = torch.linspace(-(kernel_size // 2), kernel_size // 2, kernel_size)
        Y, X = torch.meshgrid(yy, xx, indexing="ij")

        masks = []
        for i in range(num_angles):
            theta     = math.radians(i * (180.0 / num_angles))
            dist_perp = torch.abs(X * math.sin(theta) - Y * math.cos(theta))
            m = torch.exp(-0.5 * (dist_perp / 0.65) ** 2)
            masks.append(m / (m.sum() + 1e-6))

        mask_tensor = torch.stack(masks, dim=0).unsqueeze(1).repeat(channels, 1, 1, 1)
        self.register_buffer("mask", mask_tensor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w   = self.weight * self.mask
        out = F.conv2d(x, w, padding=self.weight.shape[-1] // 2, groups=self.channels)
        B, _, H, W = out.shape
        out = out.reshape(B, self.channels, self.num_angles, H, W).transpose(1, 2).contiguous()
        return out  # [B, A, C, H, W]


class TransportSharpHead(nn.Module):
    def __init__(
        self,
        width: int,
        ray_feat_width: int  = RAY_FEAT_CH,
        geom_hard_width: int = GEOM_HARD_CH,
        sharp_width: int     = TRANSPORT_WIDTH,
        num_angles: int      = 8,
    ):
        super().__init__()
        g_small = pick_gn_groups(sharp_width)
        g_main  = pick_gn_groups(width)

        self.pre = nn.Sequential(
            nn.Conv2d(width + ray_feat_width, sharp_width, 1, bias=False),
            nn.GroupNorm(g_small, sharp_width),
            nn.GELU(),
        )

        self.wavelet = LocalWaveletPath(sharp_width)

        self.long_h   = nn.Conv2d(sharp_width, sharp_width, kernel_size=(1, 17), padding=(0, 8),  groups=sharp_width, bias=False)
        self.long_v   = nn.Conv2d(sharp_width, sharp_width, kernel_size=(17, 1), padding=(8, 0),  groups=sharp_width, bias=False)
        self.long_mix = nn.Sequential(
            nn.Conv2d(2 * sharp_width, sharp_width, 1, bias=False),
            nn.GroupNorm(g_small, sharp_width),
            nn.GELU(),
        )

        self.oriented_bank = EfficientOrientedBank(sharp_width, num_angles=num_angles, kernel_size=13)
        self.orient_logits = nn.Sequential(
            nn.Conv2d(geom_hard_width + ray_feat_width, max(16, sharp_width // 2), 1),
            nn.GELU(),
            nn.Conv2d(max(16, sharp_width // 2), num_angles, 1),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(3 * sharp_width, sharp_width, 1, bias=False),
            nn.GroupNorm(g_small, sharp_width),
            nn.GELU(),
            nn.Conv2d(sharp_width, sharp_width, 3, padding=1, bias=False),
            nn.GroupNorm(g_small, sharp_width),
            nn.GELU(),
        )

        self.post = nn.Sequential(
            nn.Conv2d(sharp_width, width, 1, bias=False),
            nn.GroupNorm(g_main, width),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, geom_hard: torch.Tensor, ray_feat: torch.Tensor) -> torch.Tensor:
        xs   = self.pre(torch.cat([x, ray_feat], dim=1))
        x_hp = xs - F.avg_pool2d(xs, kernel_size=3, stride=1, padding=1)

        wv = self.wavelet(x_hp)
        lg = self.long_mix(torch.cat([self.long_h(x_hp), self.long_v(x_hp)], dim=1))

        bank     = self.oriented_bank(x_hp)
        alpha    = F.softmax(self.orient_logits(torch.cat([geom_hard, ray_feat], dim=1)), dim=1).unsqueeze(2)
        oriented = torch.sum(bank * alpha, dim=1)

        fused = self.fuse(torch.cat([wv, lg, oriented], dim=1))
        return self.post(fused)


# ---------------------------------------------------------------------------
# Ray evidence bank – compact 5-channel transport descriptor
# ---------------------------------------------------------------------------

def _build_line_kernel(kernel_size: int, angle_deg: float, length_scale: float, sigma_perp: float = 1.0) -> torch.Tensor:
    coords = torch.linspace(-(kernel_size // 2), kernel_size // 2, kernel_size)
    Y, X   = torch.meshgrid(coords, coords, indexing="ij")

    theta = math.radians(angle_deg)
    x_rot =  X * math.cos(theta) + Y * math.sin(theta)
    y_rot = -X * math.sin(theta) + Y * math.cos(theta)

    sigma_para = max(1.0, length_scale / 3.0)
    line = (
        torch.exp(-(y_rot**2) / (2 * sigma_perp**2))
        * torch.exp(-(x_rot**2) / (2 * sigma_para**2))
    )
    line = line / (line.sum() + 1e-6)

    iso  = torch.exp(-(X**2 + Y**2) / (2 * (0.8 * sigma_para) ** 2))
    iso  = iso / (iso.sum() + 1e-6)

    k    = line - iso
    k    = k - k.mean()
    k    = k / (k.abs().sum() + 1e-6)
    return k


class RayEvidenceBank(nn.Module):
    """
    Compact 5-channel transport descriptor.

    Channels:
      0  mag_max_rescaled
      1  coherence
      2  dir_cos_2theta
      3  dir_sin_2theta
      4  long_minus_short_rescaled
    """

    def __init__(
        self,
        angles_deg = (0, 22.5, 45, 67.5, 90, 112.5, 135, 157.5),
        lengths    = (9, 17),
        kernel_size: int   = 17,
        temp: float        = 10.0,
    ):
        super().__init__()
        self.angles_deg  = list(angles_deg)
        self.lengths     = list(lengths)
        self.kernel_size = kernel_size
        self.temp        = temp

        kernels = []
        dir_c   = []
        dir_s   = []

        for L in self.lengths:
            for ang in self.angles_deg:
                kernels.append(_build_line_kernel(kernel_size, ang, L))
                theta2 = math.radians(2.0 * ang)
                dir_c.append(math.cos(theta2))
                dir_s.append(math.sin(theta2))

        kernels = torch.stack(kernels, dim=0).unsqueeze(1).to(torch.float32)
        self.register_buffer("kernels", kernels)
        self.register_buffer("dir_c",   torch.tensor(dir_c, dtype=torch.float32).view(1, -1, 1, 1))
        self.register_buffer("dir_s",   torch.tensor(dir_s, dtype=torch.float32).view(1, -1, 1, 1))
        self.num_angles = len(self.angles_deg)
        self.num_scales = len(self.lengths)
        self.register_buffer("gauss5", _GAUSS5.to(torch.float32))

    def _oriented_stats(self, base: torch.Tensor) -> torch.Tensor:
        resp  = F.conv2d(base, self.kernels, padding=self.kernel_size // 2).abs()  # [B,K,H,W]
        probs = F.softmax(self.temp * resp, dim=1)

        dir_c     = torch.sum(probs * self.dir_c, dim=1, keepdim=True)
        dir_s     = torch.sum(probs * self.dir_s, dim=1, keepdim=True)
        coherence = torch.sqrt(dir_c**2 + dir_s**2 + 1e-8)

        mag     = resp.max(dim=1, keepdim=True)[0]
        mag_loc = F.avg_pool2d(mag, kernel_size=9, stride=1, padding=4)
        mag_ratio = mag / (mag_loc + 1e-4)
        mag_s   = torch.log1p(4.0 * mag_ratio)

        resp_scales   = resp.view(resp.shape[0], self.num_scales, self.num_angles, resp.shape[2], resp.shape[3])
        short_mag     = resp_scales[:, 0].max(dim=1, keepdim=True)[0]
        long_mag      = resp_scales[:, -1].max(dim=1, keepdim=True)[0]

        long_minus_short = (long_mag - short_mag) / (long_mag + short_mag + 1e-4)
        lms_s = torch.tanh(3.0 * long_minus_short)

        return torch.cat([mag_s, coherence, dir_c, dir_s, lms_s], dim=1)

    def compact_map(self, x_norm: torch.Tensor) -> torch.Tensor:
        x_db    = torch.clamp(denorm_db(x_norm.to(torch.float32)), min=FLOOR_DB, max=DB_MAX)
        amp     = torch.pow(10.0, 0.05 * (x_db - DB_MAX))
        smooth_s = F.conv2d(amp, self.gauss5.expand(1, 1, 5, 5), padding=2)
        smooth_l = F.avg_pool2d(amp, kernel_size=9, stride=1, padding=4)
        base     = F.relu(0.65 * (amp - smooth_s) + 0.35 * (smooth_s - smooth_l))
        return self._oriented_stats(base)

    def compact_delta(self, curr_norm: torch.Tensor, ref_norm: torch.Tensor) -> torch.Tensor:
        curr_db  = torch.clamp(denorm_db(curr_norm.to(torch.float32)), min=FLOOR_DB, max=DB_MAX)
        ref_db   = torch.clamp(denorm_db(ref_norm.to(torch.float32)),  min=FLOOR_DB, max=DB_MAX)
        delta_pos = F.relu(curr_db - ref_db)
        delta_log = torch.log1p(delta_pos)
        delta_s   = F.conv2d(delta_log, self.gauss5.expand(1, 1, 5, 5), padding=2)
        delta_l   = F.avg_pool2d(delta_log, kernel_size=9, stride=1, padding=4)
        base      = F.relu(0.70 * (delta_log - delta_s) + 0.30 * (delta_s - delta_l))
        return self._oriented_stats(base)

    def transport_weight(
        self,
        low_feat: torch.Tensor,
        targ_feat: torch.Tensor,
        mask: torch.Tensor,
        geom_hard=None,
    ) -> torch.Tensor:
        mag_l, coh_l, _, _, _ = torch.chunk(low_feat.to(torch.float32),  5, dim=1)
        mag_t, coh_t, _, _, _ = torch.chunk(targ_feat.to(torch.float32), 5, dim=1)

        ctx_support = torch.sigmoid(2.0 * (mag_l - 0.20))
        targ_gate   = torch.sigmoid(2.5 * (mag_t - 0.15))
        coh_gate    = torch.clamp(coh_t, 0.0, 1.0)

        w = mask.to(torch.float32)
        w = w * (0.12 + 0.88 * targ_gate)
        w = w * (0.10 + 0.90 * coh_gate)
        w = w * (0.50 + 0.50 * ctx_support)

        if geom_hard is not None:
            wedge     = geom_hard[:, 10:11].to(torch.float32)
            isb       = geom_hard[:, 13:14].to(torch.float32)
            rsb       = geom_hard[:, 14:15].to(torch.float32)
            phys_boost = torch.clamp(0.85 + 0.60 * wedge + 0.30 * isb + 0.30 * rsb, 0.85, 1.90)
            w = w * phys_boost

        return torch.clamp(w, 0.0, 3.0)

    def compact(self, x_norm: torch.Tensor) -> torch.Tensor:
        return self.compact_map(x_norm)


# ---------------------------------------------------------------------------
# Quadrature filter bank initialisation helper
# ---------------------------------------------------------------------------

def _init_quadrature_bank(even_conv: nn.Conv2d, odd_conv: nn.Conv2d, num_dirs: int) -> None:
    """Initialise a depthwise quadrature filter pair as oriented Gabor-like filters.

    even_conv: cosine-phase (even-symmetric) bank, weight [D*num_dirs, 1, k, k]
    odd_conv:  sine-phase   (odd-symmetric)  bank, weight [D*num_dirs, 1, k, k]

    For direction index a, the filter orientation is a*π/num_dirs.  The Gabor
    envelope gives oscillatory sensitivity similar to wave-atom decompositions.
    """
    D_out, _, k, _ = even_conv.weight.shape   # [D*num_dirs, 1, k, k]
    D = D_out // num_dirs
    coords = torch.linspace(-(k // 2), k // 2, k, dtype=torch.float32)
    Y, X   = torch.meshgrid(coords, coords, indexing="ij")

    sigma_perp = max(0.8, k / 6.0)
    period     = max(1.5, k / 2.5)   # ~1–2 oscillation cycles across the kernel

    with torch.no_grad():
        for a in range(num_dirs):
            theta     = math.pi * a / num_dirs
            dist_para =  X * math.cos(theta) + Y * math.sin(theta)
            dist_perp = -X * math.sin(theta) + Y * math.cos(theta)

            envelope = torch.exp(-dist_perp**2 / (2.0 * sigma_perp**2))
            even_k   = envelope * torch.cos(math.pi * dist_para / period)
            odd_k    = envelope * torch.sin(math.pi * dist_para / period)

            even_k = even_k - even_k.mean()
            odd_k  = odd_k  - odd_k.mean()
            even_k = even_k / (even_k.abs().sum() + 1e-6)
            odd_k  = odd_k  / (odd_k.abs().sum()  + 1e-6)

            for d in range(D):
                idx = d * num_dirs + a
                even_conv.weight[idx, 0].copy_(even_k)
                odd_conv.weight[idx, 0].copy_(odd_k)


# ---------------------------------------------------------------------------
# Adaptive sizing / hard-region importance field
# ---------------------------------------------------------------------------

class AdaptiveSizingHead(nn.Module):
    """Predicts a spatial importance map for adaptive compute allocation.

    Identifies hard regions (wedge zones, shadow boundaries, diffraction
    corridors) where extra local computation should be concentrated.

    Returns:
        sizing_field [B, 1, H, W] in (0, 1); higher values mark harder regions.
    """

    def __init__(
        self,
        feat_channels: int,
        geom_hard_channels: int = GEOM_HARD_CH,
        ray_feat_channels: int  = RAY_FEAT_CH,
    ):
        super().__init__()
        in_ch = feat_channels + geom_hard_channels + ray_feat_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 1),
            nn.GELU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, 1),
        )
        # Sparse init: sigmoid(−1.5) ≈ 0.18 → most regions start at low importance
        nn.init.constant_(self.net[-1].bias, -1.5)

    def forward(
        self,
        x: torch.Tensor,
        geom_hard: torch.Tensor,
        ray_low_feat: torch.Tensor,
    ) -> torch.Tensor:
        h = torch.cat([x, geom_hard, ray_low_feat], dim=1)
        return torch.sigmoid(self.net(h))   # [B, 1, H, W]


# ---------------------------------------------------------------------------
# Local wedge-conditioned diffraction operator
# ---------------------------------------------------------------------------

class WedgeConditionedDiffractionOperator(nn.Module):
    """Local directional oscillatory diffraction processing.

    Uses two scales of local quadrature filter banks:
      - Fine scale  (k=5, no dilation):   captures near-field oscillations.
      - Coarse scale (k=5, dilation=2 → effective 9-px support): captures
        longer diffraction corridors.

    For each scale, num_dirs depthwise even/odd (cosine/sine Gabor) filter
    pairs are applied.  The local amplitude sqrt(even²+odd²) combined with a
    wedge/corner/ISB/RSB geometry gate produces an amplitude-weighted
    directional response that preserves the signed wave character of the even
    component.  A learnable scale-mix parameter blends the two scales.

    An adaptive sizing field modulates the total diffraction amplitude so that
    hard regions receive stronger correction.

    A weak spectral fallback (SteerableDirectionalPyramid, learned weight
    clamped to [0, 0.15]) provides a smooth global residual correction.

    geom_hard channels used:
        10  wedge_score
        15  corner_fan
        13  isb_score
        14  rsb_score
    """

    def __init__(
        self,
        in_channels: int,
        diff_width: int,
        num_dirs: int = 8,
    ):
        super().__init__()
        self.diff_width = diff_width
        self.num_dirs   = num_dirs
        g = pick_gn_groups(diff_width)

        self.in_proj = nn.Sequential(
            nn.Conv2d(in_channels, diff_width, 1, bias=False),
            nn.GroupNorm(g, diff_width),
            nn.GELU(),
        )

        # Fine-scale quadrature pair (k=5, stride=1)
        self.dw_even_fine = nn.Conv2d(
            diff_width, diff_width * num_dirs, 5,
            padding=2, groups=diff_width, bias=False,
        )
        self.dw_odd_fine = nn.Conv2d(
            diff_width, diff_width * num_dirs, 5,
            padding=2, groups=diff_width, bias=False,
        )

        # Coarse-scale quadrature pair (k=5, dilation=2 → effective 9-px support)
        self.dw_even_coarse = nn.Conv2d(
            diff_width, diff_width * num_dirs, 5,
            padding=4, dilation=2, groups=diff_width, bias=False,
        )
        self.dw_odd_coarse = nn.Conv2d(
            diff_width, diff_width * num_dirs, 5,
            padding=4, dilation=2, groups=diff_width, bias=False,
        )

        # Wedge-conditioned gate: 4 geom channels → 2*num_dirs (one set per scale)
        self.wedge_gate = nn.Sequential(
            nn.Conv2d(4, 16, 1),
            nn.GELU(),
            nn.Conv2d(16, 2 * num_dirs, 1),
        )
        nn.init.zeros_(self.wedge_gate[-1].bias)   # neutral sigmoid(0)=0.5 at init

        # Learnable scale mix: softmax([logit_fine, logit_coarse])
        self.scale_logits = nn.Parameter(torch.tensor([0.4, 0.0]))   # init → [0.6, 0.4]

        # Normalise fused directional response before projection
        self.resp_norm = nn.GroupNorm(g, diff_width)

        # Output projection: diff_width → in_channels (zero-init for stable start)
        self.out_proj = nn.Conv2d(diff_width, in_channels, 1, bias=False)
        init_small_residual_conv(self.out_proj, std=1e-3)

        # Weak global fallback (learned weight clamped to [0, 0.15])
        self.steer_pyr    = SteerableDirectionalPyramid(num_scales=2, num_directions=4)
        self.global_alpha = nn.Parameter(torch.tensor(0.05))
        self.global_proj  = nn.Conv2d(diff_width, in_channels, 1, bias=False)
        init_small_residual_conv(self.global_proj, std=1e-3)

        # Initialise filter banks as oriented Gabor-like quadrature pairs
        _init_quadrature_bank(self.dw_even_fine,   self.dw_odd_fine,   num_dirs)
        _init_quadrature_bank(self.dw_even_coarse, self.dw_odd_coarse, num_dirs)

    def _apply_scale(
        self,
        h: torch.Tensor,
        dw_even: nn.Conv2d,
        dw_odd: nn.Conv2d,
        gate: torch.Tensor,         # [B, num_dirs, H, W]
    ) -> torch.Tensor:              # [B, diff_width, H, W]
        """Amplitude-weighted directional response for one scale.

        The local amplitude sqrt(even²+odd²) is combined with the geometry gate
        to produce a per-direction weight that focuses on both the right spatial
        direction and on locations where the filter has a strong response.
        The signed even (cosine-like) component is then used as the output,
        preserving the wave character of the diffraction field.
        """
        D, A       = self.diff_width, self.num_dirs
        B, _, H, W = h.shape

        even = dw_even(h).view(B, D, A, H, W)                       # [B, D, A, H, W]
        odd  = dw_odd(h).view(B, D, A, H, W)
        amp  = torch.sqrt(even**2 + odd**2 + 1e-8)                   # [B, D, A, H, W]

        # Combined weight: geometry gate × local amplitude, then normalise over dirs
        gate_w = gate.unsqueeze(1)                                    # [B, 1, A, H, W]
        weight = gate_w * amp                                         # [B, D, A, H, W]
        weight = weight / (weight.sum(dim=2, keepdim=True) + 1e-8)

        return (even * weight).sum(dim=2)                             # [B, D, H, W]

    def forward(
        self,
        x: torch.Tensor,
        geom_hard: torch.Tensor,
        sizing_field: torch.Tensor,    # [B, 1, H, W]
    ) -> torch.Tensor:
        h = self.in_proj(x)                                           # [B, D, H, W]

        # Geometry-conditioned gates for both scales
        wedge_ctx = torch.cat([
            geom_hard[:, 10:11],   # wedge_score
            geom_hard[:, 15:16],   # corner_fan
            geom_hard[:, 13:14],   # isb_score
            geom_hard[:, 14:15],   # rsb_score
        ], dim=1)                                                      # [B, 4, H, W]

        gates = torch.sigmoid(self.wedge_gate(wedge_ctx))             # [B, 2*A, H, W]
        gate_fine, gate_coarse = gates.chunk(2, dim=1)                # [B, A, H, W] each

        resp_fine   = self._apply_scale(h, self.dw_even_fine,   self.dw_odd_fine,   gate_fine)
        resp_coarse = self._apply_scale(h, self.dw_even_coarse, self.dw_odd_coarse, gate_coarse)

        # Learnable blend of fine and coarse scale responses
        sm   = torch.softmax(self.scale_logits, dim=0)
        resp = sm[0] * resp_fine + sm[1] * resp_coarse                # [B, D, H, W]

        # Amplify hard diffraction regions identified by the sizing field
        resp = resp * (0.50 + 0.50 * sizing_field)

        # Normalise and project to output channels
        local_out = self.out_proj(self.resp_norm(resp))               # [B, C, H, W]

        # Weak global spectral fallback (secondary path)
        lp, dirs   = self.steer_pyr.forward_transform(h)
        global_h   = self.steer_pyr.inverse_transform(lp, dirs)      # [B, D, H, W]
        alpha      = torch.clamp(self.global_alpha, 0.0, 0.15)
        global_out = alpha * self.global_proj(global_h)               # [B, C, H, W]

        return local_out + global_out


# ---------------------------------------------------------------------------
# Sparse hard-region graph corrector (MeshGraphNet-inspired)
# ---------------------------------------------------------------------------

class RelativeEdgeMessageBlock(nn.Module):
    """Single round of message passing with relative geometric edge features.

    All edge features are relative quantities (Δposition, Δgeometry), making
    the block translation-equivariant.  Zero-initialised output layers ensure
    the block starts as an identity residual and grows its corrections gradually.
    """

    def __init__(self, node_dim: int, edge_dim: int):
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + edge_dim, node_dim),
            nn.GELU(),
            nn.Linear(node_dim, node_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * node_dim, node_dim),
            nn.GELU(),
            nn.Linear(node_dim, node_dim),
        )
        self.norm = nn.LayerNorm(node_dim)

        # Zero-init output layers → identity residual at initialisation
        nn.init.zeros_(self.msg_mlp[-1].weight)
        nn.init.zeros_(self.msg_mlp[-1].bias)
        nn.init.zeros_(self.update_mlp[-1].weight)
        nn.init.zeros_(self.update_mlp[-1].bias)

    def forward(
        self,
        node_feats: torch.Tensor,   # [N, D]
        src: torch.Tensor,          # [E] long
        dst: torch.Tensor,          # [E] long
        edge_feats: torch.Tensor,   # [E, edge_dim]
    ) -> torch.Tensor:              # [N, D]
        if src.numel() == 0:
            return node_feats       # no edges → skip this round

        msg_in   = torch.cat([node_feats[src], node_feats[dst], edge_feats], dim=1)
        messages = self.msg_mlp(msg_in)                               # [E, D]

        agg = torch.zeros(node_feats.shape[0], messages.shape[1], dtype=messages.dtype, device=messages.device)
        agg.scatter_add_(0, dst.unsqueeze(1).expand_as(messages), messages)

        update_in = torch.cat([node_feats, agg], dim=1)
        update    = self.update_mlp(update_in)                        # [N, D]
        return self.norm(node_feats + update)


class HardRegionGraphCorrector(nn.Module):
    """Sparse local message-passing corrector focused on hard diffraction regions.

    Samples top-K nodes from a learned importance map, builds two types of edges
    (Euclidean proximity and geometry-structure), runs several rounds of message
    passing, then scatters local corrections back to the full feature grid.

    Follows the adaptive-sizing idea of MeshGraphNets, applied on the regular
    pixel grid.

    Edge types:
        proximity:  all pairs within r_prox (normalised coordinates)
        geometry:   pairs within r_geom AND |Δwedge_score| < geom_thresh

    Edge features (all relative, 7-dim):
        [Δi_norm, Δj_norm, dist, Δwedge_score, Δcorner_fan, Δisb, Δrsb]
    """

    _EDGE_DIM = 7

    def __init__(
        self,
        feat_channels: int,
        graph_width: int   = GRAPH_WIDTH,
        top_k: int         = GRAPH_TOPK,
        edge_dropout_p: float = 0.0,
        r_prox: float      = 0.15,
        r_geom: float      = 0.25,
        geom_thresh: float = 0.30,
        num_mp_steps: int  = 2,
    ):
        super().__init__()
        self.top_k       = top_k
        self.edge_dropout_p = float(edge_dropout_p)
        self.r_prox      = r_prox
        self.r_geom      = r_geom
        self.geom_thresh = geom_thresh

        self.node_proj_in  = nn.Linear(feat_channels, graph_width)
        self.node_proj_out = nn.Linear(graph_width, feat_channels)
        self.mp_blocks     = nn.ModuleList([
            RelativeEdgeMessageBlock(graph_width, self._EDGE_DIM)
            for _ in range(num_mp_steps)
        ])

        # Zero-init output projection → corrections start at zero
        nn.init.zeros_(self.node_proj_out.weight)
        nn.init.zeros_(self.node_proj_out.bias)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _importance_score(
        sizing_field: torch.Tensor,   # [1, 1, H, W]
        geom_hard: torch.Tensor,      # [1, 17, H, W]
    ) -> torch.Tensor:                # [H*W] flat importance
        """Combine sizing field and wedge/corner cues into a flat importance vector."""
        score = (
            sizing_field[0, 0]
            + 0.50 * geom_hard[0, 10]   # wedge_score
            + 0.30 * geom_hard[0, 15]   # corner_fan
            + 0.10 * geom_hard[0, 13]   # isb_score
            + 0.10 * geom_hard[0, 14]   # rsb_score
        )
        return score.view(-1)           # [H*W]

    @staticmethod
    def _build_edges(
        ni: torch.Tensor,          # [K] normalised row coords in [−1, 1]
        nj: torch.Tensor,          # [K] normalised col coords in [−1, 1]
        geom_k: torch.Tensor,      # [K, 4] float32, wedge/corner/isb/rsb at nodes
        r_prox: float,
        r_geom: float,
        geom_thresh: float,
    ):
        """Build proximity + geometry-structure edge sets with relative edge features."""
        di    = ni.unsqueeze(0) - ni.unsqueeze(1)    # [K, K]
        dj    = nj.unsqueeze(0) - nj.unsqueeze(1)    # [K, K]
        dist2 = di**2 + dj**2                        # [K, K]

        # Euclidean proximity edges
        prox_mask = (dist2 < r_prox**2) & (dist2 > 1e-8)

        # Geometry-structure edges: nearby + similar wedge context
        d_wedge   = (geom_k[:, 0].unsqueeze(0) - geom_k[:, 0].unsqueeze(1)).abs()  # [K,K]
        geom_mask = (dist2 < r_geom**2) & (dist2 > 1e-8) & (d_wedge < geom_thresh)

        src, dst = (prox_mask | geom_mask).nonzero(as_tuple=True)   # [E]

        if src.numel() == 0:
            empty = torch.zeros(0, 7, device=ni.device, dtype=ni.dtype)
            return src, dst, empty

        dist_val   = torch.sqrt(dist2[src, dst] + 1e-8)
        d_wedge_e  = geom_k[src, 0] - geom_k[dst, 0]
        d_corner_e = geom_k[src, 1] - geom_k[dst, 1]
        d_isb_e    = geom_k[src, 2] - geom_k[dst, 2]
        d_rsb_e    = geom_k[src, 3] - geom_k[dst, 3]

        edge_feats = torch.stack(
            [di[src, dst], dj[src, dst], dist_val,
             d_wedge_e, d_corner_e, d_isb_e, d_rsb_e],
            dim=1,
        )                                                            # [E, 7]
        return src, dst, edge_feats

    # ------------------------------------------------------------------

    @torch.compiler.disable   # dynamic top-k + nonzero break torch.compile tracing
    def forward(
        self,
        x: torch.Tensor,             # [B, C, H, W]
        geom_hard: torch.Tensor,     # [B, 17, H, W]
        sizing_field: torch.Tensor,  # [B, 1, H, W]
    ) -> torch.Tensor:               # [B, C, H, W] correction map
        B, C, H, W = x.shape
        K = min(self.top_k, H * W)
        corrections = torch.zeros_like(x)

        for b in range(B):
            # 1. Sample top-K hard nodes by combined importance
            score   = self._importance_score(sizing_field[b:b+1], geom_hard[b:b+1])
            top_idx = torch.topk(score, K, largest=True, sorted=False).indices  # [K]

            node_i = top_idx // W   # [K] row indices
            node_j = top_idx %  W   # [K] col indices

            # 2. Gather node features [K, C] → project to graph width [K, G]
            node_x     = x[b, :, node_i, node_j].T.contiguous()   # [K, C]
            node_feats = self.node_proj_in(node_x)                  # [K, G]

            # 3. Gather geometry cues at sampled positions [K, 4]
            geom_k = torch.stack([
                geom_hard[b, 10, node_i, node_j],   # wedge_score
                geom_hard[b, 15, node_i, node_j],   # corner_fan
                geom_hard[b, 13, node_i, node_j],   # isb_score
                geom_hard[b, 14, node_i, node_j],   # rsb_score
            ], dim=1).float()                                        # [K, 4]

            # 4. Node coordinates normalised to [−1, 1]
            ni = node_i.float() / max(H - 1, 1) * 2.0 - 1.0
            nj = node_j.float() / max(W - 1, 1) * 2.0 - 1.0

            # 5. Build edges (proximity + geometry-structure)
            src, dst, edge_feats = self._build_edges(
                ni.float(), nj.float(), geom_k,
                self.r_prox, self.r_geom, self.geom_thresh,
            )
            if self.training and self.edge_dropout_p > 0.0 and src.numel() > 0:
                keep = torch.rand(src.shape[0], device=src.device) >= self.edge_dropout_p
                if torch.any(keep):
                    src = src[keep]
                    dst = dst[keep]
                    edge_feats = edge_feats[keep]
                else:
                    src = src[:0]
                    dst = dst[:0]
                    edge_feats = edge_feats[:0]

            # 6. Message passing rounds
            for mp in self.mp_blocks:
                node_feats = mp(node_feats, src, dst, edge_feats)

            # 7. Project to channel-space corrections [K, C]
            correction = self.node_proj_out(node_feats)             # [K, C]

            # 8. Scatter corrections back to the full spatial grid
            corr_flat = torch.zeros(C, H * W, device=x.device, dtype=x.dtype)
            corr_flat.scatter_add_(
                1,
                top_idx.unsqueeze(0).expand(C, -1),   # [C, K]
                correction.T.contiguous().to(corr_flat.dtype),  # [C, K]
            )
            corrections[b] = corr_flat.view(C, H, W)

        # Focus corrections on hard regions via sizing field
        corrections = corrections * (0.50 + 0.50 * sizing_field)
        return corrections


# ---------------------------------------------------------------------------
# Physics stages: specular transport, diffraction, scattering
# ---------------------------------------------------------------------------
class ReflectionLocalBranch(nn.Module):
    """Reflection-direction-aligned local operator.

    A geometry-conditioned oriented filter bank whose angle selection is driven
    by the reflected direction, radial alignment and wall proximity in geom_hard.

    geom_hard channels used:
        ch 0  – sdf_scaled        (wall proximity proxy)
        ch 5  – refl_x            (reflected direction x)
        ch 6  – refl_y            (reflected direction y)
        ch 11 – radial_align      (TX-to-wall radial alignment)
    """

    def __init__(self, width: int, num_angles: int = 8, kernel_size: int = 9):
        super().__init__()
        g = pick_gn_groups(width)

        self.oriented = EfficientOrientedBank(width, num_angles=num_angles, kernel_size=kernel_size)

        self.angle_logits = nn.Sequential(
            nn.Conv2d(4, 16, 1),
            nn.GELU(),
            nn.Conv2d(16, num_angles, 1),
        )

        self.proj = nn.Sequential(
            nn.Conv2d(width, width, 1, bias=False),
            nn.GroupNorm(g, width),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, geom_hard: torch.Tensor) -> torch.Tensor:
        bank = self.oriented(x)  # [B, num_angles, C, H, W]

        geom_sel = torch.cat([
            geom_hard[:, 5:7],    # refl_x, refl_y
            geom_hard[:, 11:12],  # radial_align
            geom_hard[:, 0:1],    # sdf_scaled
        ], dim=1)  # [B, 4, H, W]

        alpha    = F.softmax(self.angle_logits(geom_sel), dim=1).unsqueeze(2)  # [B, A, 1, H, W]
        oriented = torch.sum(bank * alpha, dim=1)                              # [B, C, H, W]
        return self.proj(oriented)


class SpecularPhysicsBlock(nn.Module):
    """
    Models specular (mirror-like) reflection using global Fourier layers,
    a reflection-direction-aligned local branch, and an optional transport head.
    """

    def __init__(
        self,
        width: int         = BASE_WIDTH,
        geom_width: int    = BASE_WIDTH,
        sem_width: int     = SEM_CTX_WIDTH,
        geom_hard_width: int = GEOM_HARD_CH,
        dist_width: int    = 9,
        ray_feat_width: int = RAY_FEAT_CH,
        spectral_impl: str = "fno",
        factor_hidden_modes: int = STAGE1_FACTOR_HIDDEN_MODES,
        wavelet_bottleneck: int = STAGE1_WAVELET_BOTTLENECK,
        fuse_hidden: int = STAGE1_FUSE_HIDDEN,
        residual_head_bottleneck: int = RESIDUAL_HEAD_BOTTLENECK,
    ):
        super().__init__()
        g = pick_gn_groups(width)

        self.geom_film            = GeometryFiLM(width, geom_width)
        self.sem_local_film       = MaterialAwareFiLM(width, sem_width)
        self.sem_transport_film   = MaterialAwareFiLM(width, sem_width)

        self.global_net = nn.ModuleList([
            FWNOBlockMasked(
                width,
                modes=20,
                spectral_impl=spectral_impl,
                hidden_modes=factor_hidden_modes,
                wavelet_bottleneck_channels=wavelet_bottleneck,
            ),
            FWNOBlockMasked(
                width,
                modes=20,
                spectral_impl=spectral_impl,
                hidden_modes=factor_hidden_modes,
                wavelet_bottleneck_channels=wavelet_bottleneck,
            ),
        ])

        self.reflection_local = ReflectionLocalBranch(width, num_angles=8, kernel_size=9)

        self.geom_to_feat = nn.Sequential(
            nn.Conv2d(geom_width + geom_hard_width, width, 1, bias=False),
            nn.GroupNorm(g, width),
            nn.GELU(),
        )

        self.main_fuse = BottleneckFuseBlock(3 * width, width, fuse_hidden)
        self.main_out = LightweightResidualHead(width, residual_head_bottleneck)

        self.transport_head     = TransportSharpHead(
            width=width, ray_feat_width=ray_feat_width,
            geom_hard_width=geom_hard_width, sharp_width=TRANSPORT_WIDTH, num_angles=8,
        )
        self.transport_lat_proj = nn.Conv2d(width, width, 1)

        self.gate      = GeometryAwareGate(dist_in_channels=dist_width, geom_in_channels=geom_hard_width)
        self.res_scale = nn.Parameter(torch.ones(1, width, 1, 1) * 0.10)

        init_small_residual_conv(self.main_out.net[-1],  std=1e-3)
        init_small_residual_conv(self.transport_lat_proj, std=1e-3)

    @torch.compiler.disable
    def forward(
        self,
        x: torch.Tensor,
        geom_ctx: torch.Tensor,
        sem_ctx: torch.Tensor,
        geom_hard: torch.Tensor,
        dist_feat: torch.Tensor,
        ray_low_feat: torch.Tensor,
        domain_mask=None,
        use_transport: bool = True,
    ) -> torch.Tensor:
        x_mod    = self.geom_film(x, geom_ctx)
        geom_lat = self.geom_to_feat(torch.cat([geom_ctx, geom_hard], dim=1))

        g = x_mod
        for blk in self.global_net:
            g = blk(g, domain_mask=domain_mask)

        l_in = self.sem_local_film(x_mod, sem_ctx)
        l    = self.reflection_local(l_in, geom_hard)

        main_res = self.main_out(self.main_fuse(torch.cat([g, l, geom_lat], dim=1)))

        if use_transport:
            t_in     = self.sem_transport_film(x_mod + 0.25 * geom_lat, sem_ctx)
            tfeat    = self.transport_head(t_in, geom_hard, ray_low_feat)
            residual = main_res + 0.35 * self.transport_lat_proj(tfeat)
            return x + self.gate(self.res_scale * residual, dist_feat, geom_hard)
        else:
            return x + self.gate(self.res_scale * main_res, dist_feat, geom_hard)


class DiffractionPhysicsBlock(nn.Module):
    """
    Models diffraction via a local wedge-conditioned oscillatory operator
    and a sparse hard-region graph corrector.

    Primary mechanism: WedgeConditionedDiffractionOperator, a two-scale local
    quadrature filter banks whose angular responses are gated by wedge/corner/
    ISB/RSB geometry and amplitude-modulated by an adaptive sizing field.

    Secondary mechanism: HardRegionGraphCorrector, sparse message passing on
    top-K hard nodes with geometry-conditioned and proximity edges.  Corrections
    are scattered back to the feature grid and modulated by the sizing field.

    The SteerableDirectionalPyramid is used only as a small secondary
    residual inside WedgeConditionedDiffractionOperator (weight ≤ 0.15).
    """

    def __init__(
        self,
        width: int            = BASE_WIDTH,
        geom_width: int       = BASE_WIDTH,
        sem_width: int        = SEM_CTX_WIDTH,
        geom_hard_width: int  = GEOM_HARD_CH,
        dist_width: int       = 9,
        ray_feat_width: int   = RAY_FEAT_CH,
        diff_inner_width: int = DIFF_INNER_WIDTH,
        num_dirs: int         = DIFF_NUM_DIRS,
        graph_topk: int       = GRAPH_TOPK,
        graph_width: int      = GRAPH_WIDTH,
        graph_edge_drop_p: float = 0.0,
        fuse_hidden: int = STAGE2_FUSE_HIDDEN,
        residual_head_bottleneck: int = RESIDUAL_HEAD_BOTTLENECK,
    ):
        super().__init__()
        g = pick_gn_groups(width)

        self.geom_film          = GeometryFiLM(width, geom_width)
        self.sem_input_film     = MaterialAwareFiLM(width, sem_width)
        self.sem_transport_film = MaterialAwareFiLM(width, sem_width)

        self.geom_to_feat = nn.Sequential(
            nn.Conv2d(geom_width + geom_hard_width, width, 1, bias=False),
            nn.GroupNorm(g, width),
            nn.GELU(),
        )

        # Primary: local wedge-conditioned directional diffraction
        self.wedge_diffraction = WedgeConditionedDiffractionOperator(
            in_channels=width,
            diff_width=diff_inner_width,
            num_dirs=num_dirs,
        )

        # Secondary: sparse graph correction on hard nodes
        self.graph_corrector = HardRegionGraphCorrector(
            feat_channels=width,
            graph_width=graph_width,
            top_k=graph_topk,
            edge_dropout_p=graph_edge_drop_p,
        )

        # Fuse local diffraction output + geometry latent → width channels
        self.fuse_conv = BottleneckFuseBlock(2 * width, width, fuse_hidden)

        self.main_out = LightweightResidualHead(width, residual_head_bottleneck)

        self.transport_head     = TransportSharpHead(
            width=width, ray_feat_width=ray_feat_width,
            geom_hard_width=geom_hard_width, sharp_width=TRANSPORT_WIDTH, num_angles=8,
        )
        self.transport_lat_proj = nn.Conv2d(width, width, 1)

        self.gate      = GeometryAwareGate(dist_in_channels=dist_width, geom_in_channels=geom_hard_width)
        self.res_scale = nn.Parameter(torch.ones(1, width, 1, 1) * 0.10)

        init_small_residual_conv(self.main_out.net[-1],   std=1e-3)
        init_small_residual_conv(self.transport_lat_proj, std=1e-3)

    def forward(
        self,
        x: torch.Tensor,
        geom_ctx: torch.Tensor,
        sem_ctx: torch.Tensor,
        geom_hard: torch.Tensor,
        dist_feat: torch.Tensor,
        ray_low_feat: torch.Tensor,
        domain_mask=None,
        use_transport: bool = True,
        sizing_field: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_mod    = self.geom_film(x, geom_ctx)
        geom_lat = self.geom_to_feat(torch.cat([geom_ctx, geom_hard], dim=1))

        x_sem = self.sem_input_film(x_mod + 0.25 * geom_lat, sem_ctx)
        if domain_mask is not None:
            x_sem = x_sem * domain_mask

        # Sizing field: use provided or fall back to geometry heuristic (no extra params)
        if sizing_field is None:
            sizing_field = torch.sigmoid(
                2.0 * (geom_hard[:, 10:11] + 0.5 * geom_hard[:, 15:16])
            )

        # Local directional diffraction (primary mechanism)
        diff_out = self.wedge_diffraction(x_sem, geom_hard, sizing_field)   # [B, C, H, W]

        # Sparse graph correction on hard regions (secondary)
        graph_corr = self.graph_corrector(x_sem + diff_out, geom_hard, sizing_field)

        combined = diff_out + 0.30 * graph_corr
        if domain_mask is not None:
            combined = combined * domain_mask

        main_res = self.main_out(self.fuse_conv(torch.cat([combined, geom_lat], dim=1)))

        spatial_boost = 1.0 + 0.5 * sizing_field if sizing_field is not None else 1.0
        if use_transport:
            t_in     = self.sem_transport_film(x_mod + 0.25 * geom_lat, sem_ctx)
            tfeat    = self.transport_head(t_in, geom_hard, ray_low_feat)
            residual = main_res + 0.40 * self.transport_lat_proj(tfeat)
            return x + self.gate(self.res_scale * spatial_boost * residual, dist_feat, geom_hard)
        else:
            return x + self.gate(self.res_scale * spatial_boost * main_res, dist_feat, geom_hard)


class MaterialModulatedScatterNet(nn.Module):
    """Two depthwise-separable scatter layers with FiLM modulation by material embedding.

    Architecture (per layer):
        DWConv(k=5) → pointwise → GN → FiLM(mat_emb) → GELU

    The FiLM scale/shift are produced by a single Conv2d(mat_embed_dim, 2*width, 1)
    applied once per layer; the output is split into (gamma, beta) and applied
    channel-wise before GELU so each spatial location is modulated independently.
    """

    def __init__(self, width: int, mat_embed_dim: int = MAT_EMBED_DIM, dropout_p: float = 0.0):
        super().__init__()
        g = pick_gn_groups(width)
        self.dropout_p = float(dropout_p)

        # Layer 1
        self.dw1  = nn.Conv2d(width, width, 5, padding=2, groups=width, bias=False)
        self.pw1  = nn.Conv2d(width, width, 1, bias=False)
        self.gn1  = nn.GroupNorm(g, width)
        self.mat_film1 = nn.Conv2d(mat_embed_dim, 2 * width, 1, bias=False)
        self.drop1 = nn.Dropout2d(p=self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()

        # Layer 2
        self.dw2  = nn.Conv2d(width, width, 5, padding=2, groups=width, bias=False)
        self.pw2  = nn.Conv2d(width, width, 1, bias=False)
        self.gn2  = nn.GroupNorm(g, width)
        self.mat_film2 = nn.Conv2d(mat_embed_dim, 2 * width, 1)
        self.drop2 = nn.Dropout2d(p=self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()

        # Zero-init FiLM biases: start at gamma=0, beta=0 → effective scale=1, shift=0
        nn.init.zeros_(self.mat_film2.bias)

    def forward(self, x: torch.Tensor, mat_emb: torch.Tensor | None) -> torch.Tensor:
        # Layer 1
        h = self.gn1(self.pw1(self.dw1(x)))
        if mat_emb is not None:
            film1        = self.mat_film1(mat_emb)           # [B, 2W, H, W]
            gamma1, beta1 = film1.chunk(2, dim=1)            # each [B, W, H, W]
            h = h * (1.0 + gamma1) + beta1
        h = self.drop1(F.gelu(h))

        # Layer 2
        h = self.gn2(self.pw2(self.dw2(h)))
        if mat_emb is not None:
            film2        = self.mat_film2(mat_emb)           # [B, 2W, H, W]
            gamma2, beta2 = film2.chunk(2, dim=1)            # each [B, W, H, W]
            h = h * (1.0 + gamma2) + beta2
        return self.drop2(F.gelu(h))


class ScatteringPhysicsBlock(nn.Module):
    """
    Models isotropic scattering via large depthwise separable convolutions
    with per-pixel material FiLM modulation.
    """

    def __init__(
        self,
        width: int           = BASE_WIDTH,
        geom_width: int      = BASE_WIDTH,
        sem_width: int       = SEM_CTX_WIDTH,
        geom_hard_width: int = GEOM_HARD_CH,
        dist_width: int      = 9,
        stage3_dropout_p: float = 0.0,
        residual_head_bottleneck: int = RESIDUAL_HEAD_BOTTLENECK,
    ):
        super().__init__()
        g = pick_gn_groups(width)

        self.geom_film       = GeometryFiLM(width, geom_width)
        self.sem_scatter_film = MaterialAwareFiLM(width, sem_width)

        self.geom_to_feat = nn.Sequential(
            nn.Conv2d(geom_width + geom_hard_width, width, 1, bias=False),
            nn.GroupNorm(g, width),
            nn.GELU(),
        )

        self.scatter_net = MaterialModulatedScatterNet(
            width,
            mat_embed_dim=MAT_EMBED_DIM,
            dropout_p=stage3_dropout_p,
        )

        self.out_proj  = LightweightResidualHead(width, residual_head_bottleneck)
        self.gate      = GeometryAwareGate(dist_in_channels=dist_width, geom_in_channels=geom_hard_width)
        self.res_scale = nn.Parameter(torch.ones(1, width, 1, 1) * 0.10)

        init_small_residual_conv(self.out_proj.net[-1], std=1e-3)

    def forward(
        self,
        x: torch.Tensor,
        geom_ctx: torch.Tensor,
        sem_ctx: torch.Tensor,
        geom_hard: torch.Tensor,
        dist_feat: torch.Tensor,
        mat_emb: torch.Tensor | None = None,
        sizing_field: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_mod    = self.geom_film(x, geom_ctx)
        geom_lat = self.geom_to_feat(torch.cat([geom_ctx, geom_hard], dim=1))
        x_sem    = self.sem_scatter_film(x_mod + 0.25 * geom_lat, sem_ctx)

        scatter_out = self.scatter_net(x_sem, mat_emb)

        # Amplify scattering in hard regions identified by the sizing field
        if sizing_field is not None:
            scatter_out = scatter_out * (0.70 + 0.30 * sizing_field)

        residual = self.out_proj(scatter_out)
        spatial_boost = 1.0 + 0.5 * sizing_field if sizing_field is not None else 1.0
        return x + self.gate(self.res_scale * spatial_boost * residual, dist_feat, geom_hard)


# ---------------------------------------------------------------------------
# RayNO
# ---------------------------------------------------------------------------
class GeometryRefinedHead(nn.Module):
    def __init__(self, width, geom_ch=17, hidden=16):
        super().__init__()
        self.main = nn.Conv2d(width, 1, 1)
        self.refine_net = nn.Sequential(
            nn.Conv2d(width + geom_ch, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1, bias=True),
        )
        nn.init.normal_(self.refine_net[-1].weight, std=1e-4)
        nn.init.zeros_(self.refine_net[-1].bias)
        init_small_residual_conv(self.main, std=1e-3)

    def forward(self, x, geom_hard):
        base = self.main(x)
        correction = self.refine_net(torch.cat([x, geom_hard], dim=1))
        return base + correction


class RayNO(nn.Module):
    """
    RayNO: physics-unrolled neural operator for high-fidelity radio maps.

    Three stages refine a low-fidelity ray-tracing map in turn: specular transport,
    edge diffraction and scattering. Each stage returns its own map, so the stages can
    be supervised with labels of matching physics.

    Input channels to rf_stem:
      low(1) + obs(1) + coords(36) + dist(9) + ray_low_feat(5) = 52
    """

    def __init__(
        self,
        base_width: int = BASE_WIDTH,
        stage3_dropout_p: float = 0.0,
        stage2_graph_edge_drop_p: float = 0.0,
        spectral_impl: str = "fno",
        stage1_factor_hidden_modes: int = STAGE1_FACTOR_HIDDEN_MODES,
        stage1_wavelet_bottleneck: int = STAGE1_WAVELET_BOTTLENECK,
        stage1_fuse_hidden: int = STAGE1_FUSE_HIDDEN,
        stage2_fuse_hidden: int = STAGE2_FUSE_HIDDEN,
        residual_head_bottleneck: int = RESIDUAL_HEAD_BOTTLENECK,
    ):
        super().__init__()
        g = pick_gn_groups(base_width)

        # RF stream stem
        self.rf_stem = nn.Sequential(
            nn.Conv2d(52, base_width, 3, padding=1, bias=False),
            nn.GroupNorm(g, base_width),
            nn.GELU(),
        )

        # Hard geometry scaffold
        self.geom_hard_stem = nn.Sequential(
            nn.Conv2d(GEOM_HARD_CH, base_width, 3, padding=1, bias=False),
            nn.GroupNorm(g, base_width),
            nn.GELU(),
        )

        # Semantic hard channels
        self.sem_hard_stem = nn.Sequential(
            nn.Conv2d(SEM_HARD_CH, base_width, 3, padding=1, bias=False),
            nn.GroupNorm(g, base_width),
            nn.GELU(),
        )

        # Learnable material embedding
        self.material_embed = nn.Embedding(NUM_MATERIALS, MAT_EMBED_DIM)
        self.material_proj  = nn.Sequential(
            nn.Conv2d(MAT_EMBED_DIM, base_width, 1, bias=False),
            nn.GroupNorm(g, base_width),
            nn.GELU(),
        )

        # Fuse semantic streams
        self.sem_fuse = nn.Sequential(
            nn.Conv2d(2 * base_width, base_width, 1, bias=False),
            nn.GroupNorm(g, base_width),
            nn.GELU(),
        )

        # Fuse hard geometry + semantic context
        self.geom_fuse = nn.Sequential(
            nn.Conv2d(3 * base_width, base_width, 1, bias=False),
            nn.GroupNorm(g, base_width),
            nn.GELU(),
        )

        self.coord_proj = nn.Conv2d(36, base_width, 1)

        self.block1 = SpecularPhysicsBlock(
            width=base_width,
            spectral_impl=spectral_impl,
            factor_hidden_modes=stage1_factor_hidden_modes,
            wavelet_bottleneck=stage1_wavelet_bottleneck,
            fuse_hidden=stage1_fuse_hidden,
            residual_head_bottleneck=residual_head_bottleneck,
        )
        self.block2 = DiffractionPhysicsBlock(
            width=base_width,
            graph_edge_drop_p=stage2_graph_edge_drop_p,
            fuse_hidden=stage2_fuse_hidden,
            residual_head_bottleneck=residual_head_bottleneck,
        )
        self.block3 = ScatteringPhysicsBlock(
            width=base_width,
            stage3_dropout_p=stage3_dropout_p,
            residual_head_bottleneck=residual_head_bottleneck,
        )

        self.adaptive_sizing = AdaptiveSizingHead(base_width)

        self.final_proj1 = nn.Conv2d(base_width, 1, 1)
        self.final_proj2 = nn.Conv2d(base_width, 1, 1)
        self.final_proj3 = GeometryRefinedHead(base_width)

        self.apply(self._init_non_residual)

        nn.init.normal_(self.coord_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.coord_proj.bias)
        nn.init.normal_(self.material_embed.weight, mean=0.0, std=0.02)

        init_small_residual_conv(self.final_proj1, std=1e-3)
        init_small_residual_conv(self.final_proj2, std=1e-3)
        init_small_residual_conv(self.final_proj3.main, std=1e-3)
        nn.init.normal_(self.final_proj3.refine_net[-1].weight, std=1e-4)
        nn.init.zeros_(self.final_proj3.refine_net[-1].bias)

        # self.apply() above resets ALL Conv2d biases to 0.  Restore the two
        # special biases that were deliberately set in their own __init__:
        #   GeometryAwareGate.conv2.bias  → -2.0  (gates start nearly closed)
        #   AdaptiveSizingHead final bias → -1.5  (sparse startup)
        for m in self.modules():
            if isinstance(m, GeometryAwareGate):
                nn.init.constant_(m.conv2.bias, -2.0)
        nn.init.constant_(self.adaptive_sizing.net[-1].bias, -1.5)

    @staticmethod
    def _init_non_residual(m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            if m.weight.is_floating_point():
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.GroupNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def material_embedding_map(self, material_id: torch.Tensor) -> torch.Tensor:
        """material_id: [B, 1, H, W] int tensor → [B, E, H, W] float."""
        mat = material_id.squeeze(1).long().clamp_(0, NUM_MATERIALS - 1)
        emb = self.material_embed(mat)              # [B, H, W, E]
        return emb.permute(0, 3, 1, 2).contiguous()  # [B, E, H, W]

    def forward(
        self,
        low: torch.Tensor,
        obs: torch.Tensor,
        geom_hard: torch.Tensor,
        sem_hard: torch.Tensor,
        material_id: torch.Tensor,
        domain_mask: torch.Tensor,
        coord_feat: torch.Tensor,
        dist_feat: torch.Tensor,
        ray_low_feat: torch.Tensor,
        max_stage: int   = 3,
        use_transport: bool = True,
    ):
        coord_emb = self.coord_proj(coord_feat)

        # RF stream
        x = self.rf_stem(torch.cat([low, obs, coord_feat, dist_feat, ray_low_feat], dim=1))

        # Hard geometry stream
        geom_hard_ctx = self.geom_hard_stem(geom_hard)

        # Semantic streams
        sem_hard_ctx = self.sem_hard_stem(sem_hard)
        mat_emb      = self.material_embedding_map(material_id)
        mat_ctx      = self.material_proj(mat_emb)

        sem_ctx  = self.sem_fuse(torch.cat([sem_hard_ctx, mat_ctx], dim=1))
        geom_ctx = self.geom_fuse(torch.cat([geom_hard_ctx, sem_hard_ctx, mat_ctx], dim=1))

        x_b1   = self.block1(
            x + coord_emb, geom_ctx, sem_ctx, geom_hard, dist_feat, ray_low_feat,
            domain_mask=domain_mask, use_transport=use_transport,
        )
        out_b1 = low + self.final_proj1(x_b1)
        if max_stage == 1:
            return out_b1, None, None

        sizing_field = self.adaptive_sizing(x_b1, geom_hard, ray_low_feat)

        x_b2   = self.block2(
            x_b1 + coord_emb, geom_ctx, sem_ctx, geom_hard, dist_feat, ray_low_feat,
            domain_mask=domain_mask, use_transport=use_transport,
            sizing_field=sizing_field,
        )
        out_b2 = out_b1 + self.final_proj2(x_b2)
        if max_stage == 2:
            return out_b1, out_b2, None

        x_b3   = self.block3(
            x_b2 + coord_emb, geom_ctx, sem_ctx, geom_hard, dist_feat,
            mat_emb=mat_emb, sizing_field=sizing_field,
        )
        out_b3 = out_b2 + self.final_proj3(x_b3, geom_hard)
        return out_b1, out_b2, out_b3
