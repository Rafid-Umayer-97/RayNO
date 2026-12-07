"""Loss functions for RayNO and baseline training."""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Sobel kernels; moved to the input's device and dtype when used.
_SOBEL_X = torch.tensor([[[[-1., 0., 1.],
                            [-2., 0., 2.],
                            [-1., 0., 1.]]]])

_SOBEL_Y = torch.tensor([[[[-1., -2., -1.],
                            [ 0.,  0.,  0.],
                            [ 1.,  2.,  1.]]]])


def _reduce_weighted_loss(
    loss: torch.Tensor,
    weight: torch.Tensor,
    reduction: str,
) -> torch.Tensor:
    numer = (loss * weight).flatten(start_dim=1).sum(dim=1)
    denom = weight.flatten(start_dim=1).sum(dim=1) + 1e-6
    per_sample = numer / denom
    if reduction == "none":
        return per_sample
    if reduction == "mean":
        return per_sample.mean()
    raise ValueError(f"Unsupported reduction: {reduction}")


def masked_huber(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    delta: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Huber loss averaged over masked pixels."""
    err  = torch.abs(pred - target)
    loss = torch.where(err <= delta, 0.5 * err**2, delta * (err - 0.5 * delta))
    return _reduce_weighted_loss(loss, mask.expand_as(loss), reduction)


def weighted_masked_feature_huber(
    pred_feat: torch.Tensor,
    target_feat: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
    delta: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Weighted Huber loss over masked feature maps."""
    err  = torch.abs(pred_feat - target_feat)
    loss = torch.where(err <= delta, 0.5 * err**2, delta * (err - 0.5 * delta))
    wm   = (weight * mask).expand_as(loss)
    return _reduce_weighted_loss(loss, wm, reduction)


def sobolev_grad_huber(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    delta: float = 1.0,
) -> torch.Tensor:
    """Huber loss on Sobel gradients (Sobolev-H1 penalty)."""
    sx = _SOBEL_X.to(device=pred.device, dtype=pred.dtype)
    sy = _SOBEL_Y.to(device=pred.device, dtype=pred.dtype)

    pred_dx = F.conv2d(pred, sx, padding=1)
    pred_dy = F.conv2d(pred, sy, padding=1)
    targ_dx = F.conv2d(target, sx, padding=1)
    targ_dy = F.conv2d(target, sy, padding=1)

    l_dx = masked_huber(pred_dx, targ_dx, mask, delta=delta)
    l_dy = masked_huber(pred_dy, targ_dy, mask, delta=delta)
    return l_dx + l_dy


def distance_modulated_sobolev(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    dist_raw: torch.Tensor,
    r_scale: float = 5.0,
    delta: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Sobolev gradient loss with distance-confidence modulation.
    Near Tx: full gradient matching (reliable label gradients).
    Far from Tx: reduced gradient matching (noisy label gradients).
    """
    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        dtype=pred.dtype, device=pred.device,
    ).reshape(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(-2, -1)

    pred_dx = F.conv2d(pred,   sobel_x, padding=1)
    pred_dy = F.conv2d(pred,   sobel_y, padding=1)
    targ_dx = F.conv2d(target, sobel_x, padding=1)
    targ_dy = F.conv2d(target, sobel_y, padding=1)

    conf = (1.0 / (1.0 + (dist_raw / r_scale) ** 2)).detach()
    w = conf * mask.float()

    def _whuber(p: torch.Tensor, t: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
        e = (p - t).abs()
        h = torch.where(e <= delta, 0.5 * e ** 2, delta * (e - 0.5 * delta))
        return _reduce_weighted_loss(h, wt.expand_as(h), reduction)

    return _whuber(pred_dx, targ_dx, w) + _whuber(pred_dy, targ_dy, w)


# ---------------------------------------------------------------------------
# Distance-confidence modulated geometry weighting
# ---------------------------------------------------------------------------

def label_confidence_weight(dist_raw: torch.Tensor, r_scale: float = 5.0) -> torch.Tensor:
    """Inverse-square confidence weight based on MC ray density proxy (distance)."""
    return (1.0 / (1.0 + (dist_raw / r_scale) ** 2)).detach()


def confidence_modulated_geometry_weight(
    geom_hard: torch.Tensor,
    dist_raw: torch.Tensor,
    lm: torch.Tensor,
    alpha: float = 0.6,
    beta: float = 0.4,
    r_scale: float = 5.0,
) -> torch.Tensor:
    """
    Spatially-varying Huber weight that boosts loss near walls and boundary
    features, attenuated by inverse-square MC confidence.

    Returns ``(1 + conf * geom_boost) * lm``; the domain mask is already
    folded in so callers can pass this directly to ``modulated_huber``.
    """
    sdf_abs = geom_hard[:, 0:1].abs()
    wedge   = geom_hard[:, 10:11]
    corner  = geom_hard[:, 15:16]
    isb     = geom_hard[:, 13:14]
    rsb     = geom_hard[:, 14:15]

    wall_prox  = torch.exp(-4.0 * sdf_abs)
    bdry_score = (0.45 * wedge + 0.25 * corner + 0.15 * isb + 0.15 * rsb).clamp(0, 2.0)
    geom_boost = alpha * wall_prox + beta * bdry_score

    conf = label_confidence_weight(dist_raw, r_scale)
    w = 1.0 + conf * geom_boost
    return (w * lm).detach()


def modulated_huber(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    delta: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Huber loss with a pre-combined spatial weight map.

    ``weight`` is expected to already incorporate the domain mask (e.g. the
    output of ``confidence_modulated_geometry_weight``).
    """
    err  = torch.abs(pred - target)
    loss = torch.where(err <= delta, 0.5 * err**2, delta * (err - 0.5 * delta))
    w    = weight.expand_as(loss)
    return _reduce_weighted_loss(loss, w, reduction)
