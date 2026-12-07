"""Fixed (non-learned) input features used by RayNO.

The geometry descriptors, material channels and ray-evidence maps depend only on the
inputs, so they are computed once per dataset and cached on the dataset object.
Coordinate and distance Fourier features are cheap and are built per batch.
"""

from __future__ import annotations

import torch

from .config import GEOM_HARD_CH, RAY_FEAT_CH, SEM_HARD_CH
from .data import RayNODataset, build_semantic_hard_from_material
from .model import ContinuousCoords, FourierFeatures, RayEvidenceBank, TransportGeometryExtractor

RAY_ANGLES_DEG = (0, 22.5, 45, 67.5, 90, 112.5, 135, 157.5)


def make_ray_bank() -> RayEvidenceBank:
    """Oriented line-filter bank used to summarise ray-like structure in a map."""
    return RayEvidenceBank(angles_deg=RAY_ANGLES_DEG, lengths=(9, 17), kernel_size=17, temp=10.0)


@torch.no_grad()
def precompute_rayno_features(dataset: RayNODataset, device: torch.device, with_targets: bool = True, chunk: int = 32) -> None:
    """Attach geometry, material and ray-evidence tensors to ``dataset``.

    With ``with_targets=True`` the ray-evidence of each stage label is also cached;
    it is only needed for the transport loss during training.
    """
    geom_ext = TransportGeometryExtractor().to(device)
    ray_bank = make_ray_bank().to(device)
    n, _, h, w = dataset.low.shape
    dataset.geom_hard = torch.empty((n, GEOM_HARD_CH, h, w), device=device)
    dataset.sem_hard = torch.empty((n, SEM_HARD_CH, h, w), device=device)
    dataset.domain_mask = torch.empty((n, 1, h, w), device=device)
    dataset.ray_low_feat = torch.empty((n, RAY_FEAT_CH, h, w), device=device)
    if with_targets:
        for name in ("ray_b1_feat", "ray_b2_feat", "ray_b3_feat"):
            setattr(dataset, name, torch.empty((n, RAY_FEAT_CH, h, w), device=device))
        for name in ("ray_b1_w", "ray_b2_w", "ray_b3_w"):
            setattr(dataset, name, torch.empty((n, 1, h, w), device=device))

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        geom = geom_ext(dataset.sdf[start:end], dataset.dist[start:end])
        sem_hard, occ_mask, free_mask = build_semantic_hard_from_material(dataset.material_id[start:end])
        geom_hard = torch.cat([geom, occ_mask], dim=1)
        low_feat = ray_bank.compact_map(dataset.low[start:end])
        dataset.geom_hard[start:end] = geom_hard
        dataset.sem_hard[start:end] = sem_hard
        dataset.domain_mask[start:end] = free_mask
        dataset.ray_low_feat[start:end] = low_feat
        if with_targets:
            lm = dataset.lm[start:end]
            b1_feat = ray_bank.compact_delta(dataset.b1[start:end], dataset.low[start:end])
            b2_feat = ray_bank.compact_delta(dataset.b2[start:end], dataset.b1[start:end])
            b3_feat = ray_bank.compact_delta(dataset.b3[start:end], dataset.b2[start:end])
            dataset.ray_b1_feat[start:end] = b1_feat
            dataset.ray_b2_feat[start:end] = b2_feat
            dataset.ray_b3_feat[start:end] = b3_feat
            dataset.ray_b1_w[start:end] = ray_bank.transport_weight(low_feat, b1_feat, lm, geom_hard)
            dataset.ray_b2_w[start:end] = ray_bank.transport_weight(low_feat, b2_feat, lm, geom_hard)
            dataset.ray_b3_w[start:end] = ray_bank.transport_weight(low_feat, b3_feat, lm, geom_hard)

    valid_ratio = dataset.lm.flatten(start_dim=1).sum(dim=1) / dataset.domain_mask.flatten(start_dim=1).sum(dim=1).clamp_min(1.0)
    dataset.coverage_quality = (valid_ratio / valid_ratio.mean().clamp_min(1e-6)).to(torch.float32)


def build_rayno_coord_features(batch: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Fourier features of the normalised pixel coordinates and of the Tx distance map."""
    coord_ext = ContinuousCoords().to(device)
    coord_fourier = FourierFeatures(num_bands=4).to(device)
    dist_fourier = FourierFeatures(num_bands=4).to(device)
    coord_feat = coord_fourier(coord_ext(batch["low"], batch["tx_z"], batch["rx_z"]))
    dist_feat = dist_fourier(batch["dist"])
    return coord_feat, dist_feat


def rayno_forward(model: torch.nn.Module, batch: dict, device: torch.device, max_stage: int = 3, use_transport: bool = True):
    """Run RayNO on a batch from :class:`RayNODataset` with cached features.

    Returns the three stage outputs (specular, diffraction, scattering) in
    normalised units; use :func:`rayno.data.denorm_db` to convert to dB.
    """
    coord_feat, dist_feat = build_rayno_coord_features(batch, device)
    return model(
        batch["low"],
        batch["obs"],
        batch["geom_hard"].float(),
        batch["sem_hard"].float(),
        batch["material_id"],
        batch["domain_mask"].float(),
        coord_feat,
        dist_feat,
        batch["ray_low_feat"].float(),
        max_stage=max_stage,
        use_transport=use_transport,
    )
