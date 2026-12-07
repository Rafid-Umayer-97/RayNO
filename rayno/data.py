"""Dataset loading and tensor preparation for processed indoor radio-map shards."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import FLOOR_DB, EPS, SDF_CLIP, NUM_MATERIALS

MU_TRAIN = 0.0
SIGMA_TRAIN = 1.0

@dataclass
class NormalizationStats:
    mu_train: float
    sigma_train: float
    p_lo_train: float
    p_hi_train: float
    num_valid: int
    dist_max_train: float
    sdf_clip: float = SDF_CLIP
    floor_db: float = FLOOR_DB
    db_max: float = 20.0

    @property
    def data_range_db(self) -> float:
        return self.db_max - self.floor_db


def set_norm_stats(mu: float, sigma: float) -> None:
    global MU_TRAIN, SIGMA_TRAIN
    MU_TRAIN = float(mu)
    SIGMA_TRAIN = float(sigma)


def norm_db(x):
    return (x - MU_TRAIN) / SIGMA_TRAIN


def denorm_db(x):
    return x * SIGMA_TRAIN + MU_TRAIN


def compute_train_norm_stats(train_np: dict[str, np.ndarray]) -> tuple[float, float, float, float, int]:
    values = train_np["b3_db"]
    valid = np.isfinite(values) & (values > FLOOR_DB + 1e-3)
    vals = values[valid].astype(np.float32)
    if vals.size == 0:
        raise RuntimeError("No valid training pixels were found for normalization.")
    p_lo, p_hi = np.percentile(vals, [0.5, 99.5])
    vals_trim = vals[(vals >= p_lo) & (vals <= p_hi)]
    return float(vals_trim.mean()), float(vals_trim.std() + EPS), float(p_lo), float(p_hi), int(vals.size)


def _resolve_split_dir(data_root: Path, split: str) -> Path:
    root = Path(data_root).expanduser()
    if (root / split).is_dir():
        return root / split
    if split == "val" and (root / "validation").is_dir():
        return root / "validation"
    if split == "val" and (root / "test").is_dir():
        return root / "test"
    return root


def load_shards_to_numpy(directory: Path, split: str = "train", has_ultra: bool = False, max_shards: int | None = None) -> dict[str, np.ndarray]:
    split_dir = _resolve_split_dir(directory, split)
    shard_prefix = "train" if split == "train" else "test"
    pattern = f"{shard_prefix}_shard_*.npz"
    shard_paths = sorted(path for path in split_dir.glob(pattern) if "_materials" not in path.stem)
    if not shard_paths and split != "train":
        shard_paths = sorted(path for path in split_dir.glob("train_shard_*.npz") if "_materials" not in path.stem)
    if max_shards is not None:
        shard_paths = shard_paths[:max_shards]
    if not shard_paths:
        raise FileNotFoundError(f"No processed shards found in {split_dir}.")

    keys = ["low_db", "b1_db", "b2_db", "b3_db", "sdf_map", "dist_map_3d", "plane_center"]
    if has_ultra:
        keys.append("b3_ultra_db")
    optional_keys = ["scene_id"]
    data: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    data["material_map"] = []
    for opt in optional_keys:
        data[opt] = []

    for shard_path in shard_paths:
        material_path = shard_path.with_name(shard_path.stem + "_materials.npz")
        if not material_path.exists():
            raise FileNotFoundError(f"Missing material shard: {material_path}")
        with np.load(shard_path, allow_pickle=False) as shard:
            for key in keys:
                if key not in shard:
                    raise KeyError(f"Missing key '{key}' in {shard_path}")
                data[key].append(shard[key].astype(np.float32))
            for key in optional_keys:
                if key in shard:
                    data[key].append(shard[key].astype(np.int64))
        with np.load(material_path, allow_pickle=False) as material:
            if "material_map" not in material:
                raise KeyError(f"Missing key 'material_map' in {material_path}")
            data["material_map"].append(material["material_map"].astype(np.int64))

    out = {key: np.concatenate(values, axis=0) for key, values in data.items() if values}
    return out


def load_data_splits(data_root: Path, max_train_shards: int | None = None, max_val_shards: int | None = None, max_test_shards: int | None = None):
    root = Path(data_root)
    train_np = load_shards_to_numpy(root, "train", has_ultra=False, max_shards=max_train_shards)
    val_np = load_shards_to_numpy(root, "val", has_ultra=True, max_shards=max_val_shards)
    test_np = load_shards_to_numpy(root, "test", has_ultra=True, max_shards=max_test_shards)
    mu, sigma, p_lo, p_hi, n_valid = compute_train_norm_stats(train_np)
    set_norm_stats(mu, sigma)
    stats = NormalizationStats(
        mu_train=mu,
        sigma_train=sigma,
        p_lo_train=p_lo,
        p_hi_train=p_hi,
        num_valid=n_valid,
        dist_max_train=float(np.nanmax(train_np["dist_map_3d"]) + EPS),
    )
    return train_np, val_np, test_np, stats


def _to_4d(arr: np.ndarray, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.from_numpy(arr).unsqueeze(1).to(device=device, dtype=dtype).contiguous()


def _to_2d(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32).contiguous()


def material_onehot(material_id: torch.Tensor) -> torch.Tensor:
    mat = material_id.to(torch.int64).clamp(0, NUM_MATERIALS - 1)
    return torch.cat([(mat == idx).to(torch.float32) for idx in range(NUM_MATERIALS)], dim=1)


def build_semantic_hard_from_material(material_id: torch.Tensor):
    mat = material_id.to(torch.int64)
    occupied = (mat > 0).to(torch.float32)
    free = (mat == 0).to(torch.float32)
    plaster = (mat == 1).to(torch.float32)
    concrete = (mat == 2).to(torch.float32)
    metal = (mat == 3).to(torch.float32)
    return torch.cat([occupied, free, plaster, concrete, metal], dim=1), occupied, free


def _height_values(np_data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    rx_z = np.asarray(np_data["plane_center"], dtype=np.float32)[:, 2]
    dist = np.asarray(np_data["dist_map_3d"], dtype=np.float32)
    tx_z = rx_z + np.amin(dist.reshape(dist.shape[0], -1), axis=1)
    return tx_z.astype(np.float32), rx_z.astype(np.float32)


def build_runtime_constants(train_np: dict[str, np.ndarray], eval_np: dict[str, np.ndarray], stats: NormalizationStats) -> dict[str, float]:
    train_tx, train_rx = _height_values(train_np)
    eval_tx, eval_rx = _height_values(eval_np)
    tx_z = np.concatenate([train_tx, eval_tx], axis=0)
    rx_z = np.concatenate([train_rx, eval_rx], axis=0)
    tx_scale = float((np.percentile(tx_z, 90) - np.percentile(tx_z, 10)) / 2.0)
    rx_scale = float((np.percentile(rx_z, 90) - np.percentile(rx_z, 10)) / 2.0)
    return {
        "mu_train": stats.mu_train,
        "sigma_train": stats.sigma_train,
        "dist_norm_m": stats.dist_max_train,
        "sdf_clip": SDF_CLIP,
        "tx_z_center": float(np.median(tx_z)),
        "tx_z_scale": max(tx_scale, 0.25),
        "rx_z_center": float(np.median(rx_z)),
        "rx_z_scale": max(rx_scale, 0.25),
    }


def _height_plane(z: torch.Tensor, center: float, scale: float, like: torch.Tensor) -> torch.Tensor:
    bsz, _, height, width = like.shape
    return ((z - center) / max(scale, 1e-6)).view(bsz, 1, 1, 1).expand(bsz, 1, height, width).to(torch.float32)


class BaselineDataset:
    def __init__(self, np_data: dict[str, np.ndarray], constants: dict[str, float], device: torch.device, has_ultra: bool):
        self.has_ultra = has_ultra
        self.num_samples = int(np_data["low_db"].shape[0])
        self.low = _to_4d(norm_db(np_data["low_db"]).astype(np.float32), device)
        self.sdf = _to_4d(np_data["sdf_map"].astype(np.float32), device)
        self.dist = _to_4d(np_data["dist_map_3d"].astype(np.float32), device)
        self.material_id = _to_4d(np_data["material_map"].astype(np.float32), device, dtype=torch.int64)
        self.plane_center = _to_2d(np_data["plane_center"].astype(np.float32), device)
        self.rx_z = self.plane_center[:, 2]
        self.tx_z = self.rx_z + torch.amin(self.dist.flatten(start_dim=1), dim=1)
        valid = (np.isfinite(np_data["b3_db"]) & (np_data["b3_db"] > FLOOR_DB + 1e-3)).astype(np.float32)
        self.lm = _to_4d(valid, device)
        self.b3 = _to_4d(norm_db(np_data["b3_db"]).astype(np.float32), device)
        if has_ultra:
            self.b3_u = _to_4d(np_data["b3_ultra_db"].astype(np.float32), device)
        sdf = torch.clamp(self.sdf, -constants["sdf_clip"], constants["sdf_clip"]) / max(constants["sdf_clip"], 1e-6)
        dist = self.dist / max(constants["dist_norm_m"], 1e-6)
        self.x = torch.cat([
            self.low,
            sdf,
            dist,
            material_onehot(self.material_id),
            _height_plane(self.tx_z, constants["tx_z_center"], constants["tx_z_scale"], self.low),
            _height_plane(self.rx_z, constants["rx_z_center"], constants["rx_z_scale"], self.low),
        ], dim=1).contiguous()

    def get_batches(self, batch_size: int, shuffle: bool = True):
        idx = torch.randperm(self.num_samples, device=self.x.device) if shuffle else torch.arange(self.num_samples, device=self.x.device)
        for start in range(0, self.num_samples, batch_size):
            bid = idx[start:min(start + batch_size, self.num_samples)]
            batch = {"x": self.x[bid], "lm": self.lm[bid], "b3": self.b3[bid]}
            if self.has_ultra:
                batch["b3_u"] = self.b3_u[bid]
            yield batch


class RayNODataset:
    def __init__(self, np_data: dict[str, np.ndarray], device: torch.device, has_ultra: bool):
        self.has_ultra = has_ultra
        self.num_samples = int(np_data["low_db"].shape[0])
        self.low = _to_4d(norm_db(np_data["low_db"]).astype(np.float32), device)
        self.sdf = _to_4d(np_data["sdf_map"].astype(np.float32), device)
        self.dist = _to_4d(np_data["dist_map_3d"].astype(np.float32), device)
        self.obs = _to_4d((np.isfinite(np_data["low_db"]) & (np_data["low_db"] > FLOOR_DB + 1e-3)).astype(np.float32), device)
        self.lm = _to_4d((np.isfinite(np_data["b3_db"]) & (np_data["b3_db"] > FLOOR_DB + 1e-3)).astype(np.float32), device)
        self.b1 = _to_4d(norm_db(np_data["b1_db"]).astype(np.float32), device)
        self.b2 = _to_4d(norm_db(np_data["b2_db"]).astype(np.float32), device)
        self.b3 = _to_4d(norm_db(np_data["b3_db"]).astype(np.float32), device)
        self.material_id = _to_4d(np_data["material_map"].astype(np.float32), device, dtype=torch.int64)
        self.plane_center = _to_2d(np_data["plane_center"].astype(np.float32), device)
        self.rx_z = self.plane_center[:, 2]
        self.tx_z = self.rx_z + torch.amin(self.dist.flatten(start_dim=1), dim=1)
        if has_ultra:
            self.b3_u = _to_4d(np_data["b3_ultra_db"].astype(np.float32), device)
        self.geom_hard = None
        self.sem_hard = None
        self.domain_mask = None
        self.coverage_quality = None
        self.ray_low_feat = None
        self.ray_b1_feat = None
        self.ray_b2_feat = None
        self.ray_b3_feat = None
        self.ray_b1_w = None
        self.ray_b2_w = None
        self.ray_b3_w = None

    def get_batches(self, batch_size: int, shuffle: bool = True):
        idx = torch.randperm(self.num_samples, device=self.low.device) if shuffle else torch.arange(self.num_samples, device=self.low.device)
        for start in range(0, self.num_samples, batch_size):
            bid = idx[start:min(start + batch_size, self.num_samples)]
            batch = {
                "low": self.low[bid], "sdf": self.sdf[bid], "dist": self.dist[bid], "obs": self.obs[bid], "lm": self.lm[bid],
                "tx_z": self.tx_z[bid], "rx_z": self.rx_z[bid], "b1": self.b1[bid], "b2": self.b2[bid], "b3": self.b3[bid],
                "material_id": self.material_id[bid],
            }
            for name in ("geom_hard", "sem_hard", "domain_mask", "coverage_quality", "ray_low_feat", "ray_b1_feat", "ray_b2_feat", "ray_b3_feat", "ray_b1_w", "ray_b2_w", "ray_b3_w"):
                value = getattr(self, name)
                if value is not None:
                    batch[name] = value[bid]
            if self.has_ultra:
                batch["b3_u"] = self.b3_u[bid]
            yield batch
