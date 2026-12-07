"""Evaluation metrics for radio-map prediction."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    FLOOR_DB, DATA_RANGE_DB, OUTAGE_THRESHOLD_DBM, LOCAL_STD_WINDOW,
    HIGHVAR_Q, CELL_EDGE_Q, BW_HZ, NOISE_FIGURE_DB,
)

EPS_W = 1e-12


def sanitize_db_numpy(x, fill_value: float = FLOOR_DB) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.where(np.isfinite(x), x, fill_value).astype(np.float32)


def sanitize_db_tensor(x: torch.Tensor, fill_value: float = FLOOR_DB) -> torch.Tensor:
    return torch.where(torch.isfinite(x), x, torch.full_like(x, fill_value))


def compute_masked_ssim_batch(pred_db: torch.Tensor, target_db: torch.Tensor, mask: torch.Tensor, data_range: float = DATA_RANGE_DB, window: int = 11, eps: float = 1e-8) -> torch.Tensor:
    pred_db = sanitize_db_tensor(pred_db, FLOOR_DB)
    target_db = sanitize_db_tensor(target_db, FLOOR_DB)
    mask = mask.float()
    pad = window // 2
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    kernel = torch.ones((1, 1, window, window), device=pred_db.device, dtype=pred_db.dtype)
    mask_sum = torch.clamp(F.conv2d(mask, kernel, padding=pad), min=eps)
    mu_x = F.conv2d(pred_db * mask, kernel, padding=pad) / mask_sum
    mu_y = F.conv2d(target_db * mask, kernel, padding=pad) / mask_sum
    ex2 = F.conv2d((pred_db ** 2) * mask, kernel, padding=pad) / mask_sum
    ey2 = F.conv2d((target_db ** 2) * mask, kernel, padding=pad) / mask_sum
    exy = F.conv2d((pred_db * target_db) * mask, kernel, padding=pad) / mask_sum
    sigma_x2 = torch.clamp(ex2 - mu_x ** 2, min=0.0)
    sigma_y2 = torch.clamp(ey2 - mu_y ** 2, min=0.0)
    sigma_xy = exy - mu_x * mu_y
    ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x2 + sigma_y2 + c2) + eps)
    valid_local = (mask_sum > eps).float()
    return (ssim_map * valid_local).sum() / (valid_local.sum() + eps)


def compute_cv_metrics(pred_db: np.ndarray, ref_db: np.ndarray, valid_mask: np.ndarray, device: torch.device, batch_size: int = 32) -> dict[str, float]:
    pred = sanitize_db_numpy(pred_db)
    ref = sanitize_db_numpy(ref_db)
    valid = valid_mask.astype(bool)
    denom = max(float(valid.sum()), 1.0)
    diff = np.where(valid, pred - ref, 0.0)
    mae = float(np.abs(diff).sum() / denom)
    rmse = math.sqrt(float((diff ** 2).sum() / denom))
    psnr = 20.0 * math.log10(DATA_RANGE_DB / max(rmse, 1e-8))
    ssim_vals = []
    for start in range(0, len(pred), batch_size):
        end = min(start + batch_size, len(pred))
        pred_t = torch.from_numpy(pred[start:end]).unsqueeze(1).to(device)
        ref_t = torch.from_numpy(ref[start:end]).unsqueeze(1).to(device)
        mask_t = torch.from_numpy(valid[start:end].astype(np.float32)).unsqueeze(1).to(device)
        ssim_vals.append(float(compute_masked_ssim_batch(pred_t, ref_t, mask_t).item()))
    return {"MAE(dB)": mae, "RMSE(dB)": rmse, "PSNR(dB)": psnr, "SSIM": float(np.mean(ssim_vals))}


def get_mean_gradient(map_db: np.ndarray, mask_bool: np.ndarray) -> float:
    x = torch.from_numpy(sanitize_db_numpy(map_db))
    if x.ndim == 3:
        x = x.unsqueeze(1)
    dy = F.pad(x[:, :, 1:, :] - x[:, :, :-1, :], (0, 0, 0, 1))
    dx = F.pad(x[:, :, :, 1:] - x[:, :, :, :-1], (0, 1, 0, 0))
    grad_mag = torch.sqrt(dy ** 2 + dx ** 2).squeeze(1).numpy()
    vals = grad_mag[mask_bool.astype(bool)]
    return float(vals.mean()) if vals.size > 0 else float("nan")


def compute_outage_classification_metrics(pred_db: np.ndarray, ref_db: np.ndarray, valid_mask: np.ndarray, threshold_db: float = OUTAGE_THRESHOLD_DBM) -> dict[str, float]:
    pred = sanitize_db_numpy(pred_db)
    ref = sanitize_db_numpy(ref_db)
    valid = valid_mask.astype(bool)
    gt_out = (ref < threshold_db) & valid
    pred_out = (pred < threshold_db) & valid
    gt_non = (~gt_out) & valid
    tp = int(np.count_nonzero(pred_out & gt_out))
    fp = int(np.count_nonzero(pred_out & gt_non))
    fn = int(np.count_nonzero((~pred_out) & gt_out & valid))
    tn = int(np.count_nonzero((~pred_out) & gt_non & valid))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    accuracy = (tp + tn) / max(tp + fp + fn + tn, 1)
    return {"Outage_Precision": float(precision), "Outage_Recall": float(recall), "Outage_F1": float(f1), "Outage_Accuracy": float(accuracy)}


@torch.no_grad()
def local_std_map_batched(x_np: np.ndarray, mask_np: np.ndarray, window: int = LOCAL_STD_WINDOW, batch_size: int = 64, device: torch.device = torch.device("cpu")) -> np.ndarray:
    x_np = sanitize_db_numpy(x_np)
    mask_np = mask_np.astype(np.float32)
    kernel = torch.ones((1, 1, window, window), dtype=torch.float32, device=device)
    pad = window // 2
    outs = []
    for start in range(0, len(x_np), batch_size):
        end = min(start + batch_size, len(x_np))
        x = torch.from_numpy(x_np[start:end]).unsqueeze(1).to(device=device, dtype=torch.float32)
        m = torch.from_numpy(mask_np[start:end]).unsqueeze(1).to(device=device, dtype=torch.float32)
        denom = torch.clamp(F.conv2d(m, kernel, padding=pad), min=1e-6)
        mu = F.conv2d(x * m, kernel, padding=pad) / denom
        mu2 = F.conv2d((x * x) * m, kernel, padding=pad) / denom
        var = torch.clamp(mu2 - mu * mu, min=0.0)
        valid_local = (F.conv2d(m, kernel, padding=pad) > 1e-6).float()
        outs.append((torch.sqrt(var) * valid_local).squeeze(1).cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def rss_to_se_bpshz(rss_dbm: np.ndarray, bw_hz: float = BW_HZ, nf_db: float = NOISE_FIGURE_DB) -> np.ndarray:
    noise_dbm = -174.0 + 10.0 * np.log10(bw_hz) + nf_db
    snr_lin = np.power(10.0, (rss_dbm - noise_dbm) / 10.0)
    return np.log2(1.0 + snr_lin)


def build_wireless_reference(ref_db: np.ndarray, valid_mask: np.ndarray, device: torch.device) -> dict:
    ref_local_std = local_std_map_batched(ref_db, valid_mask, device=device)
    highvar_thr = float(np.quantile(ref_local_std[valid_mask.astype(bool)], HIGHVAR_Q))
    highvar_mask = (ref_local_std >= highvar_thr) & valid_mask.astype(bool)
    ref_local_std_mean = float(ref_local_std[highvar_mask].mean()) if np.any(highvar_mask) else float("nan")
    ref_se = rss_to_se_bpshz(ref_db)
    ref_se_5pct = float(np.percentile(ref_se[highvar_mask], 5)) if np.any(highvar_mask) else float("nan")
    highvar_valid = highvar_mask & valid_mask.astype(bool)
    if np.any(highvar_valid):
        cell_edge_thr = float(np.quantile(ref_db[highvar_valid], CELL_EDGE_Q))
        cell_edge_mask = highvar_valid & (ref_db <= cell_edge_thr)
    else:
        cell_edge_mask = np.zeros_like(valid_mask, dtype=bool)
    ref_throughput = float((ref_se[valid_mask.astype(bool)] * BW_HZ).sum())
    return {"highvar_mask": highvar_mask, "ref_local_std_mean": ref_local_std_mean, "ref_se_5pct": ref_se_5pct, "cell_edge_mask": cell_edge_mask, "ref_se": ref_se, "ref_throughput": ref_throughput}


def compute_perceptual_metrics(pred_db: np.ndarray, ref_db: np.ndarray, valid_mask: np.ndarray, device: torch.device, batch_size: int = 32) -> dict[str, float]:
    try:
        from piq import DISTS, LPIPS
    except Exception:
        return {"DISTS": float("nan"), "LPIPS": float("nan")}
    pred = np.clip((sanitize_db_numpy(pred_db) - FLOOR_DB) / DATA_RANGE_DB, 0.0, 1.0).astype(np.float32)
    ref = np.clip((sanitize_db_numpy(ref_db) - FLOOR_DB) / DATA_RANGE_DB, 0.0, 1.0).astype(np.float32)
    mask = valid_mask.astype(np.float32)
    pred = pred * mask + 0.0 * (1.0 - mask)
    ref = ref * mask + 0.0 * (1.0 - mask)
    try:
        dists = DISTS(reduction="none").to(device).eval()
        lpips = LPIPS(reduction="none").to(device).eval()
    except Exception:
        # Both metrics download pretrained VGG weights on first use.
        return {"DISTS": float("nan"), "LPIPS": float("nan")}
    d_vals, l_vals = [], []
    with torch.no_grad():
        for start in range(0, len(pred), batch_size):
            end = min(start + batch_size, len(pred))
            pred_t = torch.from_numpy(pred[start:end]).unsqueeze(1).repeat(1, 3, 1, 1).to(device)
            ref_t = torch.from_numpy(ref[start:end]).unsqueeze(1).repeat(1, 3, 1, 1).to(device)
            d_vals.extend(dists(pred_t, ref_t).detach().cpu().numpy().reshape(-1).tolist())
            l_vals.extend(lpips(pred_t, ref_t).detach().cpu().numpy().reshape(-1).tolist())
    return {"DISTS": float(np.mean(d_vals)), "LPIPS": float(np.mean(l_vals))}


def compute_full_metrics(pred_db: np.ndarray, ref_db: np.ndarray, valid_mask: np.ndarray, device: torch.device, batch_size: int = 32, wireless_ref: dict | None = None) -> dict[str, float]:
    pred = sanitize_db_numpy(pred_db)
    ref = sanitize_db_numpy(ref_db)
    valid = valid_mask.astype(bool)
    out = compute_cv_metrics(pred, ref, valid, device=device, batch_size=batch_size)
    out["GradMean"] = get_mean_gradient(pred, valid)
    out.update(compute_outage_classification_metrics(pred, ref, valid))
    if wireless_ref is None:
        wireless_ref = build_wireless_reference(ref, valid, device)
    pred_local_std = local_std_map_batched(pred, valid, device=device)
    highvar = wireless_ref["highvar_mask"]
    pred_local_std_mean = float(pred_local_std[highvar].mean()) if np.any(highvar) else float("nan")
    pred_se = rss_to_se_bpshz(pred)
    out["LocalStd9_ratio_HighVar"] = pred_local_std_mean / (wireless_ref["ref_local_std_mean"] + EPS_W)
    out["|SE_5pct_err|_HighVar"] = abs(float(np.percentile(pred_se[highvar], 5)) - wireless_ref["ref_se_5pct"]) if np.any(highvar) else float("nan")
    cell_edge = wireless_ref["cell_edge_mask"]
    out["MCESE"] = float(np.mean(np.abs(pred_se[cell_edge] - wireless_ref["ref_se"][cell_edge]))) if np.any(cell_edge) else float("nan")
    pred_throughput = float((pred_se[valid] * BW_HZ).sum())
    out["TCA"] = pred_throughput / (wireless_ref["ref_throughput"] + EPS_W)
    essim = compute_edge_ssim(pred, ref, valid, device=device)
    out["ESSIM"] = essim
    out.update(compute_perceptual_metrics(pred, ref, valid, device=device, batch_size=batch_size))
    return out


def compute_edge_ssim(pred_db: np.ndarray, ref_db: np.ndarray, valid_mask: np.ndarray, device: torch.device) -> float:
    pred = np.clip((sanitize_db_numpy(pred_db) - FLOOR_DB) / DATA_RANGE_DB, 0.0, 1.0).astype(np.float32)
    ref = np.clip((sanitize_db_numpy(ref_db) - FLOOR_DB) / DATA_RANGE_DB, 0.0, 1.0).astype(np.float32)
    pred_edge = local_std_map_batched(pred, valid_mask, window=3, device=device)
    ref_edge = local_std_map_batched(ref, valid_mask, window=3, device=device)
    pred_t = torch.from_numpy(pred_edge).unsqueeze(1).to(device)
    ref_t = torch.from_numpy(ref_edge).unsqueeze(1).to(device)
    mask_t = torch.from_numpy(valid_mask.astype(np.float32)).unsqueeze(1).to(device)
    return float(compute_masked_ssim_batch(pred_t, ref_t, mask_t, data_range=1.0).item())
