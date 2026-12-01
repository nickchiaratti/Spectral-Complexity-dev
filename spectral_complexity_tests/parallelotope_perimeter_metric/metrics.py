"""
metrics.py
==========
GPU-accelerated evaluation implementations of the proposed illumination-invariant
parallelotope perimeter / ratio metrics alongside baseline MaxD-OSP metrics and
mathematically grounded alternatives.

Reuses `maximumDistance_cholesky_torch` and `calculate_3d_equivalent_volume`
from `SpecComplexTorch.py`.
"""

import math
import sys
from pathlib import Path
import numpy as np
import torch

# Ensure repository root is importable regardless of working directory
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import SpecComplexTorch as sc


def get_device(device=None):
    """Selects CUDA GPU if available unless an explicit device is provided."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_tile_heights(
    cube_hwc,
    tile_size=3,
    stride=1,
    num_endmembers=None,
    unit_normalize=False,
    device=None,
    chunk_size=30000,
):
    """
    Runs GPU-batched sliding-window MaxD-OSP Cholesky decomposition on a single
    image cube (H, W, C) without reflectance range clipping so both radiance and
    surface reflectance cubes can be evaluated identically.

    Args:
        cube_hwc: ndarray or Tensor of shape (H, W, C).
        tile_size: int, spatial window size (e.g. 3 for 3x3).
        stride: int, sliding window stride.
        num_endmembers: int or None (defaults to min(9, tile_size * tile_size)).
        unit_normalize: bool, if True projects each pixel vector onto the L2 unit
            hypersphere prior to MaxD-OSP (conical / SAM projective geometry).
        device: torch.device or str or None.
        chunk_size: int, batch size for VRAM-bounded Cholesky execution.

    Returns:
        dict with keys:
            'heights': (out_h, out_w, K) float32 ndarray of orthogonal heights
                where index 0 is 0.0, index 1 is h_1 = ||e_max - e_min||,
                index 2 is h_2 (first lateral departure), etc.
            'volumes': (out_h, out_w, K) float32 ndarray of cumulative volumes.
            'mean_norm': (out_h, out_w) float32 ndarray of ||mean(x)||_2 per tile.
            'max_norm': (out_h, out_w) float32 ndarray of max_i ||x_i||_2 per tile.
            'valid_mask': (out_h, out_w) bool ndarray (True iff all tile pixels finite).
    """
    if cube_hwc.ndim != 3:
        raise ValueError(f"Expected (H, W, C) cube, got shape {cube_hwc.shape}")

    if num_endmembers is None:
        num_endmembers = min(9, tile_size * tile_size)
    num_endmembers = min(num_endmembers, tile_size * tile_size)

    target_device = get_device(device)
    if isinstance(cube_hwc, np.ndarray):
        t_chw = torch.from_numpy(np.ascontiguousarray(cube_hwc)).permute(2, 0, 1)
    else:
        t_chw = cube_hwc.permute(2, 0, 1)

    t_chw = t_chw.to(device=target_device, dtype=torch.float32)
    C, H, W = t_chw.shape
    n_pix = tile_size * tile_size
    out_h = (H - tile_size) // stride + 1
    out_w = (W - tile_size) // stride + 1
    L = out_h * out_w

    # Unfold to (L, C, n_pix)
    patches = torch.nn.functional.unfold(
        t_chw.unsqueeze(0), kernel_size=(tile_size, tile_size), stride=stride
    )
    flat_windows = patches.view(C, n_pix, L).permute(2, 0, 1).contiguous()

    # Strict validity: fail/mark NaN if any pixel or band inside the window is non-finite
    valid_mask = torch.isfinite(flat_windows).reshape(L, -1).all(dim=1)

    heights_out = torch.full((L, num_endmembers), float("nan"), dtype=torch.float32, device=target_device)
    vols_out = torch.full((L, num_endmembers), float("nan"), dtype=torch.float32, device=target_device)
    mean_norm_out = torch.full((L,), float("nan"), dtype=torch.float32, device=target_device)
    max_norm_out = torch.full((L,), float("nan"), dtype=torch.float32, device=target_device)

    if valid_mask.any():
        valid_win = flat_windows[valid_mask]
        # Compute raw tile brightness descriptors prior to optional sphere normalization
        tile_mean_norm = torch.linalg.vector_norm(valid_win.mean(dim=2), dim=1)
        tile_max_norm = torch.linalg.vector_norm(valid_win, dim=1).max(dim=1)[0]
        mean_norm_out[valid_mask] = tile_mean_norm
        max_norm_out[valid_mask] = tile_max_norm

        if unit_normalize:
            pix_norms = torch.linalg.vector_norm(valid_win, dim=1, keepdim=True)
            # Reject zero-norm vectors rather than synthesizing a direction
            zero_norm_win = (pix_norms <= 1e-12).any(dim=2).squeeze(1)
            safe_win = valid_win / torch.clamp(pix_norms, min=1e-12)
        else:
            zero_norm_win = torch.zeros(valid_win.shape[0], dtype=torch.bool, device=target_device)
            safe_win = valid_win

        n_val = safe_win.shape[0]
        h_buf = torch.empty((n_val, num_endmembers), dtype=torch.float32, device=target_device)
        v_buf = torch.empty((n_val, num_endmembers), dtype=torch.float32, device=target_device)

        for s in range(0, n_val, chunk_size):
            e = min(s + chunk_size, n_val)
            _, v_chunk, h_chunk = sc.maximumDistance_cholesky_torch(
                safe_win[s:e], num_endmembers, return_heights=True
            )
            h_buf[s:e] = h_chunk
            v_buf[s:e] = v_chunk

        if zero_norm_win.any():
            h_buf[zero_norm_win] = float("nan")
            v_buf[zero_norm_win] = float("nan")

        heights_out[valid_mask] = h_buf
        vols_out[valid_mask] = v_buf

    return {
        "heights": heights_out.view(out_h, out_w, num_endmembers).cpu().numpy(),
        "volumes": vols_out.view(out_h, out_w, num_endmembers).cpu().numpy(),
        "mean_norm": mean_norm_out.view(out_h, out_w).cpu().numpy(),
        "max_norm": max_norm_out.view(out_h, out_w).cpu().numpy(),
        "valid_mask": valid_mask.view(out_h, out_w).cpu().numpy(),
    }


def compute_metrics_from_heights(
    heights,
    volumes,
    mean_norm,
    bands,
    separability_threshold=0.01,
    sphere_heights=None,
    sphere_volumes=None,
    noise_tau=None,
):
    """
    Computes all candidate spectral complexity formulations from extracted
    orthogonal heights and volumes.

    Note on indexing in SpecComplexTorch:
        heights[..., 0] == 0.0 (origin e_min)
        heights[..., 1] == h_1 = ||e_max - e_min|| (primary generating edge)
        heights[..., 2] == h_2 (first lateral orthogonal height, endmember e_3)
        heights[..., 3] == h_3 (second lateral orthogonal height, endmember e_4)
        ...
        heights[..., K-1] == h_{K-1} (K-th endmember)

    Returns:
        dict[str, np.ndarray] mapping metric name to array of shape heights.shape[:-1].
    """
    h = np.asarray(heights, dtype=np.float64)
    v = np.asarray(volumes, dtype=np.float64)
    mu = np.asarray(mean_norm, dtype=np.float64)
    K = h.shape[-1]

    # Guard denominators cleanly without inventing fill values: zero denominator -> NaN
    h1 = h[..., 1]
    h1_safe = np.where(h1 > 1e-15, h1, np.nan)
    mu_safe = np.where(mu > 1e-15, mu, np.nan)

    # Lateral heights:
    #   lat_full = h[..., 2:] (includes h_2..h_{K-1}: ALL lateral endmembers e_3..e_K)
    #   lat_memo = h[..., 3:] (literal memo index j>=3, which inadvertently omits h_2)
    lat_full = h[..., 2:] if K > 2 else h[..., :0]
    lat_memo = h[..., 3:] if K > 3 else h[..., :0]
    all_nz = h[..., 1:]

    out = {}

    # 1. Existing baselines
    out["maxVol"] = np.max(v[..., 2:], axis=-1) if K > 2 else np.full(h.shape[:-1], np.nan)
    out["V_3D"] = sc.calculate_3d_equivalent_volume(
        h.astype(np.float32), bands=bands, separability_threshold=separability_threshold
    ).astype(np.float64)

    # 2. Memo Formulation A (literal index j>=3 vs corrected lateral index j>=2)
    out["SCR_memo_j3"] = np.sum(lat_memo, axis=-1) / h1_safe
    out["SCR_lat_j2"] = np.sum(lat_full, axis=-1) / h1_safe
    out["SCR_l2_j2"] = np.sqrt(np.sum(np.square(lat_full), axis=-1)) / h1_safe
    out["h2_over_h1"] = (h[..., 2] / h1_safe) if K > 2 else np.full(h.shape[:-1], np.nan)

    # 2b. Dominant-to-Residual Ratio (DRR): self-referential local SNR / reciprocal SCR
    # Compare both unnormalized tail sum (no division by endmember count) and per-endmember tail mean
    if K > 2:
        tail2_sum = np.sum(h[..., 2:], axis=-1)
        tail2_mean = np.mean(h[..., 2:], axis=-1)
        out["DRR_1_sum"] = h1 / np.where(tail2_sum > 1e-15, tail2_sum, np.nan)
        out["DRR_1_mean"] = h1 / np.where(tail2_mean > 1e-15, tail2_mean, np.nan)
    if K > 3:
        lead2 = np.sqrt(h1 ** 2 + h[..., 2] ** 2)
        tail3_sum = np.sum(h[..., 3:], axis=-1)
        tail3_mean = np.mean(h[..., 3:], axis=-1)
        out["DRR_2_sum"] = lead2 / np.where(tail3_sum > 1e-15, tail3_sum, np.nan)
        out["DRR_2_mean"] = lead2 / np.where(tail3_mean > 1e-15, tail3_mean, np.nan)
    if K > 4:
        lead3 = np.sqrt(h1 ** 2 + h[..., 2] ** 2 + h[..., 3] ** 2)
        tail4_sum = np.sum(h[..., 4:], axis=-1)
        tail4_mean = np.mean(h[..., 4:], axis=-1)
        out["DRR_3_sum"] = lead3 / np.where(tail4_sum > 1e-15, tail4_sum, np.nan)
        out["DRR_3_mean"] = lead3 / np.where(tail4_mean > 1e-15, tail4_mean, np.nan)

    # 3. Memo Formulation A2: ln V_adaptive = ln(V_3) + sum_{j>=4} ln(1 + h_j/h_1)
    # Note: V_3 in SpecComplexTorch is volumes[..., 3] = h_1 * h_2 * h_3
    if K > 3:
        v3 = np.where(v[..., 3] > 1e-30, v[..., 3], np.nan)
        out["lnV_adaptive"] = np.log(v3) + np.sum(np.log1p(h[..., 4:] / h1_safe[..., None]), axis=-1)
    else:
        out["lnV_adaptive"] = np.full(h.shape[:-1], np.nan)

    # 4. Memo Formulation B: Omega_chromatic = (prod_{j=2}^{k-1} h_j) / h_1
    # Test both k=4 (3D lateral area / h1, dimensionless only for k=4 -> prod(h2,h3)/h1 has units rho^1)
    # and full K-1 product, plus dimensionally consistent geometric mean / h1
    if K > 3:
        out["Omega_k4"] = (h[..., 2] * h[..., 3]) / h1_safe
        out["Omega_geom_full"] = np.power(
            np.prod(np.maximum(lat_full, 0.0), axis=-1), 1.0 / lat_full.shape[-1]
        ) / h1_safe
    else:
        out["Omega_k4"] = np.full(h.shape[:-1], np.nan)
        out["Omega_geom_full"] = np.full(h.shape[:-1], np.nan)

    if noise_tau is not None and noise_tau > 0:
        out["SCR_reg"] = np.sum(lat_full, axis=-1) / np.sqrt(h1 ** 2 + float(noise_tau) ** 2)

    # 5. Shape / Dimensionality metrics from prior conversation
    energy = np.square(all_nz)
    total_energy = np.sum(energy, axis=-1, keepdims=True)
    total_energy_safe = np.where(total_energy > 1e-30, total_energy, np.nan)
    p = energy / total_energy_safe
    # 0 * log(0) = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p > 1e-30, np.log(p), 0.0)
    out["Orth_Entropy"] = np.where(
        np.isfinite(total_energy[..., 0]), -np.sum(p * log_p, axis=-1), np.nan
    )

    m_nz = all_nz.shape[-1]
    arith_mean = np.mean(all_nz, axis=-1)
    arith_safe = np.where(arith_mean > 1e-15, arith_mean, np.nan)
    geom_mean = np.power(np.prod(np.maximum(all_nz, 0.0), axis=-1), 1.0 / m_nz)
    out["Sphericity_Psi"] = geom_mean / arith_safe

    # 6. Rigorous Alternatives: Brightness-Normalized MaxD (ELMM / Tasseled Cap analog)
    out["BN_Total_L2"] = np.sqrt(np.sum(energy, axis=-1)) / mu_safe
    out["BN_Lat_L1"] = np.sum(lat_full, axis=-1) / mu_safe
    if K > 3:
        out["BN_V3_cbrt"] = np.power(np.maximum(v[..., 3], 0.0), 1.0 / 3.0) / mu_safe
    out["BN_h1"] = h1 / mu_safe

    # 7. Rigorous Alternatives: Unit-Hypersphere / SAM Projective MaxD (VCA / conical analog)
    if sphere_heights is not None and sphere_volumes is not None:
        sh = np.asarray(sphere_heights, dtype=np.float64)
        sv = np.asarray(sphere_volumes, dtype=np.float64)
        out["Sphere_h1"] = sh[..., 1]
        out["Sphere_Total_L2"] = np.sqrt(np.sum(np.square(sh[..., 1:]), axis=-1))
        out["Sphere_maxVol"] = (
            np.max(sv[..., 2:], axis=-1) if K > 2 else np.full(sh.shape[:-1], np.nan)
        )
        out["Sphere_V3_cbrt"] = (
            np.power(np.maximum(sv[..., 3], 0.0), 1.0 / 3.0)
            if K > 3
            else np.full(sh.shape[:-1], np.nan)
        )

    return out
