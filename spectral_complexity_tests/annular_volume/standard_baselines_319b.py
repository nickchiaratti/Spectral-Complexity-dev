"""
Publication-Standard Textbook Hyperspectral Baselines (319-Band HySpex)
========================================================================
Single-source-of-truth baseline module producing frozen, library-verified
full-strip (7706 x 665, EVAL_STRIDE = 1) baseline maps on the verified
319-band clean HySpex cube (`hyspex_band_mask.py`, dynamic 1/sqrt(319)
scaling, zero -1.0 fill interpolation):

  1. `LRX_std`      : Standard Unregularized Local RX (Reed & Yu, 1990 /
                      `spectral.rx` equivalent) using unbiased sample
                      covariance Sigma_bg = cov(Omega, rowvar=False, ddof=1)
                      (M = 456 > B = 319, full-rank) solved via Cholesky
                      (`scipy.linalg.solve(..., assume_a='pos')` parity;
                      minimal 1e-10 * tr(Sigma_bg)/B * I jitter ONLY if
                      Cholesky fails on a numerically constant window).
  2. `LRX_lw`       : Optional Ledoit-Wolf shrinkage Local RX
                      (`sklearn.covariance.LedoitWolf` exact parity, zero
                      hand-tuned regularization parameter).
  3. `PCA_res_std`  : Standard Unnormalized Local PCA Reconstruction
                      Residual (Stein et al., 2002; Matteoli et al., 2010)
                      using K = 4 principal components (`sklearn.decomposition.PCA`
                      exact parity): r_perp = ||(I - U_K U_K^T) d||_2
                      (plus `PCA_res_std_sq = r_perp**2`).

Fixed Dual-Window Baseline Geometry:
  W_in = 3x3, W_guard = 25x25, W_out = 49x49, RING_STRIDE = 2
  -> M = 456 background samples > B = 319 spectral bands, K = 4 PCs.

Output Companion HDF5 (never overwrites existing `*_319b.h5` outputs):
  spectral_complexity_tests/annular_volume/archB1_3em_outputs_319b/standard_baselines_319b.h5

Usage:
  python standard_baselines_319b.py --verify-only   # 10-window scipy/sklearn parity test
  python standard_baselines_319b.py                 # verify + full-strip compute
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Prevent OpenMP duplicate-library abort and BLAS thread oversubscription on Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import h5py
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hyspex_band_mask import (
    BAND_MASK_TAG,
    EXPECTED_CLEAN_BANDS,
    get_hyspex_clean_band_mask,
    write_band_mask_attrs,
)


# =============================================================================
# TOP-OF-FILE CONFIGURATION & FIXED TEXTBOOK BASELINE GEOMETRY
# =============================================================================
H5_PATH: Path = Path(
    r"C:\satelliteImagery\hyspex\20250910_GE18\dual\10092025_ge18_1cm_3_01_Mjolnir_float32_geo_VS620.h5"
)
OUT_DIR: Path = SCRIPT_DIR / "archB1_3em_outputs_319b"
DEFAULT_OUT_H5: Path = OUT_DIR / "standard_baselines_319b.h5"

# Fixed dual-window geometry shared across Architectures B, B1, and C
W_IN: int = 3
W_GUARD: int = 25
W_OUT: int = 49
RING_STRIDE: int = 2
EXPECTED_M: int = 456           # 25^2 - 13^2 = 625 - 169 = 456 > B = 319
K_PCA: int = 4                  # Top 4 principal components

# Strict valid-pixel thresholds (zero fill interpolation)
MIN_VALID_FRAC_IN: float = 0.90     # >= 9/9 valid pixels in 3x3 core
MIN_VALID_FRAC_OMEGA: float = 0.85  # >= 388/456 valid pixels in Omega (> 319 full-rank)
JITTER_SCALE: float = 1e-10         # Applied ONLY if Cholesky fails on constant window

# Optional secondary reference: exact Ledoit-Wolf shrinkage Local RX
INCLUDE_LEDOIT_WOLF: bool = True

# Memory-safe row chunking for full-strip evaluation
CHUNK_EVAL_ROWS: int = 800
GPU_BATCH_SZ: int = 256
PARITY_REL_TOL: float = 1e-6

# 10 representative verification windows spanning Central Dirt, Sunlit Brush, Shaded Brush
VERIFY_SAMPLE_COORDS: tuple[tuple[str, int, int], ...] = (
    ("Central_Dirt_1", 2200, 300),
    ("Central_Dirt_2", 2260, 420),
    ("Central_Dirt_3", 2380, 280),
    ("Central_Dirt_4", 2520, 360),
    ("Sunlit_Brush_1", 3580, 260),
    ("Sunlit_Brush_2", 3640, 380),
    ("Sunlit_Brush_3", 3700, 310),
    ("Shaded_Brush_1", 680, 260),
    ("Shaded_Brush_2", 740, 360),
    ("Shaded_Brush_3", 800, 310),
)


# =============================================================================
# 1. SHARED LOADER FOR ARCHITECTURE B, B1, AND C SCRIPTS
# =============================================================================
def load_standard_baselines(
    h5_path: Path | str = DEFAULT_OUT_H5,
    roi_slice: tuple[int, int, int, int] | None = None,
    include_lw: bool = True,
) -> dict[str, Any]:
    """
    Load frozen textbook baseline maps (`LRX_std`, `PCA_res_std`, `PCA_res_std_sq`,
    and optionally `LRX_lw`) from `standard_baselines_319b.h5`.

    Fails fast if the companion HDF5 file or required datasets are missing.
    Never silently falls back to legacy `R_LRX_lit` / `PCA_res_lit` layers.

    Parameters
    ----------
    h5_path : Path | str
        Path to `standard_baselines_319b.h5`.
    roi_slice : tuple[int, int, int, int] | None
        Optional `(r0, r1, c0, c1)` slice to load only an ROI subset.
    include_lw : bool
        If True and `maps/LRX_lw` is present in the file, include it in output.

    Returns
    -------
    dict[str, Any]
        Dictionary containing float32 arrays (`LRX_std`, `PCA_res_std`,
        `PCA_res_std_sq`, optional `LRX_lw`) and `attrs` provenance dict.
    """
    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Standard baselines HDF5 not found: {path}. "
            f"Run `python {Path(__file__).name}` first to generate frozen 319-band baselines."
        )

    with h5py.File(path, "r") as hf:
        n_bands = int(hf.attrs.get("n_bands", -1))
        if n_bands != EXPECTED_CLEAN_BANDS:
            raise ValueError(
                f"Expected n_bands={EXPECTED_CLEAN_BANDS} in {path}, got {n_bands}."
            )

        required = ("maps/LRX_std", "maps/PCA_res_std", "maps/PCA_res_std_sq")
        for key in required:
            if key not in hf:
                raise KeyError(f"Missing required dataset '{key}' in {path}.")

        if roi_slice is not None:
            r0, r1, c0, c1 = roi_slice
            full_h, full_w = hf["maps/LRX_std"].shape
            if not (0 <= r0 < r1 <= full_h and 0 <= c0 < c1 <= full_w):
                raise ValueError(
                    f"roi_slice={roi_slice} out of bounds for shape {(full_h, full_w)}."
                )
            sl = (slice(r0, r1), slice(c0, c1))
        else:
            sl = (slice(None), slice(None))

        out: dict[str, Any] = {
            "LRX_std": np.asarray(hf["maps/LRX_std"][sl], dtype=np.float32),
            "PCA_res_std": np.asarray(hf["maps/PCA_res_std"][sl], dtype=np.float32),
            "PCA_res_std_sq": np.asarray(hf["maps/PCA_res_std_sq"][sl], dtype=np.float32),
            "attrs": {k: hf.attrs[k] for k in hf.attrs.keys()},
        }
        if include_lw and "maps/LRX_lw" in hf:
            out["LRX_lw"] = np.asarray(hf["maps/LRX_lw"][sl], dtype=np.float32)

    return out


# =============================================================================
# 2. STENCIL GEOMETRY & 319-BAND HYSPEX DATA LOADER
# =============================================================================
def build_dense_square_stencil(w_in: int = W_IN) -> tuple[np.ndarray, np.ndarray]:
    """Dense W_in x W_in inner test core stencil."""
    if w_in % 2 != 1 or w_in < 3:
        raise ValueError(f"W_in must be an odd integer >= 3, got {w_in}")
    hw = w_in // 2
    gy, gx = np.meshgrid(np.arange(-hw, hw + 1), np.arange(-hw, hw + 1), indexing="ij")
    return gy.ravel().astype(np.int64), gx.ravel().astype(np.int64)


def build_square_ring_stencil(
    w_out: int = W_OUT,
    w_guard: int = W_GUARD,
    ring_stride: int = RING_STRIDE,
) -> tuple[np.ndarray, np.ndarray]:
    """Square annulus stencil W_out \\ W_guard at fixed stride (M = 456)."""
    if w_out % 2 != 1 or w_guard % 2 != 1 or not (w_guard < w_out):
        raise ValueError(f"Invalid ring geometry: W_guard={w_guard}, W_out={w_out}")
    ho, hg = w_out // 2, w_guard // 2
    drs, dcs = [], []
    for dr in range(-ho, ho + 1, ring_stride):
        for dc in range(-ho, ho + 1, ring_stride):
            if abs(dr) <= hg and abs(dc) <= hg:
                continue
            drs.append(dr)
            dcs.append(dc)
    dr_arr = np.asarray(drs, dtype=np.int64)
    dc_arr = np.asarray(dcs, dtype=np.int64)
    if (w_out, w_guard, ring_stride) == (W_OUT, W_GUARD, RING_STRIDE) and dr_arr.size != EXPECTED_M:
        raise AssertionError(f"Expected M={EXPECTED_M} ring samples, got {dr_arr.size}.")
    return dr_arr, dc_arr


def inspect_h5_metadata(h5_path: Path = H5_PATH) -> dict[str, Any]:
    """Load wavelengths, GeoTransform, CRS, and verified 319-band clean mask."""
    if not h5_path.exists():
        raise FileNotFoundError(f"HySpex HDF5 dataset not found: {h5_path}")
    with h5py.File(h5_path, "r") as f:
        sr = f["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        if sr.ndim != 4:
            raise ValueError(f"Expected 4D [T,B,H,W] reflectance cube, got {sr.shape}")
        _, n_wl, full_h, full_w = sr.shape
        wl_all = np.asarray(sr.attrs["wavelengths"], dtype=np.float32)
        fillvalue = float(sr.fillvalue)
        geotransform = np.asarray(sr.attrs["GeoTransform"]) if "GeoTransform" in sr.attrs else None
        spatial_ref = sr.attrs["spatial_ref"] if "spatial_ref" in sr.attrs else None
        probe = sr[0, :, 2400:2450, 250:350]

    probe_flat = probe.reshape(n_wl, -1)
    probe_invalid = ~(
        np.all(np.isfinite(probe_flat) & (probe_flat != fillvalue) & (probe_flat >= 0.0), axis=1)
        & (np.std(probe_flat, axis=1) > 1e-6)
    )
    keep_band = get_hyspex_clean_band_mask(
        wl_all, raw_fill_invalid_mask=probe_invalid, expected_count=EXPECTED_CLEAN_BANDS
    )
    n_bands = int(keep_band.sum())

    return {
        "n_wl_raw": int(n_wl),
        "n_bands": n_bands,
        "full_h": int(full_h),
        "full_w": int(full_w),
        "fillvalue": fillvalue,
        "wl_all": wl_all,
        "wl_kept": wl_all[keep_band].copy(),
        "keep_band": keep_band,
        "raw_fill_invalid_mask": probe_invalid,
        "band_mask_name": BAND_MASK_TAG,
        "geotransform": geotransform,
        "spatial_ref": spatial_ref,
    }


def load_rows_scaled_hwc(
    h5_path: Path,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    meta: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load [r0:r1, c0:c1] from HDF5, prune to clean 319 bands, apply dynamic
    1/sqrt(319) scaling without interpolating -1.0 fill values, and return:
      - cube_hwc : (H, W, 319) float32 BIP array (0.0 on invalid pixels)
      - valid_px : (H, W) bool mask
    """
    with h5py.File(h5_path, "r") as f:
        sr = f["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        raw = sr[0, :, r0:r1, c0:c1]
    cube_u = np.ascontiguousarray(raw[meta["keep_band"]], dtype=np.float32)  # (B, H, W)
    del raw
    fv = float(meta["fillvalue"])
    valid_px = np.all(np.isfinite(cube_u) & (cube_u != fv) & (cube_u >= 0.0), axis=0)
    inv_sqrt_b = np.float32(1.0 / math.sqrt(float(meta["n_bands"])))
    cube_s = np.where(valid_px[None, :, :], cube_u * inv_sqrt_b, np.float32(0.0))
    cube_hwc = np.ascontiguousarray(np.transpose(cube_s, (1, 2, 0)), dtype=np.float32)
    return cube_hwc, valid_px


# =============================================================================
# 3. EXACT SCIPY / SKLEARN REFERENCE IMPLEMENTATIONS (PER-WINDOW)
# =============================================================================
def compute_window_baselines_scipy_sklearn(
    x_in_samples: np.ndarray,
    omega_samples: np.ndarray,
    k_pca: int = K_PCA,
    include_lw: bool = INCLUDE_LEDOIT_WOLF,
) -> dict[str, Any]:
    """
    Exact single-window textbook reference using `scipy.linalg` and `sklearn`:
      - LRX_std     : `scipy.linalg.solve(Sigma_bg, d, assume_a='pos')`
      - LRX_lw      : `sklearn.covariance.LedoitWolf().fit(Omega)`
      - PCA_res_std : `sklearn.decomposition.PCA(n_components=k_pca).fit(Omega)`
    """
    from scipy import linalg as sp_linalg
    from sklearn.covariance import LedoitWolf
    from sklearn.decomposition import PCA

    X_in = np.asarray(x_in_samples, dtype=np.float64)
    Omega = np.asarray(omega_samples, dtype=np.float64)
    M, B = Omega.shape
    if M <= B:
        raise ValueError(f"Underdetermined window: M={M} <= B={B}.")

    x_in = X_in.mean(axis=0)
    mu_bg = Omega.mean(axis=0)
    d = x_in - mu_bg
    Sigma_bg = np.cov(Omega, rowvar=False, ddof=1)

    # 1) Standard Unregularized Local RX (Reed & Yu, 1990)
    jitter_used = False
    try:
        w_rx = sp_linalg.solve(Sigma_bg, d, assume_a="pos")
    except sp_linalg.LinAlgError:
        jitter_used = True
        jitter = JITTER_SCALE * (float(np.trace(Sigma_bg)) / float(B))
        if jitter <= 0.0:
            jitter = JITTER_SCALE
        w_rx = sp_linalg.solve(Sigma_bg + jitter * np.eye(B, dtype=np.float64), d, assume_a="pos")
    lrx_std = float(d @ w_rx)

    # 2) Optional Ledoit-Wolf Shrinkage Local RX
    lrx_lw = float("nan")
    jitter_lw_used = False
    if include_lw:
        lw = LedoitWolf(store_precision=False, assume_centered=False).fit(Omega)
        Sigma_lw = lw.covariance_
        try:
            w_lw = sp_linalg.solve(Sigma_lw, d, assume_a="pos")
        except sp_linalg.LinAlgError:
            jitter_lw_used = True
            jitter = JITTER_SCALE * (float(np.trace(Sigma_lw)) / float(B))
            if jitter <= 0.0:
                jitter = JITTER_SCALE
            w_lw = sp_linalg.solve(Sigma_lw + jitter * np.eye(B, dtype=np.float64), d, assume_a="pos")
        lrx_lw = float(d @ w_lw)

    # 3) Standard Unnormalized Local PCA Reconstruction Residual (K = 4)
    pca = PCA(n_components=k_pca, svd_solver="full")
    pca.fit(Omega)
    x_in_2d = x_in.reshape(1, -1)
    recon = pca.inverse_transform(pca.transform(x_in_2d))[0]
    r_perp = float(np.linalg.norm(x_in - recon))

    return {
        "LRX_std": lrx_std,
        "LRX_lw": lrx_lw,
        "PCA_res_std": r_perp,
        "PCA_res_std_sq": r_perp * r_perp,
        "jitter_used": jitter_used,
        "jitter_lw_used": jitter_lw_used,
    }


# =============================================================================
# 4. VECTORIZED FLOAT64 GPU / CPU RUNNER (EXACT PARITY WITH SCIPY / SKLEARN)
# =============================================================================
def run_batch_baselines_torch(
    cube_hwc_t,
    valid_t,
    r_idx,
    c_idx,
    dr_in_t,
    dc_in_t,
    dr_ring_t,
    dc_ring_t,
    k_pca: int = K_PCA,
    include_lw: bool = INCLUDE_LEDOIT_WOLF,
    batch_sz: int = GPU_BATCH_SZ,
) -> dict[str, Any]:
    """
    Batched float64 PyTorch (CUDA or CPU) implementation of `LRX_std`, `LRX_lw`,
    and `PCA_res_std` with exact algebraic parity to `scipy.linalg` and `sklearn`.

    All covariance formation, Cholesky solves, Ledoit-Wolf shrinkage, and
    eigendecompositions execute in float64 to guarantee < 1e-6 relative error
    even under high hyperspectral covariance condition numbers (kappa ~ 1e6-1e9).
    """
    import torch

    device = cube_hwc_t.device
    B = int(cube_hwc_t.shape[2])
    M = int(dr_ring_t.shape[0])
    n_pts = int(r_idx.shape[0])

    min_in = int(math.ceil(MIN_VALID_FRAC_IN * int(dr_in_t.shape[0]) - 1e-9))
    min_M = max(B + 1, int(math.ceil(MIN_VALID_FRAC_OMEGA * M - 1e-9)))

    lrx_std_out = torch.full((n_pts,), float("nan"), dtype=torch.float32, device=device)
    lrx_lw_out = torch.full((n_pts,), float("nan"), dtype=torch.float32, device=device) if include_lw else None
    pca_res_out = torch.full((n_pts,), float("nan"), dtype=torch.float32, device=device)
    pca_sq_out = torch.full((n_pts,), float("nan"), dtype=torch.float32, device=device)

    eye_B = torch.eye(B, dtype=torch.float64, device=device).unsqueeze(0)
    jitter_count = 0
    jitter_count_lw = 0

    t_lrx_std = 0.0
    t_lrx_lw = 0.0
    t_pca = 0.0
    is_cuda = device.type == "cuda"

    with torch.no_grad():
        for s in range(0, n_pts, batch_sz):
            e = min(s + batch_sz, n_pts)
            rb_in = r_idx[s:e, None] + dr_in_t[None, :]
            cb_in = c_idx[s:e, None] + dc_in_t[None, :]
            vm_in = valid_t[rb_in, cb_in]
            cnt_in = vm_in.sum(dim=1)

            rb = r_idx[s:e, None] + dr_ring_t[None, :]
            cb = c_idx[s:e, None] + dc_ring_t[None, :]
            vm = valid_t[rb, cb]
            cnt_m = vm.sum(dim=1)

            ok = (cnt_in >= min_in) & (cnt_m >= min_M)
            if not ok.any():
                continue

            vm_in_f = vm_in[ok].to(torch.float64)
            cnt_in_f = cnt_in[ok].to(torch.float64)
            vm_f = vm[ok].to(torch.float64)
            cnt_f = cnt_m[ok].to(torch.float64)

            # Inner core mean x_in (Mb, B) in float64
            Xin_raw = cube_hwc_t[rb_in[ok], cb_in[ok], :].to(torch.float64)
            Xin_raw.mul_(vm_in_f.unsqueeze(2))
            x_in = Xin_raw.sum(dim=1) / cnt_in_f.unsqueeze(1)
            del Xin_raw

            # Background annulus Omega (Mb, M, B) in float64
            Xbg = cube_hwc_t[rb[ok], cb[ok], :].to(torch.float64)
            Xbg.mul_(vm_f.unsqueeze(2))
            mu_bg = Xbg.sum(dim=1) / cnt_f.unsqueeze(1)
            Xbg.sub_(mu_bg.unsqueeze(1))
            Xbg.mul_(vm_f.unsqueeze(2))

            # Centered scatter matrix S_scat = X_c^T X_c (Mb, B, B)
            S_scat = torch.bmm(Xbg.transpose(1, 2), Xbg)
            d = x_in - mu_bg                                            # (Mb, B)
            d_col = d.unsqueeze(2)                                      # (Mb, B, 1)

            # Unbiased sample covariance Sigma_bg = S_scat / (cnt - 1)
            Sigma_bg = S_scat / (cnt_f - 1.0).view(-1, 1, 1)

            # -----------------------------------------------------------------
            # 1) LRX_std: Unregularized Cholesky solve (jitter ONLY on failure)
            # -----------------------------------------------------------------
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            L_c, info = torch.linalg.cholesky_ex(Sigma_bg)
            bad = info != 0
            if bad.any():
                n_bad = int(bad.sum().item())
                jitter_count += n_bad
                Sigma_bad = Sigma_bg[bad]
                tr_bad = torch.diagonal(Sigma_bad, dim1=1, dim2=2).sum(dim=1)
                jit = torch.clamp(JITTER_SCALE * (tr_bad / float(B)), min=JITTER_SCALE)
                Sigma_bad = Sigma_bad + jit.view(-1, 1, 1) * eye_B
                L_bad, _ = torch.linalg.cholesky_ex(Sigma_bad)
                L_c[bad] = L_bad

            w_rx = torch.cholesky_solve(d_col, L_c).squeeze(2)
            rx_vals = torch.sum(d * w_rx, dim=1)
            if is_cuda:
                torch.cuda.synchronize()
            t_lrx_std += time.perf_counter() - t0

            rx_sub = lrx_std_out[s:e]
            rx_sub[ok] = rx_vals.to(torch.float32)
            lrx_std_out[s:e] = rx_sub

            # -----------------------------------------------------------------
            # 2) LRX_lw: Exact Ledoit-Wolf shrinkage (sklearn.covariance parity)
            # -----------------------------------------------------------------
            if include_lw and lrx_lw_out is not None:
                if is_cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                emp_cov = S_scat / cnt_f.view(-1, 1, 1)
                mu_lw = torch.diagonal(emp_cov, dim1=1, dim2=2).sum(dim=1) / float(B)
                emp_frob_sq = torch.sum(emp_cov * emp_cov, dim=(1, 2))
                delta_ = (emp_frob_sq / float(B)) - (mu_lw * mu_lw)

                # sum_i (||x_i||_2^2)^2 over valid pixels (invalid rows are already 0)
                row_norm_sq = torch.sum(Xbg * Xbg, dim=2)               # (Mb, M)
                sum_norm4 = torch.sum(row_norm_sq * row_norm_sq, dim=1) # (Mb,)
                beta_ = (sum_norm4 / cnt_f - emp_frob_sq) / (float(B) * cnt_f)
                beta_ = torch.clamp(beta_, min=0.0)
                shrink = torch.where(
                    delta_ > 0.0,
                    torch.clamp(beta_ / torch.clamp(delta_, min=1e-30), min=0.0, max=1.0),
                    torch.zeros_like(delta_),
                )
                Sigma_lw = (
                    (1.0 - shrink).view(-1, 1, 1) * emp_cov
                    + (shrink * mu_lw).view(-1, 1, 1) * eye_B
                )
                L_lw, info_lw = torch.linalg.cholesky_ex(Sigma_lw)
                bad_lw = info_lw != 0
                if bad_lw.any():
                    jitter_count_lw += int(bad_lw.sum().item())
                    S_lw_bad = Sigma_lw[bad_lw]
                    tr_lw_bad = torch.diagonal(S_lw_bad, dim1=1, dim2=2).sum(dim=1)
                    jit_lw = torch.clamp(JITTER_SCALE * (tr_lw_bad / float(B)), min=JITTER_SCALE)
                    L_lw_bad, _ = torch.linalg.cholesky_ex(S_lw_bad + jit_lw.view(-1, 1, 1) * eye_B)
                    L_lw[bad_lw] = L_lw_bad

                w_lw = torch.cholesky_solve(d_col, L_lw).squeeze(2)
                lw_vals = torch.sum(d * w_lw, dim=1)
                if is_cuda:
                    torch.cuda.synchronize()
                t_lrx_lw += time.perf_counter() - t0

                lw_sub = lrx_lw_out[s:e]
                lw_sub[ok] = lw_vals.to(torch.float32)
                lrx_lw_out[s:e] = lw_sub

            del Xbg, S_scat

            # -----------------------------------------------------------------
            # 3) PCA_res_std: Exact unnormalized orthogonal residual (K = 4)
            # -----------------------------------------------------------------
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _, evecs = torch.linalg.eigh(Sigma_bg)                      # ascending eigenvalues
            U_top = evecs[:, :, -k_pca:]                                # (Mb, B, K)
            coeffs = torch.bmm(U_top.transpose(1, 2), d_col)            # (Mb, K, 1)
            proj = torch.bmm(U_top, coeffs).squeeze(2)                  # (Mb, B)
            res_vec = d - proj
            r_perp_sq = torch.sum(res_vec * res_vec, dim=1)
            r_perp = torch.sqrt(torch.clamp(r_perp_sq, min=0.0))
            if is_cuda:
                torch.cuda.synchronize()
            t_pca += time.perf_counter() - t0

            pca_sub = pca_res_out[s:e]
            pca_sub[ok] = r_perp.to(torch.float32)
            pca_res_out[s:e] = pca_sub

            pca_sq_sub = pca_sq_out[s:e]
            pca_sq_sub[ok] = r_perp_sq.to(torch.float32)
            pca_sq_out[s:e] = pca_sq_sub

    return {
        "LRX_std": lrx_std_out.cpu().numpy(),
        "LRX_lw": lrx_lw_out.cpu().numpy() if lrx_lw_out is not None else None,
        "PCA_res_std": pca_res_out.cpu().numpy(),
        "PCA_res_std_sq": pca_sq_out.cpu().numpy(),
        "jitter_count": jitter_count,
        "jitter_count_lw": jitter_count_lw,
        "runtime_LRX_std_sec": t_lrx_std,
        "runtime_LRX_lw_sec": t_lrx_lw,
        "runtime_PCA_res_std_sec": t_pca,
    }


# =============================================================================
# 5. MANDATORY 10-WINDOW SCIPY / SKLEARN PARITY UNIT TEST
# =============================================================================
def run_library_parity_verification(
    h5_path: Path = H5_PATH,
    meta: dict[str, Any] | None = None,
    include_lw: bool = INCLUDE_LEDOIT_WOLF,
    rel_tol: float = PARITY_REL_TOL,
) -> dict[str, float]:
    """
    Verify < 1e-6 max relative error between the vectorized runner and direct
    calls to `scipy.linalg.solve(..., assume_a='pos')`, `sklearn.covariance.LedoitWolf`,
    and `sklearn.decomposition.PCA(n_components=4)` across 10 valid windows
    spanning Central Dirt, Sunlit Brush, and Shaded Brush.
    """
    import torch

    if meta is None:
        meta = inspect_h5_metadata(h5_path)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dr_in, dc_in = build_dense_square_stencil(W_IN)
    dr_ring, dc_ring = build_square_ring_stencil(W_OUT, W_GUARD, RING_STRIDE)
    dr_in_t = torch.from_numpy(dr_in).to(device=device, dtype=torch.long)
    dc_in_t = torch.from_numpy(dc_in).to(device=device, dtype=torch.long)
    dr_ring_t = torch.from_numpy(dr_ring).to(device=device, dtype=torch.long)
    dc_ring_t = torch.from_numpy(dc_ring).to(device=device, dtype=torch.long)

    halo = (W_OUT // 2) + 2
    max_err_rx = 0.0
    max_err_lw = 0.0
    max_err_pca = 0.0
    max_err_pca_sq = 0.0

    print("\n--- Library-Parity Unit Test (10 Windows: Central Dirt, Sunlit Brush, Shaded Brush) ---")
    print(f"Device : {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}")
    print(f"Geom   : W_in={W_IN}x{W_IN}, W_guard={W_GUARD}x{W_GUARD}, W_out={W_OUT}x{W_OUT}, stride={RING_STRIDE}, M={dr_ring.size}, B={meta['n_bands']}, K={K_PCA}")
    print(f"{'Window':16s} | {'(r,c)':12s} | {'M_val':>5s} | {'err_LRX_std':>11s} | {'err_LRX_lw':>11s} | {'err_PCA_std':>11s}")
    print("-" * 82)

    for label, r_glob, c_glob in VERIFY_SAMPLE_COORDS:
        r0, r1 = r_glob - halo, r_glob + halo + 1
        c0, c1 = c_glob - halo, c_glob + halo + 1
        cube_hwc, valid_px = load_rows_scaled_hwc(h5_path, r0, r1, c0, c1, meta)
        rl, cl = halo, halo

        in_ok = valid_px[rl + dr_in, cl + dc_in]
        om_ok = valid_px[rl + dr_ring, cl + dc_ring]
        if not np.all(in_ok) or int(om_ok.sum()) < int(math.ceil(MIN_VALID_FRAC_OMEGA * dr_ring.size - 1e-9)):
            raise RuntimeError(
                f"Verification window '{label}' at ({r_glob},{c_glob}) failed validity threshold "
                f"(in={int(in_ok.sum())}/{dr_in.size}, omega={int(om_ok.sum())}/{dr_ring.size})."
            )

        X_in_ref = cube_hwc[rl + dr_in[in_ok], cl + dc_in[in_ok], :]
        Omega_ref = cube_hwc[rl + dr_ring[om_ok], cl + dc_ring[om_ok], :]
        ref = compute_window_baselines_scipy_sklearn(X_in_ref, Omega_ref, k_pca=K_PCA, include_lw=include_lw)

        cube_t = torch.from_numpy(cube_hwc).to(device)
        valid_t = torch.from_numpy(valid_px).to(device)
        r_t = torch.tensor([rl], dtype=torch.long, device=device)
        c_t = torch.tensor([cl], dtype=torch.long, device=device)
        vec = run_batch_baselines_torch(
            cube_t, valid_t, r_t, c_t, dr_in_t, dc_in_t, dr_ring_t, dc_ring_t,
            k_pca=K_PCA, include_lw=include_lw, batch_sz=1,
        )

        err_rx = abs(float(vec["LRX_std"][0]) - ref["LRX_std"]) / max(abs(ref["LRX_std"]), 1e-30)
        err_pca = abs(float(vec["PCA_res_std"][0]) - ref["PCA_res_std"]) / max(abs(ref["PCA_res_std"]), 1e-30)
        err_pca_sq = abs(float(vec["PCA_res_std_sq"][0]) - ref["PCA_res_std_sq"]) / max(abs(ref["PCA_res_std_sq"]), 1e-30)
        err_lw = (
            abs(float(vec["LRX_lw"][0]) - ref["LRX_lw"]) / max(abs(ref["LRX_lw"]), 1e-30)
            if include_lw
            else 0.0
        )

        max_err_rx = max(max_err_rx, err_rx)
        max_err_lw = max(max_err_lw, err_lw)
        max_err_pca = max(max_err_pca, err_pca)
        max_err_pca_sq = max(max_err_pca_sq, err_pca_sq)

        lw_str = f"{err_lw:11.3e}" if include_lw else f"{'N/A':>11s}"
        print(f"{label:16s} | ({r_glob:4d},{c_glob:3d}) | {int(om_ok.sum()):5d} | {err_rx:11.3e} | {lw_str} | {err_pca:11.3e}")

    print("-" * 82)
    print(
        f"MAX RELATIVE ERROR | LRX_std={max_err_rx:.3e} | "
        f"LRX_lw={max_err_lw:.3e} | PCA_res_std={max_err_pca:.3e} | PCA_res_std_sq={max_err_pca_sq:.3e}"
    )

    worst = max(max_err_rx, max_err_lw, max_err_pca, max_err_pca_sq)
    if worst >= rel_tol:
        raise AssertionError(
            f"Library-parity verification FAILED (max rel_err={worst:.3e} >= tol={rel_tol:.1e})."
        )
    print(f"PASS: All 10 windows match scipy.linalg & sklearn within < {rel_tol:.1e} max relative error.")
    return {
        "max_err_LRX_std": max_err_rx,
        "max_err_LRX_lw": max_err_lw,
        "max_err_PCA_res_std": max_err_pca,
        "max_err_PCA_res_std_sq": max_err_pca_sq,
    }


# =============================================================================
# 6. FULL-STRIP EXECUTION & COMPANION HDF5 PERSISTENCE
# =============================================================================
def run_fullstrip_standard_baselines(
    h5_path: Path = H5_PATH,
    out_h5: Path = DEFAULT_OUT_H5,
    include_lw: bool = INCLUDE_LEDOIT_WOLF,
    batch_sz: int = GPU_BATCH_SZ,
) -> Path:
    """
    Execute library-verified standard baselines (`LRX_std`, optional `LRX_lw`,
    `PCA_res_std`, `PCA_res_std_sq`) across the full 7706 x 665 strip at
    EVAL_STRIDE = 1 and save to dedicated companion HDF5 `out_h5`.
    """
    import torch

    t_all = time.perf_counter()
    meta = inspect_h5_metadata(h5_path)
    full_h, full_w, n_bands = meta["full_h"], meta["full_w"], meta["n_bands"]

    # Mandatory fail-fast library parity check before full-strip compute
    parity = run_library_parity_verification(h5_path=h5_path, meta=meta, include_lw=include_lw)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dr_in, dc_in = build_dense_square_stencil(W_IN)
    dr_ring, dc_ring = build_square_ring_stencil(W_OUT, W_GUARD, RING_STRIDE)
    dr_in_t = torch.from_numpy(dr_in).to(device=device, dtype=torch.long)
    dc_in_t = torch.from_numpy(dc_in).to(device=device, dtype=torch.long)
    dr_ring_t = torch.from_numpy(dr_ring).to(device=device, dtype=torch.long)
    dc_ring_t = torch.from_numpy(dc_ring).to(device=device, dtype=torch.long)

    max_halo = (W_OUT // 2) + 2
    map_lrx_std = np.full((full_h, full_w), np.nan, dtype=np.float32)
    map_lrx_lw = np.full((full_h, full_w), np.nan, dtype=np.float32) if include_lw else None
    map_pca_std = np.full((full_h, full_w), np.nan, dtype=np.float32)
    map_pca_sq = np.full((full_h, full_w), np.nan, dtype=np.float32)

    chunks: list[tuple[int, int, int, int]] = []
    for ev_r0 in range(0, full_h, CHUNK_EVAL_ROWS):
        ev_r1 = min(full_h, ev_r0 + CHUNK_EVAL_ROWS)
        chunks.append((max(0, ev_r0 - max_halo), min(full_h, ev_r1 + max_halo), ev_r0, ev_r1))

    total_jitter = 0
    total_jitter_lw = 0
    rt_lrx_std = 0.0
    rt_lrx_lw = 0.0
    rt_pca = 0.0

    print(
        f"\n--- Full-Strip Standard Baselines ({full_h} x {full_w}, B={n_bands}, "
        f"M={dr_ring.size}, K={K_PCA}, {len(chunks)} chunks, batch={batch_sz}) ---"
    )
    t_sweep = time.perf_counter()
    for ci, (ld_r0, ld_r1, ev_r0, ev_r1) in enumerate(chunks, start=1):
        cube_hwc, v_px = load_rows_scaled_hwc(h5_path, ld_r0, ld_r1, 0, full_w, meta)
        sl_l0, sl_l1 = ev_r0 - ld_r0, ev_r1 - ld_r0
        v_ev = v_px[sl_l0:sl_l1]

        cube_pad = np.pad(
            cube_hwc,
            ((max_halo, max_halo), (max_halo, max_halo), (0, 0)),
            mode="constant",
            constant_values=0.0,
        )
        valid_pad = np.pad(
            v_px,
            ((max_halo, max_halo), (max_halo, max_halo)),
            mode="constant",
            constant_values=False,
        )
        del cube_hwc

        cube_t = torch.from_numpy(cube_pad).to(device)
        valid_t = torch.from_numpy(valid_pad).to(device)
        del cube_pad, valid_pad

        ev_rr, ev_cc = np.where(v_ev)
        r_pad_t = torch.from_numpy(ev_rr + sl_l0 + max_halo).to(device=device, dtype=torch.long)
        c_pad_t = torch.from_numpy(ev_cc + max_halo).to(device=device, dtype=torch.long)
        gr_idx = ev_rr + ev_r0
        gc_idx = ev_cc

        res = run_batch_baselines_torch(
            cube_t, valid_t, r_pad_t, c_pad_t, dr_in_t, dc_in_t, dr_ring_t, dc_ring_t,
            k_pca=K_PCA, include_lw=include_lw, batch_sz=batch_sz,
        )

        map_lrx_std[gr_idx, gc_idx] = res["LRX_std"]
        if include_lw and map_lrx_lw is not None:
            map_lrx_lw[gr_idx, gc_idx] = res["LRX_lw"]
        map_pca_std[gr_idx, gc_idx] = res["PCA_res_std"]
        map_pca_sq[gr_idx, gc_idx] = res["PCA_res_std_sq"]

        total_jitter += int(res["jitter_count"])
        total_jitter_lw += int(res["jitter_count_lw"])
        rt_lrx_std += float(res["runtime_LRX_std_sec"])
        rt_lrx_lw += float(res["runtime_LRX_lw_sec"])
        rt_pca += float(res["runtime_PCA_res_std_sec"])

        del cube_t, valid_t
        if device.type == "cuda":
            torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t_sweep
        frac = ev_r1 / float(full_h)
        eta = elapsed * (1.0 - frac) / max(frac, 1e-6)
        print(
            f"  [Chunk {ci:2d}/{len(chunks)}] rows {ev_r0:4d}:{ev_r1:4d} ({len(ev_rr):6d} valid px) | "
            f"jitter={total_jitter} | elapsed={elapsed:6.1f}s | ETA={eta:6.1f}s"
        )

    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as hf:
        hf.attrs["source_hdf5"] = str(h5_path)
        hf.attrs["n_bands"] = int(n_bands)
        hf.attrs["W_in"] = int(W_IN)
        hf.attrs["W_guard"] = int(W_GUARD)
        hf.attrs["W_out"] = int(W_OUT)
        hf.attrs["ring_stride"] = int(RING_STRIDE)
        hf.attrs["M"] = int(dr_ring.size)
        hf.attrs["K"] = int(K_PCA)
        hf.attrs["min_valid_frac_in"] = float(MIN_VALID_FRAC_IN)
        hf.attrs["min_valid_frac_omega"] = float(MIN_VALID_FRAC_OMEGA)
        hf.attrs["jitter_scale"] = float(JITTER_SCALE)
        hf.attrs["jitter_count"] = int(total_jitter)
        hf.attrs["jitter_count_lw"] = int(total_jitter_lw)
        hf.attrs["include_ledoit_wolf"] = bool(include_lw)
        hf.attrs["runtime_LRX_std_sec"] = float(rt_lrx_std)
        hf.attrs["runtime_LRX_lw_sec"] = float(rt_lrx_lw)
        hf.attrs["runtime_PCA_res_std_sec"] = float(rt_pca)
        hf.attrs["runtime_total_sec"] = float(time.perf_counter() - t_all)
        for pk, pv in parity.items():
            hf.attrs[f"parity_{pk}"] = float(pv)

        write_band_mask_attrs(
            hf, meta["wl_all"], raw_fill_invalid_mask=meta.get("raw_fill_invalid_mask")
        )
        if meta.get("geotransform") is not None:
            hf.attrs["GeoTransform"] = meta["geotransform"]
        if meta.get("spatial_ref") is not None:
            hf.attrs["spatial_ref"] = meta["spatial_ref"]

        mgrp = hf.create_group("maps")
        chk = (min(512, full_h), full_w)
        mgrp.create_dataset("LRX_std", data=map_lrx_std, dtype="float32", chunks=chk, compression="gzip", compression_opts=4)
        if include_lw and map_lrx_lw is not None:
            mgrp.create_dataset("LRX_lw", data=map_lrx_lw, dtype="float32", chunks=chk, compression="gzip", compression_opts=4)
        mgrp.create_dataset("PCA_res_std", data=map_pca_std, dtype="float32", chunks=chk, compression="gzip", compression_opts=4)
        mgrp.create_dataset("PCA_res_std_sq", data=map_pca_sq, dtype="float32", chunks=chk, compression="gzip", compression_opts=4)

    print(
        f"\nSaved Frozen Standard Baselines HDF5: {out_h5} ({out_h5.stat().st_size / (1024**2):.1f} MB)\n"
        f"  LRX_std runtime     : {rt_lrx_std:.1f}s (jitter_count={total_jitter})\n"
        f"  LRX_lw runtime      : {rt_lrx_lw:.1f}s (enabled={include_lw}, jitter_count_lw={total_jitter_lw})\n"
        f"  PCA_res_std runtime : {rt_pca:.1f}s\n"
        f"  Total wall time     : {time.perf_counter() - t_all:.1f}s"
    )
    return out_h5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute and verify publication-standard 319-band LRX and PCA baselines."
    )
    parser.add_argument("--h5", type=Path, default=H5_PATH, help="Raw 487-band HySpex HDF5 path.")
    parser.add_argument("--out-h5", type=Path, default=DEFAULT_OUT_H5, help="Output companion HDF5 path.")
    parser.add_argument("--verify-only", action="store_true", help="Run 10-window scipy/sklearn parity test only.")
    parser.add_argument("--no-ledoit-wolf", action="store_true", help="Disable optional LRX_lw computation.")
    parser.add_argument("--batch-size", type=int, default=GPU_BATCH_SZ, help="Batch size for GPU/CPU runner.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    include_lw = INCLUDE_LEDOIT_WOLF and (not args.no_ledoit_wolf)
    if args.verify_only:
        run_library_parity_verification(h5_path=args.h5, include_lw=include_lw)
    else:
        run_fullstrip_standard_baselines(
            h5_path=args.h5,
            out_h5=args.out_h5,
            include_lw=include_lw,
            batch_sz=args.batch_size,
        )


if __name__ == "__main__":
    main()
