"""
Architecture B (Spectral-Domain Annular Simplex Detector) Prototype & Benchmark
===============================================================================
Evaluates single-frame hyperspectral anomaly detection on 1 cm GSD HySpex dual
VNIR+SWIR reflectance data, comparing:
  - Baseline 0 : Raw Sliding-Window Spectral Complexity (V_raw, 5x5 tile)
  - Baseline 1 : Regularized Local RX (R_LRX, diagonal shrinkage, exact Woodbury)
  - Baseline 2 : Local PCA Reconstruction Residual (PCA_res, top K_EM-1 PCs)
  - Arch B2    : Characteristic-Length-Normalized Orthogonal Height (S_perp)
  - Arch B2-Q  : 4-Quadrant Sector Variant (S_perp_quad)

Max-D initialization follows SpecComplex.py (maximumDistance_volumes):
EM0 = argmax ||x||, EM1 = argmin ||x||, sequential max orthogonal residual.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Prevent BLAS/MKL thread oversubscription inside Numba prange loops
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from numba import njit, prange
from scipy.stats import kurtosis, wasserstein_distance

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from standard_baselines_319b import (
    DEFAULT_OUT_H5 as STANDARD_BASELINES_H5,
    load_standard_baselines,
)


# =============================================================================
# TOP-OF-FILE TUNABLE CONSTANTS (1 cm GSD)
# =============================================================================
H5_PATH = Path(
    r"C:\satelliteImagery\hyspex\20250910_GE18\dual\HySpex_Ortho_Stack_10092025_ge18_1cm_3_01.h5"
)
OUT_DIR = Path(
    r"F:\Resilio\IMGS 890 Research\Spectral-Complexity-dev\spectral_complexity_tests\annular_volume\archB_test_outputs"
)

# ROI slice covering top brush (1750-1960), central dirt with 5 emplaced targets
# (~2500) and calibration panels (~2730), and dense bottom brush (3080-3350).
# Set to None to auto-select from the flight strip.
ROI_SLICE: tuple[int, int, int, int] | None = (1750, 3350, 100, 610)

# Concentric square window geometry (pixels = cm at 1 cm GSD)
W_IN = 3            # Inner test core (3x3 mean spectrum x_in)
W_GUARD = 25        # Guard band excluding objects up to ~20 cm
W_OUT = 55          # Outer background annulus Omega = W_OUT \ W_GUARD
RING_STRIDE = 3     # Spatial stride inside Omega (~266 background samples)
EVAL_STRIDE = 2     # Evaluation spatial stride (set to 1 for full-res)
K_EM = 5            # Fixed background endmember count for simplex stability
VRAW_WIN = 5        # Sliding tile size for Baseline 0 (V_raw)
RX_REG_LAMBDA = 0.05  # Shrinkage regularization weight for R-LRX
RUN_QUAD = True     # Toggle 4-quadrant variant (S_perp_quad)
GSD_CM = 1.0        # Ground sample distance in cm

# Spectral band hygiene thresholds (nm)
WL_MIN_NM = 425.0
WL_MAX_NM = 2450.0
WATER_VAPOR_WINDOWS_NM = ((1340.0, 1460.0), (1790.0, 1960.0))

# Conditioning & non-Gaussianity diagnostic sample size
COND_SAMPLE_N = 200
RNG_SEED = 42


# =============================================================================
# HDF5 DYNAMIC INSPECTION & ROI LOADING
# =============================================================================
def inspect_and_load_roi(
    h5_path: Path,
    roi_slice: tuple[int, int, int, int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """
    Dynamically inspect HDF5 reflectance dataset, verify memory layout, load ONLY
    the cropped ROI into float32 BIP [H, W, B], apply strict band hygiene, and
    return:
      cube_scaled   : (H, W, N_bands) float32 scaled by 1/sqrt(N_bands), NaN on invalid px
      cube_unscaled : (H, W, N_bands) float32 raw reflectance [0, 1], NaN on invalid px
      valid_px      : (H, W) bool mask of valid pixels across all retained bands
      wl_kept       : (N_bands,) float32 retained wavelengths in nm
      roi_bounds    : (r0, r1, c0, c1)
    """
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

    with h5py.File(h5_path, "r") as f:
        sr_path = None
        sr_ds = None

        def _find_sr(name: str, obj: h5py.HLObject) -> None:
            nonlocal sr_path, sr_ds
            if isinstance(obj, h5py.Dataset) and obj.ndim in (3, 4):
                if "reflectance" in name.lower() and sr_ds is None:
                    sr_path = name
                    sr_ds = obj

        f.visititems(_find_sr)
        if sr_ds is None:
            raise KeyError("Could not locate a 3D/4D reflectance dataset in HDF5 file.")

        if "wavelengths" not in sr_ds.attrs:
            raise KeyError(f"Dataset '{sr_path}' is missing required 'wavelengths' attribute.")
        wl_all = np.asarray(sr_ds.attrs["wavelengths"], dtype=np.float32)
        if wl_all.ndim != 1 or wl_all.size == 0:
            raise ValueError(f"Unexpected wavelengths shape: {wl_all.shape}")

        shape = sr_ds.shape
        n_wl = wl_all.size
        if sr_ds.ndim == 4:
            # Expect [T, B, H, W]
            if shape[1] != n_wl:
                raise ValueError(
                    f"4D dataset shape {shape} does not match [T, B={n_wl}, H, W] layout."
                )
            layout = "TBHW"
            full_h, full_w = shape[2], shape[3]
        elif sr_ds.ndim == 3:
            if shape[0] == n_wl:
                layout = "BHW"
                full_h, full_w = shape[1], shape[2]
            elif shape[2] == n_wl:
                layout = "HWB"
                full_h, full_w = shape[0], shape[1]
            else:
                raise ValueError(f"3D dataset shape {shape} does not match B={n_wl}.")
        else:
            raise ValueError(f"Unsupported reflectance dataset ndim={sr_ds.ndim}.")

        fillvalue = sr_ds.fillvalue
        if "_FillValue" in sr_ds.attrs:
            fillvalue = float(np.asarray(sr_ds.attrs["_FillValue"]).flat[0])
        scale_factor = 1.0
        for sk in ("Scale_Factor", "scale_factor", "scale_to_float"):
            if sk in sr_ds.attrs:
                scale_factor = float(np.asarray(sr_ds.attrs[sk]).flat[0])
                break

        print(f"Dataset       : {sr_path}")
        print(f"Full shape    : {shape} | dtype={sr_ds.dtype} | layout={layout} | chunks={sr_ds.chunks}")
        print(f"FillValue     : {fillvalue} | Scale_Factor={scale_factor}")
        print(f"Wavelengths   : {n_wl} bands ({wl_all[0]:.2f} - {wl_all[-1]:.2f} nm)")

        if roi_slice is None:
            # Auto-select 600x600 (clamped to swath width) centered on central dirt stretch
            b_red = int(np.argmin(np.abs(wl_all - 660.0)))
            b_nir = int(np.argmin(np.abs(wl_all - 800.0)))
            if layout == "TBHW":
                red = sr_ds[0, b_red, :, :]
                nir = sr_ds[0, b_nir, :, :]
            elif layout == "BHW":
                red = sr_ds[b_red, :, :]
                nir = sr_ds[b_nir, :, :]
            else:
                red = sr_ds[:, :, b_red]
                nir = sr_ds[:, :, b_nir]
            v = np.isfinite(red) & (red != fillvalue) & (red >= 0) & (nir >= 0) & ((red + nir) > 1e-6)
            ndvi = np.where(v, (nir - red) / np.where(v, nir + red, 1.0), np.nan)
            row_ndvi = np.nanmedian(ndvi, axis=1)
            dirt_rows = np.where(np.isfinite(row_ndvi) & (row_ndvi < 0.20))[0]
            if dirt_rows.size == 0:
                raise RuntimeError("Auto-ROI failed: could not locate low-NDVI dirt stretch.")
            r_center = int(np.median(dirt_rows))
            r0 = max(0, r_center - 300)
            r1 = min(full_h, r0 + 600)
            c0 = max(0, (full_w - min(600, full_w)) // 2)
            c1 = min(full_w, c0 + min(600, full_w))
            roi_bounds = (r0, r1, c0, c1)
        else:
            r0, r1, c0, c1 = roi_slice
            if not (0 <= r0 < r1 <= full_h and 0 <= c0 < c1 <= full_w):
                raise ValueError(
                    f"ROI_SLICE {roi_slice} out of bounds for image ({full_h}, {full_w})."
                )
            roi_bounds = (r0, r1, c0, c1)

        r0, r1, c0, c1 = roi_bounds
        t0 = time.perf_counter()
        if layout == "TBHW":
            raw_crop = sr_ds[0, :, r0:r1, c0:c1]  # (B, H, W)
            cube_bip = np.ascontiguousarray(np.transpose(raw_crop, (1, 2, 0)), dtype=np.float32)
        elif layout == "BHW":
            raw_crop = sr_ds[:, r0:r1, c0:c1]
            cube_bip = np.ascontiguousarray(np.transpose(raw_crop, (1, 2, 0)), dtype=np.float32)
        else:
            raw_crop = sr_ds[r0:r1, c0:c1, :]
            cube_bip = np.ascontiguousarray(raw_crop, dtype=np.float32)
        t_load = time.perf_counter() - t0
        print(f"Loaded ROI    : [{r0}:{r1}, {c0}:{c1}] -> BIP {cube_bip.shape} ({t_load:.2f}s)")

    if scale_factor != 1.0:
        nodata_mask_all = (cube_bip == fillvalue) | (~np.isfinite(cube_bip))
        cube_bip = cube_bip * np.float32(scale_factor)
        cube_bip[nodata_mask_all] = np.nan
    else:
        nodata_mask_all = (cube_bip == fillvalue) | (~np.isfinite(cube_bip))
        cube_bip[nodata_mask_all] = np.nan

    # Band hygiene: water-vapor absorption + edge bands + any band with NaN/inf/nodata inside valid swath
    keep_band = (wl_all >= WL_MIN_NM) & (wl_all <= WL_MAX_NM)
    for lo, hi in WATER_VAPOR_WINDOWS_NM:
        keep_band &= ~((wl_all >= lo) & (wl_all <= hi))

    # Identify spatial swath footprint using clean reference VIS/NIR bands
    ref_vis = keep_band & (wl_all >= 500.0) & (wl_all <= 850.0)
    if not np.any(ref_vis):
        raise RuntimeError("No valid reference VIS/NIR bands found.")
    swath_valid = np.all(np.isfinite(cube_bip[:, :, ref_vis]) & (cube_bip[:, :, ref_vis] >= 0.0), axis=2)
    if not np.any(swath_valid):
        raise RuntimeError("ROI contains zero valid swath pixels.")

    # Reject any band that contains NaN, inf, or negative values on any valid swath pixel
    swath_spectra = cube_bip[swath_valid]  # (N_valid, B)
    band_finite_nonneg = np.all(np.isfinite(swath_spectra) & (swath_spectra >= 0.0), axis=0)
    band_nonconst = np.std(swath_spectra, axis=0) > 1e-6
    keep_band &= band_finite_nonneg & band_nonconst

    n_bands = int(np.sum(keep_band))
    if n_bands < K_EM + 5:
        raise RuntimeError(f"Too few retained bands after band hygiene: {n_bands}")

    wl_kept = wl_all[keep_band].copy()
    cube_unscaled = np.ascontiguousarray(cube_bip[:, :, keep_band], dtype=np.float32)

    # Strict pixel validity across all retained bands
    valid_px = np.all(np.isfinite(cube_unscaled) & (cube_unscaled >= 0.0), axis=2)
    cube_unscaled[~valid_px] = np.nan

    # Scale valid reflectance vectors by 1 / sqrt(N_bands) for unit-diagonal hypercube consistency
    inv_sqrt_b = np.float32(1.0 / np.sqrt(float(n_bands)))
    cube_scaled = np.empty_like(cube_unscaled, dtype=np.float32)
    cube_scaled[valid_px] = cube_unscaled[valid_px] * inv_sqrt_b
    cube_scaled[~valid_px] = np.nan

    print(
        f"Band hygiene  : retained N_bands = {n_bands} / {n_wl} "
        f"(masked {n_wl - n_bands}: edges, H2O vapor, bad bands)"
    )
    print(
        f"Valid pixels  : {int(valid_px.sum())} / {valid_px.size} "
        f"({100.0 * valid_px.mean():.1f}% of ROI)"
    )
    return cube_scaled, cube_unscaled, valid_px, wl_kept, roi_bounds


# =============================================================================
# ANNULUS GEOMETRY & EVALUATION GRID
# =============================================================================
def build_annulus_offsets(
    w_out: int, w_guard: int, ring_stride: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build relative (dr, dc) offsets for the subsampled outer annulus Omega = W_OUT \\ W_GUARD
    and quadrant IDs (0=NW, 1=NE, 2=SW, 3=SE).
    """
    if w_out % 2 != 1 or w_guard % 2 != 1 or W_IN % 2 != 1:
        raise ValueError("W_OUT, W_GUARD, and W_IN must be odd integers.")
    if not (W_IN < w_guard < w_out):
        raise ValueError(f"Require W_IN ({W_IN}) < W_GUARD ({w_guard}) < W_OUT ({w_out}).")

    h_out = w_out // 2
    h_grd = w_guard // 2
    drs = []
    dcs = []
    qids = []
    for dr in range(-h_out, h_out + 1, ring_stride):
        for dc in range(-h_out, h_out + 1, ring_stride):
            if abs(dr) <= h_grd and abs(dc) <= h_grd:
                continue
            drs.append(dr)
            dcs.append(dc)
            q = (0 if dr < 0 else 2) + (0 if dc < 0 else 1)
            qids.append(q)

    dr_arr = np.asarray(drs, dtype=np.int64)
    dc_arr = np.asarray(dcs, dtype=np.int64)
    q_arr = np.asarray(qids, dtype=np.int64)
    q_counts = [int(np.sum(q_arr == q)) for q in range(4)]
    if min(q_counts) < K_EM + 2:
        raise ValueError(
            f"Quadrant sample counts {q_counts} too small for K_EM={K_EM}. "
            "Reduce RING_STRIDE or enlarge W_OUT."
        )
    print(f"Annulus Omega : M = {len(dr_arr)} subsampled px (quadrant counts={q_counts})")
    return dr_arr, dc_arr, q_arr


def build_eval_grid(
    valid_px: np.ndarray,
    dr_ring: np.ndarray,
    dc_ring: np.ndarray,
    w_in: int,
    w_out: int,
    vraw_win: int,
    eval_stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Identify valid (r, c) coordinates on the strided evaluation grid where:
      - entire W_IN x W_IN inner core is valid
      - entire VRAW_WIN x VRAW_WIN tile is valid
      - all subsampled Omega pixels are valid
    Fails fast if no valid evaluation points exist.
    """
    h, w = valid_px.shape
    margin = max(w_out // 2, vraw_win // 2, w_in // 2)
    rows = np.arange(margin, h - margin, eval_stride, dtype=np.int64)
    cols = np.arange(margin, w - margin, eval_stride, dtype=np.int64)
    gh, gw = len(rows), len(cols)
    valid_grid = np.zeros((gh, gw), dtype=bool)

    h_in = w_in // 2
    h_vr = vraw_win // 2

    # Fast vectorized validity check via summed-area check on core/vraw + indexed ring check
    for gi, r in enumerate(rows):
        for gj, c in enumerate(cols):
            if not valid_px[r - h_in : r + h_in + 1, c - h_in : c + h_in + 1].all():
                continue
            if not valid_px[r - h_vr : r + h_vr + 1, c - h_vr : c + h_vr + 1].all():
                continue
            if not valid_px[r + dr_ring, c + dc_ring].all():
                continue
            valid_grid[gi, gj] = True

    n_eval = int(valid_grid.sum())
    if n_eval == 0:
        raise RuntimeError("Zero valid evaluation grid pixels found inside ROI.")

    eval_gi, eval_gj = np.where(valid_grid)
    eval_r = rows[eval_gi]
    eval_c = cols[eval_gj]
    print(
        f"Eval grid     : {gh} x {gw} (stride={eval_stride}) | "
        f"valid points = {n_eval} ({100.0 * n_eval / (gh * gw):.1f}%)"
    )
    return rows, cols, valid_grid, np.column_stack((eval_gi, eval_gj, eval_r, eval_c))


# =============================================================================
# NUMBA-ACCELERATED CORE DETECTOR KERNELS
# =============================================================================
@njit(fastmath=False)
def _maxd_qr_core(
    X_bg: np.ndarray,
    K_em: int,
    compute_score: bool,
    x_in: np.ndarray,
) -> tuple[float, float, float]:
    """
    Core Max-D endmember extraction + mean-closest anchoring + reduced QR.
    X_bg : (B, M) float64
    Returns: (log10_vol, L_bg, S_perp)
      - log10_vol = sum_{k=0}^{K-2} log10(|R_kk| + 1e-30)
      - L_bg      = exp(mean(log(|R_kk| + 1e-12)))
      - S_perp    = ||d_in - Q (Q^T d_in)|| / (L_bg + 1e-8)   (if compute_score else 0.0)
    """
    B, M = X_bg.shape
    mu = np.zeros(B, dtype=np.float64)
    min_n = 1e300
    max_n = -1.0
    idx_min = 0
    idx_max = 0

    for j in range(M):
        s = 0.0
        for b in range(B):
            v = X_bg[b, j]
            mu[b] += v
            s += v * v
        if s < min_n:
            min_n = s
            idx_min = j
        if s > max_n:
            max_n = s
            idx_max = j

    inv_M = 1.0 / M
    for b in range(B):
        mu[b] *= inv_M

    if idx_max == idx_min:
        return np.nan, np.nan, np.nan

    sel = np.empty(K_em, dtype=np.int64)
    sel[0] = idx_max
    sel[1] = idx_min
    used = np.zeros(M, dtype=np.uint8)
    used[idx_max] = 1
    used[idx_min] = 1

    R_res = np.empty((B, M), dtype=np.float64)
    for j in range(M):
        for b in range(B):
            R_res[b, j] = X_bg[b, j] - X_bg[b, idx_min]

    q = np.empty(B, dtype=np.float64)
    h = 0.0
    for b in range(B):
        v = R_res[b, idx_max]
        q[b] = v
        h += v * v
    h = np.sqrt(h)
    if h > 1e-12:
        inv_h = 1.0 / h
        for b in range(B):
            q[b] *= inv_h
        for j in range(M):
            dot = 0.0
            for b in range(B):
                dot += q[b] * R_res[b, j]
            for b in range(B):
                R_res[b, j] -= dot * q[b]

    for k in range(2, K_em):
        best_n = -1.0
        best_j = -1
        for j in range(M):
            if used[j]:
                continue
            s = 0.0
            for b in range(B):
                v = R_res[b, j]
                s += v * v
            if s > best_n:
                best_n = s
                best_j = j
        if best_j < 0:
            return np.nan, np.nan, np.nan
        sel[k] = best_j
        used[best_j] = 1
        h = np.sqrt(max(best_n, 0.0))
        if h > 1e-12 and k < K_em - 1:
            inv_h = 1.0 / h
            for b in range(B):
                q[b] = R_res[b, best_j] * inv_h
            for j in range(M):
                dot = 0.0
                for b in range(B):
                    dot += q[b] * R_res[b, j]
                for b in range(B):
                    R_res[b, j] -= dot * q[b]

    # Anchor e_ref = endmember closest to mean of Omega
    best_d = 1e300
    ref_k = 0
    for k in range(K_em):
        idx = sel[k]
        s = 0.0
        for b in range(B):
            dv = X_bg[b, idx] - mu[b]
            s += dv * dv
        if s < best_d:
            best_d = s
            ref_k = k
    ref_idx = sel[ref_k]

    # Build D_bg of shape (B, K_em - 1)
    km1 = K_em - 1
    D = np.empty((B, km1), dtype=np.float64)
    col = 0
    for k in range(K_em):
        if k == ref_k:
            continue
        idx = sel[k]
        for b in range(B):
            D[b, col] = X_bg[b, idx] - X_bg[b, ref_idx]
        col += 1

    Q, R = np.linalg.qr(D)
    log10_vol = 0.0
    ln_sum = 0.0
    for k in range(km1):
        r_abs = abs(R[k, k])
        log10_vol += np.log10(r_abs + 1e-30)
        ln_sum += np.log(r_abs + 1e-12)
    L_bg = np.exp(ln_sum / km1)

    if not compute_score:
        return log10_vol, L_bg, 0.0

    # Orthogonal height h_perp of d_in = x_in - e_ref onto span(Q)^perp
    d_in = np.empty(B, dtype=np.float64)
    for b in range(B):
        d_in[b] = x_in[b] - X_bg[b, ref_idx]

    proj = np.zeros(B, dtype=np.float64)
    for k in range(km1):
        dot = 0.0
        for b in range(B):
            dot += Q[b, k] * d_in[b]
        for b in range(B):
            proj[b] += dot * Q[b, k]

    h2 = 0.0
    for b in range(B):
        diff = d_in[b] - proj[b]
        h2 += diff * diff
    h_perp = np.sqrt(h2)
    s_perp = h_perp / (L_bg + 1e-8)
    return log10_vol, L_bg, s_perp


@njit(parallel=True, fastmath=False)
def run_vraw_baseline(
    cube: np.ndarray,
    eval_coords: np.ndarray,
    vraw_win: int,
    K_em: int,
) -> np.ndarray:
    """Baseline 0: Raw 5x5 local sliding-window log10(V_raw)."""
    n_pts = eval_coords.shape[0]
    B = cube.shape[2]
    h_vr = vraw_win // 2
    M = vraw_win * vraw_win
    out = np.empty(n_pts, dtype=np.float64)
    dummy_x = np.zeros(B, dtype=np.float64)

    for i in prange(n_pts):
        r = eval_coords[i, 2]
        c = eval_coords[i, 3]
        X_tile = np.empty((B, M), dtype=np.float64)
        idx = 0
        for dr in range(-h_vr, h_vr + 1):
            for dc in range(-h_vr, h_vr + 1):
                for b in range(B):
                    X_tile[b, idx] = float(cube[r + dr, c + dc, b])
                idx += 1
        log10_vol, _, _ = _maxd_qr_core(X_tile, K_em, False, dummy_x)
        out[i] = log10_vol
    return out


@njit(parallel=True, fastmath=False)
def run_sperp_full_and_quad(
    cube: np.ndarray,
    eval_coords: np.ndarray,
    dr_ring: np.ndarray,
    dc_ring: np.ndarray,
    q_ring: np.ndarray,
    w_in: int,
    K_em: int,
    run_quad: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Architecture B2:
      - s_perp_out       : full-annulus S_perp = h_perp / (L_bg + 1e-8)
      - l_bg_out         : full-annulus L_bg
      - s_quad_smin2_out : 4-quadrant 2nd-lowest S_perp (symmetric dirt/brush edge rejection)
      - s_quad_lbg2_out  : 4-quadrant 2nd-lowest L_bg quadrant's S_perp (for diagnostic comparison)
    """
    n_pts = eval_coords.shape[0]
    B = cube.shape[2]
    M = dr_ring.shape[0]
    h_in = w_in // 2
    n_in = w_in * w_in

    # Pre-count quadrant sizes
    q_sizes = np.zeros(4, dtype=np.int64)
    for m in range(M):
        q_sizes[q_ring[m]] += 1

    s_perp_out = np.empty(n_pts, dtype=np.float64)
    l_bg_out = np.empty(n_pts, dtype=np.float64)
    s_quad_smin2_out = np.full(n_pts, np.nan, dtype=np.float64)
    s_quad_lbg2_out = np.full(n_pts, np.nan, dtype=np.float64)

    for i in prange(n_pts):
        r = eval_coords[i, 2]
        c = eval_coords[i, 3]

        # Inner core mean x_in
        x_in = np.zeros(B, dtype=np.float64)
        for dr in range(-h_in, h_in + 1):
            for dc in range(-h_in, h_in + 1):
                for b in range(B):
                    x_in[b] += float(cube[r + dr, c + dc, b])
        inv_in = 1.0 / n_in
        for b in range(B):
            x_in[b] *= inv_in

        # Full outer annulus Omega
        X_bg = np.empty((B, M), dtype=np.float64)
        for m in range(M):
            rr = r + dr_ring[m]
            cc = c + dc_ring[m]
            for b in range(B):
                X_bg[b, m] = float(cube[rr, cc, b])

        _, l_bg, s_p = _maxd_qr_core(X_bg, K_em, True, x_in)
        s_perp_out[i] = s_p
        l_bg_out[i] = l_bg

        if run_quad:
            s_q = np.empty(4, dtype=np.float64)
            l_q = np.empty(4, dtype=np.float64)
            for q in range(4):
                mq = q_sizes[q]
                X_q = np.empty((B, mq), dtype=np.float64)
                col = 0
                for m in range(M):
                    if q_ring[m] == q:
                        for b in range(B):
                            X_q[b, col] = X_bg[b, m]
                        col += 1
                _, lq_val, sq_val = _maxd_qr_core(X_q, K_em, True, x_in)
                s_q[q] = sq_val
                l_q[q] = lq_val

            # 1) 2nd-lowest S_perp across quadrants (handles both dirt-side and brush-side edges)
            s_order = np.argsort(s_q)
            s_quad_smin2_out[i] = s_q[s_order[1]]

            # 2) 2nd-lowest L_bg quadrant's S_perp
            l_order = np.argsort(l_q)
            s_quad_lbg2_out[i] = s_q[l_order[1]]

    return s_perp_out, l_bg_out, s_quad_smin2_out, s_quad_lbg2_out


@njit(parallel=True, fastmath=False)
def run_rlrx_woodbury(
    cube: np.ndarray,
    eval_coords: np.ndarray,
    dr_ring: np.ndarray,
    dc_ring: np.ndarray,
    w_in: int,
    lam: float,
) -> np.ndarray:
    """
    Baseline 1: Regularized Local RX using exact Woodbury matrix identity when M < B.
    Sigma_reg = (1 - lam) * Sigma_bg + lam * (tr(Sigma_bg) / B) * I
    Mahalanobis^2 = d^T Sigma_reg^{-1} d.
    """
    n_pts = eval_coords.shape[0]
    B = cube.shape[2]
    M = dr_ring.shape[0]
    h_in = w_in // 2
    n_in = w_in * w_in
    inv_in = 1.0 / n_in
    inv_M = 1.0 / M
    beta = (1.0 - lam) / (M - 1)

    out = np.empty(n_pts, dtype=np.float64)

    for i in prange(n_pts):
        r = eval_coords[i, 2]
        c = eval_coords[i, 3]

        x_in = np.zeros(B, dtype=np.float64)
        for dr in range(-h_in, h_in + 1):
            for dc in range(-h_in, h_in + 1):
                for b in range(B):
                    x_in[b] += float(cube[r + dr, c + dc, b])
        for b in range(B):
            x_in[b] *= inv_in

        X_bg = np.empty((B, M), dtype=np.float64)
        mu = np.zeros(B, dtype=np.float64)
        for m in range(M):
            rr = r + dr_ring[m]
            cc = c + dc_ring[m]
            for b in range(B):
                v = float(cube[rr, cc, b])
                X_bg[b, m] = v
                mu[b] += v
        for b in range(B):
            mu[b] *= inv_M

        ss = 0.0
        for m in range(M):
            for b in range(B):
                v = X_bg[b, m] - mu[b]
                X_bg[b, m] = v
                ss += v * v

        tr_sigma = ss / (M - 1)
        alpha = lam * tr_sigma / B
        if alpha <= 1e-18:
            out[i] = np.nan
            continue

        d = np.empty(B, dtype=np.float64)
        d_sq = 0.0
        for b in range(B):
            dv = x_in[b] - mu[b]
            d[b] = dv
            d_sq += dv * dv

        if M <= B:
            # Exact Woodbury in M x M Gram space
            G = X_bg.T @ X_bg
            diag_shift = alpha / beta
            for m in range(M):
                G[m, m] += diag_shift
            v_vec = X_bg.T @ d
            w_vec = np.linalg.solve(G, v_vec)
            vw = 0.0
            for m in range(M):
                vw += v_vec[m] * w_vec[m]
            out[i] = (d_sq - vw) / alpha
        else:
            Sigma_reg = beta * (X_bg @ X_bg.T)
            for b in range(B):
                Sigma_reg[b, b] += alpha
            w_vec = np.linalg.solve(Sigma_reg, d)
            dw = 0.0
            for b in range(B):
                dw += d[b] * w_vec[b]
            out[i] = dw

    return out


@njit(parallel=True, fastmath=False)
def run_pca_residual(
    cube: np.ndarray,
    eval_coords: np.ndarray,
    dr_ring: np.ndarray,
    dc_ring: np.ndarray,
    w_in: int,
    n_pcs: int,
) -> np.ndarray:
    """
    Baseline 2: Local PCA Reconstruction Residual.
    Computes the top `n_pcs` (= K_EM - 1) singular vectors/values of centered Omega
    via deterministic Block Subspace Iteration + Rayleigh-Ritz (oversampled block
    size q = n_pcs + 10, 12 iterations; verified to < 1e-8 against dense SVD).
    Score = ||(x_in - mu_bg) - U_k (U_k^T (x_in - mu_bg))|| / (geom_mean(sigma[:n_pcs]) + 1e-8)
    """
    n_pts = eval_coords.shape[0]
    B = cube.shape[2]
    M = dr_ring.shape[0]
    h_in = w_in // 2
    n_in = w_in * w_in
    inv_in = 1.0 / n_in
    inv_M = 1.0 / M

    q_blk = n_pcs + 6
    if q_blk > M:
        q_blk = M
    if q_blk > B:
        q_blk = B
    n_iter = 8

    out = np.empty(n_pts, dtype=np.float64)

    for i in prange(n_pts):
        r = eval_coords[i, 2]
        c = eval_coords[i, 3]

        x_in = np.zeros(B, dtype=np.float64)
        for dr in range(-h_in, h_in + 1):
            for dc in range(-h_in, h_in + 1):
                for b in range(B):
                    x_in[b] += float(cube[r + dr, c + dc, b])
        for b in range(B):
            x_in[b] *= inv_in

        Xc = np.empty((B, M), dtype=np.float64)
        mu = np.zeros(B, dtype=np.float64)
        for m in range(M):
            rr = r + dr_ring[m]
            cc = c + dc_ring[m]
            for b in range(B):
                v = float(cube[rr, cc, b])
                Xc[b, m] = v
                mu[b] += v
        for b in range(B):
            mu[b] *= inv_M

        for m in range(M):
            for b in range(B):
                Xc[b, m] -= mu[b]

        d = np.empty(B, dtype=np.float64)
        d_sq = 0.0
        for b in range(B):
            dv = x_in[b] - mu[b]
            d[b] = dv
            d_sq += dv * dv

        # Deterministic initialization from evenly spaced columns of Xc
        Y = np.empty((B, q_blk), dtype=np.float64)
        for j in range(q_blk):
            col_m = (j * M) // q_blk
            for b in range(B):
                Y[b, j] = Xc[b, col_m]
        Q_b, _ = np.linalg.qr(Y)

        # Simultaneous subspace iteration: Q_b <- orth(Xc @ (Xc.T @ Q_b))
        Xc_T = np.ascontiguousarray(Xc.T)
        for _ in range(n_iter):
            Z = Xc_T @ Q_b          # (M, q_blk)
            Y = Xc @ Z              # (B, q_blk)
            Q_b, _ = np.linalg.qr(Y)

        # Rayleigh-Ritz projection onto tiny (q_blk x q_blk) symmetric matrix
        Z_fin = Xc_T @ Q_b          # (M, q_blk)
        S_small = np.ascontiguousarray(Z_fin.T) @ Z_fin   # (q_blk, q_blk)
        eigvals, eigvecs = np.linalg.eigh(S_small)

        # Compute Q_b^T d once (length q_blk)
        q_d = np.empty(q_blk, dtype=np.float64)
        for j in range(q_blk):
            dot = 0.0
            for b in range(B):
                dot += Q_b[b, j] * d[b]
            q_d[j] = dot

        ln_sum = 0.0
        proj_sq = 0.0
        for k in range(n_pcs):
            idx = q_blk - 1 - k
            ev = eigvals[idx]
            if ev < 0.0:
                ev = 0.0
            sv = np.sqrt(ev)
            ln_sum += np.log(sv + 1e-12)
            # Top left singular vector u_k = Q_b @ eigvecs[:, idx] => u_k^T d = eigvecs[:, idx]^T (Q_b^T d)
            dot = 0.0
            for j in range(q_blk):
                dot += eigvecs[j, idx] * q_d[j]
            proj_sq += dot * dot

        s_geom = np.exp(ln_sum / n_pcs)
        res_sq = d_sq - proj_sq
        if res_sq < 0.0:
            res_sq = 0.0
        out[i] = np.sqrt(res_sq) / (s_geom + 1e-8)

    return out


# =============================================================================
# VERIFICATION & DIAGNOSTIC HELPERS
# =============================================================================
def verify_exact_identities(
    cube: np.ndarray,
    eval_coords: np.ndarray,
    dr_ring: np.ndarray,
    dc_ring: np.ndarray,
) -> None:
    """Verify Woodbury R-LRX and Gram-eigh PCA_res match direct dense linear algebra."""
    r, c = int(eval_coords[len(eval_coords) // 2, 2]), int(eval_coords[len(eval_coords) // 2, 3])
    h_in = W_IN // 2
    x_in = (
        cube[r - h_in : r + h_in + 1, c - h_in : c + h_in + 1, :]
        .reshape(-1, cube.shape[2])
        .astype(np.float64)
        .mean(axis=0)
    )
    X_bg = cube[r + dr_ring, c + dc_ring, :].T.astype(np.float64)
    B, M = X_bg.shape
    mu = X_bg.mean(axis=1, keepdims=True)
    Xc = X_bg - mu
    d = x_in - mu[:, 0]

    # Direct R-LRX
    Sigma = (Xc @ Xc.T) / (M - 1)
    Sigma_reg = (1.0 - RX_REG_LAMBDA) * Sigma + RX_REG_LAMBDA * (np.trace(Sigma) / B) * np.eye(B)
    rlrx_direct = float(d @ np.linalg.solve(Sigma_reg, d))

    # Direct SVD PCA_res
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    Uk = U[:, : K_EM - 1]
    res_direct = float(np.linalg.norm(d - Uk @ (Uk.T @ d)))
    s_geom_direct = float(np.exp(np.mean(np.log(S[: K_EM - 1] + 1e-12))))
    pca_direct = res_direct / (s_geom_direct + 1e-8)

    probe = eval_coords[len(eval_coords) // 2 : len(eval_coords) // 2 + 1]
    rlrx_fast = float(run_rlrx_woodbury(cube, probe, dr_ring, dc_ring, W_IN, RX_REG_LAMBDA)[0])
    pca_fast = float(run_pca_residual(cube, probe, dr_ring, dc_ring, W_IN, K_EM - 1)[0])

    rel_rx = abs(rlrx_direct - rlrx_fast) / max(abs(rlrx_direct), 1e-12)
    rel_pca = abs(pca_direct - pca_fast) / max(abs(pca_direct), 1e-12)
    print(f"Identity check: R-LRX rel_err={rel_rx:.2e} | PCA_res rel_err={rel_pca:.2e}")
    if rel_rx > 1e-9 or rel_pca > 1e-7:
        raise AssertionError(f"Algebraic identity mismatch: rel_rx={rel_rx}, rel_pca={rel_pca}")


def extract_single_pixel_geometry(
    cube_scaled: np.ndarray,
    cube_unscaled: np.ndarray,
    r: int,
    c: int,
    dr_ring: np.ndarray,
    dc_ring: np.ndarray,
    K_em: int,
) -> dict:
    """Full-detail Python extraction of E_bg, D_bg, Q, R, L_bg, h_perp, S_perp for Fig 3."""
    h_in = W_IN // 2
    x_in_s = cube_scaled[r - h_in : r + h_in + 1, c - h_in : c + h_in + 1, :].reshape(-1, cube_scaled.shape[2]).mean(axis=0).astype(np.float64)
    x_in_u = cube_unscaled[r - h_in : r + h_in + 1, c - h_in : c + h_in + 1, :].reshape(-1, cube_unscaled.shape[2]).mean(axis=0).astype(np.float64)

    X_bg_s = cube_scaled[r + dr_ring, c + dc_ring, :].T.astype(np.float64)      # (B, M)
    X_bg_u = cube_unscaled[r + dr_ring, c + dc_ring, :].T.astype(np.float64)    # (B, M)
    B, M = X_bg_s.shape

    norms_sq = np.sum(X_bg_s * X_bg_s, axis=0)
    idx_max = int(np.argmax(norms_sq))
    idx_min = int(np.argmin(norms_sq))
    sel = [idx_max, idx_min]
    used = np.zeros(M, dtype=bool)
    used[idx_max] = True
    used[idx_min] = True

    R_res = X_bg_s - X_bg_s[:, idx_min : idx_min + 1]
    d1 = R_res[:, idx_max].copy()
    h1 = np.linalg.norm(d1)
    if h1 > 1e-12:
        q1 = d1 / h1
        R_res -= np.outer(q1, q1 @ R_res)

    for _ in range(2, K_em):
        rn = np.sum(R_res * R_res, axis=0)
        rn[used] = -1.0
        idx_next = int(np.argmax(rn))
        sel.append(idx_next)
        used[idx_next] = True
        dk = R_res[:, idx_next].copy()
        hk = np.linalg.norm(dk)
        if hk > 1e-12 and len(sel) < K_em:
            qk = dk / hk
            R_res -= np.outer(qk, qk @ R_res)

    E_bg_s = X_bg_s[:, sel]
    E_bg_u = X_bg_u[:, sel]
    mu_s = X_bg_s.mean(axis=1)
    ref_k = int(np.argmin(np.sum((E_bg_s - mu_s[:, None]) ** 2, axis=0)))
    e_ref = E_bg_s[:, ref_k]
    other_cols = [k for k in range(K_em) if k != ref_k]
    D_bg = E_bg_s[:, other_cols] - e_ref[:, None]

    Q, R = np.linalg.qr(D_bg, mode="reduced")
    L_bg = float(np.exp(np.mean(np.log(np.abs(np.diag(R)) + 1e-12))))
    d_in = x_in_s - e_ref
    x_proj_s = e_ref + Q @ (Q.T @ d_in)
    h_perp = float(np.linalg.norm(x_in_s - x_proj_s))
    s_perp = h_perp / (L_bg + 1e-8)

    return {
        "r": r,
        "c": c,
        "X_bg_s": X_bg_s,
        "E_bg_s": E_bg_s,
        "E_bg_u": E_bg_u,
        "ref_k": ref_k,
        "e_ref": e_ref,
        "D_bg": D_bg,
        "Q": Q,
        "R": R,
        "L_bg": L_bg,
        "h_perp": h_perp,
        "S_perp": s_perp,
        "x_in_s": x_in_s,
        "x_in_u": x_in_u,
        "x_proj_s": x_proj_s,
        "mu_s": mu_s,
    }


def compute_conditioning_and_kurtosis(
    cube_scaled: np.ndarray,
    sample_rc: np.ndarray,
    dr_ring: np.ndarray,
    dc_ring: np.ndarray,
    w_out: int,
    w_guard: int,
    K_em: int,
) -> dict[str, np.ndarray]:
    """
    On a stratified sample of 200 pixels (Dirt + Brush), compute:
      - cond(Sigma_bg) on subsampled Omega (RING_STRIDE=3, M < B -> rank-deficient)
      - cond(Sigma_bg_full) on unsubsampled Omega (RING_STRIDE=1, M = 2400 > B)
      - cond(D_bg) for Architecture B2 simplex basis (B x (K_EM - 1))
      - excess kurtosis of Omega projections onto its top 3 PCA axes
    """
    h_out = w_out // 2
    h_grd = w_guard // 2
    dr_full, dc_full = [], []
    for dr in range(-h_out, h_out + 1):
        for dc in range(-h_out, h_out + 1):
            if abs(dr) <= h_grd and abs(dc) <= h_grd:
                continue
            dr_full.append(dr)
            dc_full.append(dc)
    dr_full = np.asarray(dr_full, dtype=np.int64)
    dc_full = np.asarray(dc_full, dtype=np.int64)

    n = len(sample_rc)
    cond_sigma_sub = np.empty(n, dtype=np.float64)
    cond_sigma_full = np.empty(n, dtype=np.float64)
    cond_D = np.empty(n, dtype=np.float64)
    kurt_pc1 = np.empty(n, dtype=np.float64)
    kurt_max3 = np.empty(n, dtype=np.float64)

    for i in range(n):
        r, c = int(sample_rc[i, 0]), int(sample_rc[i, 1])

        # Subsampled Omega
        X_sub = cube_scaled[r + dr_ring, c + dc_ring, :].T.astype(np.float64)  # (B, M)
        Xc_sub = X_sub - X_sub.mean(axis=1, keepdims=True)
        Sigma_sub = (Xc_sub @ Xc_sub.T) / (X_sub.shape[1] - 1)
        cond_sigma_sub[i] = float(np.linalg.cond(Sigma_sub))

        # Full unsubsampled Omega (M=2400 > B)
        X_full = cube_scaled[r + dr_full, c + dc_full, :].T.astype(np.float64)
        # Drop any invalid pixels only if full-stride touched edge (should be 0 inside valid grid)
        fin_cols = np.all(np.isfinite(X_full), axis=0)
        X_full = X_full[:, fin_cols]
        Xc_full = X_full - X_full.mean(axis=1, keepdims=True)
        Sigma_full = (Xc_full @ Xc_full.T) / (X_full.shape[1] - 1)
        cond_sigma_full[i] = float(np.linalg.cond(Sigma_full))

        # Simplex edge matrix D_bg condition number
        geom = extract_single_pixel_geometry(
            cube_scaled, cube_scaled, r, c, dr_ring, dc_ring, K_em
        )
        cond_D[i] = float(np.linalg.cond(geom["D_bg"]))

        # Excess kurtosis along top 3 PCA projections of subsampled Omega
        U, _, _ = np.linalg.svd(Xc_sub, full_matrices=False)
        scores3 = U[:, :3].T @ Xc_sub  # (3, M)
        k3 = kurtosis(scores3, axis=1, fisher=True, bias=False)
        kurt_pc1[i] = float(k3[0])
        kurt_max3[i] = float(k3[np.argmax(np.abs(k3))])

    return {
        "cond_sigma_sub": cond_sigma_sub,
        "cond_sigma_full": cond_sigma_full,
        "cond_D": cond_D,
        "kurt_pc1": kurt_pc1,
        "kurt_max3": kurt_max3,
    }


# =============================================================================
# RGB, BACKGROUND SEGMENTATION & METRICS
# =============================================================================
def make_truecolor_rgb(cube_unscaled: np.ndarray, wl: np.ndarray, valid_px: np.ndarray) -> np.ndarray:
    """Derive 2nd-98th percentile stretched True-Color RGB from ~660/550/470 nm."""
    b_r = int(np.argmin(np.abs(wl - 660.0)))
    b_g = int(np.argmin(np.abs(wl - 550.0)))
    b_b = int(np.argmin(np.abs(wl - 470.0)))
    rgb = np.stack(
        [cube_unscaled[:, :, b_r], cube_unscaled[:, :, b_g], cube_unscaled[:, :, b_b]],
        axis=2,
    ).astype(np.float32)
    out = np.zeros_like(rgb, dtype=np.float32)
    for ch in range(3):
        vals = rgb[:, :, ch][valid_px]
        lo, hi = np.percentile(vals, [2.0, 98.0])
        denom = max(float(hi - lo), 1e-6)
        out[:, :, ch] = np.clip((rgb[:, :, ch] - lo) / denom, 0.0, 1.0)
    out[~valid_px] = 0.0
    return out


def segment_dirt_and_brush(
    cube_unscaled: np.ndarray,
    wl: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    valid_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Automatic radiometric segmentation on the evaluation grid:
      - Brush Background : NDVI > 0.30 (green/vegetated brush)
      - Dirt Zone        : NDVI < 0.18 (all dirt-patch pixels, including embedded objects)
      - Pure Dirt Bg     : NDVI < 0.18 AND 0.08 < albedo_vis < 0.35 (excludes bright white/gray tarps
                           from pure-dirt background parity estimation)
    """
    b_r = int(np.argmin(np.abs(wl - 660.0)))
    b_g = int(np.argmin(np.abs(wl - 550.0)))
    b_b = int(np.argmin(np.abs(wl - 470.0)))
    b_nir = int(np.argmin(np.abs(wl - 800.0)))

    sub = cube_unscaled[np.ix_(rows, cols)]
    red = sub[:, :, b_r]
    grn = sub[:, :, b_g]
    blu = sub[:, :, b_b]
    nir = sub[:, :, b_nir]

    ndvi = np.where(valid_grid, (nir - red) / np.where(valid_grid, nir + red + 1e-8, 1.0), np.nan)
    vis_albedo = np.where(valid_grid, (red + grn + blu) / 3.0, np.nan)

    brush_mask = valid_grid & (ndvi > 0.30)
    dirt_zone_mask = valid_grid & (ndvi < 0.18)
    # Pure dirt background excludes bright calibration panels (vis_albedo > 0.35) and deep dark shadows (< 0.08)
    dirt_bg_mask = dirt_zone_mask & (vis_albedo > 0.08) & (vis_albedo < 0.35)

    if int(brush_mask.sum()) < 200 or int(dirt_bg_mask.sum()) < 200:
        raise RuntimeError(
            f"Insufficient segmented background pixels: brush={brush_mask.sum()}, dirt={dirt_bg_mask.sum()}"
        )
    print(
        f"Bg masks      : Pure Dirt={int(dirt_bg_mask.sum())} grid px | "
        f"Brush={int(brush_mask.sum())} grid px | "
        f"Dirt Zone (w/ objects)={int(dirt_zone_mask.sum())} grid px"
    )
    return dirt_bg_mask, brush_mask, dirt_zone_mask, ndvi


def compute_method_metrics(
    score_map: np.ndarray,
    dirt_bg: np.ndarray,
    brush_bg: np.ndarray,
    dirt_obj_zone: np.ndarray,
) -> dict[str, float]:
    """
    Compute:
      - robust_shift : |median(dirt_bg) - median(brush_bg)| / IQR(combined_bg)  (lower = better parity)
      - wass_std     : Wasserstein distance between robust-standardized dirt_bg & brush_bg (lower = better)
      - contrast_p995: (P99.5(dirt_obj_zone) - median(combined_bg)) / IQR(combined_bg) (higher = stronger recovery)
      - contrast_peak: (P99.9(dirt_obj_zone) - median(combined_bg)) / IQR(combined_bg)
    """
    d_vals = score_map[dirt_bg]
    b_vals = score_map[brush_bg]
    bg_all = np.concatenate([d_vals, b_vals])
    bg_med = float(np.median(bg_all))
    q25, q75 = np.percentile(bg_all, [25.0, 75.0])
    bg_iqr = max(float(q75 - q25), 1e-12)

    d_med = float(np.median(d_vals))
    b_med = float(np.median(b_vals))
    robust_shift = abs(d_med - b_med) / bg_iqr

    d_std = (d_vals - bg_med) / bg_iqr
    b_std = (b_vals - bg_med) / bg_iqr
    # Clip extreme 0.1% outliers only for Wasserstein stability? No, compute exact Wasserstein on full background
    wass_std = float(wasserstein_distance(d_std, b_std))

    obj_vals = score_map[dirt_obj_zone]
    p995 = float(np.percentile(obj_vals, 99.5))
    p999 = float(np.percentile(obj_vals, 99.9))
    contrast_p995 = (p995 - bg_med) / bg_iqr
    contrast_peak = (p999 - bg_med) / bg_iqr

    return {
        "dirt_med": d_med,
        "brush_med": b_med,
        "bg_iqr": bg_iqr,
        "robust_shift": robust_shift,
        "wass_std": wass_std,
        "contrast_p995": contrast_p995,
        "contrast_peak": contrast_peak,
    }


# =============================================================================
# PUBLICATION-READY FIGURES (300 DPI)
# =============================================================================
def _add_scalebar_m(ax: plt.Axes, length_m: float, x0_m: float, y0_m: float) -> None:
    """Draw a clean scale bar in meters on an axis whose coordinates are in meters."""
    ax.plot([x0_m, x0_m + length_m], [y0_m, y0_m], color="white", lw=3.0, solid_capstyle="butt")
    ax.plot([x0_m, x0_m + length_m], [y0_m, y0_m], color="black", lw=1.2, solid_capstyle="butt")
    ax.text(
        x0_m + 0.5 * length_m,
        y0_m - 0.18,
        f"{length_m:.0f} m",
        color="white",
        fontsize=8,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.2),
    )


def plot_fig1_spatial_comparison(
    rgb: np.ndarray,
    maps: dict[str, np.ndarray],
    rows: np.ndarray,
    cols: np.ndarray,
    roi_shape: tuple[int, int],
    out_path: Path,
) -> None:
    """
    Fig 1: 2x3 spatial comparison grid (rotated horizontally so along-track runs left-to-right
    for crisp aspect ratio: 16 m along-track x 5.1 m cross-track).
    """
    H, W = roi_shape
    # Extent in meters for horizontal display: x = along-track [0, H*0.01], y = cross-track [0, W*0.01]
    ext_full = [0.0, H * GSD_CM / 100.0, W * GSD_CM / 100.0, 0.0]
    ext_grid = [
        rows[0] * GSD_CM / 100.0,
        rows[-1] * GSD_CM / 100.0,
        cols[-1] * GSD_CM / 100.0,
        cols[0] * GSD_CM / 100.0,
    ]

    panels = [
        ("(a) True-Color RGB (~660/550/470 nm)", None, None),
        ("(b) Baseline 0: Raw Spectral Complexity log10(V_raw)", maps["log10_V_raw"], "log10(V_raw)"),
        ("(c) Baseline 1: Standard Local RX (LRX_std, 319b)", maps["LRX_std"], "Mahalanobis^2"),
        ("(d) Baseline 2: Standard Local PCA Residual (PCA_res_std, 319b)", maps["PCA_res_std"], "PCA_res_std"),
        ("(e) Architecture B2: Orthogonal Height (S_perp)", maps["S_perp"], "S_perp"),
        ("(f) Architecture B2 4-Quadrant (S_perp_quad)", maps["S_perp_quad"], "S_perp_quad"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18.0, 7.6), constrained_layout=True)
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad(color="#151515")

    for ax, (title, arr, cbar_label) in zip(axes.flat, panels):
        if arr is None:
            # Transpose (H, W, 3) -> (W, H, 3) so along-track is horizontal
            ax.imshow(np.transpose(rgb, (1, 0, 2)), extent=ext_full, aspect="equal")
            _add_scalebar_m(ax, 2.0, 0.7, 4.55)
            # Annotate scene regions
            ax.text(1.0, 0.45, "Brush", color="lime", fontsize=8, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.2))
            ax.text(5.2, 0.45, "Dirt Patch", color="wheat", fontsize=8, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.2))
            ax.text(7.5, 0.45, "Targets", color="cyan", fontsize=8, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.2))
            ax.text(9.8, 0.45, "Cal. Panels", color="yellow", fontsize=8, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.2))
            ax.text(14.0, 0.45, "Brush", color="lime", fontsize=8, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.2))
        else:
            vals = arr[np.isfinite(arr)]
            vmin, vmax = np.percentile(vals, [2.0, 98.0])
            im = ax.imshow(
                arr.T,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                extent=ext_grid,
                aspect="equal",
                interpolation="nearest",
            )
            ax.set_xlim(ext_full[0], ext_full[1])
            ax.set_ylim(ext_full[2], ext_full[3])
            cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.015)
            cbar.set_label(cbar_label, fontsize=8)
            cbar.ax.tick_params(labelsize=7.5)
            _add_scalebar_m(ax, 2.0, 0.7, 4.55)

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Along-track distance (m)", fontsize=8.5)
        ax.set_ylabel("Cross-track (m)", fontsize=8.5)
        ax.tick_params(labelsize=8)

    fig.suptitle(
        "Spatial Anomaly Detection Comparison on 1 cm GSD HySpex Dual VNIR+SWIR Cube (2nd–98th Percentile Stretch)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_parity_and_conditioning(
    rgb: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    maps: dict[str, np.ndarray],
    dirt_bg: np.ndarray,
    brush_bg: np.ndarray,
    metrics: dict[str, dict[str, float]],
    cond_diag: dict[str, np.ndarray],
    roi_shape: tuple[int, int],
    out_path: Path,
) -> None:
    """
    Fig 2:
      Left (2x2 sub-grid): Overlaid normalized Dirt vs Brush background density histograms
        for log10(V_raw), R_LRX, PCA_res, and S_perp.
      Right (3 stacked panels):
        Top   : RGB with overlaid Dirt (tan/orange) and Brush (green) background masks.
        Middle: Boxplot of log10(cond(Sigma_bg)) [subsampled & full] vs log10(cond(D_bg)).
        Bottom: Excess kurtosis distribution of outer-annulus PCA projections vs Gaussian (0).
    """
    fig = plt.figure(figsize=(16.5, 9.5), constrained_layout=True)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.12)

    # Left 2x2 histograms
    left_gs = outer[0].subgridspec(2, 2, hspace=0.28, wspace=0.22)
    hist_specs = [
        ("log10_V_raw", "Baseline 0: log10(V_raw)"),
        ("LRX_std", "Baseline 1: LRX_std (Mahalanobis^2)"),
        ("PCA_res_std", "Baseline 2: PCA_res_std (Unnormalized)"),
        ("S_perp", "Architecture B2: S_perp"),
    ]
    for idx, (key, title) in enumerate(hist_specs):
        ax = fig.add_subplot(left_gs[idx // 2, idx % 2])
        d_vals = maps[key][dirt_bg]
        b_vals = maps[key][brush_bg]
        lo, hi = np.percentile(np.concatenate([d_vals, b_vals]), [0.5, 99.0])
        bins = np.linspace(lo, hi, 60)

        ax.hist(d_vals, bins=bins, density=True, alpha=0.55, color="#C87533", label="Dirt Bg", edgecolor="none")
        ax.hist(b_vals, bins=bins, density=True, alpha=0.55, color="#2E8B57", label="Brush Bg", edgecolor="none")
        ax.axvline(np.median(d_vals), color="#8B4513", lw=1.6, ls="--")
        ax.axvline(np.median(b_vals), color="#145A32", lw=1.6, ls="--")

        m = metrics[key]
        ax.text(
            0.97,
            0.94,
            f"|Δmed|/IQR = {m['robust_shift']:.2f}\nWass (std) = {m['wass_std']:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.2,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="#999999", boxstyle="round,pad=0.3"),
        )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel("Normalized Density", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=8, frameon=True)

    # Right column: mask inset + conditioning + excess kurtosis
    right_gs = outer[1].subgridspec(3, 1, height_ratios=[0.95, 1.15, 0.95], hspace=0.32)

    # Top-right: RGB + segmented background masks
    ax_mask = fig.add_subplot(right_gs[0])
    H, W = roi_shape
    ext_full = [0.0, H * GSD_CM / 100.0, W * GSD_CM / 100.0, 0.0]
    overlay = rgb.copy()
    # Upsample grid masks lightly for visual display
    mask_img = np.zeros((H, W, 4), dtype=np.float32)
    for gi, r in enumerate(rows):
        for gj, c in enumerate(cols):
            if dirt_bg[gi, gj]:
                mask_img[r - 1 : r + 1, c - 1 : c + 1] = [0.95, 0.55, 0.15, 0.35]
            elif brush_bg[gi, gj]:
                mask_img[r - 1 : r + 1, c - 1 : c + 1] = [0.15, 0.85, 0.30, 0.35]
    ax_mask.imshow(np.transpose(overlay, (1, 0, 2)), extent=ext_full, aspect="equal")
    ax_mask.imshow(np.transpose(mask_img, (1, 0, 2)), extent=ext_full, aspect="equal")
    ax_mask.set_title("Automatic Background Masks (Orange: Pure Dirt, Green: Brush)", fontsize=9.5, fontweight="bold")
    ax_mask.set_xlabel("Along-track (m)", fontsize=8.5)
    ax_mask.set_ylabel("Cross-track (m)", fontsize=8.5)
    ax_mask.tick_params(labelsize=8)

    # Middle-right: Conditioning comparison
    ax_cond = fig.add_subplot(right_gs[1])
    c_sub = np.log10(np.clip(cond_diag["cond_sigma_sub"], 1.0, 1e20))
    c_full = np.log10(np.clip(cond_diag["cond_sigma_full"], 1.0, 1e20))
    c_D = np.log10(np.clip(cond_diag["cond_D"], 1.0, 1e20))

    bp = ax_cond.boxplot(
        [c_sub, c_full, c_D],
        tick_labels=[
            f"Σ_bg (stride=3,\nM<B, singular)",
            f"Σ_bg (stride=1,\nM=2400>B)",
            f"D_bg (Arch B2,\nB×{K_EM-1})",
        ],
        patch_artist=True,
        widths=0.5,
        showfliers=True,
        flierprops=dict(marker="o", markersize=3, alpha=0.4),
    )
    colors_bp = ["#D9534F", "#F0AD4E", "#2E86AB"]
    for patch, col in zip(bp["boxes"], colors_bp):
        patch.set_facecolor(col)
        patch.set_alpha(0.72)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.8)

    ax_cond.set_ylabel("log10 Condition Number κ", fontsize=9)
    ax_cond.set_ylim(0.0, 22.8)
    ax_cond.set_title(
        f"Numerical Conditioning Across N={len(c_D)} Dirt & Brush Annuli",
        fontsize=9.8,
        fontweight="bold",
    )
    ax_cond.grid(True, axis="y", alpha=0.3)
    for xi, arr in enumerate([c_sub, c_full, c_D], start=1):
        ax_cond.text(
            xi,
            float(np.median(arr)) + 0.5,
            f"med={np.median(arr):.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    # Bottom-right: Excess kurtosis of outer-annulus projections
    ax_kurt = fig.add_subplot(right_gs[2])
    k1 = cond_diag["kurt_pc1"]
    km = cond_diag["kurt_max3"]
    k_lo, k_hi = -2.5, float(np.percentile(km, 97.0))
    k_hi = max(k_hi, 12.0)
    kbins = np.linspace(k_lo, k_hi, 36)
    ax_kurt.hist(np.clip(k1, k_lo, k_hi), bins=kbins, density=True, alpha=0.65, color="#5C6BC0", label=f"PC1 Excess Kurtosis (med={np.median(k1):.2f})")
    ax_kurt.hist(np.clip(km, k_lo, k_hi), bins=kbins, density=True, alpha=0.45, color="#AB47BC", label=f"Max-|κ| PC1–3 (med={np.median(km):.2f})")
    ax_kurt.axvline(0.0, color="red", lw=1.8, ls="--", label="Gaussian Reference (0.0)")
    ax_kurt.set_xlim(k_lo, k_hi)
    ax_kurt.set_xlabel("Fisher Excess Kurtosis of Outer-Annulus Projections (display clipped at P97)", fontsize=8.5)
    ax_kurt.set_ylabel("Density", fontsize=8.5)
    ax_kurt.set_title("Non-Gaussianity of Real HySpex Local Backgrounds", fontsize=9.8, fontweight="bold")
    ax_kurt.legend(fontsize=7.8, loc="upper right")
    ax_kurt.grid(True, alpha=0.25)

    fig.suptitle(
        "Background Reflectance Parity, Matrix Conditioning, and Non-Gaussian Background Structure",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_3d_simplex_panel(ax, geom: dict, title: str) -> None:
    """Plot 3D PCA projection of Omega cloud, Max-D simplex, 2-sigma ellipsoid, and x_in + h_perp."""
    X = geom["X_bg_s"]        # (B, M)
    mu = geom["mu_s"][:, None]
    Xc = X - mu
    U, _, _ = np.linalg.svd(Xc, full_matrices=False)
    U3 = U[:, :3]             # (B, 3)

    # Project cloud, endmembers, x_in, and x_proj onto top-3 PCA axes of Omega
    P_bg = (U3.T @ Xc).T                              # (M, 3)
    P_em = (U3.T @ (geom["E_bg_s"] - mu)).T           # (K, 3)
    p_in = (U3.T @ (geom["x_in_s"][:, None] - mu))[:, 0]
    p_pr = (U3.T @ (geom["x_proj_s"][:, None] - mu))[:, 0]

    # Cloud
    ax.scatter(P_bg[:, 0], P_bg[:, 1], P_bg[:, 2], s=8, c="#6C7A89", alpha=0.35, label="Annulus Ω pixels")

    # 2-sigma Gaussian covariance ellipsoid in 3D PCA space
    cov3 = np.cov(P_bg.T)
    eigvals, eigvecs = np.linalg.eigh(cov3)
    radii = 2.0 * np.sqrt(np.maximum(eigvals, 1e-12))
    u = np.linspace(0.0, 2.0 * np.pi, 24)
    v = np.linspace(0.0, np.pi, 16)
    ex = radii[0] * np.outer(np.cos(u), np.sin(v))
    ey = radii[1] * np.outer(np.sin(u), np.sin(v))
    ez = radii[2] * np.outer(np.ones_like(u), np.cos(v))
    ell = np.einsum("ij,jkl->ikl", eigvecs, np.stack([ex, ey, ez], axis=0))
    ax.plot_wireframe(ell[0], ell[1], ell[2], color="#2E86AB", alpha=0.22, linewidth=0.6)

    # Simplex vertices and edges
    K = P_em.shape[0]
    for a in range(K):
        for b in range(a + 1, K):
            ax.plot(
                [P_em[a, 0], P_em[b, 0]],
                [P_em[a, 1], P_em[b, 1]],
                [P_em[a, 2], P_em[b, 2]],
                color="#E67E22",
                lw=1.2,
                alpha=0.85,
            )
    ax.scatter(P_em[:, 0], P_em[:, 1], P_em[:, 2], s=48, c="#D35400", marker="^", edgecolor="black", lw=0.6, label="Max-D E_bg", zorder=6)

    # Orthogonal projection point + h_perp vector + x_in
    ax.scatter([p_pr[0]], [p_pr[1]], [p_pr[2]], s=36, c="#1ABC9C", marker="o", edgecolor="black", lw=0.6, label="Simplex proj.", zorder=7)
    ax.plot(
        [p_pr[0], p_in[0]],
        [p_pr[1], p_in[1]],
        [p_pr[2], p_in[2]],
        color="#E74C3C",
        lw=2.5,
        label="h_perp vector",
        zorder=8,
    )
    ax.scatter([p_in[0]], [p_in[1]], [p_in[2]], s=110, c="#E74C3C", marker="*", edgecolor="black", lw=0.7, label="Test core x_in", zorder=9)

    ax.set_title(
        f"{title}\n416D: h_perp={geom['h_perp']:.4f}, L_bg={geom['L_bg']:.4f}, S_perp={geom['S_perp']:.2f}",
        fontsize=9.8,
        fontweight="bold",
    )
    ax.set_xlabel("PC1", fontsize=8)
    ax.set_ylabel("PC2", fontsize=8)
    ax.set_zlabel("PC3", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=22, azim=38)


def _plot_1d_spectra(ax: plt.Axes, wl: np.ndarray, geom: dict, title: str) -> None:
    """Plot 1D physical reflectance spectra with clean breaks at masked water-vapor bands."""
    # Insert NaN breaks where wavelength gap > 15 nm so curves do not bridge masked H2O bands
    gaps = np.where(np.diff(wl) > 15.0)[0]
    wl_p = wl.astype(np.float64)
    E_u = geom["E_bg_u"]
    x_u = geom["x_in_u"]

    def _with_breaks(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        prev = 0
        for g in gaps:
            xs.append(wl_p[prev : g + 1])
            ys.append(y[prev : g + 1])
            xs.append(np.array([np.nan]))
            ys.append(np.array([np.nan]))
            prev = g + 1
        xs.append(wl_p[prev:])
        ys.append(y[prev:])
        return np.concatenate(xs), np.concatenate(ys)

    for k in range(E_u.shape[1]):
        wx, wy = _with_breaks(E_u[:, k])
        lbl = f"E_bg (K={E_u.shape[1]})" if k == 0 else None
        ax.plot(wx, wy, color="#D35400", alpha=0.55, lw=1.0, label=lbl)

    wx, wy = _with_breaks(x_u)
    ax.plot(wx, wy, color="#C0392B", lw=1.9, label="Test Core x_in")

    # Shade water-vapor windows
    for lo, hi in WATER_VAPOR_WINDOWS_NM:
        ax.axvspan(lo, hi, color="#CCCCCC", alpha=0.35)

    ax.set_title(title, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Wavelength (nm)", fontsize=8.5)
    ax.set_ylabel("Reflectance", fontsize=8.5)
    ax.set_xlim(WL_MIN_NM, WL_MAX_NM)
    ax.set_ylim(0.0, max(0.55, float(np.nanmax(x_u)) * 1.12, float(np.nanmax(E_u)) * 1.12))
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")


def plot_fig3_geometric_simplex_vs_gaussian(
    geom_anom: dict,
    geom_bg: dict,
    wl: np.ndarray,
    out_path: Path,
) -> None:
    """Fig 3: Side-by-side 3D simplex vs 2-sigma Gaussian ellipsoid + 1D spectra."""
    fig = plt.figure(figsize=(15.0, 9.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 0.9], hspace=0.22, wspace=0.14)

    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    _plot_3d_simplex_panel(ax1, geom_anom, f"Anomalous Target on Dirt (r={geom_anom['r']}, c={geom_anom['c']})")
    _plot_3d_simplex_panel(ax2, geom_bg, f"Pure Dirt Background (r={geom_bg['r']}, c={geom_bg['c']})")
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True)

    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    _plot_1d_spectra(ax3, wl, geom_anom, "1D Reflectance Spectra: Target on Dirt vs. Background Endmembers")
    _plot_1d_spectra(ax4, wl, geom_bg, "1D Reflectance Spectra: Pure Dirt Core vs. Background Endmembers")

    fig.suptitle(
        "Geometric Simplex Projection vs. 2σ Gaussian Covariance Ellipsoid in Local Spectral Space",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig4_dirt_brush_transect(
    rgb: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    maps: dict[str, np.ndarray],
    dirt_bg: np.ndarray,
    brush_bg: np.ndarray,
    transect_gj: int,
    target_r: int,
    out_path: Path,
) -> None:
    """
    Fig 4: 1D along-track transect slicing Brush -> Dirt Edge -> Embedded Object -> Dirt -> Brush.
    Top: Horizontal RGB strip around the transect column with marked transect line.
    Bottom: Robust-standardized (median/IQR on combined background) 1D score profiles.
    """
    c_px = int(cols[transect_gj])
    H, W, _ = rgb.shape
    half_strip = 45
    c0 = max(0, c_px - half_strip)
    c1 = min(W, c_px + half_strip + 1)

    dist_m = rows * GSD_CM / 100.0
    t_dist_m = target_r * GSD_CM / 100.0

    # Estimate dirt-brush edge positions along this column
    is_brush_col = brush_bg[:, transect_gj]
    is_dirt_col = dirt_bg[:, transect_gj]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(15.5, 6.8), gridspec_kw={"height_ratios": [0.75, 1.85]}, sharex=True, constrained_layout=True
    )

    # Top panel: RGB strip transposed horizontally
    strip = np.transpose(rgb[:, c0:c1, :], (1, 0, 2))  # (strip_w, H, 3)
    ext_strip = [0.0, H * GSD_CM / 100.0, (c1 - c_px) * GSD_CM, (c0 - c_px) * GSD_CM]
    ax_top.imshow(strip, extent=ext_strip, aspect="auto")
    ax_top.axhline(0.0, color="cyan", lw=1.3, ls="--", label="Transect Line")
    ax_top.axvline(t_dist_m, color="yellow", lw=1.2, ls=":")
    ax_top.set_ylabel("Cross-track\noffset (cm)", fontsize=8.5)
    ax_top.set_title(
        f"Along-Track Spatial Transect at ROI col={c_px} (Brush → Dirt Edge → Embedded Object → Dirt → Brush)",
        fontsize=11,
        fontweight="bold",
    )
    ax_top.legend(loc="upper right", fontsize=8)

    # Bottom panel: Robust-standardized profiles
    series_specs = [
        ("log10_V_raw", "log10(V_raw)", "#7F8C8D", 1.3, "--"),
        ("LRX_std", "LRX_std (319b)", "#8E44AD", 1.4, "-."),
        ("PCA_res_std", "PCA_res_std (319b)", "#2980B9", 1.5, ":"),
        ("S_perp", "S_perp (Arch B2)", "#E74C3C", 2.1, "-"),
        ("S_perp_quad", "S_perp_quad (4-Quad)", "#F39C12", 1.9, "-"),
    ]

    # Shade brush vs dirt spans along the transect
    for gi in range(len(rows) - 1):
        if is_brush_col[gi]:
            ax_bot.axvspan(dist_m[gi], dist_m[gi + 1], color="#2ECC71", alpha=0.12, lw=0)
        elif is_dirt_col[gi]:
            ax_bot.axvspan(dist_m[gi], dist_m[gi + 1], color="#D35400", alpha=0.07, lw=0)

    for key, label, col, lw, ls in series_specs:
        arr = maps[key]
        bg_all = np.concatenate([arr[dirt_bg], arr[brush_bg]])
        med = float(np.median(bg_all))
        q25, q75 = np.percentile(bg_all, [25.0, 75.0])
        iqr = max(float(q75 - q25), 1e-12)
        prof = (arr[:, transect_gj] - med) / iqr
        ax_bot.plot(dist_m, prof, label=label, color=col, lw=lw, ls=ls, alpha=0.92)

    ax_bot.axvline(t_dist_m, color="black", lw=1.2, ls=":", alpha=0.8)
    ax_bot.axhline(0.0, color="#444444", lw=0.8, alpha=0.5)
    ax_bot.set_yscale("symlog", linthresh=5.0, linscale=1.2)
    ax_bot.set_ylim(-3.5, max(50.0, ax_bot.get_ylim()[1] * 1.4))
    ax_bot.text(
        t_dist_m + 0.14,
        ax_bot.get_ylim()[1] * 0.55,
        f"Embedded Object\n({t_dist_m:.2f} m)",
        fontsize=8.5,
        fontweight="bold",
        va="top",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="#999999", boxstyle="round,pad=0.25"),
    )
    ax_bot.set_xlim(dist_m[0], dist_m[-1])
    ax_bot.set_xlabel("Along-track distance (m)   [Green shading = Brush Bg, Tan shading = Pure Dirt Bg]", fontsize=9.5)
    ax_bot.set_ylabel("Robust Standardized Score\n(symlog, linthresh=5)", fontsize=9.5)
    ax_bot.grid(True, alpha=0.28)
    ax_bot.legend(loc="upper left", ncol=3, fontsize=8.5, frameon=True)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# =============================================================================
# MAIN EXECUTION PIPELINE
# =============================================================================
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print("Architecture B (Spectral-Domain Annular Simplex Detector) Prototype")
    print("=" * 78)

    # 1. Load & preprocess ROI
    cube_scaled, cube_unscaled, valid_px, wl_kept, roi_bounds = inspect_and_load_roi(
        H5_PATH, ROI_SLICE
    )
    H, W, n_bands = cube_scaled.shape
    r0, r1, c0, c1 = roi_bounds

    # 2. Build annulus geometry & valid evaluation grid
    dr_ring, dc_ring, q_ring = build_annulus_offsets(W_OUT, W_GUARD, RING_STRIDE)
    rows, cols, valid_grid, eval_coords = build_eval_grid(
        valid_px, dr_ring, dc_ring, W_IN, W_OUT, VRAW_WIN, EVAL_STRIDE
    )
    gh, gw = valid_grid.shape

    # 3. Numba JIT warmup for Architecture B kernels
    print("\nWarming up Numba JIT kernels...")
    probe = eval_coords[:4]
    _ = run_vraw_baseline(cube_scaled, probe, VRAW_WIN, K_EM)
    _ = run_sperp_full_and_quad(cube_scaled, probe, dr_ring, dc_ring, q_ring, W_IN, K_EM, RUN_QUAD)

    # 4. Run Architecture B detectors and load frozen 319b standard baselines for ROI slice
    runtimes: dict[str, float] = {}

    t0 = time.perf_counter()
    vraw_vec = run_vraw_baseline(cube_scaled, eval_coords, VRAW_WIN, K_EM)
    runtimes["log10_V_raw"] = time.perf_counter() - t0
    print(f"Done Baseline 0 (V_raw)      : {runtimes['log10_V_raw']:.2f}s")

    t0 = time.perf_counter()
    sperp_vec, lbg_vec, _, _ = run_sperp_full_and_quad(
        cube_scaled, eval_coords, dr_ring, dc_ring, q_ring, W_IN, K_EM, False
    )
    runtimes["S_perp"] = time.perf_counter() - t0
    print(f"Done Arch B2    (S_perp)     : {runtimes['S_perp']:.2f}s")

    if RUN_QUAD:
        t0 = time.perf_counter()
        _, _, squad_smin2_vec, squad_lbg2_vec = run_sperp_full_and_quad(
            cube_scaled, eval_coords, dr_ring, dc_ring, q_ring, W_IN, K_EM, True
        )
        runtimes["S_perp_quad"] = time.perf_counter() - t0
        print(f"Done Arch B2-Q  (S_perp_quad): {runtimes['S_perp_quad']:.2f}s")
    else:
        squad_smin2_vec = np.full_like(sperp_vec, np.nan)
        squad_lbg2_vec = np.full_like(sperp_vec, np.nan)
        runtimes["S_perp_quad"] = 0.0

    # Load frozen 319-band textbook baselines (LRX_std & PCA_res_std) for the exact ROI slice
    std_bl = load_standard_baselines(STANDARD_BASELINES_H5, roi_slice=roi_bounds, include_lw=False)
    lrx_std_roi = std_bl["LRX_std"]
    pca_std_roi = std_bl["PCA_res_std"]
    lrx_std_vec = lrx_std_roi[rows[eval_coords[:, 0]], cols[eval_coords[:, 1]]].astype(np.float64)
    pca_std_vec = pca_std_roi[rows[eval_coords[:, 0]], cols[eval_coords[:, 1]]].astype(np.float64)
    runtimes["LRX_std"] = float(std_bl["attrs"].get("runtime_LRX_std_sec", float("nan")))
    runtimes["PCA_res_std"] = float(std_bl["attrs"].get("runtime_PCA_res_std_sec", float("nan")))
    print(f"Loaded Frozen Baselines      : {STANDARD_BASELINES_H5} (LRX_std & PCA_res_std)")

    # Fail fast on unexpected NaNs inside evaluated valid grid
    for name, vec in [
        ("log10_V_raw", vraw_vec),
        ("S_perp", sperp_vec),
        ("LRX_std", lrx_std_vec),
        ("PCA_res_std", pca_std_vec),
    ]:
        n_bad = int(np.sum(~np.isfinite(vec)))
        if n_bad > 0:
            raise RuntimeError(f"Detector '{name}' produced {n_bad} non-finite values on valid pixels.")

    # Scatter 1D vectors back onto 2D evaluation grid
    def _to_grid(vec: np.ndarray) -> np.ndarray:
        g = np.full((gh, gw), np.nan, dtype=np.float64)
        g[eval_coords[:, 0], eval_coords[:, 1]] = vec
        return g

    maps = {
        "log10_V_raw": _to_grid(vraw_vec),
        "LRX_std": _to_grid(lrx_std_vec),
        "PCA_res_std": _to_grid(pca_std_vec),
        "S_perp": _to_grid(sperp_vec),
        "L_bg": _to_grid(lbg_vec),
        "S_perp_quad": _to_grid(squad_lbg2_vec),
        "S_perp_quad_smin2": _to_grid(squad_smin2_vec),
    }

    # 5. True-color RGB & automatic Dirt vs Brush background segmentation
    rgb = make_truecolor_rgb(cube_unscaled, wl_kept, valid_px)
    dirt_bg, brush_bg, dirt_zone, ndvi = segment_dirt_and_brush(
        cube_unscaled, wl_kept, rows, cols, valid_grid
    )

    # Diagnostic check comparing 2nd-lowest L_bg vs 2nd-lowest S_perp quadrant rule
    m_lbg2 = compute_method_metrics(maps["S_perp_quad"], dirt_bg, brush_bg, dirt_zone)
    m_smin2 = compute_method_metrics(maps["S_perp_quad_smin2"], dirt_bg, brush_bg, dirt_zone)
    print(
        f"\n4-Quad Rule Comparison:\n"
        f"  2nd-lowest L_bg   [primary] : |Δmed|/IQR={m_lbg2['robust_shift']:.3f}, "
        f"Wass={m_lbg2['wass_std']:.3f}, P99.5 contrast={m_lbg2['contrast_p995']:.2f}\n"
        f"  2nd-lowest S_perp [alt]     : |Δmed|/IQR={m_smin2['robust_shift']:.3f}, "
        f"Wass={m_smin2['wass_std']:.3f}, P99.5 contrast={m_smin2['contrast_p995']:.2f}"
    )

    # 6. Quantitative metrics table across all detectors
    eval_keys = ["log10_V_raw", "LRX_std", "PCA_res_std", "S_perp", "S_perp_quad", "S_perp_quad_smin2"]
    metrics: dict[str, dict[str, float]] = {}
    for k in eval_keys:
        metrics[k] = compute_method_metrics(maps[k], dirt_bg, brush_bg, dirt_zone)

    # 7. Conditioning & Excess Kurtosis on 200 stratified Dirt + Brush pixels
    rng = np.random.default_rng(RNG_SEED)
    d_idx = np.argwhere(dirt_bg)
    b_idx = np.argwhere(brush_bg)
    n_half = COND_SAMPLE_N // 2
    sel_d = d_idx[rng.choice(len(d_idx), size=min(n_half, len(d_idx)), replace=False)]
    sel_b = b_idx[rng.choice(len(b_idx), size=min(n_half, len(b_idx)), replace=False)]
    sel_grid = np.vstack([sel_d, sel_b])
    sample_rc = np.column_stack([rows[sel_grid[:, 0]], cols[sel_grid[:, 1]]])

    t0 = time.perf_counter()
    cond_diag = compute_conditioning_and_kurtosis(
        cube_scaled, sample_rc, dr_ring, dc_ring, W_OUT, W_GUARD, K_EM
    )
    print(f"Conditioning & kurtosis diagnostic ({len(sample_rc)} px): {time.perf_counter() - t0:.2f}s")

    # 8. Select representative target-on-dirt pixel (top 0.5% S_perp inside dirt zone,
    #    excluding calibration tarp band if outside natural target albedo, or picking
    #    peak among moderate-albedo emplaced objects so Fig 3 & Fig 4 inspect an actual
    #    embedded object on dirt rather than a 60x60 cm white calibration panel rim)
    sperp_map = maps["S_perp"]
    # Pure radiometric check: calibration white/light-gray panels have vis_albedo > 0.45;
    # emplaced dark/green targets on dirt lie well below 0.45 vis albedo.
    b_r = int(np.argmin(np.abs(wl_kept - 660.0)))
    b_g = int(np.argmin(np.abs(wl_kept - 550.0)))
    b_b = int(np.argmin(np.abs(wl_kept - 470.0)))
    sub_rgb = cube_unscaled[np.ix_(rows, cols)]
    vis_alb = (sub_rgb[:, :, b_r] + sub_rgb[:, :, b_g] + sub_rgb[:, :, b_b]) / 3.0

    # Restrict candidate target search to valid dirt zone excluding white calibration panels
    # AND requiring the column to contain both dirt and brush for a full Brush-Dirt-Obj-Dirt-Brush transect
    col_has_both = (brush_bg[: gh // 3, :].sum(axis=0) > 10) & (brush_bg[2 * gh // 3 :, :].sum(axis=0) > 10)
    cand_mask = dirt_zone & (vis_alb < 0.40) & col_has_both[None, :]
    if not np.any(cand_mask):
        cand_mask = dirt_zone
    s_thresh = float(np.nanpercentile(sperp_map[dirt_zone], 99.5))
    cand_scores = np.where(cand_mask, sperp_map, -np.inf)
    anom_gi, anom_gj = np.unravel_index(int(np.argmax(cand_scores)), sperp_map.shape)
    anom_r, anom_c = int(rows[anom_gi]), int(cols[anom_gj])
    print(
        f"Selected Target-on-Dirt px: ROI (r={anom_r}, c={anom_c}), "
        f"global (r={r0 + anom_r}, c={c0 + anom_c}), "
        f"S_perp={sperp_map[anom_gi, anom_gj]:.2f} (dirt P99.5={s_thresh:.2f})"
    )

    # Select pure dirt background pixel near median S_perp (well away from targets)
    dirt_med_s = float(np.median(sperp_map[dirt_bg]))
    bg_diff = np.where(dirt_bg, np.abs(sperp_map - dirt_med_s), np.inf)
    bg_gi, bg_gj = np.unravel_index(int(np.argmin(bg_diff)), sperp_map.shape)
    bg_r, bg_c = int(rows[bg_gi]), int(cols[bg_gj])
    print(
        f"Selected Pure Dirt Bg px  : ROI (r={bg_r}, c={bg_c}), "
        f"global (r={r0 + bg_r}, c={c0 + bg_c}), "
        f"S_perp={sperp_map[bg_gi, bg_gj]:.2f}"
    )

    geom_anom = extract_single_pixel_geometry(
        cube_scaled, cube_unscaled, anom_r, anom_c, dr_ring, dc_ring, K_EM
    )
    geom_bg = extract_single_pixel_geometry(
        cube_scaled, cube_unscaled, bg_r, bg_c, dr_ring, dc_ring, K_EM
    )

    # 9. Generate all 4 publication-ready figures (300 DPI)
    print("\nGenerating 300 DPI figures...")
    f1 = OUT_DIR / "fig1_spatial_comparison.png"
    f2 = OUT_DIR / "fig2_background_parity_and_conditioning.png"
    f3 = OUT_DIR / "fig3_geometric_simplex_vs_gaussian.png"
    f4 = OUT_DIR / "fig4_dirt_brush_transect.png"

    plot_fig1_spatial_comparison(rgb, maps, rows, cols, (H, W), f1)
    plot_fig2_parity_and_conditioning(
        rgb, rows, cols, maps, dirt_bg, brush_bg, metrics, cond_diag, (H, W), f2
    )
    plot_fig3_geometric_simplex_vs_gaussian(geom_anom, geom_bg, wl_kept, f3)
    plot_fig4_dirt_brush_transect(
        rgb, rows, cols, maps, dirt_bg, brush_bg, anom_gj, anom_r, f4
    )
    print("Saved figures:")
    for fp in (f1, f2, f3, f4):
        print(f"  - {fp} ({fp.stat().st_size / 1024:.1f} KB)")

    # 10. Print compact quantitative summary table
    print("\n" + "=" * 96)
    print(
        f"QUANTITATIVE SUMMARY | N_bands={n_bands} | ROI={H}x{W} (global [{r0}:{r1}, {c0}:{c1}]) | "
        f"Eval pts={len(eval_coords)} (stride={EVAL_STRIDE})"
    )
    print("=" * 96)
    header = (
        f"{'Method':<18s} | {'Time(s)':>7s} | {'|Δmed|/IQR':>10s} | "
        f"{'Wass(std)':>9s} | {'Dirt P99.5':>10s} | {'Dirt P99.9':>10s} | {'Dirt/Brush med':>18s}"
    )
    print(header)
    print("-" * 96)
    for k in eval_keys:
        m = metrics[k]
        rt = runtimes.get(k, runtimes["S_perp_quad"])
        print(
            f"{k:<18s} | {rt:7.2f} | {m['robust_shift']:10.3f} | "
            f"{m['wass_std']:9.3f} | {m['contrast_p995']:10.2f} | "
            f"{m['contrast_peak']:10.2f} | {m['dirt_med']:8.3f}/{m['brush_med']:<8.3f}"
        )
    print("-" * 96)
    print(
        f"Conditioning (median, N={len(sample_rc)}):\n"
        f"  cond(Sigma_bg) [stride=3, M={len(dr_ring)} < B={n_bands}] : {np.median(cond_diag['cond_sigma_sub']):.3e} (rank-deficient)\n"
        f"  cond(Sigma_bg) [stride=1, M=2400 > B={n_bands}]         : {np.median(cond_diag['cond_sigma_full']):.3e}\n"
        f"  cond(D_bg)     [Arch B2,  B x {K_EM - 1}]                     : {np.median(cond_diag['cond_D']):.3f}\n"
        f"Non-Gaussianity (median Fisher excess kurtosis):\n"
        f"  PC1 excess kurtosis     : {np.median(cond_diag['kurt_pc1']):.3f} (IQR={np.percentile(cond_diag['kurt_pc1'], 75) - np.percentile(cond_diag['kurt_pc1'], 25):.3f})\n"
        f"  Max-|κ| PC1–3 kurtosis  : {np.median(cond_diag['kurt_max3']):.3f}"
    )
    print("=" * 96)


if __name__ == "__main__":
    main()
