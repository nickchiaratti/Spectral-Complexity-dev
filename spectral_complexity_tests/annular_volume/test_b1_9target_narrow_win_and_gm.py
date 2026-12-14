"""
9-Target Narrow W_in Sweep & Geometric Mean Spatial Filter Diagnostic (B1-Direct)
=================================================================================
Full-resolution (EVAL_STRIDE = 1, 1 cm GSD) diagnostic evaluating:
  1. Part 1 — Localization and physical extent verification of the 9-target 3x3
     grid (~11.9 x 6.4 cm primary targets) on the central dirt sub-ROI
     [1970:2490, 90:615] using full-strip R_LRX_lit + local spectral contrast.
  2. Part 2 — Narrow inner-window sweep W_in in {9, 11, 13, 15, 17, 19}
     (t_guard = 5, Regime B budget-capped sparse 4-bar & Regime C full 4-bar),
     extracting both along-track (row) and cross-track (col) 1D profiles,
     Centroid Z, Pk/C, anisotropic FWHMs, and 2D centroid localization error
     aggregated across all N = 9 targets.
  3. Part 3 — Strictly mask-aware log-space Geometric Mean spatial filtering
     (BoxGM 5/9/13 and GaussGM sigma=2/3/4, >= 85% valid kernel weight) on both
     the 9-target dirt ensemble (W_in_best and W_in=17) and the precomputed
     full-strip 77.1 m `archB1_3em_fullstrip_results.h5` dataset (zero recompute).
  4. Part 4 — Three publication-ready 300 DPI diagnostic figures and console tables.
"""

from __future__ import annotations

import os
import sys
import math
import time
from pathlib import Path

# Prevent OpenMP duplicate-library abort and BLAS oversubscription on Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import torch
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.stats import wasserstein_distance

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Reuse verified GPU Vol_5^{3EM} (n*=5) kernel, 319-band clean mask, and 4-bar builders
from hyspex_band_mask import EXPECTED_CLEAN_BANDS, get_hyspex_clean_band_mask
from run_archB1_3em_fullstrip import (
    B1_EPS,
    CAL_PANEL_R_HI,
    CAL_PANEL_R_LO,
    DIRT_R_NORTH,
    DIRT_R_SOUTH,
    GSD_CM,
    H5_PATH,
    MIN_VALID_FRAC_IN,
    MIN_VALID_FRAC_OMEGA,
    N_STAR,
    SAT_THRESH,
    T_GUARD,
    TRANSITION_HALF_PX,
    build_4bar_stencil,
    build_dense_square_stencil,
    gpu_vol3em_stencil,
    inspect_h5_metadata,
    load_rows_scaled,
    resolve_regime_nbar,
)


# =============================================================================
# TOP-OF-FILE CONFIGURATION
# =============================================================================
FULLSTRIP_H5 = SCRIPT_DIR / "archB1_3em_outputs_319b" / "archB1_3em_fullstrip_results_319b.h5"
OUT_DIR = SCRIPT_DIR / "archB1_9target_gm_outputs_319b"

# Dirt sub-ROI encompassing the full 3x3 grid of primary targets (520 x 525 px)
SUB_ROI: tuple[int, int, int, int] = (1970, 2490, 90, 615)
# Halo padding around SUB_ROI so max W_in=19 (g=15) + max GaussGM_s4 (radius=12) = 27 <= 30 px
# has 100% unclipped support across the entire sub-ROI without border artifacts
LOAD_HALO_PX = 30

# User-supplied ground-truth coordinates in rotated display convention (x = row, y = 664 - col)
FULL_STRIP_WIDTH = 665
PRIMARY_TARGETS_USER_XY: list[tuple[str, int, int]] = [
    ("T1", 2108, 140),  # East-North -> HDF5 (2108, 524)
    ("T2", 2233, 123),  # East-Mid   -> HDF5 (2233, 541)
    ("T3", 2389, 122),  # East-South -> HDF5 (2389, 542)
    ("T4", 2115, 314),  # Ctr-North  -> HDF5 (2115, 350)
    ("T5", 2232, 310),  # Ctr-Mid    -> HDF5 (2232, 354)
    ("T6", 2393, 297),  # Ctr-South  -> HDF5 (2393, 367)
    ("T7", 2149, 472),  # West-North -> HDF5 (2149, 192)
    ("T8", 2262, 467),  # West-Mid   -> HDF5 (2262, 197)
    ("T9", 2407, 462),  # West-South -> HDF5 (2407, 202)
]
LARGER_DIRT_USER_XY: list[tuple[str, int, int]] = [
    ("L1", 2499, 94),   # -> HDF5 (2499, 570)
    ("L2", 2496, 175),  # -> HDF5 (2496, 489)
    ("L3", 2499, 228),  # -> HDF5 (2499, 436)
    ("L4", 2503, 304),  # -> HDF5 (2503, 360)
    ("L5", 2502, 383),  # -> HDF5 (2502, 281)
]
CAL_PANELS_USER_XY: list[tuple[str, int, int]] = [
    ("Panel_20pct", 2712, 98),   # -> HDF5 (2712, 566)
    ("Panel_80pct", 2733, 275),  # -> HDF5 (2733, 389)
]
BRUSH_TARGETS_USER_XY: list[tuple[str, str, int, int]] = [
    ("BC1", "Confirmed Cylinder", 4942, 369),  # -> HDF5 (4942, 295)
    ("BU1", "Unconfirmed Brush", 3946, 227),   # -> HDF5 (3946, 437)
    ("BU2", "Unconfirmed Brush", 3956, 280),   # -> HDF5 (3956, 384)
    ("BU3", "Unconfirmed Brush", 4878, 201),   # -> HDF5 (4878, 463)
    ("BU4", "Unconfirmed Brush", 5133, 184),   # -> HDF5 (5133, 480)
]


def user_xy_to_h5_rc(x: int, y: int, full_w: int = FULL_STRIP_WIDTH) -> tuple[int, int]:
    """Convert user rotated display (x, y) coordinates to HDF5 (row, col) = (x, W - 1 - y)."""
    return int(x), int((full_w - 1) - y)


SEARCH_HALF_PX = 12            # +/-12 px local refinement around exact verified ground-truth coords
MIN_CORE_AREA_PX = 6           # Minimum contiguous core (>50% peak) area to accept target
MIN_TARGET_SEP_PX = 80.0       # Minimum pairwise Euclidean separation across T1..T9

# Narrow W_in sweep parameters
WIN_LIST = (9, 11, 13, 15, 17, 19)
REGIMES_SWEEP = ("B", "C")     # Regime B (budget sparse) & Regime C (full unthinned bars)
CLEAN_DIRT_EXCLUSION_PX = 30   # +/-30 px exclusion buffer around each localized target
SWATH_EROSION_SUB_PX = 16      # Erosion from valid swath border for clean-dirt stats

# Profile & metric windows
PROF_HALF_PX = 25              # +/-25 cm 1D profiles (51 px long)
LOCAL_PEAK_HALF_PX = 12        # +/-12 px local search window for Pk/C and 2D localization error

# Geometric Mean spatial filter suite (strict >= 85% valid kernel weight requirement)
GM_MIN_VALID_WEIGHT = 0.85
GM_FLOOR = 1e-12
GM_FILTERS: list[tuple[str, str, float]] = [
    ("Raw", "raw", 0.0),
    ("BoxGM_5", "box", 5.0),
    ("BoxGM_9", "box", 9.0),
    ("BoxGM_13", "box", 13.0),
    ("GaussGM_s2", "gauss", 2.0),
    ("GaussGM_s3", "gauss", 3.0),
    ("GaussGM_s4", "gauss", 4.0),
]


# =============================================================================
# MASK-AWARE GEOMETRIC MEAN SPATIAL FILTER (EXACT SEPARABLE LOG-SPACE)
# =============================================================================
def apply_geometric_mean_filter(
    arr: np.ndarray,
    kind: str,
    param: float,
    valid_override: np.ndarray | None = None,
    min_valid_weight: float = GM_MIN_VALID_WEIGHT,
) -> np.ndarray:
    """
    Strictly mask-aware log-space geometric mean spatial filter:
        S_gm(r, c) = exp( sum(w * m * ln(max(S, 1e-12))) / sum(w * m) )
    requiring sum(w * m) >= min_valid_weight (default 0.85) of unit-sum kernel weight,
    else NaN. Never interpolates across NaN/nodata voids.
    """
    arr_f64 = np.asarray(arr, dtype=np.float64)
    m = np.isfinite(arr_f64) & (arr_f64 > 0.0)
    if valid_override is not None:
        m = m & valid_override

    if kind == "raw":
        out = np.where(m, arr_f64, np.nan)
        return out.astype(np.float32)

    if kind == "box":
        k = int(round(param))
        if k % 2 != 1 or k < 3:
            raise ValueError(f"BoxGM kernel size must be odd >= 3, got {k}")
        w1d = np.full(k, 1.0 / float(k), dtype=np.float64)
    elif kind == "gauss":
        sigma = float(param)
        if sigma <= 0.0:
            raise ValueError(f"GaussGM sigma must be > 0, got {sigma}")
        rad = int(math.ceil(3.0 * sigma))
        x = np.arange(-rad, rad + 1, dtype=np.float64)
        w1d = np.exp(-0.5 * (x / sigma) ** 2)
        w1d /= np.sum(w1d)
    else:
        raise ValueError(f"Unsupported GM filter kind: '{kind}'")

    log_masked = np.zeros_like(arr_f64, dtype=np.float64)
    log_masked[m] = np.log(np.maximum(arr_f64[m], GM_FLOOR))
    mask_f64 = m.astype(np.float64)

    # Exact separable 2D convolution (constant=0.0 outside image boundary so border weight drops naturally)
    num = ndimage.convolve1d(
        ndimage.convolve1d(log_masked, w1d, axis=0, mode="constant", cval=0.0),
        w1d, axis=1, mode="constant", cval=0.0,
    )
    den = ndimage.convolve1d(
        ndimage.convolve1d(mask_f64, w1d, axis=0, mode="constant", cval=0.0),
        w1d, axis=1, mode="constant", cval=0.0,
    )

    ok = den >= min_valid_weight
    out = np.full(arr_f64.shape, np.nan, dtype=np.float64)
    out[ok] = np.exp(num[ok] / den[ok])
    return out.astype(np.float32)


# =============================================================================
# PART 1: 9-TARGET 3x3 GRID LOCALIZATION & EXTENT VERIFICATION
# =============================================================================
def localize_nine_targets(
    cube_s_pad: np.ndarray,
    valid_pad: np.ndarray,
    sat_pad: np.ndarray,
    fullstrip_h5: Path,
    sub_roi: tuple[int, int, int, int],
    halo: int,
    meta: dict,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """
    Locate all 9 primary targets (T1..T9) within +/-SEARCH_HALF_PX of the 3x3 grid
    priors using R_LRX_lit (from archB1_3em_fullstrip_results.h5) combined with
    local spectral Euclidean contrast vs. median dirt spectrum.
    Fails fast if fewer than 9 distinct valid targets are found.
    """
    r0, r1, c0, c1 = sub_roi
    ld_r0, ld_r1 = r0 - halo, r1 + halo
    ld_c0, ld_c1 = c0 - halo, c1 + halo
    sub_h, sub_w = r1 - r0, c1 - c0

    if not fullstrip_h5.exists():
        raise FileNotFoundError(f"Full-strip results HDF5 not found: {fullstrip_h5}")

    with h5py.File(fullstrip_h5, "r") as hf:
        required_keys = (
            "maps/R_LRX_lit",
            "maps/B1_direct_budget",
            "masks/valid_mask",
            "masks/saturation_mask",
            "masks/regime_mask",
            "masks/truecolor_rgb",
            "masks/ndvi",
        )
        for rk in required_keys:
            if rk not in hf:
                raise KeyError(f"Missing required dataset '{rk}' in {fullstrip_h5}")
        rx_sub = hf["maps/R_LRX_lit"][r0:r1, c0:c1].astype(np.float64)
        ndvi_sub = hf["masks/ndvi"][r0:r1, c0:c1].astype(np.float64)
        rgb_sub = hf["masks/truecolor_rgb"][r0:r1, c0:c1].copy()

    # Slice central SUB_ROI from padded cube for spectral-contrast map
    cube_sub = cube_s_pad[:, halo : halo + sub_h, halo : halo + sub_w]
    valid_sub = valid_pad[halo : halo + sub_h, halo : halo + sub_w]
    sat_sub = sat_pad[halo : halo + sub_h, halo : halo + sub_w]

    # Preliminary clean dirt pixels (excluding +/-28 px around all 9 primary + 5 larger dirt targets)
    full_w = int(meta["full_w"])
    rr_s, cc_s = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
    away_priors = np.ones((sub_h, sub_w), dtype=bool)
    for _, ux, uy in PRIMARY_TARGETS_USER_XY:
        pr, pc = user_xy_to_h5_rc(ux, uy, full_w)
        away_priors &= (np.abs(rr_s - pr) > 28) | (np.abs(cc_s - pc) > 28)
    for _, ux, uy in LARGER_DIRT_USER_XY:
        lr, lc = user_xy_to_h5_rc(ux, uy, full_w)
        away_priors &= (np.abs(rr_s - lr) > 35) | (np.abs(cc_s - lc) > 35)
    prelim_dirt = valid_sub & (~sat_sub) & (ndvi_sub < 0.18) & away_priors
    if int(prelim_dirt.sum()) < 5000:
        raise RuntimeError(f"Insufficient preliminary dirt pixels in sub-ROI: {int(prelim_dirt.sum())}")

    med_dirt_spec = np.median(cube_sub[:, prelim_dirt], axis=1).astype(np.float64)  # (B,)
    diff_sub = cube_sub.astype(np.float64) - med_dirt_spec[:, None, None]
    spec_dist = np.where(valid_sub, np.linalg.norm(diff_sub, axis=0), np.nan)

    # Robustly standardize both R_LRX_lit and spectral distance on preliminary clean dirt
    def _rob_z(arr2d: np.ndarray, bg_mask: np.ndarray) -> np.ndarray:
        vals = arr2d[bg_mask & np.isfinite(arr2d)]
        if vals.size < 100:
            raise RuntimeError("Insufficient valid background values for robust standardization.")
        med = float(np.median(vals))
        iqr = max(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 1e-12)
        return (arr2d - med) / iqr

    z_rx = _rob_z(rx_sub, prelim_dirt)
    z_spec = _rob_z(spec_dist, prelim_dirt)

    # Joint localization score: combines R_LRX_lit and spectral contrast where both are finite;
    # near swath border where R_LRX_lit may lack 49x49 support, falls back only if valid_sub & z_spec is strong
    rx_fin = np.isfinite(z_rx)
    # Scale z_rx via log1p(max(0, z_rx)) so extreme Mahalanobis^2 spikes don't swamp spatial extent weighting
    z_rx_comp = np.where(rx_fin, np.log1p(np.maximum(z_rx, 0.0)) * 3.0, 0.0)
    z_spec_pos = np.where(valid_sub & np.isfinite(z_spec), np.maximum(z_spec, 0.0), 0.0)
    joint_score = np.where(valid_sub, np.where(rx_fin, z_rx_comp + z_spec_pos, z_spec_pos), np.nan)

    # Erode valid swath slightly (4 px) so swath-border noise cannot be chosen as a target peak
    swath_safe = ndimage.binary_erosion(valid_sub, structure=np.ones((3, 3)), iterations=4)

    targets: list[dict] = []
    for t_idx, (tid, ux, uy) in enumerate(PRIMARY_TARGETS_USER_XY, start=1):
        pr, pc = user_xy_to_h5_rc(ux, uy, full_w)
        pr_l = pr - r0
        pc_l = pc - c0
        wr0 = max(0, pr_l - SEARCH_HALF_PX)
        wr1 = min(sub_h, pr_l + SEARCH_HALF_PX + 1)
        wc0 = max(0, pc_l - SEARCH_HALF_PX)
        wc1 = min(sub_w, pc_l + SEARCH_HALF_PX + 1)

        win_joint = joint_score[wr0:wr1, wc0:wc1]
        win_rx = rx_sub[wr0:wr1, wc0:wc1]
        win_ok = swath_safe[wr0:wr1, wc0:wc1] & np.isfinite(win_joint)
        if not np.any(win_ok):
            raise RuntimeError(f"Target {tid} search box around ({pr}, {pc}) has no valid swath pixels.")

        # Mild 3x3 smoothing strictly for locating the contiguous target cluster peak (avoids 1-px glint)
        win_clean = np.where(win_ok, win_joint, 0.0)
        win_sm = ndimage.uniform_filter(win_clean, size=3, mode="constant", cval=0.0)
        win_sm = np.where(win_ok, win_sm, -np.inf)
        pk_lr, pk_lc = np.unravel_index(int(np.argmax(win_sm)), win_sm.shape)
        peak_val = float(win_joint[pk_lr, pk_lc])
        base_val = float(np.nanmedian(win_joint[win_ok]))
        if peak_val < base_val + 4.0:
            raise RuntimeError(
                f"Target {tid} near ({pr}, {pc}) failed detection threshold "
                f"(peak={peak_val:.2f}, base={base_val:.2f})."
            )

        # Extract contiguous target core (> 50% of local peak above baseline) containing (pk_lr, pk_lc)
        half_thr = base_val + 0.50 * (peak_val - base_val)
        above = win_ok & (win_joint >= half_thr)
        lbl, _ = ndimage.label(above, structure=np.ones((3, 3), dtype=int))
        core_lab = int(lbl[pk_lr, pk_lc])
        if core_lab == 0:
            raise RuntimeError(f"Target {tid} peak pixel not inside >50% core mask.")
        core_mask = lbl == core_lab
        core_pts = np.argwhere(core_mask)
        if len(core_pts) < MIN_CORE_AREA_PX:
            raise RuntimeError(
                f"Target {tid} near ({pr}, {pc}) core too small ({len(core_pts)} < {MIN_CORE_AREA_PX} px)."
            )

        # Intensity-weighted centroid of contiguous target core
        weights = np.maximum(win_joint[core_mask] - base_val, 1e-6)
        rc_w = float(np.sum(core_pts[:, 0] * weights) / np.sum(weights))
        cc_w = float(np.sum(core_pts[:, 1] * weights) / np.sum(weights))

        r_local_f = wr0 + rc_w
        c_local_f = wc0 + cc_w
        r_glob_f = r0 + r_local_f
        c_glob_f = c0 + c_local_f
        r_local_i = int(round(r_local_f))
        c_local_i = int(round(c_local_f))

        # Measure physical along-track (row) & cross-track (col) footprint extent from spectral contrast
        # within +/-15 px of the localized centroid (> 50% of local spectral-contrast peak)
        er0, er1 = max(0, r_local_i - 15), min(sub_h, r_local_i + 16)
        ec0, ec1 = max(0, c_local_i - 15), min(sub_w, c_local_i + 16)
        sp_patch = z_spec_pos[er0:er1, ec0:ec1]
        sp_pk = float(np.nanmax(sp_patch))
        sp_base = float(np.nanmedian(sp_patch))
        sp_above = sp_patch >= (sp_base + 0.50 * (sp_pk - sp_base))
        sp_lbl, _ = ndimage.label(sp_above, structure=np.ones((3, 3), dtype=int))
        ctr_er, ctr_ec = r_local_i - er0, c_local_i - ec0
        sp_lab = int(sp_lbl[ctr_er, ctr_ec])
        if sp_lab == 0:
            sp_lab = int(sp_lbl[np.unravel_index(int(np.argmax(sp_patch)), sp_patch.shape)])
        ext_pts = np.argwhere(sp_lbl == sp_lab)
        along_ext_px = int(ext_pts[:, 0].max() - ext_pts[:, 0].min() + 1)
        cross_ext_px = int(ext_pts[:, 1].max() - ext_pts[:, 1].min() + 1)

        targets.append({
            "id": tid,
            "user_xy": (ux, uy),
            "prior_r": pr,
            "prior_c": pc,
            "r_glob_f": r_glob_f,
            "c_glob_f": c_glob_f,
            "r_glob_i": int(round(r_glob_f)),
            "c_glob_i": int(round(c_glob_f)),
            "r_sub_f": r_local_f,
            "c_sub_f": c_local_f,
            "r_sub_i": r_local_i,
            "c_sub_i": c_local_i,
            "core_area_px": int(len(core_pts)),
            "along_ext_px": along_ext_px,
            "cross_ext_px": cross_ext_px,
            "rx_peak": float(np.nanmax(win_rx[core_mask])) if np.any(np.isfinite(win_rx[core_mask])) else float("nan"),
            "spec_z_peak": sp_pk,
            "any_sat_core": bool(np.any(sat_sub[wr0:wr1, wc0:wc1][core_mask])),
        })

    # Fail-fast verification: strictly 9 distinct targets
    if len(targets) != 9:
        raise RuntimeError(f"Expected 9 targets, localized {len(targets)}.")
    for i in range(9):
        for j in range(i + 1, 9):
            dist = math.hypot(
                targets[i]["r_glob_f"] - targets[j]["r_glob_f"],
                targets[i]["c_glob_f"] - targets[j]["c_glob_f"],
            )
            if dist < MIN_TARGET_SEP_PX:
                raise RuntimeError(
                    f"Duplicate/colliding target localization: {targets[i]['id']} and "
                    f"{targets[j]['id']} separated by only {dist:.1f} px (< {MIN_TARGET_SEP_PX} px)."
                )

    # Final clean dirt background mask inside SUB_ROI (excluding +/-30 px around all 9 targets,
    # +/-35 px around the 5 larger row~2500 objects, non-dirt, saturation, and swath border)
    swath_eroded = ndimage.binary_erosion(valid_sub, structure=np.ones((3, 3)), iterations=SWATH_EROSION_SUB_PX)
    clean_dirt_mask = swath_eroded & (~sat_sub) & (ndvi_sub < 0.18)
    for t in targets:
        clean_dirt_mask &= (
            (np.abs(rr_s - t["r_glob_i"]) > CLEAN_DIRT_EXCLUSION_PX)
            | (np.abs(cc_s - t["c_glob_i"]) > CLEAN_DIRT_EXCLUSION_PX)
        )
    for _, ux, uy in LARGER_DIRT_USER_XY:
        lr, lc = user_xy_to_h5_rc(ux, uy, full_w)
        clean_dirt_mask &= (np.abs(rr_s - lr) > 35) | (np.abs(cc_s - lc) > 35)
    if int(clean_dirt_mask.sum()) < 5000:
        raise RuntimeError(f"Clean dirt background mask too small: {int(clean_dirt_mask.sum())} px.")

    return targets, clean_dirt_mask, rgb_sub


# =============================================================================
# PART 2: 1D PROFILE, FWHM, & 2D TARGET METRIC EXTRACTION
# =============================================================================
def _measure_1d_fwhm_cm(prof: np.ndarray, baseline: float) -> float:
    """
    Measure FWHM (in px = cm at 1 cm GSD) at 50% above baseline to local peak along
    a 1D profile of length 2*PROF_HALF_PX + 1, using linear sub-pixel interpolation
    stepping outward from the peak. Returns NaN if profile does not drop below half-max.
    """
    if not np.all(np.isfinite(prof)):
        return float("nan")
    pk_idx = int(np.argmax(prof))
    pk_val = float(prof[pk_idx])
    if pk_val <= baseline + 1e-12:
        return float("nan")
    half = baseline + 0.5 * (pk_val - baseline)

    # Step left from peak
    left_x = float("nan")
    for i in range(pk_idx - 1, -1, -1):
        if prof[i] <= half:
            denom = float(prof[i + 1] - prof[i])
            frac = (half - float(prof[i])) / denom if abs(denom) > 1e-12 else 0.0
            left_x = float(i) + frac
            break

    # Step right from peak
    right_x = float("nan")
    n = prof.size
    for i in range(pk_idx + 1, n):
        if prof[i] <= half:
            denom = float(prof[i - 1] - prof[i])
            frac = (half - float(prof[i])) / denom if abs(denom) > 1e-12 else 0.0
            right_x = float(i) - frac
            break

    if not (math.isfinite(left_x) and math.isfinite(right_x)):
        return float("nan")
    return (right_x - left_x) * GSD_CM


def evaluate_map_on_nine_targets(
    score_map: np.ndarray,
    targets: list[dict],
    clean_dirt_mask: np.ndarray,
    raw_peaks_ref: list[float] | None = None,
) -> dict:
    """
    Evaluate a 2D score map (shape = SUB_ROI) across all N = 9 targets:
      - Clean dirt median & IQR
      - Per-target & ensemble Mean +/- SD of Centroid Z (3x3 mean at reference centroid),
        Pk/C (+/-12 px), Along-track & Cross-track FWHM (cm), 2D Localization Error (cm),
        and optional Peak Moat Pull-Down (filtered_peak / raw_peak).
      - Per-target & ensemble 1D along-track and cross-track standardized Z profiles (+/-25 cm).
      - Ensemble-averaged aligned 2D PSF (51 x 51 px, Z-score).
    """
    H, W = score_map.shape
    fin = np.isfinite(score_map)
    bg_vals = score_map[clean_dirt_mask & fin].astype(np.float64)
    if bg_vals.size < 1000:
        raise RuntimeError(f"Too few finite clean-dirt background pixels: {bg_vals.size}")

    med_d = float(np.median(bg_vals))
    iqr_d = max(float(np.percentile(bg_vals, 75.0) - np.percentile(bg_vals, 25.0)), 1e-12)
    z_map = (score_map.astype(np.float64) - med_d) / iqr_d

    z_cent_list, pkc_list, fwhm_a_list, fwhm_c_list, loc_err_list = [], [], [], [], []
    raw_pk_list, moat_pull_list = [], []
    prof_along_z = []
    prof_cross_z = []
    psf_2d_z = []

    for idx, t in enumerate(targets):
        ri, ci = t["r_sub_i"], t["c_sub_i"]
        rf, cf = t["r_sub_f"], t["c_sub_f"]

        if not (PROF_HALF_PX <= ri < H - PROF_HALF_PX and PROF_HALF_PX <= ci < W - PROF_HALF_PX):
            raise RuntimeError(f"Target {t['id']} too close to sub-ROI edge for +/-{PROF_HALF_PX} px profile.")

        # 3x3 mean at true reference centroid
        core3 = score_map[ri - 1 : ri + 2, ci - 1 : ci + 2].astype(np.float64)
        if not np.all(np.isfinite(core3)):
            raise RuntimeError(f"Non-finite values inside 3x3 core at target {t['id']} ({ri}, {ci}).")
        cent_val = float(np.mean(core3))
        z_cent = (cent_val - med_d) / iqr_d

        # Local +/-12 px box for peak, Pk/C, and 2D centroid localization error
        box = score_map[ri - LOCAL_PEAK_HALF_PX : ri + LOCAL_PEAK_HALF_PX + 1,
                        ci - LOCAL_PEAK_HALF_PX : ci + LOCAL_PEAK_HALF_PX + 1].astype(np.float64)
        if not np.any(np.isfinite(box)):
            raise RuntimeError(f"All-NaN +/-{LOCAL_PEAK_HALF_PX} px box at target {t['id']}.")
        pk_val = float(np.nanmax(box))
        # Handle tied plateau maxima cleanly by averaging coordinates within 1e-7 of max
        ties = np.argwhere(np.isfinite(box) & (box >= pk_val - 1e-7 * max(abs(pk_val), 1.0)))
        pk_r_sub = (ri - LOCAL_PEAK_HALF_PX) + float(np.mean(ties[:, 0]))
        pk_c_sub = (ci - LOCAL_PEAK_HALF_PX) + float(np.mean(ties[:, 1]))
        loc_err_cm = math.hypot(pk_r_sub - rf, pk_c_sub - cf) * GSD_CM
        pk_to_c = pk_val / max(cent_val, 1e-12)

        # 1D Along-track (row) and Cross-track (col) profiles (+/-25 cm)
        p_along_raw = score_map[ri - PROF_HALF_PX : ri + PROF_HALF_PX + 1, ci].astype(np.float64)
        p_cross_raw = score_map[ri, ci - PROF_HALF_PX : ci + PROF_HALF_PX + 1].astype(np.float64)
        fwhm_a = _measure_1d_fwhm_cm(p_along_raw, med_d)
        fwhm_c = _measure_1d_fwhm_cm(p_cross_raw, med_d)

        z_cent_list.append(z_cent)
        pkc_list.append(pk_to_c)
        fwhm_a_list.append(fwhm_a)
        fwhm_c_list.append(fwhm_c)
        loc_err_list.append(loc_err_cm)
        raw_pk_list.append(pk_val)
        if raw_peaks_ref is not None:
            moat_pull_list.append(pk_val / max(raw_peaks_ref[idx], 1e-12))

        prof_along_z.append((p_along_raw - med_d) / iqr_d)
        prof_cross_z.append((p_cross_raw - med_d) / iqr_d)
        psf_2d_z.append(
            z_map[ri - PROF_HALF_PX : ri + PROF_HALF_PX + 1, ci - PROF_HALF_PX : ci + PROF_HALF_PX + 1]
        )

    def _mean_sd(vals: list[float]) -> tuple[float, float]:
        a = np.asarray(vals, dtype=np.float64)
        fin_a = a[np.isfinite(a)]
        if fin_a.size == 0:
            return float("nan"), float("nan")
        return float(np.mean(fin_a)), float(np.std(fin_a, ddof=1)) if fin_a.size > 1 else 0.0

    zc_m, zc_s = _mean_sd(z_cent_list)
    pkc_m, pkc_s = _mean_sd(pkc_list)
    fa_m, fa_s = _mean_sd(fwhm_a_list)
    fc_m, fc_s = _mean_sd(fwhm_c_list)
    le_m, le_s = _mean_sd(loc_err_list)
    mp_m, mp_s = _mean_sd(moat_pull_list) if moat_pull_list else (1.0, 0.0)

    prof_a_arr = np.vstack(prof_along_z)
    prof_c_arr = np.vstack(prof_cross_z)
    psf_mean = np.nanmean(np.stack(psf_2d_z, axis=0), axis=0)

    return {
        "med_dirt": med_d,
        "iqr_dirt": iqr_d,
        "z_cent_mean": zc_m,
        "z_cent_sd": zc_s,
        "pkc_mean": pkc_m,
        "pkc_sd": pkc_s,
        "fwhm_along_mean": fa_m,
        "fwhm_along_sd": fa_s,
        "fwhm_cross_mean": fc_m,
        "fwhm_cross_sd": fc_s,
        "loc_err_mean": le_m,
        "loc_err_sd": le_s,
        "moat_pull_mean": mp_m,
        "moat_pull_sd": mp_s,
        "raw_peaks": raw_pk_list,
        "prof_along_mean": np.nanmean(prof_a_arr, axis=0),
        "prof_along_sd": np.nanstd(prof_a_arr, axis=0, ddof=1),
        "prof_cross_mean": np.nanmean(prof_c_arr, axis=0),
        "prof_cross_sd": np.nanstd(prof_c_arr, axis=0, ddof=1),
        "psf_2d_mean": psf_mean,
    }


def run_narrow_win_sweep_gpu(
    cube_s_pad: np.ndarray,
    valid_pad: np.ndarray,
    sub_shape: tuple[int, int],
    halo: int,
    device: torch.device,
) -> tuple[dict[tuple[int, str], np.ndarray], list[dict], float]:
    """
    Evaluate B1-Direct (Vol_5^{3EM}, n*=5, t_guard=5) at EVAL_STRIDE=1 across
    W_in in WIN_LIST for Regimes B and C on the padded sub-ROI.
    Returns:
      maps_win[(w_in, reg)] : (sub_h + 2*gm_pad, sub_w + 2*gm_pad) float32
                              (retains +/-12 px margin around SUB_ROI so downstream
                               GM filters have full unclipped support on SUB_ROI!)
    """
    t0 = time.perf_counter()
    sub_h, sub_w = sub_shape
    gm_margin = 12  # Matches max GaussGM_s4 radius = ceil(3*4) = 12 px
    eval_h = sub_h + 2 * gm_margin
    eval_w = sub_w + 2 * gm_margin
    off0 = halo - gm_margin  # Offset of eval region inside padded cube (>= 18 px > max g=15)
    if off0 < (max(WIN_LIST) + 12) // 2:
        raise ValueError(f"LOAD_HALO_PX={halo} too small for W_in={max(WIN_LIST)} + GM margin={gm_margin}.")

    cube_t = torch.from_numpy(cube_s_pad).to(device)
    valid_t = torch.from_numpy(valid_pad).to(device)

    ev_valid = valid_pad[off0 : off0 + eval_h, off0 : off0 + eval_w]
    er, ec = np.where(ev_valid)
    r_pad_t = torch.from_numpy(er + off0).to(device=device, dtype=torch.long)
    c_pad_t = torch.from_numpy(ec + off0).to(device=device, dtype=torch.long)

    maps_win: dict[tuple[int, str], np.ndarray] = {}
    geom_log: list[dict] = []

    for w_in in WIN_LIST:
        dr_in, dc_in = build_dense_square_stencil(w_in)
        dr_in_t = torch.from_numpy(dr_in).to(device=device, dtype=torch.long)
        dc_in_t = torch.from_numpy(dc_in).to(device=device, dtype=torch.long)

        vin = gpu_vol3em_stencil(cube_t, valid_t, r_pad_t, c_pad_t, dr_in_t, dc_in_t, MIN_VALID_FRAC_IN)

        for reg in REGIMES_SWEEP:
            n_bar, L, spacing = resolve_regime_nbar(w_in, reg)
            dr_om, dc_om = build_4bar_stencil(w_in, n_bar, bar_thickness=1)
            dr_om_t = torch.from_numpy(dr_om).to(device=device, dtype=torch.long)
            dc_om_t = torch.from_numpy(dc_om).to(device=device, dtype=torch.long)

            vom = gpu_vol3em_stencil(cube_t, valid_t, r_pad_t, c_pad_t, dr_om_t, dc_om_t, MIN_VALID_FRAC_OMEGA)
            s_b1 = torch.sqrt(vin / (vom + B1_EPS)).to(torch.float32).cpu().numpy()

            grid_out = np.full((eval_h, eval_w), np.nan, dtype=np.float32)
            grid_out[er, ec] = s_b1
            maps_win[(w_in, reg)] = grid_out
            geom_log.append({
                "W_in": w_in,
                "regime": reg,
                "area_in": w_in * w_in,
                "L": L,
                "W_out": w_in + 12,
                "n_bar": n_bar,
                "omega_cnt": int(dr_om.size),
                "spacing": spacing,
                "omega_to_win": float(dr_om.size) / float(w_in * w_in),
            })

    torch.cuda.synchronize()
    del cube_t, valid_t
    torch.cuda.empty_cache()
    return maps_win, geom_log, time.perf_counter() - t0


# =============================================================================
# PART 3B: FULL-STRIP 77.1 m GEOMETRIC MEAN EVALUATION (ZERO RECOMPUTE)
# =============================================================================
def evaluate_fullstrip_gm_suite(fullstrip_h5: Path) -> tuple[dict[str, dict], list[dict], float]:
    """
    Load precomputed full-strip `maps/B1_direct_budget` (W_in=17, W_out=29) and masks
    from `archB1_3em_fullstrip_results.h5`, strictly erode valid_mask by (W_out+1)//2 = 15 px
    to eliminate partial-bar swath borders (e.g. A7), apply all 7 GM filter variants,
    report 3-regime parity / volatility / contrast, and score all known larger dirt objects
    and brush targets (including the confirmed cylinder at (4942, 369) -> (4942, 295)).
    """
    t0 = time.perf_counter()
    with h5py.File(fullstrip_h5, "r") as hf:
        b1_full = hf["maps/B1_direct_budget"][:]
        b1_med_full = hf["maps/B1_direct_medobj"][:]
        rx_full = hf["maps/R_LRX_lit"][:]
        pca_full = hf["maps/PCA_res_lit"][:]
        valid_u8 = hf["masks/valid_mask"][:]
        sat_u8 = hf["masks/saturation_mask"][:]
        reg_u8 = hf["masks/regime_mask"][:]
        w_in_saved = int(hf.attrs["W_in_opt"])
        t_guard_saved = int(hf.attrs["t_guard_px"])

    H, W = b1_full.shape
    w_out_saved = w_in_saved + 2 * t_guard_saved + 2  # 29 for W_in=17, t_guard=5
    erode_px = (w_out_saved + 1) // 2                 # 15 px strict swath-edge erosion
    valid_bool = valid_u8 == 1
    strict_swath = ndimage.binary_erosion(valid_bool, structure=np.ones((3, 3)), iterations=erode_px)

    sat = sat_u8 == 1
    m_dirt = (reg_u8 == 1) & strict_swath
    m_sun = (reg_u8 == 2) & strict_swath
    m_shd = (reg_u8 == 3) & strict_swath
    m_bnd = (reg_u8 == 4) & strict_swath
    m_cal = reg_u8 == 5

    rows_vec = np.arange(H)[:, None]
    in_dirt_int = (
        strict_swath
        & (rows_vec > DIRT_R_NORTH + TRANSITION_HALF_PX)
        & (rows_vec < DIRT_R_SOUTH - TRANSITION_HALF_PX)
        & (~m_cal)
    )
    in_brush_int = strict_swath & (
        (rows_vec < DIRT_R_NORTH - TRANSITION_HALF_PX)
        | (rows_vec > DIRT_R_SOUTH + TRANSITION_HALF_PX)
    )

    def _pw(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        both = np.concatenate([a, b])
        med = float(np.median(both))
        iqr = max(float(np.percentile(both, 75.0) - np.percentile(both, 25.0)), 1e-12)
        a_s = a[:: max(1, len(a) // 50000)]
        b_s = b[:: max(1, len(b) // 50000)]
        return (
            abs(float(np.median(a)) - float(np.median(b))) / iqr,
            float(wasserstein_distance((a_s - med) / iqr, (b_s - med) / iqr)),
        )

    results: dict[str, dict] = {}
    filt_cache: dict[str, tuple[np.ndarray, float, float]] = {}
    for fname, fkind, fparam in GM_FILTERS:
        filt = apply_geometric_mean_filter(
            b1_full, fkind, fparam, valid_override=strict_swath, min_valid_weight=GM_MIN_VALID_WEIGHT
        ).astype(np.float64)
        fin = np.isfinite(filt)

        vd = filt[m_dirt & fin]
        vs = filt[m_sun & fin]
        vh = filt[m_shd & fin]
        ds_sh, ds_w = _pw(vd, vs)
        ss_sh, ss_w = _pw(vs, vh)

        bg_all = np.concatenate([vd, vs, vh])
        bg_med = float(np.median(bg_all))
        bg_iqr = max(float(np.percentile(bg_all, 75.0) - np.percentile(bg_all, 25.0)), 1e-12)

        br_clean = filt[in_brush_int & fin & (~sat)]
        br_vol = float(np.percentile(br_clean, 99.5) / max(float(np.median(br_clean)), 1e-12))

        bnd_v = filt[m_bnd & fin]
        bnd_p995 = (float(np.percentile(bnd_v, 99.5)) - bg_med) / bg_iqr

        dt_v = filt[in_dirt_int & fin & (~sat)]
        dt_p995 = (float(np.percentile(dt_v, 99.5)) - bg_med) / bg_iqr
        dt_p999 = (float(np.percentile(dt_v, 99.9)) - bg_med) / bg_iqr

        results[fname] = {
            "d_sun_shift": ds_sh,
            "d_sun_wass": ds_w,
            "sun_shd_shift": ss_sh,
            "sun_shd_wass": ss_w,
            "brush_vol": br_vol,
            "bnd_p995": bnd_p995,
            "dirt_p995": dt_p995,
            "dirt_p999": dt_p999,
            "erode_px": erode_px,
        }
        if fname in ("Raw", "BoxGM_9", "GaussGM_s2", "GaussGM_s3"):
            filt_cache[fname] = (filt, bg_med, bg_iqr)

    # Zero-recompute check at the 5 larger dirt objects & 5 brush targets (incl. confirmed cylinder)
    def _bg_stats(arr: np.ndarray) -> tuple[float, float]:
        fin_a = np.isfinite(arr)
        v = arr[(m_dirt | m_sun | m_shd) & fin_a & (~sat)].astype(np.float64)
        return float(np.median(v)), max(float(np.percentile(v, 75.0) - np.percentile(v, 25.0)), 1e-12)

    med_b1m, iqr_b1m = _bg_stats(b1_med_full)
    med_rx, iqr_rx = _bg_stats(rx_full)
    med_pca, iqr_pca = _bg_stats(pca_full)

    def _pk_z(arr: np.ndarray, r: int, c: int, med: float, iqr: float, hw: int = 8) -> float:
        sub = arr[max(0, r - hw) : min(H, r + hw + 1), max(0, c - hw) : min(W, c + hw + 1)]
        if not np.any(np.isfinite(sub)):
            return float("nan")
        return (float(np.nanmax(sub)) - med) / iqr

    field_eval: list[dict] = []
    for lid, ux, uy in LARGER_DIRT_USER_XY:
        r, c = user_xy_to_h5_rc(ux, uy, W)
        rec = {"id": lid, "desc": "Larger Dirt Obj", "user_xy": (ux, uy), "h5_rc": (r, c)}
        for fn, (farr, fmed, fiqr) in filt_cache.items():
            rec[f"Z_{fn}"] = _pk_z(farr, r, c, fmed, fiqr)
        rec["Z_B1med"] = _pk_z(b1_med_full, r, c, med_b1m, iqr_b1m)
        rec["Z_RX"] = _pk_z(rx_full, r, c, med_rx, iqr_rx)
        rec["Z_PCA"] = _pk_z(pca_full, r, c, med_pca, iqr_pca)
        field_eval.append(rec)

    for bid, desc, ux, uy in BRUSH_TARGETS_USER_XY:
        r, c = user_xy_to_h5_rc(ux, uy, W)
        rec = {"id": bid, "desc": desc, "user_xy": (ux, uy), "h5_rc": (r, c)}
        for fn, (farr, fmed, fiqr) in filt_cache.items():
            rec[f"Z_{fn}"] = _pk_z(farr, r, c, fmed, fiqr)
        rec["Z_B1med"] = _pk_z(b1_med_full, r, c, med_b1m, iqr_b1m)
        rec["Z_RX"] = _pk_z(rx_full, r, c, med_rx, iqr_rx)
        rec["Z_PCA"] = _pk_z(pca_full, r, c, med_pca, iqr_pca)
        field_eval.append(rec)

    return results, field_eval, time.perf_counter() - t0


# =============================================================================
# PART 4: PUBLICATION-READY 300 DPI FIGURES (FIGS 1 - 3)
# =============================================================================
def plot_fig1_9target_grid_and_win_sweep(
    rgb_sub: np.ndarray,
    targets: list[dict],
    sweep_metrics: dict[tuple[int, str], dict],
    w_in_best: int,
    sub_roi: tuple[int, int, int, int],
    out_path: Path,
) -> None:
    """Fig 1: 9-target RGB map + 3x3 thumbnails (top) and N=9 ensemble W_in sweep curves (bottom)."""
    r0, r1, c0, c1 = sub_roi
    fig = plt.figure(figsize=(18.5, 11.4), constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 0.95], hspace=0.22)

    # Top: Sub-ROI RGB (left) + 3x3 grid of 30x30 cm thumbnails (right)
    top_gs = outer[0].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.14)
    ax_rgb = fig.add_subplot(top_gs[0])
    ext_sub = [c0, c1, r1, r0]
    ax_rgb.imshow(rgb_sub, extent=ext_sub)
    for t in targets:
        ax_rgb.scatter([t["c_glob_f"]], [t["r_glob_f"]], s=95, facecolors="none", edgecolors="#00E5FF", lw=1.8)
        ax_rgb.text(
            t["c_glob_f"] + 8, t["r_glob_f"] - 6, t["id"],
            color="#00E5FF", fontsize=8.5, fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=1.0),
        )
    ax_rgb.set_title(f"Central Dirt Sub-ROI [{r0}:{r1}, {c0}:{c1}] — Verified 9-Target 3×3 Grid (T1–T9)", fontsize=10.5, fontweight="bold")
    ax_rgb.set_xlabel("Global Col (cross-track, px = cm)", fontsize=8.8)
    ax_rgb.set_ylabel("Global Row (along-track, px = cm)", fontsize=8.8)
    ax_rgb.tick_params(labelsize=8)

    thumb_gs = top_gs[1].subgridspec(3, 3, wspace=0.12, hspace=0.28)
    th_hw = 15  # 31x31 px (~30x30 cm)
    sub_h, sub_w, _ = rgb_sub.shape
    for idx, t in enumerate(targets):
        ax = fig.add_subplot(thumb_gs[idx // 3, idx % 3])
        ri, ci = t["r_sub_i"], t["c_sub_i"]
        y0, y1 = max(0, ri - th_hw), min(sub_h, ri + th_hw + 1)
        x0, x1 = max(0, ci - th_hw), min(sub_w, ci + th_hw + 1)
        patch = rgb_sub[y0:y1, x0:x1]
        ax.imshow(patch, extent=[x0 - ci, x1 - ci, y1 - ri, y0 - ri])
        ax.axhline(t["r_sub_f"] - ri, color="cyan", lw=0.8, ls="--")
        ax.axvline(t["c_sub_f"] - ci, color="cyan", lw=0.8, ls="--")
        ax.set_title(
            f"{t['id']} ({t['r_glob_i']},{t['c_glob_i']}) | {t['along_ext_px']}×{t['cross_ext_px']}px",
            fontsize=8.2, fontweight="bold",
        )
        ax.tick_params(labelsize=6.8)

    # Bottom: 4 panels of Ensemble Mean +/- 1 SD across N=9 targets vs W_in
    bot_gs = outer[1].subgridspec(1, 4, wspace=0.22)
    ws = np.array(WIN_LIST, dtype=float)
    reg_cfg = [("B", "#27AE60", "o", "Regime B (Budget Sparse)"), ("C", "#D35400", "^", "Regime C (Full 4-Bar)")]

    ax_z = fig.add_subplot(bot_gs[0])
    ax_pk = fig.add_subplot(bot_gs[1])
    ax_fw = fig.add_subplot(bot_gs[2])
    ax_le = fig.add_subplot(bot_gs[3])

    for reg, col, mk, lbl in reg_cfg:
        zm = [sweep_metrics[(w, reg)]["z_cent_mean"] for w in WIN_LIST]
        zs = [sweep_metrics[(w, reg)]["z_cent_sd"] for w in WIN_LIST]
        pkm = [sweep_metrics[(w, reg)]["pkc_mean"] for w in WIN_LIST]
        pks = [sweep_metrics[(w, reg)]["pkc_sd"] for w in WIN_LIST]
        lem = [sweep_metrics[(w, reg)]["loc_err_mean"] for w in WIN_LIST]
        les = [sweep_metrics[(w, reg)]["loc_err_sd"] for w in WIN_LIST]

        dx = -0.15 if reg == "B" else 0.15
        ax_z.errorbar(ws + dx, zm, yerr=zs, color=col, marker=mk, lw=1.7, capsize=3, label=lbl)
        ax_pk.errorbar(ws + dx, pkm, yerr=pks, color=col, marker=mk, lw=1.7, capsize=3)
        ax_le.errorbar(ws + dx, lem, yerr=les, color=col, marker=mk, lw=1.7, capsize=3)

    # Panel (c): Along-track vs Cross-track FWHM (Regime B)
    fa_m = [sweep_metrics[(w, "B")]["fwhm_along_mean"] for w in WIN_LIST]
    fa_s = [sweep_metrics[(w, "B")]["fwhm_along_sd"] for w in WIN_LIST]
    fc_m = [sweep_metrics[(w, "B")]["fwhm_cross_mean"] for w in WIN_LIST]
    fc_s = [sweep_metrics[(w, "B")]["fwhm_cross_sd"] for w in WIN_LIST]
    ax_fw.errorbar(ws - 0.15, fa_m, yerr=fa_s, color="#2980B9", marker="o", lw=1.7, capsize=3, label="Along-Track (Row)")
    ax_fw.errorbar(ws + 0.15, fc_m, yerr=fc_s, color="#8E44AD", marker="s", lw=1.7, capsize=3, label="Cross-Track (Col)")

    for ax in (ax_z, ax_pk, ax_fw, ax_le):
        ax.axvline(w_in_best, color="#C0392B", lw=1.2, ls=":")
        ax.set_xticks(WIN_LIST)
        ax.set_xlabel("Inner Window Width W_in (px = cm)", fontsize=8.5)
        ax.grid(True, alpha=0.28)
        ax.tick_params(labelsize=8)

    ax_pk.axhline(1.0, color="black", lw=0.9, ls="--", alpha=0.55)
    ax_z.set_title(f"(a) Centroid Z (N=9 Mean±SD)\nSelected W_in_best={w_in_best}", fontsize=9.3, fontweight="bold")
    ax_z.set_ylabel("Dirt-Standardized Z", fontsize=8.5)
    ax_z.legend(fontsize=7.6, loc="best")

    ax_pk.set_title("(b) Peak / Centroid Ratio\n(>>1 Crater | ~1 Solid Peak)", fontsize=9.3, fontweight="bold")
    ax_pk.set_ylabel("Pk / C", fontsize=8.5)

    ax_fw.set_title("(c) Anisotropic FWHM (Regime B)", fontsize=9.3, fontweight="bold")
    ax_fw.set_ylabel("FWHM (cm)", fontsize=8.5)
    ax_fw.legend(fontsize=7.6, loc="best")

    ax_le.set_title("(d) 2D Centroid Localization Error", fontsize=9.3, fontweight="bold")
    ax_le.set_ylabel("Euclidean Error (cm)", fontsize=8.5)

    fig.suptitle(
        "Part 1 & 2: 9-Target 3×3 Grid Verification & Narrow W_in Sweep (t_guard = 5 px, EVAL_STRIDE = 1)",
        fontsize=12.8, fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_anisotropic_profiles(
    targets: list[dict],
    sweep_metrics: dict[tuple[int, str], dict],
    gm_metrics_best: dict[str, dict],
    w_in_best: int,
    out_path: Path,
) -> None:
    """Fig 2: 2x2 Ensemble Mean +/- 1 SD (N=9) along-track & cross-track 1D profiles (+/-25 cm)."""
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.5), sharex=True, constrained_layout=True)
    x_cm = np.arange(-PROF_HALF_PX, PROF_HALF_PX + 1, dtype=float)
    mean_along_half = 0.5 * float(np.mean([t["along_ext_px"] for t in targets]))
    mean_cross_half = 0.5 * float(np.mean([t["cross_ext_px"] for t in targets]))

    # Top row: Raw B1-Direct (Regime B) across W_in in {9..19}
    win_cols = plt.cm.viridis(np.linspace(0.08, 0.92, len(WIN_LIST)))
    for w_in, col in zip(WIN_LIST, win_cols):
        m = sweep_metrics[(w_in, "B")]
        lw = 2.2 if w_in == w_in_best else 1.4
        lbl = f"W_in={w_in}" + (" (best)" if w_in == w_in_best else "")
        axes[0, 0].plot(x_cm, m["prof_along_mean"], color=col, lw=lw, label=lbl)
        axes[0, 0].fill_between(
            x_cm, m["prof_along_mean"] - m["prof_along_sd"], m["prof_along_mean"] + m["prof_along_sd"],
            color=col, alpha=0.10,
        )
        axes[0, 1].plot(x_cm, m["prof_cross_mean"], color=col, lw=lw, label=lbl)
        axes[0, 1].fill_between(
            x_cm, m["prof_cross_mean"] - m["prof_cross_sd"], m["prof_cross_mean"] + m["prof_cross_sd"],
            color=col, alpha=0.10,
        )

    # Bottom row: Raw vs BoxGM (5, 9, 13) vs GaussGM (s=2, 3, 4) at W_in_best
    flt_styles = {
        "Raw": ("#2C3E50", "-", 2.1),
        "BoxGM_5": ("#E67E22", "--", 1.5),
        "BoxGM_9": ("#D35400", "--", 1.7),
        "BoxGM_13": ("#A04000", "--", 1.5),
        "GaussGM_s2": ("#27AE60", "-", 1.8),
        "GaussGM_s3": ("#2980B9", "-", 1.9),
        "GaussGM_s4": ("#8E44AD", "-", 1.7),
    }
    for fname, _, _ in GM_FILTERS:
        m = gm_metrics_best[fname]
        col, ls, lw = flt_styles[fname]
        axes[1, 0].plot(x_cm, m["prof_along_mean"], color=col, ls=ls, lw=lw, label=fname)
        axes[1, 1].plot(x_cm, m["prof_cross_mean"], color=col, ls=ls, lw=lw, label=fname)
        if fname in ("Raw", "GaussGM_s2", "GaussGM_s3"):
            axes[1, 0].fill_between(
                x_cm, m["prof_along_mean"] - m["prof_along_sd"], m["prof_along_mean"] + m["prof_along_sd"],
                color=col, alpha=0.10,
            )
            axes[1, 1].fill_between(
                x_cm, m["prof_cross_mean"] - m["prof_cross_sd"], m["prof_cross_mean"] + m["prof_cross_sd"],
                color=col, alpha=0.10,
            )

    for row_i in range(2):
        axes[row_i, 0].axvspan(-mean_along_half, mean_along_half, color="gray", alpha=0.18, label="Mean Target Span" if row_i == 0 else None)
        axes[row_i, 1].axvspan(-mean_cross_half, mean_cross_half, color="gray", alpha=0.18, label="Mean Target Span" if row_i == 0 else None)
        for col_j in range(2):
            ax = axes[row_i, col_j]
            ax.axhline(0.0, color="black", lw=0.8, alpha=0.45)
            ax.axvline(0.0, color="black", lw=0.8, ls=":", alpha=0.45)
            ax.grid(True, alpha=0.25)
            ax.tick_params(labelsize=8.5)
            ax.legend(fontsize=7.8, loc="upper right", ncol=2)

    axes[0, 0].set_title(f"(a) Along-Track (Row) Raw Profiles — W_in Sweep (mean target span={2*mean_along_half:.1f} cm)", fontsize=10, fontweight="bold")
    axes[0, 1].set_title(f"(b) Cross-Track (Col) Raw Profiles — W_in Sweep (mean target span={2*mean_cross_half:.1f} cm)", fontsize=10, fontweight="bold")
    axes[1, 0].set_title(f"(c) Along-Track Geometric Mean Filter Comparison (W_in_best={w_in_best})", fontsize=10, fontweight="bold")
    axes[1, 1].set_title(f"(d) Cross-Track Geometric Mean Filter Comparison (W_in_best={w_in_best})", fontsize=10, fontweight="bold")
    axes[0, 0].set_ylabel("Dirt-Standardized Z (Mean ± 1 SD)", fontsize=9)
    axes[1, 0].set_ylabel("Dirt-Standardized Z (Mean ± 1 SD)", fontsize=9)
    axes[1, 0].set_xlabel("Along-Track Offset from Verified Centroid (cm)", fontsize=9.2)
    axes[1, 1].set_xlabel("Cross-Track Offset from Verified Centroid (cm)", fontsize=9.2)

    fig.suptitle(
        "Ensemble-Averaged (N = 9) Anisotropic 1D Target Profiles: Window Scaling & Geometric Mean Spatial Filtering",
        fontsize=12.8, fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig3_psf_and_fullstrip_gain(
    gm_metrics_best: dict[str, dict],
    fullstrip_gm: dict[str, dict],
    w_in_best: int,
    out_path: Path,
) -> None:
    """Fig 3: Ensemble-averaged 2D target PSF (top) and 9-target + full-strip GM filter comparison (bottom)."""
    fig = plt.figure(figsize=(18.2, 9.8), constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.26)

    # Top row: 4 aligned 2D ensemble-mean PSF panels (50x50 cm) with 50% & 80% contours
    top_gs = outer[0].subgridspec(1, 4, wspace=0.18)
    psf_keys = ["Raw", "BoxGM_9", "GaussGM_s2", "GaussGM_s3"]
    ext = [-PROF_HALF_PX, PROF_HALF_PX, PROF_HALF_PX, -PROF_HALF_PX]
    grid_x = np.arange(-PROF_HALF_PX, PROF_HALF_PX + 1)

    for idx, fkey in enumerate(psf_keys):
        ax = fig.add_subplot(top_gs[idx])
        psf = gm_metrics_best[fkey]["psf_2d_mean"]
        vmax = float(np.nanmax(psf))
        vmin = float(np.nanpercentile(psf, 2.0))
        im = ax.imshow(psf, cmap="inferno", vmin=vmin, vmax=vmax, extent=ext, interpolation="nearest")
        if vmax > 0.5:
            ax.contour(grid_x, grid_x, psf, levels=[0.50 * vmax, 0.80 * vmax], colors=["#00E5FF", "#76FF03"], linewidths=[1.3, 1.5])
        ax.axhline(0, color="white", lw=0.7, ls=":", alpha=0.6)
        ax.axvline(0, color="white", lw=0.7, ls=":", alpha=0.6)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cbar.set_label("Z-score", fontsize=8)
        cbar.ax.tick_params(labelsize=7.2)
        m = gm_metrics_best[fkey]
        ax.set_title(
            f"{fkey} (W_in={w_in_best})\nZ={m['z_cent_mean']:.2f}, Err={m['loc_err_mean']:.1f}cm, Pk/C={m['pkc_mean']:.2f}",
            fontsize=9.3, fontweight="bold",
        )
        ax.set_xlabel("Cross-track (cm)", fontsize=8.2)
        if idx == 0:
            ax.set_ylabel("Along-track (cm)", fontsize=8.2)
        ax.tick_params(labelsize=7.5)

    # Bottom row: 3 grouped summary panels across all 7 filters
    bot_gs = outer[1].subgridspec(1, 3, wspace=0.24)
    fnames = [f[0] for f in GM_FILTERS]
    x = np.arange(len(fnames))
    w_b = 0.36

    # Panel B1: 9-Target Ensemble Centroid Z (left axis) & 2D Localization Error (right axis)
    ax1 = fig.add_subplot(bot_gs[0])
    z_m = [gm_metrics_best[f]["z_cent_mean"] for f in fnames]
    z_s = [gm_metrics_best[f]["z_cent_sd"] for f in fnames]
    le_m = [gm_metrics_best[f]["loc_err_mean"] for f in fnames]
    ax1.bar(x - w_b / 2, z_m, yerr=z_s, width=w_b, color="#27AE60", alpha=0.85, capsize=2.5, label="Centroid Z (↑)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(fnames, rotation=28, ha="right", fontsize=8)
    ax1.set_ylabel("9-Target Centroid Z (↑)", fontsize=8.8, color="#1E8449")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1_r = ax1.twinx()
    ax1_r.plot(x + w_b / 2, le_m, color="#C0392B", marker="D", lw=1.8, ms=5.5, label="2D Loc Err cm (↓)")
    ax1_r.set_ylabel("2D Localization Error (cm, ↓)", fontsize=8.8, color="#C0392B")
    ax1.set_title(f"(a) 9-Target Ensemble Z & Loc Error (W_in={w_in_best})", fontsize=9.6, fontweight="bold")

    # Panel B2: Full-Strip Brush Volatility (P99.5/Med) & Dirt-Sunlit Wasserstein
    ax2 = fig.add_subplot(bot_gs[1])
    bv = [fullstrip_gm[f]["brush_vol"] for f in fnames]
    dw = [fullstrip_gm[f]["d_sun_wass"] for f in fnames]
    ax2.bar(x - w_b / 2, bv, width=w_b, color="#E67E22", alpha=0.85, label="Brush P99.5/Med (↓)")
    ax2.bar(x + w_b / 2, dw, width=w_b, color="#2980B9", alpha=0.85, label="Dirt–Sunlit Wass (↓)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(fnames, rotation=28, ha="right", fontsize=8)
    ax2.set_ylabel("Lower = Cleaner / Better Parity", fontsize=8.8)
    ax2.set_title("(b) Full-Strip (77.1 m, W_in=17) Volatility & Parity", fontsize=9.6, fontweight="bold")
    ax2.legend(fontsize=7.8, loc="upper right")
    ax2.grid(True, axis="y", alpha=0.25)

    # Panel B3: Full-Strip Dirt Target P99.5 Contrast vs Boundary P99.5 Z
    ax3 = fig.add_subplot(bot_gs[2])
    dt995 = [fullstrip_gm[f]["dirt_p995"] for f in fnames]
    bnd995 = [fullstrip_gm[f]["bnd_p995"] for f in fnames]
    ax3.bar(x - w_b / 2, dt995, width=w_b, color="#2E86AB", alpha=0.88, label="Dirt Target P99.5 Z (↑)")
    ax3.bar(x + w_b / 2, bnd995, width=w_b, color="#8E44AD", alpha=0.82, label="Boundary ±30px P99.5 Z (↓)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(fnames, rotation=28, ha="right", fontsize=8)
    ax3.set_ylabel("Full-Strip Standardized Z", fontsize=8.8)
    ax3.set_title("(c) Full-Strip (77.1 m, W_in=17) Contrast vs. Edge", fontsize=9.6, fontweight="bold")
    y3_max = max(max(dt995), max(bnd995))
    ax3.set_ylim(0.0, y3_max * 1.24)
    ax3.legend(fontsize=7.6, loc="upper right", framealpha=0.90)
    ax3.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Geometric Mean Spatial Filter PSF Conversion (50% Cyan / 80% Green Contours) & Full-Strip Trade-Off",
        fontsize=12.8, fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def main() -> None:
    t_wall0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the full-resolution narrow W_in sweep.")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_properties(device).name

    print("=" * 114)
    print("9-Target Narrow W_in Sweep & Geometric Mean Spatial Filter Diagnostic (B1-Direct, EVAL_STRIDE = 1)")
    print("=" * 114)
    print(f"GPU Device    : {gpu_name}")

    meta = inspect_h5_metadata(H5_PATH)
    r0, r1, c0, c1 = SUB_ROI
    ld_r0, ld_r1 = r0 - LOAD_HALO_PX, r1 + LOAD_HALO_PX
    ld_c0, ld_c1 = c0 - LOAD_HALO_PX, c1 + LOAD_HALO_PX
    if not (0 <= ld_r0 < ld_r1 <= meta["full_h"] and 0 <= ld_c0 < ld_c1 <= meta["full_w"]):
        raise ValueError(f"Padded sub-ROI [{ld_r0}:{ld_r1}, {ld_c0}:{ld_c1}] out of bounds.")

    t0 = time.perf_counter()
    cube_s_pad, valid_pad, sat_pad = load_rows_scaled(H5_PATH, ld_r0, ld_r1, ld_c0, ld_c1, meta)
    t_load = time.perf_counter() - t0
    print(f"Loaded Sub-ROI: [{r0}:{r1}, {c0}:{c1}] (+{LOAD_HALO_PX}px halo -> {cube_s_pad.shape}) in {t_load:.2f}s")

    # -------------------------------------------------------------------------
    # PART 1: 9-Target Localization & Verification Table
    # -------------------------------------------------------------------------
    targets, clean_dirt_mask, rgb_sub = localize_nine_targets(
        cube_s_pad, valid_pad, sat_pad, FULLSTRIP_H5, SUB_ROI, LOAD_HALO_PX, meta
    )
    print("\n--- PART 1: Verified 9-Target 3x3 Grid Coordinates & Physical Footprint Extents ---")
    print(
        f"{'ID':<3s} | {'User (x,y)':<12s} | {'H5 Prior (r,c)':<14s} | {'Centroid (r,c)':<16s} | {'Core':>4s} | "
        f"{'Along×Cross':<11s} | {'R_LRX pk':>9s} | {'SpecZ':>6s} | {'Sat':>5s}"
    )
    print("-" * 106)
    for t in targets:
        ux, uy = t["user_xy"]
        print(
            f"{t['id']:<3s} | ({ux:4d}, {uy:3d}) | ({t['prior_r']:4d}, {t['prior_c']:3d})   | "
            f"({t['r_glob_f']:6.1f}, {t['c_glob_f']:5.1f})  | {t['core_area_px']:4d} | "
            f"{t['along_ext_px']:2d} × {t['cross_ext_px']:2d} px  | "
            f"{t['rx_peak']:9.1f} | {t['spec_z_peak']:6.1f} | {str(t['any_sat_core']):>5s}"
        )
    print(f"Clean dirt background pixels inside sub-ROI: {int(clean_dirt_mask.sum())}")

    # -------------------------------------------------------------------------
    # PART 2: Narrow W_in Sweep Across All 9 Targets (Regime B & Regime C)
    # -------------------------------------------------------------------------
    sub_h, sub_w = r1 - r0, c1 - c0
    maps_win, geom_log, t_sweep = run_narrow_win_sweep_gpu(
        cube_s_pad, valid_pad, (sub_h, sub_w), LOAD_HALO_PX, device
    )
    gm_margin = 12
    print(f"\n--- PART 2: Narrow W_in Sweep (N = 9 Ensemble Mean ± 1 SD) [GPU sweep: {t_sweep:.2f}s] ---")

    sweep_metrics: dict[tuple[int, str], dict] = {}
    for g in geom_log:
        w_in, reg = g["W_in"], g["regime"]
        sub_map = maps_win[(w_in, reg)][gm_margin : gm_margin + sub_h, gm_margin : gm_margin + sub_w]
        sweep_metrics[(w_in, reg)] = evaluate_map_on_nine_targets(sub_map, targets, clean_dirt_mask)

    print(
        f"{'W_in':>4s} | {'Reg':>3s} | {'n_bar':>5s} | {'|Om|':>4s} | {'|Om|/|W|':>8s} | "
        f"{'Centroid Z':>13s} | {'Pk/C':>11s} | {'FWHM Along':>12s} | {'FWHM Cross':>12s} | {'Loc Err (cm)':>12s}"
    )
    print("-" * 114)
    for g in geom_log:
        w_in, reg = g["W_in"], g["regime"]
        m = sweep_metrics[(w_in, reg)]
        print(
            f"{w_in:4d} | {reg:>3s} | {g['n_bar']:5d} | {g['omega_cnt']:4d} | {g['omega_to_win']:8.3f} | "
            f"{m['z_cent_mean']:5.2f} ± {m['z_cent_sd']:4.2f} | "
            f"{m['pkc_mean']:4.2f} ± {m['pkc_sd']:4.2f} | "
            f"{m['fwhm_along_mean']:5.1f} ± {m['fwhm_along_sd']:4.1f} | "
            f"{m['fwhm_cross_mean']:5.1f} ± {m['fwhm_cross_sd']:4.1f} | "
            f"{m['loc_err_mean']:5.2f} ± {m['loc_err_sd']:4.2f}"
        )

    # Select W_in_best objectively on Regime B balancing Centroid Z, tight FWHM, Pk/C ~ 1, low Loc Error
    def _rank_win(w: int) -> float:
        m = sweep_metrics[(w, "B")]
        fwhm_avg = 0.5 * (m["fwhm_along_mean"] + m["fwhm_cross_mean"])
        if not math.isfinite(fwhm_avg) or fwhm_avg <= 0.0:
            fwhm_avg = 30.0
        return m["z_cent_mean"] / (m["pkc_mean"] * (fwhm_avg / 15.0) * (1.0 + m["loc_err_mean"] / 5.0))

    non_crater = [w for w in WIN_LIST if sweep_metrics[(w, "B")]["pkc_mean"] <= 1.25]
    pool_w = non_crater if non_crater else list(WIN_LIST)
    w_in_best = int(max(pool_w, key=_rank_win))
    print(f"-> Empirically selected W_in_best (Regime B) = {w_in_best} px")

    # -------------------------------------------------------------------------
    # PART 3: Geometric Mean Spatial Filter Evaluation (9-Target + Full-Strip)
    # -------------------------------------------------------------------------
    print("\n--- PART 3A: Geometric Mean Spatial Filters on 9-Target Dirt Ensemble (Regime B) ---")
    eval_wins = [w_in_best] if w_in_best == 17 else [w_in_best, 17]
    gm_results_by_w: dict[int, dict[str, dict]] = {}

    for w_eval in eval_wins:
        ext_map = maps_win[(w_eval, "B")]
        raw_sub = ext_map[gm_margin : gm_margin + sub_h, gm_margin : gm_margin + sub_w]
        raw_m = evaluate_map_on_nine_targets(raw_sub, targets, clean_dirt_mask)
        raw_iqr = raw_m["iqr_dirt"]
        raw_pks = raw_m["raw_peaks"]

        gm_dict: dict[str, dict] = {}
        print(f"\n  [W_in = {w_eval}, Regime B]")
        print(
            f"  {'Filter':<11s} | {'Centroid Z':>13s} | {'Pk/C':>11s} | {'FWHM Along':>11s} | "
            f"{'FWHM Cross':>11s} | {'Loc Err cm':>11s} | {'Moat Pull':>11s} | {'IQR Red%':>8s}"
        )
        print("  " + "-" * 106)
        for fname, fkind, fparam in GM_FILTERS:
            filt_ext = apply_geometric_mean_filter(ext_map, fkind, fparam, min_valid_weight=GM_MIN_VALID_WEIGHT)
            filt_sub = filt_ext[gm_margin : gm_margin + sub_h, gm_margin : gm_margin + sub_w]
            m = evaluate_map_on_nine_targets(filt_sub, targets, clean_dirt_mask, raw_peaks_ref=raw_pks)
            iqr_red = 100.0 * (1.0 - m["iqr_dirt"] / max(raw_iqr, 1e-12))
            m["iqr_red_pct"] = iqr_red
            gm_dict[fname] = m
            print(
                f"  {fname:<11s} | {m['z_cent_mean']:5.2f} ± {m['z_cent_sd']:4.2f} | "
                f"{m['pkc_mean']:4.2f} ± {m['pkc_sd']:4.2f} | "
                f"{m['fwhm_along_mean']:4.1f} ± {m['fwhm_along_sd']:4.1f} | "
                f"{m['fwhm_cross_mean']:4.1f} ± {m['fwhm_cross_sd']:4.1f} | "
                f"{m['loc_err_mean']:4.2f} ± {m['loc_err_sd']:4.2f} | "
                f"{m['moat_pull_mean']:4.2f} ± {m['moat_pull_sd']:4.2f} | {iqr_red:7.1f}%"
            )
        gm_results_by_w[w_eval] = gm_dict

    print("\n--- PART 3B: Full-Strip 77.1 m GM Filter Evaluation (Zero Recompute from archB1_3em_fullstrip_results.h5) ---")
    fullstrip_gm, field_eval, t_fs_gm = evaluate_fullstrip_gm_suite(FULLSTRIP_H5)
    print(
        f"{'Filter':<11s} | {'D-Sun |Δ|':>9s} | {'D-Sun W':>7s} | {'Sun-Shd |Δ|':>11s} | "
        f"{'Sun-Shd W':>9s} | {'Brush P99.5/M':>13s} | {'Bnd P99.5 Z':>11s} | {'Dirt P99.5 Z':>12s}"
    )
    print("-" * 104)
    for fname, _, _ in GM_FILTERS:
        fs = fullstrip_gm[fname]
        print(
            f"{fname:<11s} | {fs['d_sun_shift']:9.3f} | {fs['d_sun_wass']:7.3f} | "
            f"{fs['sun_shd_shift']:11.3f} | {fs['sun_shd_wass']:9.3f} | "
            f"{fs['brush_vol']:13.3f} | {fs['bnd_p995']:11.2f} | {fs['dirt_p995']:12.2f}"
        )
    print(f"Full-strip GM filtering completed in {t_fs_gm:.2f}s (swath erosion = {fullstrip_gm['Raw']['erode_px']} px)")

    print("\n--- PART 3C: Full-Strip Peak Z-Scores at Known Larger Dirt Objects & Brush Targets (Zero Recompute) ---")
    print(
        f"{'ID':<4s} | {'Description':<18s} | {'User (x,y)':<11s} | {'H5 (r,c)':<11s} | "
        f"{'Raw B1':>7s} | {'BoxGM9':>7s} | {'GausS2':>7s} | {'GausS3':>7s} | {'B1med':>7s} | {'R_LRX':>9s} | {'PCA':>7s}"
    )
    print("-" * 118)
    for rec in field_eval:
        ux, uy = rec["user_xy"]
        hr, hc = rec["h5_rc"]
        print(
            f"{rec['id']:<4s} | {rec['desc']:<18s} | ({ux:4d},{uy:3d})  | ({hr:4d},{hc:3d})  | "
            f"{rec['Z_Raw']:7.2f} | {rec['Z_BoxGM_9']:7.2f} | {rec['Z_GaussGM_s2']:7.2f} | "
            f"{rec['Z_GaussGM_s3']:7.2f} | {rec['Z_B1med']:7.2f} | {rec['Z_RX']:9.1f} | {rec['Z_PCA']:7.2f}"
        )

    # -------------------------------------------------------------------------
    # PART 4: Generate All 3 Publication-Ready 300 DPI Figures
    # -------------------------------------------------------------------------
    t_fig0 = time.perf_counter()
    f1 = OUT_DIR / "fig1_9target_grid_and_win_sweep.png"
    f2 = OUT_DIR / "fig2_anisotropic_1d_profiles.png"
    f3 = OUT_DIR / "fig3_geom_mean_psf_and_fullstrip_gain.png"

    plot_fig1_9target_grid_and_win_sweep(rgb_sub, targets, sweep_metrics, w_in_best, SUB_ROI, f1)
    plot_fig2_anisotropic_profiles(targets, sweep_metrics, gm_results_by_w[w_in_best], w_in_best, f2)
    plot_fig3_psf_and_fullstrip_gain(gm_results_by_w[w_in_best], fullstrip_gm, w_in_best, f3)
    print(f"\nGenerated 300 DPI figures in {time.perf_counter() - t_fig0:.2f}s:")
    for fp in (f1, f2, f3):
        print(f"  - {fp} ({fp.stat().st_size / 1024:.1f} KB)")
    print(f"Total wall time: {time.perf_counter() - t_wall0:.2f}s")


if __name__ == "__main__":
    main()
