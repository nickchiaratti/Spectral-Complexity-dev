"""
Architecture B2 South Brush Sweep & Spectral-Proximity Gating Benchmark
=======================================================================
Extends `test_archB_brush_extension.py` with:
  1. New detector `S_perp_quad_gated_smin`: keeps the 2 valid quadrants whose
     spectral mean mu_q is closest (Euclidean) to x_in, then returns min(S_perp)
     across those 2 matched sectors to eliminate dirt-brush / shadow-sunlit
     boundary leakage while preserving anomaly contrast.
  2. Task 1 — Remaining South Brush Sweep ([4750:7550, 35:635], 28.0 m x 6.0 m)
     with specular NIR-saturation filtering (max(unscaled x_in) >= 0.995),
     non-saturated disagreement target hunting (SB1-SB6), and full-resolution
     (EVAL_STRIDE=1) 150x150 candidate chip analysis including PCA_res.
  3. Task 2 — Compact Dirt Target Contrast & Boundary Benchmark
     ([1850:3180, 35:635], 13.3 m x 6.0 m) quantifying dirt target contrast
     (excluding calibration panels near r~2730), dirt-brush boundary ridge
     suppression (+/-35 px around r=1950 and r=3080), and South Brush
     Sunlit-vs-Shaded parity.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Pin BLAS/OpenMP single-threaded before importing NumPy/Numba
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange
from scipy import ndimage

# Reuse verified constants, helpers, and Numba kernels
from test_annular_simplex_archB import (
    GSD_CM,
    H5_PATH,
    K_EM,
    RING_STRIDE,
    RX_REG_LAMBDA,
    VRAW_WIN,
    WATER_VAPOR_WINDOWS_NM,
    WL_MAX_NM,
    WL_MIN_NM,
    W_GUARD,
    W_IN,
    W_OUT,
    _maxd_qr_core,
    build_annulus_offsets,
    build_eval_grid,
    run_pca_residual,
    run_rlrx_woodbury,
    run_vraw_baseline,
)
from test_archB_brush_extension import (
    _maxd_quad_full_metrics,
    compute_pairwise_parity,
    load_chunk_scaled,
)


# =============================================================================
# TOP-OF-FILE CONFIGURATION
# =============================================================================
OUT_DIR = SCRIPT_DIR / "archB_south_brush_outputs"

# Task 1: Remaining South Brush (28.0 m x 6.0 m)
SOUTH_BRUSH_ROI: tuple[int, int, int, int] = (4750, 7550, 35, 635)
# Task 2: Dirt Target Contrast & Boundary Benchmark (13.3 m x 6.0 m)
DIRT_BENCH_ROI: tuple[int, int, int, int] = (1850, 3180, 35, 635)

EVAL_STRIDE_SWEEP = 3
CHUNK_ROWS_SB = 1480           # 2 overlapping chunks for South Brush (< 1.6 GB peak RAM)

# Saturation filter threshold (unscaled reflectance in any retained band)
SAT_THRESH = 0.995

# Dirt benchmark geometry
DIRT_R_NORTH = 1950
DIRT_R_SOUTH = 3080
BOUNDARY_GUARD_PX = 35
CAL_PANEL_R_LO = 2660          # Excludes the 3 calibration tarps near r~2730
CAL_PANEL_R_HI = 2815

# Candidate hunting parameters (non-saturated clusters)
PCT_THRESH = 99.7
MIN_CLUSTER_PTS = 4
MIN_CAND_SEP_PX = 120
CHIP_SIZE = 150
YELLOW_FEATURE_BOX = (5120, 5400, 100, 320)  # ~52-53 m along-track, ~2 m cross-track
N_CONSENSUS = 2
N_B2_ADV = 3                   # 2 gated_smin + 1 angle_aff
N_RX_ONLY = 1                  # Total 6 chips: SB1..SB6


# =============================================================================
# SINGLE-PASS NUMBA ARCHITECTURE B2 SUITE + SATURATION FLAG
# =============================================================================
@njit(parallel=True, fastmath=False)
def run_archB_suite_with_smin(
    cube: np.ndarray,
    eval_coords: np.ndarray,
    dr_ring: np.ndarray,
    dc_ring: np.ndarray,
    q_ring: np.ndarray,
    w_in: int,
    K_em: int,
    compute_full_annulus: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Single-pass Numba kernel computing all Architecture B2 variants and core max reflectance:
      0. s_perp_full   : full-annulus S_perp (if compute_full_annulus else NaN)
      1. s_quad_lmin2  : 4-quadrant 2nd-lowest L_bg quadrant's S_perp
      2. s_quad_gated  : 2 spectrally closest quadrants (||x_in - mu_q||), lower-L_bg of the 2
      3. s_quad_smin   : NEW — 2 spectrally closest quadrants, min(S_perp) across those 2
      4. s_angle_aff   : affine h_perp / (||d_in|| + 1e-8) on the smin-selected quadrant q_smin
      5. s_angle_quad  : origin-anchored shadow-invariant sin_theta_0 on q_smin
      6. x_in_max_u    : max(unscaled x_in) across all retained bands (for saturation mask >= 0.995)
    """
    n_pts = eval_coords.shape[0]
    B = cube.shape[2]
    M = dr_ring.shape[0]
    h_in = w_in // 2
    n_in = w_in * w_in
    inv_in = 1.0 / n_in
    scale_back = np.sqrt(float(B))

    q_sizes = np.zeros(4, dtype=np.int64)
    for m in range(M):
        q_sizes[q_ring[m]] += 1

    s_perp_full = np.full(n_pts, np.nan, dtype=np.float64)
    s_quad_lmin2 = np.empty(n_pts, dtype=np.float64)
    s_quad_gated = np.empty(n_pts, dtype=np.float64)
    s_quad_smin = np.empty(n_pts, dtype=np.float64)
    s_angle_aff = np.empty(n_pts, dtype=np.float64)
    s_angle_quad = np.empty(n_pts, dtype=np.float64)
    x_in_max_u = np.empty(n_pts, dtype=np.float64)

    for i in prange(n_pts):
        r = eval_coords[i, 2]
        c = eval_coords[i, 3]

        x_in = np.zeros(B, dtype=np.float64)
        for dr in range(-h_in, h_in + 1):
            for dc in range(-h_in, h_in + 1):
                for b in range(B):
                    x_in[b] += float(cube[r + dr, c + dc, b])
        max_x = -1.0
        for b in range(B):
            val = x_in[b] * inv_in
            x_in[b] = val
            if val > max_x:
                max_x = val
        x_in_max_u[i] = max_x * scale_back

        X_bg = np.empty((B, M), dtype=np.float64)
        for m in range(M):
            rr = r + dr_ring[m]
            cc = c + dc_ring[m]
            for b in range(B):
                X_bg[b, m] = float(cube[rr, cc, b])

        if compute_full_annulus:
            _, _, sp_f = _maxd_qr_core(X_bg, K_em, True, x_in)
            s_perp_full[i] = sp_f

        mu_d = np.empty(4, dtype=np.float64)
        l_q = np.empty(4, dtype=np.float64)
        s_q = np.empty(4, dtype=np.float64)
        ang0_q = np.empty(4, dtype=np.float64)
        anga_q = np.empty(4, dtype=np.float64)

        for q in range(4):
            mq = q_sizes[q]
            X_q = np.empty((B, mq), dtype=np.float64)
            col = 0
            for m in range(M):
                if q_ring[m] == q:
                    for b in range(B):
                        X_q[b, col] = X_bg[b, m]
                    col += 1
            md, lval, sval, a0, aa = _maxd_quad_full_metrics(X_q, K_em, x_in)
            mu_d[q] = md
            l_q[q] = lval
            s_q[q] = sval
            ang0_q[q] = a0
            anga_q[q] = aa

        # 1) 2nd-lowest L_bg quadrant
        l_ord = np.argsort(l_q)
        s_quad_lmin2[i] = s_q[l_ord[1]]

        # 2) Two quadrants closest to x_in in spectral mean mu_q
        d_ord = np.argsort(mu_d)
        q0 = d_ord[0]
        q1 = d_ord[1]

        # Lower-L_bg of the 2 closest (prior S_perp_quad_gated)
        q_lmin = q0 if l_q[q0] <= l_q[q1] else q1
        s_quad_gated[i] = s_q[q_lmin]

        # NEW: min(S_perp) of the 2 closest (S_perp_quad_gated_smin)
        q_smin = q0 if s_q[q0] <= s_q[q1] else q1
        s_quad_smin[i] = s_q[q_smin]
        s_angle_aff[i] = anga_q[q_smin]
        s_angle_quad[i] = ang0_q[q_smin]

    return (
        s_perp_full,
        s_quad_lmin2,
        s_quad_gated,
        s_quad_smin,
        s_angle_aff,
        s_angle_quad,
        x_in_max_u,
    )


# =============================================================================
# BAND HYGIENE & QUICK-LOOK RGB/NDVI EXTRACTION
# =============================================================================
def get_band_hygiene_and_dims(h5_path: Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Derive exact 416-band hygiene mask and full strip (H, W) dimensions."""
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")
    with h5py.File(h5_path, "r") as f:
        sr = f["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        if sr.ndim != 4:
            raise ValueError(f"Expected 4D [T,B,H,W] reflectance cube, got {sr.shape}")
        _, n_wl, full_h, full_w = sr.shape
        wl_all = np.asarray(sr.attrs["wavelengths"], dtype=np.float32)
        fillvalue = float(sr.fillvalue)
        probe = sr[0, :, 2400:2450, 250:350]
    keep_band = (wl_all >= WL_MIN_NM) & (wl_all <= WL_MAX_NM)
    for lo, hi in WATER_VAPOR_WINDOWS_NM:
        keep_band &= ~((wl_all >= lo) & (wl_all <= hi))
    probe_flat = probe.reshape(n_wl, -1)
    keep_band &= np.all(np.isfinite(probe_flat) & (probe_flat != fillvalue) & (probe_flat >= 0.0), axis=1)
    keep_band &= np.std(probe_flat, axis=1) > 1e-6
    wl_kept = wl_all[keep_band].copy()
    if int(keep_band.sum()) < K_EM + 5:
        raise RuntimeError(f"Insufficient retained bands: {int(keep_band.sum())}")
    print(f"Band hygiene  : retained N_bands = {int(keep_band.sum())} / {n_wl} | full strip = {full_h}x{full_w}")
    return keep_band, wl_kept, full_h, full_w


def load_roi_quicklook(
    h5_path: Path, roi: tuple[int, int, int, int], wl_kept: np.ndarray, keep_band: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load only 5 quick-look bands (470, 550, 660, 800, 1650 nm) for an ROI to build
    True-Color RGB, NDVI, 5-band albedo, and VIS albedo cleanly without keeping 416 bands in RAM.
    """
    r0, r1, c0, c1 = roi
    with h5py.File(h5_path, "r") as f:
        sr = f["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        wl_all = np.asarray(sr.attrs["wavelengths"], dtype=np.float32)
        fillvalue = float(sr.fillvalue)
        b_idx = [int(np.argmin(np.abs(wl_all - t))) for t in (470.0, 550.0, 660.0, 800.0, 1650.0)]
        q5 = sr[0, b_idx, r0:r1, c0:c1].astype(np.float32)

    valid5 = np.all(np.isfinite(q5) & (q5 != fillvalue) & (q5 >= 0.0), axis=0)
    if not np.any(valid5):
        raise RuntimeError(f"ROI {roi} contains zero valid pixels.")
    blu, grn, red, nir, _ = q5
    ndvi = np.where(valid5, (nir - red) / np.where(valid5, nir + red + 1e-8, 1.0), np.nan)
    alb5 = np.where(valid5, q5.mean(axis=0), np.nan)
    vis_alb = np.where(valid5, (red + grn + blu) / 3.0, np.nan)

    rgb = np.zeros((r1 - r0, c1 - c0, 3), dtype=np.float32)
    for ch, band in enumerate((red, grn, blu)):
        lo, hi = np.percentile(band[valid5], [2.0, 98.0])
        rgb[:, :, ch] = np.clip((band - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    rgb[~valid5] = 0.0
    return rgb, ndvi, alb5, vis_alb


def sweep_roi_chunked(
    h5_path: Path,
    roi: tuple[int, int, int, int],
    keep_band: np.ndarray,
    dr_ring: np.ndarray,
    dc_ring: np.ndarray,
    q_ring: np.ndarray,
    chunk_rows: int,
    eval_stride: int,
    run_vraw: bool,
    compute_full_sperp: bool,
    label: str,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Run chunked sweep (V_raw optional, R_LRX, full ArchB suite + sat_mask) over an ROI."""
    r0, r1, c0, c1 = roi
    margin = max(W_OUT // 2, VRAW_WIN // 2, W_IN // 2)
    rows_g = np.arange(r0 + margin, r1 - margin, eval_stride, dtype=np.int64)
    cols_g = np.arange(c0 + margin, c1 - margin, eval_stride, dtype=np.int64)
    gh, gw = len(rows_g), len(cols_g)

    keys = [
        "R_LRX",
        "S_perp",
        "S_perp_quad_lmin2",
        "S_perp_quad_gated",
        "S_perp_quad_gated_smin",
        "S_angle_aff",
        "S_angle_quad",
        "x_in_max_u",
    ]
    if run_vraw:
        keys.insert(0, "log10_V_raw")

    maps = {k: np.full((gh, gw), np.nan, dtype=np.float64) for k in keys}
    valid_grid = np.zeros((gh, gw), dtype=bool)
    runtimes = {"load": 0.0, "V_raw": 0.0, "ArchB_suite": 0.0, "R_LRX": 0.0}

    # Build overlapping chunk bounds
    chunks = []
    cur = r0
    while cur < r1:
        ev_lo = cur + margin if cur == r0 else cur
        ev_hi = min(r1 - margin, ev_lo + chunk_rows - 2 * margin)
        ld_lo = max(r0, ev_lo - margin)
        ld_hi = min(r1, ev_hi + margin)
        chunks.append((ld_lo, ld_hi, ev_lo, ev_hi))
        if ev_hi >= r1 - margin:
            break
        cur = ev_hi

    h_in = W_IN // 2
    h_vr = VRAW_WIN // 2
    total_pts = 0
    jit_ready = False

    for ci, (ld_lo, ld_hi, ev_lo, ev_hi) in enumerate(chunks, start=1):
        t0 = time.perf_counter()
        cube_s, valid_px = load_chunk_scaled(h5_path, ld_lo, ld_hi, c0, c1, keep_band)
        runtimes["load"] += time.perf_counter() - t0

        gi_chunk = np.where((rows_g >= ev_lo) & (rows_g < ev_hi))[0]
        if gi_chunk.size == 0:
            continue

        coords = []
        for gi in gi_chunk:
            rl = int(rows_g[gi] - ld_lo)
            for gj in range(gw):
                cl = int(cols_g[gj] - c0)
                if not valid_px[rl - h_in : rl + h_in + 1, cl - h_in : cl + h_in + 1].all():
                    continue
                if run_vraw and not valid_px[rl - h_vr : rl + h_vr + 1, cl - h_vr : cl + h_vr + 1].all():
                    continue
                if not valid_px[rl + dr_ring, cl + dc_ring].all():
                    continue
                coords.append((gi, gj, rl, cl))

        if not coords:
            raise RuntimeError(f"{label} chunk {ci} has zero valid evaluation points.")
        eval_coords = np.asarray(coords, dtype=np.int64)
        total_pts += len(eval_coords)
        print(f"  [{label} chunk {ci}/{len(chunks)}] [{ld_lo}:{ld_hi}, {c0}:{c1}] -> {len(eval_coords)} valid pts")

        if not jit_ready:
            probe = eval_coords[:4]
            if run_vraw:
                _ = run_vraw_baseline(cube_s, probe, VRAW_WIN, K_EM)
            _ = run_rlrx_woodbury(cube_s, probe, dr_ring, dc_ring, W_IN, RX_REG_LAMBDA)
            _ = run_archB_suite_with_smin(cube_s, probe, dr_ring, dc_ring, q_ring, W_IN, K_EM, compute_full_sperp)
            jit_ready = True

        gis, gjs = eval_coords[:, 0], eval_coords[:, 1]
        valid_grid[gis, gjs] = True

        if run_vraw:
            t0 = time.perf_counter()
            vr = run_vraw_baseline(cube_s, eval_coords, VRAW_WIN, K_EM)
            runtimes["V_raw"] += time.perf_counter() - t0
            if not np.all(np.isfinite(vr)):
                raise RuntimeError(f"{label}: non-finite values in V_raw")
            maps["log10_V_raw"][gis, gjs] = vr

        t0 = time.perf_counter()
        sp_f, sq_l2, sq_g, sq_sm, sang_a, sang_0, xmax_u = run_archB_suite_with_smin(
            cube_s, eval_coords, dr_ring, dc_ring, q_ring, W_IN, K_EM, compute_full_sperp
        )
        runtimes["ArchB_suite"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        rx = run_rlrx_woodbury(cube_s, eval_coords, dr_ring, dc_ring, W_IN, RX_REG_LAMBDA)
        runtimes["R_LRX"] += time.perf_counter() - t0

        for nm, arr in [
            ("S_perp_quad_lmin2", sq_l2),
            ("S_perp_quad_gated", sq_g),
            ("S_perp_quad_gated_smin", sq_sm),
            ("S_angle_aff", sang_a),
            ("S_angle_quad", sang_0),
            ("R_LRX", rx),
        ]:
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"{label}: non-finite values in {nm}")

        maps["S_perp"][gis, gjs] = sp_f
        maps["S_perp_quad_lmin2"][gis, gjs] = sq_l2
        maps["S_perp_quad_gated"][gis, gjs] = sq_g
        maps["S_perp_quad_gated_smin"][gis, gjs] = sq_sm
        maps["S_angle_aff"][gis, gjs] = sang_a
        maps["S_angle_quad"][gis, gjs] = sang_0
        maps["x_in_max_u"][gis, gjs] = xmax_u
        maps["R_LRX"][gis, gjs] = rx

        del cube_s, valid_px

    print(
        f"[{label}] Done: {total_pts} pts | load={runtimes['load']:.1f}s, "
        f"V_raw={runtimes['V_raw']:.1f}s, ArchB_suite={runtimes['ArchB_suite']:.1f}s, "
        f"R_LRX={runtimes['R_LRX']:.1f}s"
    )
    return maps, valid_grid, rows_g, cols_g, runtimes


# =============================================================================
# TASK 1: NON-SATURATED SOUTH BRUSH CANDIDATE HUNT & FULL-RES CHIPS
# =============================================================================
def hunt_south_brush_candidates(
    maps: dict[str, np.ndarray],
    valid_grid: np.ndarray,
    sat_mask: np.ndarray,
    rows_g: np.ndarray,
    cols_g: np.ndarray,
) -> tuple[list[dict], dict[str, np.ndarray], dict[str, float]]:
    """
    1. Quantify % of top-0.3% South Brush detections that are saturated (>= 0.995)
       for each detector.
    2. Exclude `sat_mask`, standardize on clean non-saturated South Brush, cluster
       connected components (area >= 4, > 99.7th pct), and select SB1-SB6:
         - 2 Consensus (explicitly checking the yellow feature near 52-53 m, ~2 m)
         - 3 B2-Advantage (2 gated_smin + 1 angle_aff)
         - 1 RX-Only non-saturated control
    """
    det_keys = [
        "R_LRX",
        "S_perp",
        "S_perp_quad_lmin2",
        "S_perp_quad_gated",
        "S_perp_quad_gated_smin",
        "S_angle_aff",
        "S_angle_quad",
    ]
    sat_pct_top: dict[str, float] = {}
    for k in det_keys:
        vals = maps[k][valid_grid]
        thr = float(np.percentile(vals, PCT_THRESH))
        top_mask = valid_grid & (maps[k] >= thr)
        sat_pct_top[k] = 100.0 * float((top_mask & sat_mask).sum()) / max(int(top_mask.sum()), 1)

    clean_mask = valid_grid & (~sat_mask)
    n_clean = int(clean_mask.sum())
    if n_clean < 1000:
        raise RuntimeError(f"Too few non-saturated South Brush pixels: {n_clean}")
    print(
        f"Saturation    : sat_mask = {int(sat_mask.sum())} / {int(valid_grid.sum())} "
        f"({100.0 * sat_mask.sum() / valid_grid.sum():.2f}% of South Brush)"
    )

    z_maps: dict[str, np.ndarray] = {}
    rank_maps: dict[str, np.ndarray] = {}
    c_idx = np.where(clean_mask)
    for k in det_keys + ["log10_V_raw"]:
        vals = maps[k][clean_mask]
        med = float(np.median(vals))
        q25, q75 = np.percentile(vals, [25.0, 75.0])
        iqr = max(float(q75 - q25), 1e-12)
        z_maps[k] = (maps[k] - med) / iqr

        order = np.argsort(vals)
        ranks = np.empty(n_clean, dtype=np.float64)
        ranks[order] = np.linspace(0.0, 100.0, n_clean)
        rm = np.full_like(maps[k], np.nan)
        rm[c_idx] = ranks
        rank_maps[k] = rm

    def _clusters(key: str) -> list[dict]:
        vals = maps[key][clean_mask]
        thr = float(np.percentile(vals, PCT_THRESH))
        hot = clean_mask & (maps[key] >= thr)
        labeled, n_lab = ndimage.label(hot, structure=np.ones((3, 3), dtype=int))
        out = []
        for lab in range(1, n_lab + 1):
            pts = np.argwhere(labeled == lab)
            if len(pts) < MIN_CLUSTER_PTS:
                continue
            pk = pts[int(np.argmax(maps[key][pts[:, 0], pts[:, 1]]))]
            gi, gj = int(pk[0]), int(pk[1])
            out.append({
                "gi": gi,
                "gj": gj,
                "r": int(rows_g[gi]),
                "c": int(cols_g[gj]),
                "area": len(pts),
                "source": key,
                "z_smin": float(z_maps["S_perp_quad_gated_smin"][gi, gj]),
                "z_gated": float(z_maps["S_perp_quad_gated"][gi, gj]),
                "z_ang_aff": float(z_maps["S_angle_aff"][gi, gj]),
                "z_ang_quad": float(z_maps["S_angle_quad"][gi, gj]),
                "z_rlrx": float(z_maps["R_LRX"][gi, gj]),
                "z_vraw": float(z_maps["log10_V_raw"][gi, gj]),
                "rk_smin": float(rank_maps["S_perp_quad_gated_smin"][gi, gj]),
                "rk_ang_aff": float(rank_maps["S_angle_aff"][gi, gj]),
                "rk_rlrx": float(rank_maps["R_LRX"][gi, gj]),
                "x_max_u": float(maps["x_in_max_u"][gi, gj]),
            })
        return out

    cl_smin = _clusters("S_perp_quad_gated_smin")
    cl_ang = _clusters("S_angle_aff")
    cl_rx = _clusters("R_LRX")
    print(
        f"Non-sat clust : S_perp_quad_gated_smin={len(cl_smin)}, "
        f"S_angle_aff={len(cl_ang)}, R_LRX={len(cl_rx)}"
    )

    selected: list[dict] = []

    def _far_enough(cand: dict) -> bool:
        for s in selected:
            if np.hypot(cand["r"] - s["r"], cand["c"] - s["c"]) < MIN_CAND_SEP_PX:
                return False
        return True

    # 1a) Explicitly inspect the bright yellow feature near ~52-53 m along-track, ~2 m cross-track
    yr0, yr1, yc0, yc1 = YELLOW_FEATURE_BOX
    yellow_cands = [
        c for c in (cl_smin + cl_rx)
        if (yr0 <= c["r"] <= yr1) and (yc0 <= c["c"] <= yc1)
    ]
    if yellow_cands:
        yellow_cands.sort(key=lambda x: x["z_smin"] + 0.25 * x["z_rlrx"], reverse=True)
        yc = dict(yellow_cands[0])
        yc["category"] = "Consensus (Yellow)" if yc["rk_rlrx"] >= 98.0 else "B2-Adv (Yellow)"
        selected.append(yc)
        print(
            f"Yellow ~52-53m: found cluster at global ({yc['r']}, {yc['c']}), "
            f"area={yc['area']}, Z_smin={yc['z_smin']:.1f}, Z_RX={yc['z_rlrx']:.1f}"
        )
    else:
        # Check highest non-saturated pixel inside the yellow box even if area < 4
        y_box_mask = (
            clean_mask
            & (rows_g[:, None] >= yr0) & (rows_g[:, None] <= yr1)
            & (cols_g[None, :] >= yc0) & (cols_g[None, :] <= yc1)
        )
        if np.any(y_box_mask):
            sc = np.where(y_box_mask, z_maps["S_perp_quad_gated_smin"] + 0.5 * z_maps["R_LRX"], -np.inf)
            gi, gj = np.unravel_index(int(np.argmax(sc)), sc.shape)
            selected.append({
                "gi": int(gi), "gj": int(gj), "r": int(rows_g[gi]), "c": int(cols_g[gj]),
                "area": 1, "source": "yellow_box", "category": "Consensus (Yellow)",
                "z_smin": float(z_maps["S_perp_quad_gated_smin"][gi, gj]),
                "z_gated": float(z_maps["S_perp_quad_gated"][gi, gj]),
                "z_ang_aff": float(z_maps["S_angle_aff"][gi, gj]),
                "z_ang_quad": float(z_maps["S_angle_quad"][gi, gj]),
                "z_rlrx": float(z_maps["R_LRX"][gi, gj]),
                "z_vraw": float(z_maps["log10_V_raw"][gi, gj]),
                "rk_smin": float(rank_maps["S_perp_quad_gated_smin"][gi, gj]),
                "rk_ang_aff": float(rank_maps["S_angle_aff"][gi, gj]),
                "rk_rlrx": float(rank_maps["R_LRX"][gi, gj]),
                "x_max_u": float(maps["x_in_max_u"][gi, gj]),
            })
            print(f"Yellow ~52-53m: peak pixel at global ({rows_g[gi]}, {cols_g[gj]})")

    # 1b) Remaining Consensus candidates
    cons_pool = [c for c in cl_smin if c["rk_rlrx"] >= 98.5]
    cons_pool.sort(key=lambda x: min(x["z_smin"], x["z_rlrx"]), reverse=True)
    for c in cons_pool:
        if len([s for s in selected if s["category"].startswith("Consensus")]) >= N_CONSENSUS:
            break
        if _far_enough(c):
            cc = dict(c)
            cc["category"] = "Consensus"
            selected.append(cc)

    # 2) B2-Advantage candidates: 2 from gated_smin + 1 from angle_aff
    b2_smin_pool = sorted(cl_smin, key=lambda x: x["rk_smin"] - x["rk_rlrx"], reverse=True)
    for c in b2_smin_pool:
        if len([s for s in selected if s["category"] == "B2-Adv (smin)"]) >= max(1, N_B2_ADV - 1):
            break
        if _far_enough(c):
            cc = dict(c)
            cc["category"] = "B2-Adv (smin)"
            selected.append(cc)

    b2_ang_pool = sorted(cl_ang, key=lambda x: x["rk_ang_aff"] - x["rk_rlrx"], reverse=True)
    for c in b2_ang_pool:
        if len([s for s in selected if s["category"].startswith("B2-Adv")]) >= N_B2_ADV:
            break
        if _far_enough(c):
            cc = dict(c)
            cc["category"] = "B2-Adv (ang_aff)"
            selected.append(cc)

    # 3) RX-Only non-saturated control
    rx_pool = sorted(cl_rx, key=lambda x: x["rk_rlrx"] - x["rk_smin"], reverse=True)
    for c in rx_pool:
        if len([s for s in selected if s["category"] == "RX-Only"]) >= N_RX_ONLY:
            break
        if _far_enough(c):
            cc = dict(c)
            cc["category"] = "RX-Only"
            selected.append(cc)

    for idx, cand in enumerate(selected, start=1):
        cand["id"] = f"SB{idx}"

    return selected, z_maps, sat_pct_top


def extract_smin_pixel_spectra(
    cube_scaled: np.ndarray,
    r: int,
    c: int,
    dr_ring: np.ndarray,
    dc_ring: np.ndarray,
    q_ring: np.ndarray,
    wl_kept: np.ndarray,
) -> dict:
    """Exact Python extraction of gated-smin selected quadrant E_bg, x_in, and %SWIR_h_perp."""
    B = cube_scaled.shape[2]
    scale_back = np.sqrt(float(B))
    h_in = W_IN // 2
    x_in_s = (
        cube_scaled[r - h_in : r + h_in + 1, c - h_in : c + h_in + 1, :]
        .reshape(-1, B)
        .astype(np.float64)
        .mean(axis=0)
    )
    X_bg_s = cube_scaled[r + dr_ring, c + dc_ring, :].T.astype(np.float64)

    q_info = []
    for q in range(4):
        Xq = X_bg_s[:, q_ring == q]
        mu_q = Xq.mean(axis=1)
        mu_d = float(np.linalg.norm(x_in_s - mu_q))

        norms_sq = np.sum(Xq * Xq, axis=0)
        idx_max = int(np.argmax(norms_sq))
        idx_min = int(np.argmin(norms_sq))
        sel = [idx_max, idx_min]
        used = np.zeros(Xq.shape[1], dtype=bool)
        used[idx_max] = True
        used[idx_min] = True
        R_res = Xq - Xq[:, idx_min : idx_min + 1]
        d1 = R_res[:, idx_max].copy()
        h1 = np.linalg.norm(d1)
        if h1 > 1e-12:
            q1 = d1 / h1
            R_res -= np.outer(q1, q1 @ R_res)
        for _ in range(2, K_EM):
            rn = np.sum(R_res * R_res, axis=0)
            rn[used] = -1.0
            idx_next = int(np.argmax(rn))
            sel.append(idx_next)
            used[idx_next] = True
            dk = R_res[:, idx_next].copy()
            hk = np.linalg.norm(dk)
            if hk > 1e-12 and len(sel) < K_EM:
                qk = dk / hk
                R_res -= np.outer(qk, qk @ R_res)
        E_q = Xq[:, sel]
        ref_k = int(np.argmin(np.sum((E_q - mu_q[:, None]) ** 2, axis=0)))
        others = [k for k in range(K_EM) if k != ref_k]
        D_q = E_q[:, others] - E_q[:, ref_k : ref_k + 1]
        Q_q, R_q = np.linalg.qr(D_q, mode="reduced")
        L_q = float(np.exp(np.mean(np.log(np.abs(np.diag(R_q)) + 1e-12))))
        d_in = x_in_s - E_q[:, ref_k]
        r_perp = d_in - Q_q @ (Q_q.T @ d_in)
        h_perp = float(np.linalg.norm(r_perp))
        s_q = h_perp / (L_q + 1e-8)
        q_info.append((mu_d, s_q, L_q, E_q, r_perp, h_perp))

    d_ord = np.argsort([x[0] for x in q_info])
    q0, q1 = int(d_ord[0]), int(d_ord[1])
    q_smin = q0 if q_info[q0][1] <= q_info[q1][1] else q1
    _, s_val, L_bg, E_bg_s, r_perp, h_perp = q_info[q_smin]

    swir_mask = wl_kept >= 970.0
    swir_pct = 100.0 * float(np.sum(r_perp[swir_mask] ** 2)) / (float(np.sum(r_perp * r_perp)) + 1e-18)
    x_in_u = x_in_s * scale_back

    return {
        "E_bg_u": E_bg_s * scale_back,
        "x_in_u": x_in_u,
        "swir_pct": swir_pct,
        "max_refl": float(np.max(x_in_u)),
        "is_sat": bool(np.max(x_in_u) >= SAT_THRESH),
        "s_smin": s_val,
    }


def evaluate_south_brush_chip(
    h5_path: Path,
    cand: dict,
    keep_band: np.ndarray,
    wl_kept: np.ndarray,
    dr_ring: np.ndarray,
    dc_ring: np.ndarray,
    q_ring: np.ndarray,
    full_h: int,
    full_w: int,
) -> dict:
    """Run EVAL_STRIDE=1 chip (150x150) for R_LRX, PCA_res, S_perp_quad_gated_smin, S_angle_aff."""
    margin = W_OUT // 2
    half_c = CHIP_SIZE // 2
    rc, cc = cand["r"], cand["c"]

    r0 = max(0, rc - half_c - margin)
    r1 = min(full_h, rc + half_c + margin)
    c0 = max(0, cc - half_c - margin)
    c1 = min(full_w, cc + half_c + margin)

    cube_s, valid_px = load_chunk_scaled(h5_path, r0, r1, c0, c1, keep_band)
    rows_l, cols_l, valid_grid, eval_coords = build_eval_grid(
        valid_px, dr_ring, dc_ring, W_IN, W_OUT, VRAW_WIN, eval_stride=1
    )
    gh, gw = valid_grid.shape

    rlrx_v = run_rlrx_woodbury(cube_s, eval_coords, dr_ring, dc_ring, W_IN, RX_REG_LAMBDA)
    pca_v = run_pca_residual(cube_s, eval_coords, dr_ring, dc_ring, W_IN, K_EM - 1)
    _, _, _, smin_v, ang_aff_v, _, _ = run_archB_suite_with_smin(
        cube_s, eval_coords, dr_ring, dc_ring, q_ring, W_IN, K_EM, False
    )

    def _grid(v: np.ndarray) -> np.ndarray:
        g = np.full((gh, gw), np.nan, dtype=np.float64)
        g[eval_coords[:, 0], eval_coords[:, 1]] = v
        return g

    pca_map = _grid(pca_v)
    cr = rc - (r0 + int(rows_l[0]))
    cc_l = cc - (c0 + int(cols_l[0]))

    # Compute chip-standardized Z_PCA at candidate center
    pca_valid = pca_map[np.isfinite(pca_map)]
    p_med = float(np.median(pca_valid))
    p_q25, p_q75 = np.percentile(pca_valid, [25.0, 75.0])
    p_iqr = max(float(p_q75 - p_q25), 1e-12)
    z_pca_chip = float((pca_map[cr, cc_l] - p_med) / p_iqr)

    # Local RGB stretched on chip
    scale_back = np.float32(np.sqrt(float(cube_s.shape[2])))
    b_r = int(np.argmin(np.abs(wl_kept - 660.0)))
    b_g = int(np.argmin(np.abs(wl_kept - 550.0)))
    b_b = int(np.argmin(np.abs(wl_kept - 470.0)))
    sub_rgb = np.stack([cube_s[:, :, b_r], cube_s[:, :, b_g], cube_s[:, :, b_b]], axis=2) * scale_back
    sub_rgb_c = sub_rgb[rows_l[0] : rows_l[-1] + 1, cols_l[0] : cols_l[-1] + 1, :]
    v_crop = valid_px[rows_l[0] : rows_l[-1] + 1, cols_l[0] : cols_l[-1] + 1]
    rgb_chip = np.zeros_like(sub_rgb_c, dtype=np.float32)
    for ch in range(3):
        vals = sub_rgb_c[:, :, ch][v_crop]
        lo, hi = np.percentile(vals, [2.0, 98.0])
        rgb_chip[:, :, ch] = np.clip((sub_rgb_c[:, :, ch] - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    rgb_chip[~v_crop] = 0.0

    spec = extract_smin_pixel_spectra(cube_s, rc - r0, cc - c0, dr_ring, dc_ring, q_ring, wl_kept)
    nir_idx = int(np.argmin(np.abs(wl_kept - 800.0)))
    swir_idx = int(np.argmin(np.abs(wl_kept - 1650.0)))
    x_u = spec["x_in_u"]
    vis_alb = float(np.mean(x_u[[b_r, b_g, b_b]]))
    ndvi_c = float((x_u[nir_idx] - x_u[b_r]) / (x_u[nir_idx] + x_u[b_r] + 1e-8))
    swir_c = float(x_u[swir_idx])

    return {
        "cand": cand,
        "rgb_chip": rgb_chip,
        "R_LRX": _grid(rlrx_v),
        "PCA_res": pca_map,
        "S_perp_quad_gated_smin": _grid(smin_v),
        "S_angle_aff": _grid(ang_aff_v),
        "center_local": (cr, cc_l),
        "spec": spec,
        "z_pca_chip": z_pca_chip,
        "vis_alb": vis_alb,
        "ndvi": ndvi_c,
        "swir1650": swir_c,
    }


# =============================================================================
# REQUIRED 300 DPI FIGURES
# =============================================================================
def plot_fig1_south_brush_maps(
    rgb_sb: np.ndarray,
    maps_sb: dict[str, np.ndarray],
    sat_mask: np.ndarray,
    rows_g: np.ndarray,
    cols_g: np.ndarray,
    candidates: list[dict],
    roi: tuple[int, int, int, int],
    out_path: Path,
) -> None:
    """6 stacked horizontal panels across South Brush (47.5 - 75.5 m)."""
    r0, r1, c0, c1 = roi
    ext_full = [r0 * 0.01, r1 * 0.01, c1 * 0.01, c0 * 0.01]
    ext_grid = [rows_g[0] * 0.01, rows_g[-1] * 0.01, cols_g[-1] * 0.01, cols_g[0] * 0.01]

    panels = [
        ("(a) South Brush True-Color RGB + Non-Sat Candidates (SB1–SB6) + Saturated Glint (Magenta)", None, None),
        ("(b) Baseline 0: Raw Spectral Complexity log10(V_raw)", maps_sb["log10_V_raw"], "log10(V_raw)"),
        ("(c) Baseline 1: Regularized Local RX (R_LRX)", maps_sb["R_LRX"], "Mahalanobis²"),
        ("(d) Arch B2 Gated 4-Quad (argmin L_bg: S_perp_quad_gated)", maps_sb["S_perp_quad_gated"], "S_quad_gated"),
        ("(e) Arch B2 Gated-Min 4-Quad (NEW: S_perp_quad_gated_smin)", maps_sb["S_perp_quad_gated_smin"], "S_quad_smin"),
        ("(f) Arch B2 Affine Subspace Angle (S_angle_aff)", maps_sb["S_angle_aff"], "sin(θ_aff)"),
    ]

    fig, axes = plt.subplots(6, 1, figsize=(18.0, 14.5), sharex=True, constrained_layout=True)
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#141414")

    cat_colors = {
        "Consensus": "#00E5FF",
        "Consensus (Yellow)": "#FFEA00",
        "B2-Adv (Yellow)": "#FFEA00",
        "B2-Adv (smin)": "#76FF03",
        "B2-Adv (ang_aff)": "#FFB300",
        "RX-Only": "#FF4081",
    }

    # Build sparse magenta overlay for saturated glint pixels on RGB
    sat_rgba = np.zeros((sat_mask.shape[0], sat_mask.shape[1], 4), dtype=np.float32)
    sat_rgba[sat_mask] = [1.0, 0.0, 0.85, 0.72]

    for idx, (ax, (title, arr, clabel)) in enumerate(zip(axes, panels)):
        if arr is None:
            ax.imshow(np.transpose(rgb_sb, (1, 0, 2)), extent=ext_full, aspect="auto")
            ax.imshow(np.transpose(sat_rgba, (1, 0, 2)), extent=ext_grid, aspect="auto", interpolation="nearest")
        else:
            vals = arr[np.isfinite(arr)]
            vmin, vmax = np.percentile(vals, [2.0, 98.0])
            im = ax.imshow(arr.T, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext_grid, aspect="auto", interpolation="nearest")
            ax.set_xlim(ext_full[0], ext_full[1])
            ax.set_ylim(ext_full[2], ext_full[3])
            cbar = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.008)
            cbar.set_label(clabel, fontsize=8)
            cbar.ax.tick_params(labelsize=7.5)

        ax.set_title(title, fontsize=9.8, fontweight="bold", loc="left")
        ax.set_ylabel("Cross (m)", fontsize=8)
        ax.tick_params(labelsize=7.8)

        if idx in (0, 4, 5):
            for cand in candidates:
                col_c = cat_colors.get(cand["category"], "white")
                xm, ym = cand["r"] * 0.01, cand["c"] * 0.01
                ax.scatter([xm], [ym], s=60, facecolors="none", edgecolors=col_c, linewidths=1.7, zorder=6)
                ax.text(
                    xm + 0.25,
                    max(c0 * 0.01 + 0.45, ym - 0.12),
                    cand["id"],
                    color=col_c,
                    fontsize=8,
                    fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=1.0),
                    zorder=7,
                )

    axes[-1].set_xlabel("Global along-track distance (m)", fontsize=9.5)
    fig.suptitle(
        "Remaining South Brush Sweep (47.5–75.5 m, 28.0 m × 6.0 m, EVAL_STRIDE=3, 2nd–98th Percentile Stretch)",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_south_brush_chips(
    chip_results: list[dict],
    wl_kept: np.ndarray,
    out_path: Path,
) -> None:
    """6-row x 5-col full-res (1.5 m x 1.5 m) gallery for SB1-SB6."""
    n_rows = len(chip_results)
    fig, axes = plt.subplots(
        n_rows, 5, figsize=(19.0, 3.15 * n_rows),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0, 1.65]},
        constrained_layout=True,
    )
    if n_rows == 1:
        axes = axes[None, :]

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#151515")

    gaps = np.where(np.diff(wl_kept) > 15.0)[0]
    wl_p = wl_kept.astype(np.float64)

    def _breaks(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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

    col_titles = [
        "(i) Zoomed RGB (1.5×1.5 m)",
        "(ii) Full-Res R_LRX",
        "(iii) Full-Res PCA_res",
        "(iv) Full-Res S_perp_quad_gated_smin",
        "(v) 1D VNIR+SWIR Spectra (x_in vs Local E_bg)",
    ]

    for row_i, res in enumerate(chip_results):
        cand = res["cand"]
        cr, cc = res["center_local"]
        ch_h, ch_w, _ = res["rgb_chip"].shape
        ext_c = [0.0, ch_w * 0.01, ch_h * 0.01, 0.0]

        ax = axes[row_i, 0]
        ax.imshow(res["rgb_chip"], extent=ext_c)
        ax.scatter([cc * 0.01], [cr * 0.01], s=65, facecolors="none", edgecolors="cyan", lw=1.6)
        ax.set_ylabel(
            f"{cand['id']} [{cand['category']}]\n(r={cand['r']}, c={cand['c']})",
            fontsize=8.3,
            fontweight="bold",
        )
        ax.tick_params(labelsize=7)

        for col_j, mkey in enumerate(("R_LRX", "PCA_res", "S_perp_quad_gated_smin"), start=1):
            ax = axes[row_i, col_j]
            arr = res[mkey]
            vals = arr[np.isfinite(arr)]
            vmin, vmax = np.percentile(vals, [2.0, 99.0])
            im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext_c, interpolation="nearest")
            ax.scatter([cc * 0.01], [cr * 0.01], s=65, facecolors="none", edgecolors="cyan", lw=1.5)
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            cbar.ax.tick_params(labelsize=6.5)
            ax.tick_params(labelsize=7)

        ax = axes[row_i, 4]
        spec = res["spec"]
        E_u = spec["E_bg_u"]
        x_u = spec["x_in_u"]
        for k in range(E_u.shape[1]):
            wx, wy = _breaks(E_u[:, k])
            lbl = "Local Brush E_bg (K=5)" if (k == 0 and row_i == 0) else None
            ax.plot(wx, wy, color="#2E8B57", alpha=0.48, lw=0.95, label=lbl)
        wx, wy = _breaks(x_u)
        ax.plot(wx, wy, color="#D32F2F", lw=1.8, label="Candidate Core x_in" if row_i == 0 else None)

        for lo, hi in WATER_VAPOR_WINDOWS_NM:
            ax.axvspan(lo, hi, color="#CCCCCC", alpha=0.35)
        ax.axvline(970.0, color="#34495E", lw=1.0, ls=":")
        ax.axhline(SAT_THRESH, color="#E91E63", lw=0.9, ls="--", alpha=0.55)

        sat_tag = "SATURATED" if spec["is_sat"] else f"CLEAN (max={spec['max_refl']:.2f})"
        ax.text(
            0.98,
            0.94,
            f"{sat_tag} | %SWIR={spec['swir_pct']:.1f}%\n"
            f"Z_smin={cand['z_smin']:.1f}, Z_ang={cand['z_ang_aff']:.1f}\n"
            f"Z_RX={cand['z_rlrx']:.1f}, Z_PCA(chip)={res['z_pca_chip']:.1f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.3,
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="#999999", boxstyle="round,pad=0.22"),
        )
        ax.set_xlim(WL_MIN_NM, WL_MAX_NM)
        ax.set_ylim(0.0, max(0.45, min(1.06, float(np.nanmax(x_u)) * 1.15), float(np.nanmax(E_u)) * 1.08))
        ax.set_ylabel("Refl", fontsize=7.8)
        ax.tick_params(labelsize=7.2)
        ax.grid(True, alpha=0.22)
        if row_i == 0:
            ax.legend(loc="upper left", fontsize=7.5, frameon=True)
            for j, ct in enumerate(col_titles):
                axes[0, j].set_title(ct, fontsize=9.8, fontweight="bold")
        if row_i == n_rows - 1:
            ax.set_xlabel("Wavelength (nm)  [Dotted: 970 nm split | Dashed magenta: 0.995 saturation]", fontsize=8.3)
            for j in range(4):
                axes[row_i, j].set_xlabel("Distance (m)", fontsize=8)

    fig.suptitle(
        "South Brush Non-Saturated Candidate Gallery (SB1–SB6, 1 cm GSD Full-Resolution Chips & Spectra)",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig3_gating_and_angle_tradeoff(
    bench: dict[str, dict[str, float]],
    maps_sb: dict[str, np.ndarray],
    sb_sun: np.ndarray,
    sb_shd: np.ndarray,
    sat_pct_top: dict[str, float],
    out_path: Path,
) -> None:
    """
    Two-panel summary figure:
      Left : Dirt P99.5 Contrast (↑) vs. Boundary P99.5 Z (↓) Pareto scatter plot.
      Right: Top — South Brush Sunlit vs. Shaded density histograms (R_LRX, S_perp_quad_gated_smin, S_angle_aff).
             Bottom — Stacked bar showing % of top-0.3% South Brush triggers caused by NIR saturation (>= 0.995).
    """
    fig = plt.figure(figsize=(17.0, 8.2), constrained_layout=True)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.25], wspace=0.14)

    # Left panel: Dirt Target Contrast vs. Boundary Ridge Pareto Plot
    ax_pareto = fig.add_subplot(outer[0])
    pareto_methods = [
        ("R_LRX", "R_LRX (λ=0.05)", "#8E44AD", "s", (14, -10)),
        ("S_perp_quad_lmin2", "S_perp_quad_lmin2", "#E67E22", "^", (-45, -52)),
        ("S_perp_quad_gated", "S_perp_quad_gated", "#D35400", "v", (14, 24)),
        ("S_perp_quad_gated_smin", "S_perp_quad_gated_smin (NEW)", "#27AE60", "o", (-28, 34)),
        ("S_angle_aff", "S_angle_aff", "#2980B9", "D", (18, -42)),
    ]

    xs_p, ys_p = [], []
    for k, lbl, col, mk, offset in pareto_methods:
        x = bench[k]["bnd_p995"]
        y = bench[k]["dirt_p995"]
        xs_p.append(x)
        ys_p.append(y)
        ax_pareto.scatter([x], [y], s=140, c=col, marker=mk, edgecolor="black", lw=1.2, zorder=6)
        ax_pareto.annotate(
            f"{lbl}\n(Dirt P99.5={y:.1f}, P99.9={bench[k]['dirt_p999']:.1f};\nBnd P99.5={x:.1f})",
            (x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if k == "S_perp_quad_gated_smin" else "normal",
            arrowprops=dict(arrowstyle="-", color=col, lw=1.1, shrinkA=0, shrinkB=6),
            bbox=dict(facecolor="white", alpha=0.90, edgecolor=col, boxstyle="round,pad=0.25"),
            zorder=7,
        )

    ax_pareto.set_xlim(0.0, max(xs_p) * 1.55)
    ax_pareto.set_ylim(0.0, max(ys_p) * 1.24)
    ax_pareto.annotate(
        "Ideal Region\n(High Target Contrast,\nLow Boundary Spike)",
        xy=(max(xs_p) * 0.14, max(ys_p) * 1.12),
        xytext=(max(xs_p) * 0.30, max(ys_p) * 1.07),
        arrowprops=dict(arrowstyle="->", color="#1B5E20", lw=1.8),
        fontsize=8.8,
        fontweight="bold",
        color="#1B5E20",
        bbox=dict(facecolor="#E8F5E9", alpha=0.88, edgecolor="#27AE60", boxstyle="round,pad=0.3"),
    )
    ax_pareto.set_xlabel("Dirt–Brush Boundary False-Alarm Spike (Boundary P99.5 Z, ↓ better)", fontsize=9.5)
    ax_pareto.set_ylabel("Dirt Target Contrast Excl. Cal. Panels (Dirt P99.5 Z, ↑ better)", fontsize=9.5)
    ax_pareto.set_title("Task 2 Benchmark: Target Contrast vs. Boundary Ridge Suppression", fontsize=10.5, fontweight="bold")
    ax_pareto.grid(True, alpha=0.3)

    # Right column: top = 3 Sunlit-vs-Shaded histograms, bottom = saturation contamination bar chart
    right_gs = outer[1].subgridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.32)

    hist_gs = right_gs[0].subgridspec(1, 3, wspace=0.22)
    hist_specs = [
        ("R_LRX", "R_LRX"),
        ("S_perp_quad_gated_smin", "S_perp_quad_gated_smin"),
        ("S_angle_aff", "S_angle_aff"),
    ]
    for hi_i, (k, title) in enumerate(hist_specs):
        ax = fig.add_subplot(hist_gs[0, hi_i])
        v_sun = maps_sb[k][sb_sun]
        v_shd = maps_sb[k][sb_shd]
        lo, hi = np.percentile(np.concatenate([v_sun, v_shd]), [0.5, 98.5])
        bins = np.linspace(lo, hi, 48)
        ax.hist(v_sun, bins=bins, density=True, alpha=0.52, color="#27AE60", label="Sunlit Brush", edgecolor="none")
        ax.hist(v_shd, bins=bins, density=True, alpha=0.52, color="#2980B9", label="Shaded Brush", edgecolor="none")
        ax.axvline(np.median(v_sun), color="#145A32", lw=1.4, ls="--")
        ax.axvline(np.median(v_shd), color="#1B4F72", lw=1.4, ls="--")
        ax.text(
            0.96, 0.94,
            f"|Δ|/IQR={bench[k]['sb_shift']:.2f}\nWass={bench[k]['sb_wass']:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="#999999", boxstyle="round,pad=0.2"),
        )
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.tick_params(labelsize=7.5)
        ax.grid(True, alpha=0.22)
        if hi_i == 0:
            ax.set_ylabel("Density", fontsize=8.5)
            ax.legend(loc="center right", fontsize=7.3, frameon=True)

    # Bottom-right: Saturation fraction in Top-0.3% South Brush detections
    ax_sat = fig.add_subplot(right_gs[1])
    bar_keys = [
        ("R_LRX", "R_LRX"),
        ("S_perp", "S_perp"),
        ("S_perp_quad_lmin2", "Quad\nlmin2"),
        ("S_perp_quad_gated", "Quad\ngated"),
        ("S_perp_quad_gated_smin", "Quad\ngated_smin"),
        ("S_angle_aff", "S_angle\naff"),
        ("S_angle_quad", "S_angle\nquad"),
    ]
    x_pos = np.arange(len(bar_keys))
    sat_vals = [sat_pct_top[k] for k, _ in bar_keys]
    clean_vals = [100.0 - s for s in sat_vals]

    ax_sat.bar(x_pos, sat_vals, width=0.58, color="#E91E63", alpha=0.85, label="Saturated Core (max x_in ≥ 0.995)")
    ax_sat.bar(x_pos, clean_vals, width=0.58, bottom=sat_vals, color="#26A69A", alpha=0.78, label="Non-Saturated Detections")
    for xi, sv in enumerate(sat_vals):
        ax_sat.text(xi, min(95.0, sv + 2.5), f"{sv:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#880E4F")

    ax_sat.set_xticks(x_pos)
    ax_sat.set_xticklabels([lbl for _, lbl in bar_keys], fontsize=8.3)
    ax_sat.set_ylim(0.0, 112.0)
    ax_sat.set_ylabel("% of Top-0.3% South Brush Triggers", fontsize=8.8)
    ax_sat.set_title("Specular NIR Glint Contamination in Top-0.3% South Brush Detections", fontsize=9.8, fontweight="bold")
    ax_sat.legend(loc="upper right", ncol=2, fontsize=8, frameon=True)
    ax_sat.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Spectral-Proximity Gating Trade-Off: Dirt Contrast, Boundary Suppression, Brush Parity, & Specular Saturation",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def main() -> None:
    fig3_only = "--fig3-only" in sys.argv
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()
    print("=" * 100)
    print("Architecture B2 South Brush Sweep & Spectral-Proximity Gating Benchmark")
    print("=" * 100)

    keep_band, wl_kept, full_h, full_w = get_band_hygiene_and_dims(H5_PATH)
    dr_ring, dc_ring, q_ring = build_annulus_offsets(W_OUT, W_GUARD, RING_STRIDE)

    # -------------------------------------------------------------------------
    # TASK 1: Sweep Remaining South Brush [4750:7550, 35:635]
    # -------------------------------------------------------------------------
    print("\n--- TASK 1: Remaining South Brush Sweep [4750:7550, 35:635] ---")
    rgb_sb, ndvi_sb_full, alb5_sb_full, _ = load_roi_quicklook(H5_PATH, SOUTH_BRUSH_ROI, wl_kept, keep_band)
    maps_sb, vg_sb, rows_sb, cols_sb, rt_sb = sweep_roi_chunked(
        H5_PATH, SOUTH_BRUSH_ROI, keep_band, dr_ring, dc_ring, q_ring,
        chunk_rows=CHUNK_ROWS_SB, eval_stride=EVAL_STRIDE_SWEEP,
        run_vraw=True, compute_full_sperp=True, label="SouthBrush",
    )

    sat_mask_sb = vg_sb & (maps_sb["x_in_max_u"] >= SAT_THRESH)
    candidates, z_sb, sat_pct_top = hunt_south_brush_candidates(
        maps_sb, vg_sb, sat_mask_sb, rows_sb, cols_sb
    )

    # South Brush Sunlit vs Shaded masks on evaluation grid
    sb_r0, _, sb_c0, _ = SOUTH_BRUSH_ROI
    ndvi_sb_g = ndvi_sb_full[np.ix_(rows_sb - sb_r0, cols_sb - sb_c0)]
    alb5_sb_g = alb5_sb_full[np.ix_(rows_sb - sb_r0, cols_sb - sb_c0)]
    sb_sun = vg_sb & (ndvi_sb_g >= 0.28) & (alb5_sb_g >= 0.20)
    sb_shd = vg_sb & (ndvi_sb_g >= 0.25) & (alb5_sb_g < 0.14)
    if int(sb_sun.sum()) < 500 or int(sb_shd.sum()) < 500:
        raise RuntimeError(f"Insufficient South Brush Sunlit/Shaded pts: {sb_sun.sum()}, {sb_shd.sum()}")
    print(f"South Brush   : Sunlit={int(sb_sun.sum())} pts | Shaded={int(sb_shd.sum())} pts")

    # Full-resolution (EVAL_STRIDE=1) 150x150 chips for SB1-SB6
    t_chips = 0.0
    chip_results = []
    if not fig3_only:
        print(f"\nRunning full-res (EVAL_STRIDE=1) {CHIP_SIZE}x{CHIP_SIZE} chips for {len(candidates)} South Brush candidates...")
        t_chips0 = time.perf_counter()
        for cand in candidates:
            res = evaluate_south_brush_chip(
                H5_PATH, cand, keep_band, wl_kept, dr_ring, dc_ring, q_ring, full_h, full_w
            )
            chip_results.append(res)
            print(
                f"  {cand['id']} [{cand['category']:18s}] global=({cand['r']:4d},{cand['c']:3d}) "
                f"area={cand['area']:2d} | Z_smin={cand['z_smin']:5.1f} Z_ang={cand['z_ang_aff']:5.1f} "
                f"Z_RX={cand['z_rlrx']:5.1f} Z_PCA(chip)={res['z_pca_chip']:5.1f} | "
                f"max={res['spec']['max_refl']:.2f} %SWIR={res['spec']['swir_pct']:4.1f}%"
            )
        t_chips = time.perf_counter() - t_chips0
        print(f"Full-res chips done in {t_chips:.2f}s")

    # -------------------------------------------------------------------------
    # TASK 2: Dirt Target Contrast & Boundary Benchmark [1850:3180, 35:635]
    # -------------------------------------------------------------------------
    print("\n--- TASK 2: Dirt Target Contrast & Boundary Benchmark [1850:3180, 35:635] ---")
    _, ndvi_db_full, _, vis_db_full = load_roi_quicklook(H5_PATH, DIRT_BENCH_ROI, wl_kept, keep_band)
    maps_db, vg_db, rows_db, cols_db, rt_db = sweep_roi_chunked(
        H5_PATH, DIRT_BENCH_ROI, keep_band, dr_ring, dc_ring, q_ring,
        chunk_rows=1400, eval_stride=EVAL_STRIDE_SWEEP,
        run_vraw=False, compute_full_sperp=True, label="DirtBench",
    )

    db_r0, _, db_c0, _ = DIRT_BENCH_ROI
    ndvi_db_g = ndvi_db_full[np.ix_(rows_db - db_r0, cols_db - db_c0)]
    vis_db_g = vis_db_full[np.ix_(rows_db - db_r0, cols_db - db_c0)]

    in_dirt_interior = (rows_db >= DIRT_R_NORTH + BOUNDARY_GUARD_PX) & (rows_db <= DIRT_R_SOUTH - BOUNDARY_GUARD_PX)
    in_cal_panels = (rows_db >= CAL_PANEL_R_LO) & (rows_db <= CAL_PANEL_R_HI)
    in_bnd_band = (np.abs(rows_db - DIRT_R_NORTH) <= BOUNDARY_GUARD_PX) | (np.abs(rows_db - DIRT_R_SOUTH) <= BOUNDARY_GUARD_PX)
    in_edge_brush = (rows_db < DIRT_R_NORTH - BOUNDARY_GUARD_PX) | (rows_db > DIRT_R_SOUTH + BOUNDARY_GUARD_PX)

    # Dirt target evaluation mask: interior dirt INCLUDING 5 emplaced targets, EXCLUDING calibration panels
    dirt_target_mask = vg_db & in_dirt_interior[:, None] & (~in_cal_panels[:, None])
    dirt_pure_bg = dirt_target_mask & (ndvi_db_g < 0.18) & (vis_db_g > 0.08) & (vis_db_g < 0.35)
    edge_brush_bg = vg_db & in_edge_brush[:, None] & (ndvi_db_g >= 0.25)
    bnd_mask = vg_db & in_bnd_band[:, None]
    print(
        f"DirtBench mask: DirtTargetZone(no cal panels)={int(dirt_target_mask.sum())} | "
        f"PureDirtBg={int(dirt_pure_bg.sum())} | EdgeBrushBg={int(edge_brush_bg.sum())} | "
        f"Boundary={int(bnd_mask.sum())}"
    )

    bench_keys = [
        "R_LRX",
        "S_perp",
        "S_perp_quad_lmin2",
        "S_perp_quad_gated",
        "S_perp_quad_gated_smin",
        "S_angle_aff",
        "S_angle_quad",
    ]
    bench: dict[str, dict[str, float]] = {}
    for k in bench_keys:
        # Combined Dirt + South Brush background for consistent Z standardization
        bg_vals = np.concatenate([maps_db[k][dirt_pure_bg], maps_sb[k][sb_sun], maps_sb[k][sb_shd]])
        bg_med = float(np.median(bg_vals))
        q25, q75 = np.percentile(bg_vals, [25.0, 75.0])
        bg_iqr = max(float(q75 - q25), 1e-12)

        dt_vals = maps_db[k][dirt_target_mask]
        b_vals = maps_db[k][bnd_mask]
        sb_shift, sb_wass = compute_pairwise_parity(maps_sb[k][sb_sun], maps_sb[k][sb_shd])

        bench[k] = {
            "dirt_p995": (float(np.percentile(dt_vals, 99.5)) - bg_med) / bg_iqr,
            "dirt_p999": (float(np.percentile(dt_vals, 99.9)) - bg_med) / bg_iqr,
            "bnd_p99": (float(np.percentile(b_vals, 99.0)) - bg_med) / bg_iqr,
            "bnd_p995": (float(np.percentile(b_vals, 99.5)) - bg_med) / bg_iqr,
            "sb_shift": sb_shift,
            "sb_wass": sb_wass,
            "sat_pct": sat_pct_top[k],
        }

    # -------------------------------------------------------------------------
    # GENERATE ALL 3 REQUIRED 300 DPI FIGURES
    # -------------------------------------------------------------------------
    t_fig0 = time.perf_counter()
    f1 = OUT_DIR / "fig1_south_brush_maps.png"
    f2 = OUT_DIR / "fig2_south_brush_candidate_chips.png"
    f3 = OUT_DIR / "fig3_gating_and_angle_tradeoff.png"

    print("\nGenerating 300 DPI figures...")
    if not fig3_only:
        plot_fig1_south_brush_maps(rgb_sb, maps_sb, sat_mask_sb, rows_sb, cols_sb, candidates, SOUTH_BRUSH_ROI, f1)
        plot_fig2_south_brush_chips(chip_results, wl_kept, f2)
    plot_fig3_gating_and_angle_tradeoff(bench, maps_sb, sb_sun, sb_shd, sat_pct_top, f3)
    t_fig = time.perf_counter() - t_fig0
    for fp in (f1, f2, f3):
        if fp.exists():
            print(f"  - {fp} ({fp.stat().st_size / 1024:.1f} KB)")

    # -------------------------------------------------------------------------
    # CONSOLE SUMMARY TABLES
    # -------------------------------------------------------------------------
    print("\n" + "=" * 116)
    print("1. GATING & BOUNDARY BENCHMARK TABLE (Dirt Excl. Cal. Panels | Boundary +/-35 px | South Brush Parity & Saturation)")
    print("=" * 116)
    print(
        f"{'Method':<23s} | {'Dirt P99.5':>10s} | {'Dirt P99.9':>10s} | "
        f"{'Bnd P99 Z':>9s} | {'Bnd P99.5 Z':>11s} | {'SB Sun-Shd |Δ|':>14s} | "
        f"{'SB Wass':>7s} | {'%Sat Top0.3%':>12s}"
    )
    print("-" * 116)
    for k in bench_keys:
        b = bench[k]
        print(
            f"{k:<23s} | {b['dirt_p995']:10.2f} | {b['dirt_p999']:10.2f} | "
            f"{b['bnd_p99']:9.2f} | {b['bnd_p995']:11.2f} | {b['sb_shift']:14.3f} | "
            f"{b['sb_wass']:7.3f} | {b['sat_pct']:11.1f}%"
        )

    print("\n" + "=" * 124)
    print("2. SOUTH BRUSH NON-SATURATED CANDIDATE TABLE (SB1–SB6, Clean Brush-Standardized Z-Scores)")
    print("=" * 124)
    print(
        f"{'ID':<4s} | {'Global (r,c)':<13s} | {'Category':<18s} | {'Area':>4s} | "
        f"{'Vis/NDVI/SWIR':<16s} | {'Z_smin':>6s} | {'Z_gtd':>6s} | {'Z_angA':>6s} | "
        f"{'Z_RX':>7s} | {'Z_PCA*':>6s} | {'MaxRefl':>7s} | {'%SWIR':>6s}"
    )
    print("-" * 124)
    for res in chip_results:
        c = res["cand"]
        alb = f"{res['vis_alb']:.2f}/{res['ndvi']:.2f}/{res['swir1650']:.2f}"
        print(
            f"{c['id']:<4s} | ({c['r']:4d}, {c['c']:3d})  | {c['category']:<18s} | {c['area']:4d} | "
            f"{alb:<16s} | {c['z_smin']:6.2f} | {c['z_gated']:6.2f} | {c['z_ang_aff']:6.2f} | "
            f"{c['z_rlrx']:7.2f} | {res['z_pca_chip']:6.2f} | {res['spec']['max_refl']:7.3f} | "
            f"{res['spec']['swir_pct']:5.1f}%"
        )
    print("  *Z_PCA is standardized on each candidate's full-resolution 150x150 chip background.")

    print("\n" + "=" * 100)
    print("3. RUNTIME BREAKDOWN")
    print("=" * 100)
    print(
        f"  Task 1 South Brush ({int(vg_sb.sum())} pts): load={rt_sb['load']:.1f}s | V_raw={rt_sb['V_raw']:.1f}s | "
        f"ArchB_suite={rt_sb['ArchB_suite']:.1f}s | R_LRX={rt_sb['R_LRX']:.1f}s"
    )
    print(f"  Task 1 Full-Res Chips ({len(chip_results)}x 150x150, incl. PCA_res): {t_chips:.1f}s")
    print(
        f"  Task 2 Dirt Bench  ({int(vg_db.sum())} pts): load={rt_db['load']:.1f}s | "
        f"ArchB_suite={rt_db['ArchB_suite']:.1f}s | R_LRX={rt_db['R_LRX']:.1f}s"
    )
    print(f"  Figures (3x 300 DPI PNGs): {t_fig:.1f}s | Total wall time: {time.perf_counter() - t_total:.1f}s")
    print("=" * 100)


if __name__ == "__main__":
    main()
