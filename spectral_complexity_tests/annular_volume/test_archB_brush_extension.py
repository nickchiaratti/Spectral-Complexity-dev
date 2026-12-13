"""
Architecture B2 Extended Brush Sweep & Disagreement Target Hunt
================================================================
Extends the verified Architecture B prototype (`test_annular_simplex_archB.py`)
into the north and south brush sections of the 1 cm GSD HySpex dual VNIR+SWIR
flight strip to:
  1. Test 3-regime background normalization: Bare Dirt, Sunlit Brush, Shaded Brush.
  2. Evaluate Spectral-Proximity-Gated 4-Quadrant B2 (`S_perp_quad_gated`) and
     Origin-Anchored Shadow-Invariant Subspace Angle (`S_angle_quad`) against
     `V_raw`, `R_LRX`, `PCA_res`, `S_perp`, and `S_perp_quad_lmin2`.
  3. Surface hidden brush anomalies and statistical-failure disagreement targets
     at EVAL_STRIDE=3, then inspect top candidates at full 1 cm resolution
     (EVAL_STRIDE=1) on 150x150 px chips.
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
from matplotlib.patches import Rectangle
import numpy as np
from numba import njit, prange
from scipy import ndimage
from scipy.stats import wasserstein_distance

# Reuse verified kernels and constants from the baseline prototype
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
    make_truecolor_rgb,
    run_pca_residual,
    run_rlrx_woodbury,
    run_vraw_baseline,
)


# =============================================================================
# TOP-OF-FILE CONFIGURATION
# =============================================================================
OUT_DIR = SCRIPT_DIR / "archB_brush_outputs"

# Continuous extended strip: North Brush (350:1900) + Central Dirt (1900:3100) + South Brush (3100:4850)
EXT_ROI: tuple[int, int, int, int] = (350, 4850, 35, 635)
EVAL_STRIDE_SWEEP = 3          # Broad brush sweep stride (~195k valid eval pts)
CHUNK_ROWS = 2300              # Overlapping chunk height to keep peak RAM < 2.5 GB

# Dirt patch global row bounds (from strip reconnaissance) & boundary buffer
DIRT_R_NORTH = 1950
DIRT_R_SOUTH = 3080
BOUNDARY_GUARD_PX = 35

# Brush target clustering & chip parameters
BRUSH_PCT_THRESH = 99.7        # Top 0.3% inside Brush mask
MIN_CLUSTER_PTS = 4            # Min connected grid points (>= 36 cm^2 at stride=3)
MIN_CAND_SEP_PX = 120          # Min spatial separation between selected brush candidates
CHIP_SIZE = 150                # Full-res (EVAL_STRIDE=1) chip size (1.5 m x 1.5 m)
N_CONSENSUS = 2
N_B2_ADV = 3
N_RX_ONLY = 1                  # 6 total gallery chips (2 Consensus + 3 B2-Adv + 1 RX-Only)

# Shrinkage diagnostic sample size per regime
SHRINK_SAMPLE_PER_REGIME = 100
RNG_SEED = 42


# =============================================================================
# NEW ARCHITECTURE B2 KERNELS: GATED 4-QUADRANT & SHADOW-INVARIANT ANGLE
# =============================================================================
@njit(fastmath=False)
def _maxd_quad_full_metrics(
    X_bg: np.ndarray,
    K_em: int,
    x_in: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """
    For one background quadrant X_bg (B, M) and core spectrum x_in (B,):
    Extracts K_em Max-D endmembers, anchors to mean-closest e_ref, runs reduced QR
    on D_bg (affine) and E_bg (origin-anchored), and returns:
      (mu_dist, L_bg, S_perp, sin_theta_origin, sin_theta_affine)
    where:
      - mu_dist          = ||x_in - mean(X_bg)||_2
      - L_bg             = exp(mean(log(|diag(R_affine)| + 1e-12)))
      - S_perp           = h_perp / (L_bg + 1e-8)
      - sin_theta_origin = ||x_in - Q_0 (Q_0^T x_in)|| / (||x_in|| + 1e-8), Q_0 = orth(E_bg)
                           (exact illumination-scaling / shadow invariance)
      - sin_theta_affine = h_perp / (||x_in - e_ref|| + 1e-8)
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
    mu_d2 = 0.0
    for b in range(B):
        mu[b] *= inv_M
        dm = x_in[b] - mu[b]
        mu_d2 += dm * dm
    mu_dist = np.sqrt(mu_d2)

    if idx_max == idx_min:
        return mu_dist, np.nan, np.nan, np.nan, np.nan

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
            return mu_dist, np.nan, np.nan, np.nan, np.nan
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

    # Endmember matrix E_bg (B, K_em) & mean-closest anchor e_ref
    E_bg = np.empty((B, K_em), dtype=np.float64)
    best_d = 1e300
    ref_k = 0
    for k in range(K_em):
        idx = sel[k]
        s = 0.0
        for b in range(B):
            v = X_bg[b, idx]
            E_bg[b, k] = v
            dv = v - mu[b]
            s += dv * dv
        if s < best_d:
            best_d = s
            ref_k = k

    # Affine D_bg (B, K_em - 1)
    km1 = K_em - 1
    D = np.empty((B, km1), dtype=np.float64)
    col = 0
    for k in range(K_em):
        if k == ref_k:
            continue
        for b in range(B):
            D[b, col] = E_bg[b, k] - E_bg[b, ref_k]
        col += 1

    Q, R = np.linalg.qr(D)
    ln_sum = 0.0
    for k in range(km1):
        ln_sum += np.log(abs(R[k, k]) + 1e-12)
    L_bg = np.exp(ln_sum / km1)

    d_in = np.empty(B, dtype=np.float64)
    d_in_sq = 0.0
    for b in range(B):
        dv = x_in[b] - E_bg[b, ref_k]
        d_in[b] = dv
        d_in_sq += dv * dv
    d_in_norm = np.sqrt(d_in_sq)

    proj_sq = 0.0
    for k in range(km1):
        dot = 0.0
        for b in range(B):
            dot += Q[b, k] * d_in[b]
        proj_sq += dot * dot
    h_sq = d_in_sq - proj_sq
    if h_sq < 0.0:
        h_sq = 0.0
    h_perp = np.sqrt(h_sq)

    s_perp = h_perp / (L_bg + 1e-8)
    sin_affine = h_perp / (d_in_norm + 1e-8)

    # Origin-anchored linear subspace Q0 = orth(E_bg) for exact shadow invariance:
    # For any alpha > 0, sin_origin(alpha * x) == sin_origin(x).
    Q0, _ = np.linalg.qr(E_bg)
    x_sq = 0.0
    for b in range(B):
        x_sq += x_in[b] * x_in[b]
    x_norm = np.sqrt(x_sq)
    p0_sq = 0.0
    for k in range(K_em):
        dot = 0.0
        for b in range(B):
            dot += Q0[b, k] * x_in[b]
        p0_sq += dot * dot
    h0_sq = x_sq - p0_sq
    if h0_sq < 0.0:
        h0_sq = 0.0
    sin_origin = np.sqrt(h0_sq) / (x_norm + 1e-8)

    return mu_dist, L_bg, s_perp, sin_origin, sin_affine


@njit(parallel=True, fastmath=False)
def run_archB_all_variants(
    cube: np.ndarray,
    eval_coords: np.ndarray,
    dr_ring: np.ndarray,
    dc_ring: np.ndarray,
    q_ring: np.ndarray,
    w_in: int,
    K_em: int,
    compute_full_annulus: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Single-pass Numba kernel computing all Architecture B2 variants:
      1. s_perp_full   : full-annulus S_perp (if compute_full_annulus else NaN)
      2. s_quad_lmin2  : 4-quadrant 2nd-lowest L_bg quadrant's S_perp
      3. s_quad_gated  : Spectral-proximity-gated 4-quadrant S_perp (keep 2 quadrants
                         closest to x_in in ||x_in - mu_q||_2, choose lower-L_bg of the 2)
      4. s_angle_quad  : Origin-anchored shadow-invariant sin_theta on gated quadrant q*
      5. s_angle_aff   : Affine-anchored h_perp / ||d_in|| on gated quadrant q* (control)
    """
    n_pts = eval_coords.shape[0]
    B = cube.shape[2]
    M = dr_ring.shape[0]
    h_in = w_in // 2
    n_in = w_in * w_in
    inv_in = 1.0 / n_in

    q_sizes = np.zeros(4, dtype=np.int64)
    for m in range(M):
        q_sizes[q_ring[m]] += 1

    s_perp_full = np.full(n_pts, np.nan, dtype=np.float64)
    s_quad_lmin2 = np.empty(n_pts, dtype=np.float64)
    s_quad_gated = np.empty(n_pts, dtype=np.float64)
    s_angle_quad = np.empty(n_pts, dtype=np.float64)
    s_angle_aff = np.empty(n_pts, dtype=np.float64)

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

        # 2) Spectral-proximity-gated: keep 2 quadrants closest to x_in in mean,
        #    then pick the lower-L_bg quadrant q* of those 2.
        d_ord = np.argsort(mu_d)
        q_c0 = d_ord[0]
        q_c1 = d_ord[1]
        q_star = q_c0 if l_q[q_c0] <= l_q[q_c1] else q_c1

        s_quad_gated[i] = s_q[q_star]
        s_angle_quad[i] = ang0_q[q_star]
        s_angle_aff[i] = anga_q[q_star]

    return s_perp_full, s_quad_lmin2, s_quad_gated, s_angle_quad, s_angle_aff


# =============================================================================
# STEP 1: FULL-STRIP 5-BAND RECONNAISSANCE & BAND HYGIENE
# =============================================================================
def full_strip_recon(h5_path: Path, out_fig0: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Scan full 7706x665 flight strip using only 5 quick-look bands (470, 550, 660, 800, 1650 nm),
    compute NDVI & 5-band albedo, print zone statistics, and save fig0_strip_roi_map.png.
    """
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

    t0 = time.perf_counter()
    with h5py.File(h5_path, "r") as f:
        sr = f["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        if sr.ndim != 4:
            raise ValueError(f"Expected 4D [T,B,H,W] surface_reflectance, got {sr.shape}")
        wl_all = np.asarray(sr.attrs["wavelengths"], dtype=np.float32)
        fillvalue = float(sr.fillvalue)

        targets = (470.0, 550.0, 660.0, 800.0, 1650.0)
        b_idx = [int(np.argmin(np.abs(wl_all - t))) for t in targets]
        q5 = sr[0, b_idx, :, :].astype(np.float32)  # (5, 7706, 665)

        # Also inspect one interior sample to derive global retained band mask
        probe = sr[0, :, 2400:2450, 250:350]
    t_recon = time.perf_counter() - t0
    print(f"Step 1 Recon  : read 5 quick-look bands {q5.shape} in {t_recon:.2f}s")

    # Derive global band hygiene mask (identical 416 bands)
    keep_band = (wl_all >= WL_MIN_NM) & (wl_all <= WL_MAX_NM)
    for lo, hi in WATER_VAPOR_WINDOWS_NM:
        keep_band &= ~((wl_all >= lo) & (wl_all <= hi))
    probe_flat = probe.reshape(wl_all.size, -1)
    keep_band &= np.all(np.isfinite(probe_flat) & (probe_flat != fillvalue) & (probe_flat >= 0.0), axis=1)
    keep_band &= np.std(probe_flat, axis=1) > 1e-6
    wl_kept = wl_all[keep_band].copy()
    print(f"Band hygiene  : retained N_bands = {int(keep_band.sum())} / {wl_all.size}")

    valid5 = np.all(np.isfinite(q5) & (q5 != fillvalue) & (q5 >= 0.0), axis=0)
    if not np.any(valid5):
        raise RuntimeError("Full strip 5-band reconnaissance found zero valid pixels.")

    blue, green, red, nir, swir = q5[0], q5[1], q5[2], q5[3], q5[4]
    ndvi = np.where(valid5, (nir - red) / np.where(valid5, nir + red + 1e-8, 1.0), np.nan)
    alb5 = np.where(valid5, q5.mean(axis=0), np.nan)

    # Build quick-look RGB for full strip
    rgb_full = np.zeros((q5.shape[1], q5.shape[2], 3), dtype=np.float32)
    for ch, band in enumerate((red, green, blue)):
        lo, hi = np.percentile(band[valid5], [2.0, 98.0])
        rgb_full[:, :, ch] = np.clip((band - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    rgb_full[~valid5] = 0.0

    # Save fig0_strip_roi_map.png
    r0, r1, c0, c1 = EXT_ROI
    fig, axes = plt.subplots(3, 1, figsize=(17.0, 7.2), sharex=True, constrained_layout=True)
    ext = [0.0, q5.shape[1] * GSD_CM / 100.0, q5.shape[2] * GSD_CM / 100.0, 0.0]

    # Transpose so along-track (77 m) runs horizontally
    axes[0].imshow(np.transpose(rgb_full, (1, 0, 2)), extent=ext, aspect="auto")
    axes[0].set_title("(a) Full 77.1 m HySpex Flight Strip True-Color RGB + Selected Extended ROI", fontsize=10.5, fontweight="bold")

    im1 = axes[1].imshow(ndvi.T, cmap="RdYlGn", vmin=-0.05, vmax=0.75, extent=ext, aspect="auto")
    axes[1].set_title("(b) NDVI (800 nm vs 660 nm): North Brush, Central Dirt, and South Brush", fontsize=10.5, fontweight="bold")
    cbar1 = fig.colorbar(im1, ax=axes[1], fraction=0.015, pad=0.008)
    cbar1.set_label("NDVI", fontsize=8.5)

    im2 = axes[2].imshow(np.where(valid5, swir, np.nan).T, cmap="magma", vmin=0.02, vmax=0.45, extent=ext, aspect="auto")
    axes[2].set_title("(c) SWIR Quick-Look Band (1650 nm) Reflectance", fontsize=10.5, fontweight="bold")
    cbar2 = fig.colorbar(im2, ax=axes[2], fraction=0.015, pad=0.008)
    cbar2.set_label("Refl (1650 nm)", fontsize=8.5)

    for ax in axes:
        rect = Rectangle(
            (r0 * 0.01, c0 * 0.01),
            (r1 - r0) * 0.01,
            (c1 - c0) * 0.01,
            linewidth=2.0,
            edgecolor="cyan",
            facecolor="none",
            linestyle="-",
        )
        ax.add_patch(rect)
        ax.axvline(DIRT_R_NORTH * 0.01, color="yellow", lw=1.2, ls="--")
        ax.axvline(DIRT_R_SOUTH * 0.01, color="yellow", lw=1.2, ls="--")
        ax.set_ylabel("Cross-track (m)", fontsize=8.5)
        ax.tick_params(labelsize=8)

    axes[0].text(11.0, 0.55, "North Brush\n(3.5–19.5 m)", color="cyan", fontsize=8.5, fontweight="bold",
                 bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1.5))
    axes[0].text(25.0, 0.55, "Central Dirt\n(19.5–30.8 m)", color="yellow", fontsize=8.5, fontweight="bold",
                 bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1.5))
    axes[0].text(39.0, 0.55, "South Brush\n(30.8–48.5 m)", color="cyan", fontsize=8.5, fontweight="bold",
                 bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1.5))
    axes[2].set_xlabel("Along-track distance (m)", fontsize=9.5)

    fig.suptitle(
        f"Full-Strip 5-Band Reconnaissance & Extended ROI [{r0}:{r1}, {c0}:{c1}] (45.0 m × 6.0 m)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_fig0, dpi=300)
    plt.close(fig)
    print(f"Saved Fig 0   : {out_fig0} ({out_fig0.stat().st_size / 1024:.1f} KB)")
    return q5, valid5, keep_band, wl_kept, rgb_full


def load_chunk_scaled(
    h5_path: Path,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    keep_band: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load a spatial chunk [r0:r1, c0:c1] across all bands, prune to `keep_band` (416),
    strictly mask -1.0 / non-finite / negative values as NaN, and scale by 1/sqrt(N_bands).
    Returns (cube_scaled [H, W, B] float32, valid_px [H, W] bool).
    """
    with h5py.File(h5_path, "r") as f:
        sr = f["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        fillvalue = float(sr.fillvalue)
        raw = sr[0, :, r0:r1, c0:c1]  # (487, H, W)
    pruned = raw[keep_band]           # (416, H, W)
    del raw
    cube = np.ascontiguousarray(np.transpose(pruned, (1, 2, 0)), dtype=np.float32)
    del pruned

    valid_px = np.all(np.isfinite(cube) & (cube != fillvalue) & (cube >= 0.0), axis=2)
    inv_sqrt_b = np.float32(1.0 / np.sqrt(float(cube.shape[2])))
    cube[valid_px] *= inv_sqrt_b
    cube[~valid_px] = np.nan
    return cube, valid_px


# =============================================================================
# RX SHRINKAGE FLOOR vs SWIR BAND VARIANCE DIAGNOSTIC
# =============================================================================
def sample_shrinkage_vs_swir_diagnostic(
    cube_scaled: np.ndarray,
    chunk_r0: int,
    c0: int,
    grid_rows_global: np.ndarray,
    grid_cols_global: np.ndarray,
    regime_masks: dict[str, np.ndarray],
    dr_ring: np.ndarray,
    dc_ring: np.ndarray,
    wl_kept: np.ndarray,
    rng: np.random.Generator,
    max_per_regime: int,
    accum: dict[str, list[tuple[float, float, float]]],
) -> None:
    """
    On sampled pixels inside the current chunk for each regime (Bare Dirt, Sunlit Brush,
    Shaded Brush), measure:
      - rx_floor  = RX_REG_LAMBDA * tr(Sigma_bg) / B  (RX isotropic shrinkage floor)
      - swir_var  = median per-band variance of Omega in SWIR (wl >= 1500 nm)
      - nir_var   = median per-band variance of Omega in NIR  (750 <= wl <= 1300 nm)
    All in the same scaled reflectance^2 units so ratios are directly comparable.
    """
    swir_mask = wl_kept >= 1500.0
    nir_mask = (wl_kept >= 750.0) & (wl_kept <= 1300.0)
    margin = W_OUT // 2
    chunk_h = cube_scaled.shape[0]
    B = cube_scaled.shape[2]

    for reg_name, mask_2d in regime_masks.items():
        if len(accum[reg_name]) >= max_per_regime:
            continue
        gi_all, gj_all = np.where(mask_2d)
        r_glob = grid_rows_global[gi_all]
        c_glob = grid_cols_global[gj_all]
        in_chunk = (r_glob >= chunk_r0 + margin) & (r_glob < chunk_r0 + chunk_h - margin)
        idx_valid = np.where(in_chunk)[0]
        if idx_valid.size == 0:
            continue
        need = max_per_regime - len(accum[reg_name])
        take = min(need, idx_valid.size)
        chosen = rng.choice(idx_valid, size=take, replace=False)
        for idx in chosen:
            rl = int(r_glob[idx] - chunk_r0)
            cl = int(c_glob[idx] - c0)
            X = cube_scaled[rl + dr_ring, cl + dc_ring, :].astype(np.float64)  # (M, B)
            if not np.all(np.isfinite(X)):
                continue
            band_vars = np.var(X, axis=0, ddof=1)  # (B,)
            rx_floor = float(RX_REG_LAMBDA * np.mean(band_vars))
            swir_v = float(np.median(band_vars[swir_mask]))
            nir_v = float(np.median(band_vars[nir_mask]))
            accum[reg_name].append((rx_floor, swir_v, nir_v))


# =============================================================================
# STEP 3: BRUSH CANDIDATE DISCOVERY & FULL-RES CHIP ANALYSIS
# =============================================================================
def discover_brush_candidates(
    maps: dict[str, np.ndarray],
    brush_hunt_mask: np.ndarray,
    rows_g: np.ndarray,
    cols_g: np.ndarray,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    """
    Standardize detectors on the strict Brush mask, cluster top-0.3% connected
    components (area >= MIN_CLUSTER_PTS), and select a curated set of:
      - N_CONSENSUS Consensus Brush Targets (high in both B2-gated and R_LRX)
      - N_B2_ADV    B2-Advantage Candidates (high in S_perp_quad_gated or S_angle_quad,
                    suppressed in R_LRX and/or PCA_res)
      - N_RX_ONLY   RX-Only Control Candidates (high in R_LRX, low in B2-gated)
    """
    # Brush-standardized Z scores & percentile ranks inside brush_hunt_mask
    z_maps: dict[str, np.ndarray] = {}
    rank_maps: dict[str, np.ndarray] = {}
    b_idx = np.where(brush_hunt_mask)
    n_b = len(b_idx[0])
    if n_b < 1000:
        raise RuntimeError(f"Insufficient brush hunt pixels: {n_b}")

    for k, arr in maps.items():
        vals = arr[brush_hunt_mask]
        med = float(np.median(vals))
        q25, q75 = np.percentile(vals, [25.0, 75.0])
        iqr = max(float(q75 - q25), 1e-12)
        z_maps[k] = (arr - med) / iqr

        # Compute empirical percentile ranks [0, 100] inside brush mask
        order = np.argsort(vals)
        ranks = np.empty(n_b, dtype=np.float64)
        ranks[order] = np.linspace(0.0, 100.0, n_b)
        rmap = np.full_like(arr, np.nan)
        rmap[b_idx] = ranks
        rank_maps[k] = rmap

    def _extract_clusters(score_key: str) -> list[dict]:
        vals = maps[score_key][brush_hunt_mask]
        thr = float(np.percentile(vals, BRUSH_PCT_THRESH))
        hot = brush_hunt_mask & (maps[score_key] >= thr)
        labeled, n_lab = ndimage.label(hot, structure=np.ones((3, 3), dtype=int))
        clusters = []
        for lab in range(1, n_lab + 1):
            pts = np.argwhere(labeled == lab)
            if len(pts) < MIN_CLUSTER_PTS:
                continue
            # Peak pixel inside cluster for `score_key`
            sc_vals = maps[score_key][pts[:, 0], pts[:, 1]]
            pk = pts[int(np.argmax(sc_vals))]
            gi, gj = int(pk[0]), int(pk[1])
            rg, cg = int(rows_g[gi]), int(cols_g[gj])
            # Keep chip fully inside swath interior if possible (avoid right next to nodata border)
            clusters.append({
                "gi": gi,
                "gj": gj,
                "r": rg,
                "c": cg,
                "area": len(pts),
                "source": score_key,
                "z_gated": float(z_maps["S_perp_quad_gated"][gi, gj]),
                "z_angle": float(z_maps["S_angle_quad"][gi, gj]),
                "z_lmin2": float(z_maps["S_perp_quad_lmin2"][gi, gj]),
                "z_sperp": float(z_maps["S_perp"][gi, gj]),
                "z_rlrx": float(z_maps["R_LRX"][gi, gj]),
                "z_pca": float(z_maps["PCA_res"][gi, gj]),
                "z_vraw": float(z_maps["log10_V_raw"][gi, gj]),
                "rk_gated": float(rank_maps["S_perp_quad_gated"][gi, gj]),
                "rk_angle": float(rank_maps["S_angle_quad"][gi, gj]),
                "rk_rlrx": float(rank_maps["R_LRX"][gi, gj]),
                "rk_pca": float(rank_maps["PCA_res"][gi, gj]),
            })
        return clusters

    cl_gated = _extract_clusters("S_perp_quad_gated")
    cl_angle = _extract_clusters("S_angle_quad")
    cl_rlrx = _extract_clusters("R_LRX")
    print(
        f"Brush clusters (>{BRUSH_PCT_THRESH}th pct, area>={MIN_CLUSTER_PTS}): "
        f"S_perp_quad_gated={len(cl_gated)}, S_angle_quad={len(cl_angle)}, R_LRX={len(cl_rlrx)}"
    )

    selected: list[dict] = []

    def _far_enough(cand: dict) -> bool:
        for s in selected:
            if np.hypot(cand["r"] - s["r"], cand["c"] - s["c"]) < MIN_CAND_SEP_PX:
                return False
        return True

    # 1) Consensus Brush Targets: high in BOTH B2-gated and R_LRX
    cons_pool = [c for c in cl_gated if c["rk_rlrx"] >= 98.5]
    cons_pool.sort(key=lambda x: min(x["z_gated"], x["z_rlrx"]), reverse=True)
    for c in cons_pool:
        if len([s for s in selected if s["category"] == "Consensus"]) >= N_CONSENSUS:
            break
        if _far_enough(c):
            c_copy = dict(c)
            c_copy["category"] = "Consensus"
            selected.append(c_copy)

    # 2) B2-Advantage Candidates: high in B2-gated or S_angle_quad, suppressed in R_LRX or PCA_res
    #    First pick top S_perp_quad_gated advantage, then top S_angle_quad advantage (shadowed target!)
    b2_gated_adv = sorted(
        cl_gated,
        key=lambda x: (x["rk_gated"] - x["rk_rlrx"]) + 0.5 * (x["rk_gated"] - x["rk_pca"]),
        reverse=True,
    )
    for c in b2_gated_adv:
        if len([s for s in selected if s["category"] == "B2-Adv (Gated)"]) >= max(1, N_B2_ADV - 1):
            break
        if _far_enough(c):
            c_copy = dict(c)
            c_copy["category"] = "B2-Adv (Gated)"
            selected.append(c_copy)

    b2_angle_adv = sorted(
        cl_angle,
        key=lambda x: (x["rk_angle"] - x["rk_rlrx"]) + 0.5 * (x["rk_angle"] - x["rk_pca"]),
        reverse=True,
    )
    for c in b2_angle_adv:
        if len([s for s in selected if s["category"].startswith("B2-Adv")]) >= N_B2_ADV:
            break
        if _far_enough(c):
            c_copy = dict(c)
            c_copy["category"] = "B2-Adv (Angle)"
            selected.append(c_copy)

    # 3) RX-Only Control: high in R_LRX, low in B2-gated
    rx_only_pool = sorted(
        cl_rlrx,
        key=lambda x: (x["rk_rlrx"] - x["rk_gated"]) + 0.3 * (x["rk_rlrx"] - x["rk_angle"]),
        reverse=True,
    )
    for c in rx_only_pool:
        if len([s for s in selected if s["category"] == "RX-Only"]) >= N_RX_ONLY:
            break
        if _far_enough(c):
            c_copy = dict(c)
            c_copy["category"] = "RX-Only"
            selected.append(c_copy)

    for idx, cand in enumerate(selected, start=1):
        cand["id"] = f"B{idx}"

    return selected, z_maps


def extract_gated_pixel_spectra(
    cube_scaled: np.ndarray,
    r: int,
    c: int,
    dr_ring: np.ndarray,
    dc_ring: np.ndarray,
    q_ring: np.ndarray,
    wl_kept: np.ndarray,
) -> dict:
    """
    Python exact extraction of gated-quadrant E_bg, x_in, and orthogonal residual
    vector r_perp for 1D spectral plotting and %SWIR_h_perp calculation.
    """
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

    # Evaluate all 4 quadrants to pick the exact same gated quadrant q*
    q_info = []
    for q in range(4):
        Xq = X_bg_s[:, q_ring == q]
        mu_q = Xq.mean(axis=1)
        mu_d = float(np.linalg.norm(x_in_s - mu_q))

        # Max-D on quadrant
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
        q_info.append((mu_d, L_q, E_q, r_perp, h_perp))

    d_ord = np.argsort([x[0] for x in q_info])
    q0, q1 = int(d_ord[0]), int(d_ord[1])
    q_star = q0 if q_info[q0][1] <= q_info[q1][1] else q1
    _, L_bg, E_bg_s, r_perp, h_perp = q_info[q_star]

    swir_mask = wl_kept >= 970.0
    tot_e = float(np.sum(r_perp * r_perp)) + 1e-18
    swir_pct = 100.0 * float(np.sum(r_perp[swir_mask] ** 2)) / tot_e

    return {
        "E_bg_u": E_bg_s * scale_back,
        "x_in_u": x_in_s * scale_back,
        "r_perp": r_perp,
        "h_perp": h_perp,
        "L_bg": L_bg,
        "swir_pct": swir_pct,
    }


def evaluate_fullres_chip(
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
    """
    Load a padded (CHIP_SIZE + 2*margin) chip around global (cand['r'], cand['c']),
    run EVAL_STRIDE=1 detectors (R_LRX, PCA_res, S_perp_quad_gated, S_angle_quad),
    and return full-res maps + local RGB + 1D spectra + %SWIR_h_perp.
    """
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
    _, _, sgated_v, sangle_v, _ = run_archB_all_variants(
        cube_s, eval_coords, dr_ring, dc_ring, q_ring, W_IN, K_EM, False
    )

    def _grid(v: np.ndarray) -> np.ndarray:
        g = np.full((gh, gw), np.nan, dtype=np.float64)
        g[eval_coords[:, 0], eval_coords[:, 1]] = v
        return g

    # Local RGB stretched specifically on this chip's valid interior for visual inspection
    scale_back = np.float32(np.sqrt(float(cube_s.shape[2])))
    b_r = int(np.argmin(np.abs(wl_kept - 660.0)))
    b_g = int(np.argmin(np.abs(wl_kept - 550.0)))
    b_b = int(np.argmin(np.abs(wl_kept - 470.0)))
    sub_rgb = np.stack(
        [cube_s[:, :, b_r], cube_s[:, :, b_g], cube_s[:, :, b_b]], axis=2
    ) * scale_back
    sub_rgb_crop = sub_rgb[rows_l[0] : rows_l[-1] + 1, cols_l[0] : cols_l[-1] + 1, :]
    v_crop = valid_px[rows_l[0] : rows_l[-1] + 1, cols_l[0] : cols_l[-1] + 1]
    rgb_chip = np.zeros_like(sub_rgb_crop, dtype=np.float32)
    for ch in range(3):
        vals = sub_rgb_crop[:, :, ch][v_crop]
        lo, hi = np.percentile(vals, [2.0, 98.0])
        rgb_chip[:, :, ch] = np.clip((sub_rgb_crop[:, :, ch] - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    rgb_chip[~v_crop] = 0.0

    # Local center coordinates inside cube_s and inside cropped chip
    rl_c = rc - r0
    cl_c = cc - c0
    spec_info = extract_gated_pixel_spectra(cube_s, rl_c, cl_c, dr_ring, dc_ring, q_ring, wl_kept)

    # Physical albedo note at center core
    vis_alb = float(np.mean(spec_info["x_in_u"][[b_r, b_g, b_b]]))
    nir_idx = int(np.argmin(np.abs(wl_kept - 800.0)))
    swir_idx = int(np.argmin(np.abs(wl_kept - 1650.0)))
    ndvi_c = float(
        (spec_info["x_in_u"][nir_idx] - spec_info["x_in_u"][b_r])
        / (spec_info["x_in_u"][nir_idx] + spec_info["x_in_u"][b_r] + 1e-8)
    )
    swir_c = float(spec_info["x_in_u"][swir_idx])

    return {
        "cand": cand,
        "rgb_chip": rgb_chip,
        "R_LRX": _grid(rlrx_v),
        "PCA_res": _grid(pca_v),
        "S_perp_quad_gated": _grid(sgated_v),
        "S_angle_quad": _grid(sangle_v),
        "center_local": (rc - (r0 + int(rows_l[0])), cc - (c0 + int(cols_l[0]))),
        "spec": spec_info,
        "vis_alb": vis_alb,
        "ndvi": ndvi_c,
        "swir1650": swir_c,
    }


# =============================================================================
# 3-REGIME METRICS & FIGURES (300 DPI)
# =============================================================================
def compute_pairwise_parity(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return (|med(a) - med(b)| / IQR(a U b), Wasserstein(std_a, std_b))."""
    both = np.concatenate([a, b])
    med = float(np.median(both))
    q25, q75 = np.percentile(both, [25.0, 75.0])
    iqr = max(float(q75 - q25), 1e-12)
    shift = abs(float(np.median(a)) - float(np.median(b))) / iqr
    wass = float(wasserstein_distance((a - med) / iqr, (b - med) / iqr))
    return shift, wass


def plot_fig1_extended_maps(
    rgb_ext: np.ndarray,
    maps: dict[str, np.ndarray],
    rows_g: np.ndarray,
    cols_g: np.ndarray,
    candidates: list[dict],
    ext_roi: tuple[int, int, int, int],
    out_path: Path,
) -> None:
    """7-row horizontal comparison across the full 45 m extended brush + dirt strip."""
    r0, r1, c0, c1 = ext_roi
    ext_full = [r0 * 0.01, r1 * 0.01, c1 * 0.01, c0 * 0.01]
    ext_grid = [rows_g[0] * 0.01, rows_g[-1] * 0.01, cols_g[-1] * 0.01, cols_g[0] * 0.01]

    panels = [
        ("(a) True-Color RGB + Regime Boundaries & Brush Candidates (B1–B6)", None, None),
        ("(b) Baseline 0: Raw Spectral Complexity log10(V_raw)", maps["log10_V_raw"], "log10(V_raw)"),
        ("(c) Baseline 1: Regularized Local RX (R_LRX)", maps["R_LRX"], "Mahalanobis²"),
        ("(d) Baseline 2: Local PCA Residual (PCA_res)", maps["PCA_res"], "PCA_res"),
        ("(e) Arch B2 4-Quad (2nd-lowest L_bg: S_perp_quad_lmin2)", maps["S_perp_quad_lmin2"], "S_quad_lmin2"),
        ("(f) Arch B2 Gated 4-Quad (S_perp_quad_gated)", maps["S_perp_quad_gated"], "S_quad_gated"),
        ("(g) Arch B2 Shadow-Invariant Subspace Angle (S_angle_quad)", maps["S_angle_quad"], "sin(θ₀)"),
    ]

    fig, axes = plt.subplots(7, 1, figsize=(18.5, 16.2), sharex=True, constrained_layout=True)
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#141414")

    cat_colors = {
        "Consensus": "#00E5FF",
        "B2-Adv (Gated)": "#76FF03",
        "B2-Adv (Angle)": "#FFEA00",
        "RX-Only": "#FF4081",
    }

    for idx, (ax, (title, arr, clabel)) in enumerate(zip(axes, panels)):
        if arr is None:
            ax.imshow(np.transpose(rgb_ext, (1, 0, 2)), extent=ext_full, aspect="auto")
        else:
            vals = arr[np.isfinite(arr)]
            vmin, vmax = np.percentile(vals, [2.0, 98.0])
            im = ax.imshow(
                arr.T, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext_grid, aspect="auto", interpolation="nearest"
            )
            ax.set_xlim(ext_full[0], ext_full[1])
            ax.set_ylim(ext_full[2], ext_full[3])
            cbar = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.008)
            cbar.set_label(clabel, fontsize=8)
            cbar.ax.tick_params(labelsize=7.5)

        ax.axvline(DIRT_R_NORTH * 0.01, color="cyan", lw=1.1, ls="--", alpha=0.8)
        ax.axvline(DIRT_R_SOUTH * 0.01, color="cyan", lw=1.1, ls="--", alpha=0.8)
        ax.set_title(title, fontsize=9.8, fontweight="bold", loc="left")
        ax.set_ylabel("Cross (m)", fontsize=8)
        ax.tick_params(labelsize=7.8)

        # Annotate brush candidates on RGB (0), S_perp_quad_gated (5), and S_angle_quad (6)
        if idx in (0, 5, 6):
            for cand in candidates:
                col_c = cat_colors.get(cand["category"], "white")
                x_m = cand["r"] * 0.01
                y_m = cand["c"] * 0.01
                ax.scatter([x_m], [y_m], s=55, facecolors="none", edgecolors=col_c, linewidths=1.7, zorder=6)
                ax.text(
                    x_m + 0.35,
                    max(c0 * 0.01 + 0.45, y_m - 0.15),
                    cand["id"],
                    color=col_c,
                    fontsize=8,
                    fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=1.0),
                    zorder=7,
                )

    axes[-1].set_xlabel("Global along-track distance (m)  [Dashed cyan lines: Dirt–Brush boundaries at 19.5 m & 30.8 m]", fontsize=9.5)
    fig.suptitle(
        "Extended Brush + Dirt Anomaly Detection Maps (45.0 m Strip, EVAL_STRIDE=3, 2nd–98th Percentile Stretch)",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_three_regime_normalization(
    rgb_ext: np.ndarray,
    maps: dict[str, np.ndarray],
    rows_g: np.ndarray,
    cols_g: np.ndarray,
    regimes: dict[str, np.ndarray],
    parity_stats: dict[str, dict[str, float]],
    shrink_diag: dict[str, list[tuple[float, float, float]]],
    ext_roi: tuple[int, int, int, int],
    out_path: Path,
) -> None:
    """
    Fig 2:
      Top full-width: 3-regime mask overlaid on extended RGB strip.
      Middle + Bottom-left (2x3): 3-regime overlaid density histograms for 6 detectors.
      Bottom-right: RX isotropic shrinkage floor (lam*tr(Sigma)/B) vs actual SWIR & NIR
                    band background variance across Bare Dirt, Sunlit Brush, and Shaded Brush.
    """
    fig = plt.figure(figsize=(18.0, 12.2), constrained_layout=True)
    outer = fig.add_gridspec(3, 1, height_ratios=[0.75, 1.05, 1.05], hspace=0.22)

    # Row 0: 3-regime mask on RGB
    ax_reg = fig.add_subplot(outer[0])
    r0, r1, c0, c1 = ext_roi
    ext_full = [r0 * 0.01, r1 * 0.01, c1 * 0.01, c0 * 0.01]
    H_e, W_e, _ = rgb_ext.shape
    mask_rgba = np.zeros((H_e, W_e, 4), dtype=np.float32)
    reg_rgba = {
        "Bare Dirt": [0.92, 0.55, 0.15, 0.40],
        "Sunlit Brush": [0.18, 0.85, 0.25, 0.40],
        "Shaded Brush": [0.15, 0.40, 0.95, 0.45],
    }
    for rname, col_rgba in reg_rgba.items():
        gi_a, gj_a = np.where(regimes[rname])
        for gi, gj in zip(gi_a, gj_a):
            rl = int(rows_g[gi] - r0)
            cl = int(cols_g[gj] - c0)
            mask_rgba[max(0, rl - 1) : rl + 2, max(0, cl - 1) : cl + 2] = col_rgba
    ax_reg.imshow(np.transpose(rgb_ext, (1, 0, 2)), extent=ext_full, aspect="auto")
    ax_reg.imshow(np.transpose(mask_rgba, (1, 0, 2)), extent=ext_full, aspect="auto")
    ax_reg.set_title(
        "Automatic 3-Regime Background Mask (Orange: Bare Dirt | Green: Sunlit Brush | Blue: Shaded Brush)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_reg.set_xlabel("Global along-track distance (m)", fontsize=8.5)
    ax_reg.set_ylabel("Cross-track (m)", fontsize=8.5)
    ax_reg.tick_params(labelsize=8)

    # Rows 1-2: 6 histograms (left 3 cols) + RX shrinkage floor vs SWIR variance diagnostic (right col)
    bot_gs = outer[1:].subgridspec(2, 4, width_ratios=[1.0, 1.0, 1.0, 1.15], hspace=0.32, wspace=0.22)
    hist_methods = [
        ("log10_V_raw", "Baseline 0: log10(V_raw)"),
        ("R_LRX", "Baseline 1: R_LRX"),
        ("PCA_res", "Baseline 2: PCA_res"),
        ("S_perp", "Arch B2: S_perp (Full)"),
        ("S_perp_quad_lmin2", "Arch B2: S_perp_quad (2nd L_bg)"),
        ("S_perp_quad_gated", "Arch B2: S_perp_quad_gated (NEW)"),
    ]
    reg_colors = {
        "Bare Dirt": "#D35400",
        "Sunlit Brush": "#27AE60",
        "Shaded Brush": "#2980B9",
    }

    for idx, (mkey, title) in enumerate(hist_methods):
        ax = fig.add_subplot(bot_gs[idx // 3, idx % 3])
        all_v = np.concatenate([maps[mkey][regimes[rn]] for rn in ("Bare Dirt", "Sunlit Brush", "Shaded Brush")])
        lo, hi = np.percentile(all_v, [0.5, 98.5])
        bins = np.linspace(lo, hi, 55)
        for rn in ("Bare Dirt", "Sunlit Brush", "Shaded Brush"):
            vals = maps[mkey][regimes[rn]]
            ax.hist(vals, bins=bins, density=True, alpha=0.45, color=reg_colors[rn], label=rn, edgecolor="none")
            ax.axvline(np.median(vals), color=reg_colors[rn], lw=1.4, ls="--")

        ps = parity_stats[mkey]
        ax.text(
            0.97,
            0.95,
            f"D–Sun: Δ={ps['d_sun_shift']:.2f}, W={ps['d_sun_wass']:.2f}\n"
            f"Sun–Shd: Δ={ps['sun_shd_shift']:.2f}, W={ps['sun_shd_wass']:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.6,
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="#999999", boxstyle="round,pad=0.25"),
        )
        ax.set_title(title, fontsize=9.3, fontweight="bold")
        ax.set_ylabel("Density", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.grid(True, alpha=0.22)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    # Right diagnostic spanning both bottom rows: RX isotropic shrinkage floor vs actual SWIR/NIR variance
    ax_sh = fig.add_subplot(bot_gs[:, 3])
    reg_names = ["Bare Dirt", "Sunlit Brush", "Shaded Brush"]
    x_pos = np.arange(len(reg_names))
    w_bar = 0.25

    med_floor = [np.median([t[0] for t in shrink_diag[rn]]) for rn in reg_names]
    med_swir = [np.median([t[1] for t in shrink_diag[rn]]) for rn in reg_names]
    med_nir = [np.median([t[2] for t in shrink_diag[rn]]) for rn in reg_names]

    b1 = ax_sh.bar(x_pos - w_bar, med_nir, width=w_bar, color="#27AE60", alpha=0.85, label="NIR Band Var (750–1300 nm)")
    b2 = ax_sh.bar(x_pos, med_floor, width=w_bar, color="#8E44AD", alpha=0.88, label="RX Shrinkage Floor λ·tr(Σ)/B")
    b3 = ax_sh.bar(x_pos + w_bar, med_swir, width=w_bar, color="#E67E22", alpha=0.88, label="SWIR Band Var (1500–2450 nm)")

    ax_sh.set_yscale("log")
    ax_sh.set_xticks(x_pos)
    ax_sh.set_xticklabels(["Bare\nDirt", "Sunlit\nBrush", "Shaded\nBrush"], fontsize=9)
    ax_sh.set_ylabel("Variance (scaled reflectance², log scale)", fontsize=8.8)
    ax_sh.set_title(
        "RX Isotropic Shrinkage Floor vs.\nActual SWIR & NIR Band Variance",
        fontsize=9.6,
        fontweight="bold",
    )
    ax_sh.grid(True, axis="y", alpha=0.3)
    ax_sh.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Annotate floor / SWIR ratio directly above each regime
    for i, rn in enumerate(reg_names):
        ratio = med_floor[i] / max(med_swir[i], 1e-18)
        top_y = max(med_nir[i], med_floor[i], med_swir[i]) * 1.45
        ax_sh.text(
            x_pos[i],
            top_y,
            f"Floor/SWIR\n= {ratio:.2f}×",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#4A235A",
        )
    ax_sh.set_ylim(min(med_swir + med_floor) * 0.35, max(med_nir + med_floor) * 5.0)

    fig.suptitle(
        "Three-Regime Background Normalization (Bare Dirt vs. Sunlit Brush vs. Shaded Brush) & RX SWIR-Variance Blinding Check",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig3_brush_chips_and_spectra(
    chip_results: list[dict],
    wl_kept: np.ndarray,
    out_path: Path,
) -> None:
    """
    Multi-row full-res (EVAL_STRIDE=1, 1.5 m x 1.5 m) gallery for top 6 brush candidates:
      Col 0: Zoomed RGB chip
      Col 1: Full-res R_LRX
      Col 2: Full-res PCA_res
      Col 3: Full-res S_perp_quad_gated
      Col 4: 1D VNIR+SWIR reflectance spectra (x_in vs E_bg) with %SWIR_h_perp
    """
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
        "(iv) Full-Res S_perp_quad_gated",
        "(v) 1D VNIR+SWIR Spectra (x_in vs Local E_bg)",
    ]

    for row_i, res in enumerate(chip_results):
        cand = res["cand"]
        cr, cc = res["center_local"]
        ch_h, ch_w, _ = res["rgb_chip"].shape
        ext_c = [0.0, ch_w * 0.01, ch_h * 0.01, 0.0]

        # (i) RGB
        ax = axes[row_i, 0]
        ax.imshow(res["rgb_chip"], extent=ext_c)
        ax.scatter([cc * 0.01], [cr * 0.01], s=65, facecolors="none", edgecolors="cyan", lw=1.6)
        ax.set_ylabel(
            f"{cand['id']} [{cand['category']}]\n(r={cand['r']}, c={cand['c']})",
            fontsize=8.5,
            fontweight="bold",
        )
        ax.tick_params(labelsize=7)

        # (ii)-(iv) Full-res detector chips
        for col_j, mkey in enumerate(("R_LRX", "PCA_res", "S_perp_quad_gated"), start=1):
            ax = axes[row_i, col_j]
            arr = res[mkey]
            vals = arr[np.isfinite(arr)]
            vmin, vmax = np.percentile(vals, [2.0, 99.0])
            im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext_c, interpolation="nearest")
            ax.scatter([cc * 0.01], [cr * 0.01], s=65, facecolors="none", edgecolors="cyan", lw=1.5)
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            cbar.ax.tick_params(labelsize=6.5)
            ax.tick_params(labelsize=7)

        # (v) 1D VNIR + SWIR spectra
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

        ax.text(
            0.98,
            0.94,
            f"%SWIR h_perp = {spec['swir_pct']:.1f}%\n"
            f"Z_B2g={cand['z_gated']:.1f}, Z_ang={cand['z_angle']:.1f}\n"
            f"Z_RX={cand['z_rlrx']:.1f}, Z_PCA={cand['z_pca']:.1f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.3,
            bbox=dict(facecolor="white", alpha=0.86, edgecolor="#999999", boxstyle="round,pad=0.22"),
        )
        ax.set_xlim(WL_MIN_NM, WL_MAX_NM)
        ax.set_ylim(0.0, max(0.45, float(np.nanmax(x_u)) * 1.15, float(np.nanmax(E_u)) * 1.08))
        ax.set_ylabel("Refl", fontsize=7.8)
        ax.tick_params(labelsize=7.2)
        ax.grid(True, alpha=0.22)
        if row_i == 0:
            ax.legend(loc="upper left", fontsize=7.5, frameon=True)
        if row_i == n_rows - 1:
            ax.set_xlabel("Wavelength (nm)  [Dotted line: VNIR/SWIR split at 970 nm]", fontsize=8.5)

        if row_i == 0:
            for j, ct in enumerate(col_titles):
                axes[0, j].set_title(ct, fontsize=9.8, fontweight="bold")
        if row_i == n_rows - 1:
            for j in range(4):
                axes[row_i, j].set_xlabel("Distance (m)", fontsize=8)

    fig.suptitle(
        "Full-Resolution (1 cm GSD) Brush Candidate Inspection Gallery: Consensus, B2-Advantage, and RX-Only Controls",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig4_disagreement(
    z_maps: dict[str, np.ndarray],
    brush_hunt_mask: np.ndarray,
    candidates: list[dict],
    out_path: Path,
) -> None:
    """
    2D log-density hexbin plots inside Brush mask:
      Left : R_LRX_z vs S_perp_quad_gated_z
      Right: PCA_res_z vs S_perp_quad_gated_z
    Highlights Consensus, B2-Advantage, and RX/PCA-Only quadrants with B1..B6 annotated.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), constrained_layout=True)

    y_b2 = z_maps["S_perp_quad_gated"][brush_hunt_mask]
    y_thr = float(np.percentile(y_b2, BRUSH_PCT_THRESH))

    specs = [
        ("R_LRX", "R_LRX (Brush-Standardized Z)", "RX-Only\nClutter"),
        ("PCA_res", "PCA_res (Brush-Standardized Z)", "PCA-Only\nClutter"),
    ]
    cat_markers = {
        "Consensus": ("o", "#00BCD4"),
        "B2-Adv (Gated)": ("^", "#4CAF50"),
        "B2-Adv (Angle)": ("D", "#FFC107"),
        "RX-Only": ("s", "#E91E63"),
    }

    for ax, (xkey, xlabel, rx_label) in zip(axes, specs):
        x_v = z_maps[xkey][brush_hunt_mask]
        x_thr = float(np.percentile(x_v, BRUSH_PCT_THRESH))

        # Display window capturing 99.95% of brush mass + all candidate points
        cand_xs = [c["z_rlrx"] if xkey == "R_LRX" else c["z_pca"] for c in candidates]
        cand_ys = [c["z_gated"] for c in candidates]
        x_lo, x_hi = -2.5, max(float(np.percentile(x_v, 99.92)) * 1.15, max(cand_xs) * 1.12)
        y_lo, y_hi = -2.5, max(float(np.percentile(y_b2, 99.92)) * 1.15, max(cand_ys) * 1.12)

        in_win = (x_v >= x_lo) & (x_v <= x_hi) & (y_b2 >= y_lo) & (y_b2 <= y_hi)
        hb = ax.hexbin(
            x_v[in_win],
            y_b2[in_win],
            gridsize=65,
            bins="log",
            cmap="viridis",
            mincnt=1,
            linewidths=0.1,
        )
        cbar = fig.colorbar(hb, ax=ax, fraction=0.042, pad=0.02)
        cbar.set_label("log10(pixel count)", fontsize=8.5)

        ax.axvline(x_thr, color="white", lw=1.3, ls="--", alpha=0.85)
        ax.axhline(y_thr, color="white", lw=1.3, ls="--", alpha=0.85)
        ax.axvline(x_thr, color="red", lw=0.8, ls="--", alpha=0.85)
        ax.axhline(y_thr, color="red", lw=0.8, ls="--", alpha=0.85)

        # Quadrant annotations
        ax.text(x_lo + 0.04 * (x_hi - x_lo), y_hi * 0.94, "B2-Advantage\n(Statistical Miss)",
                color="#1B5E20", fontsize=9, fontweight="bold", va="top",
                bbox=dict(facecolor="#E8F5E9", alpha=0.88, edgecolor="#4CAF50", pad=2.5))
        ax.text(x_hi * 0.97, y_hi * 0.94, "Consensus\nTargets",
                color="#006064", fontsize=9, fontweight="bold", ha="right", va="top",
                bbox=dict(facecolor="#E0F7FA", alpha=0.88, edgecolor="#00BCD4", pad=2.5))
        ax.text(x_hi * 0.97, y_lo + 0.05 * (y_hi - y_lo), rx_label,
                color="#880E4F", fontsize=9, fontweight="bold", ha="right", va="bottom",
                bbox=dict(facecolor="#FCE4EC", alpha=0.88, edgecolor="#E91E63", pad=2.5))

        # Plot candidate markers
        seen_cats = set()
        for cand in candidates:
            cx = cand["z_rlrx"] if xkey == "R_LRX" else cand["z_pca"]
            cy = cand["z_gated"]
            mk, col = cat_markers.get(cand["category"], ("o", "white"))
            lbl = cand["category"] if cand["category"] not in seen_cats else None
            seen_cats.add(cand["category"])
            ax.scatter([cx], [cy], s=95, marker=mk, c=col, edgecolor="black", lw=1.1, zorder=8, label=lbl)
            ax.annotate(
                cand["id"],
                (cx, cy),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=8.8,
                fontweight="bold",
                color="black",
                bbox=dict(facecolor="white", alpha=0.82, edgecolor=col, pad=1.2),
                zorder=9,
            )

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel("S_perp_quad_gated (Brush-Standardized Z)", fontsize=9.5)
        ax.set_title(f"Brush Disagreement: {xkey} vs. S_perp_quad_gated (99.7th pct lines)", fontsize=10.2, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="center right", fontsize=8, frameon=True)

    fig.suptitle(
        "Detector Disagreement Density Inside Brush Mask (Excluding Dirt Patch & 35 px Boundary)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 92)
    print("Architecture B2 Extended Brush Sweep & Disagreement Target Hunt")
    print("=" * 92)

    # -------------------------------------------------------------------------
    # STEP 1: Full-strip 5-band reconnaissance
    # -------------------------------------------------------------------------
    f0 = OUT_DIR / "fig0_strip_roi_map.png"
    q5_full, valid5_full, keep_band, wl_kept, rgb_full = full_strip_recon(H5_PATH, f0)
    full_h, full_w = valid5_full.shape
    r0, r1, c0, c1 = EXT_ROI
    if not (0 <= r0 < r1 <= full_h and 0 <= c0 < c1 <= full_w):
        raise ValueError(f"EXT_ROI {EXT_ROI} out of bounds for ({full_h}, {full_w}).")

    print(
        f"Selected ROI  : global [{r0}:{r1}, {c0}:{c1}] "
        f"(North Brush {r0}:{DIRT_R_NORTH}, Central Dirt {DIRT_R_NORTH}:{DIRT_R_SOUTH}, "
        f"South Brush {DIRT_R_SOUTH}:{r1})"
    )

    # -------------------------------------------------------------------------
    # STEP 2: Annulus offsets, global evaluation grid, and 2-chunk broad sweep
    # -------------------------------------------------------------------------
    dr_ring, dc_ring, q_ring = build_annulus_offsets(W_OUT, W_GUARD, RING_STRIDE)
    margin = max(W_OUT // 2, VRAW_WIN // 2, W_IN // 2)

    # Build global grid coordinates spanning EXT_ROI at EVAL_STRIDE_SWEEP
    rows_g = np.arange(r0 + margin, r1 - margin, EVAL_STRIDE_SWEEP, dtype=np.int64)
    cols_g = np.arange(c0 + margin, c1 - margin, EVAL_STRIDE_SWEEP, dtype=np.int64)
    gh, gw = len(rows_g), len(cols_g)

    # Pre-allocate stitched 2D output maps across the extended strip
    map_keys = [
        "log10_V_raw",
        "R_LRX",
        "PCA_res",
        "S_perp",
        "S_perp_quad_lmin2",
        "S_perp_quad_gated",
        "S_angle_quad",
        "S_angle_aff",
    ]
    maps: dict[str, np.ndarray] = {k: np.full((gh, gw), np.nan, dtype=np.float64) for k in map_keys}
    valid_grid = np.zeros((gh, gw), dtype=bool)
    runtimes: dict[str, float] = {
        "log10_V_raw": 0.0,
        "R_LRX": 0.0,
        "PCA_res": 0.0,
        "ArchB_all": 0.0,
    }

    # Define 3 regimes on the evaluation grid using 5-band quick-look (consistent across chunks)
    q5_grid = q5_full[:, rows_g, :][:, :, cols_g]  # (5, gh, gw)
    v5_grid = valid5_full[np.ix_(rows_g, cols_g)]
    red_g, grn_g, blu_g, nir_g = q5_grid[2], q5_grid[1], q5_grid[0], q5_grid[3]
    ndvi_g = np.where(v5_grid, (nir_g - red_g) / np.where(v5_grid, nir_g + red_g + 1e-8, 1.0), np.nan)
    alb5_g = np.where(v5_grid, q5_grid.mean(axis=0), np.nan)
    vis_alb_g = np.where(v5_grid, (red_g + grn_g + blu_g) / 3.0, np.nan)

    in_dirt_rows = (rows_g >= DIRT_R_NORTH) & (rows_g <= DIRT_R_SOUTH)
    in_brush_rows = (rows_g < DIRT_R_NORTH - BOUNDARY_GUARD_PX) | (rows_g > DIRT_R_SOUTH + BOUNDARY_GUARD_PX)
    in_boundary_band = (
        (np.abs(rows_g - DIRT_R_NORTH) <= BOUNDARY_GUARD_PX)
        | (np.abs(rows_g - DIRT_R_SOUTH) <= BOUNDARY_GUARD_PX)
    )

    # Pre-regime masks (will be intersected with final strict `valid_grid` after chunk sweep)
    pre_regimes = {
        "Bare Dirt": in_dirt_rows[:, None] & v5_grid & (ndvi_g < 0.18) & (vis_alb_g > 0.08) & (vis_alb_g < 0.35),
        "Sunlit Brush": in_brush_rows[:, None] & v5_grid & (ndvi_g >= 0.28) & (alb5_g >= 0.20),
        "Shaded Brush": in_brush_rows[:, None] & v5_grid & (ndvi_g >= 0.25) & (alb5_g < 0.14),
    }

    shrink_accum: dict[str, list[tuple[float, float, float]]] = {k: [] for k in pre_regimes}
    rng = np.random.default_rng(RNG_SEED)

    # Build overlapping row chunks covering EXT_ROI
    chunk_bounds = []
    cur_start = r0
    while cur_start < r1:
        # Interior evaluation rows assigned to this chunk
        eval_lo = cur_start + margin if cur_start == r0 else cur_start
        eval_hi = min(r1 - margin, eval_lo + CHUNK_ROWS - 2 * margin)
        load_lo = max(r0, eval_lo - margin)
        load_hi = min(r1, eval_hi + margin)
        chunk_bounds.append((load_lo, load_hi, eval_lo, eval_hi))
        if eval_hi >= r1 - margin:
            break
        cur_start = eval_hi

    print(f"Chunk plan    : {len(chunk_bounds)} overlapping chunks: {chunk_bounds}")

    jit_warmed = False
    total_eval_pts = 0

    for ci, (load_lo, load_hi, eval_lo, eval_hi) in enumerate(chunk_bounds, start=1):
        t_ld = time.perf_counter()
        cube_s, valid_px = load_chunk_scaled(H5_PATH, load_lo, load_hi, c0, c1, keep_band)
        print(f"\n[Chunk {ci}/{len(chunk_bounds)}] Loaded [{load_lo}:{load_hi}, {c0}:{c1}] -> {cube_s.shape} ({time.perf_counter() - t_ld:.2f}s)")

        # Collect RX shrinkage floor vs SWIR variance diagnostic samples in this chunk
        sample_shrinkage_vs_swir_diagnostic(
            cube_s, load_lo, c0, rows_g, cols_g, pre_regimes,
            dr_ring, dc_ring, wl_kept, rng, SHRINK_SAMPLE_PER_REGIME, shrink_accum
        )

        # Find global grid indices belonging to [eval_lo, eval_hi)
        gi_chunk = np.where((rows_g >= eval_lo) & (rows_g < eval_hi))[0]
        if gi_chunk.size == 0:
            continue

        # Build valid local eval_coords for this chunk
        h_in = W_IN // 2
        h_vr = VRAW_WIN // 2
        coords_list = []
        for gi in gi_chunk:
            rl = int(rows_g[gi] - load_lo)
            for gj in range(gw):
                cl = int(cols_g[gj] - c0)
                if not valid_px[rl - h_in : rl + h_in + 1, cl - h_in : cl + h_in + 1].all():
                    continue
                if not valid_px[rl - h_vr : rl + h_vr + 1, cl - h_vr : cl + h_vr + 1].all():
                    continue
                if not valid_px[rl + dr_ring, cl + dc_ring].all():
                    continue
                coords_list.append((gi, gj, rl, cl))

        if not coords_list:
            raise RuntimeError(f"Chunk {ci} has zero valid evaluation grid points.")
        eval_coords = np.asarray(coords_list, dtype=np.int64)
        total_eval_pts += len(eval_coords)
        print(f"[Chunk {ci}] Valid eval points = {len(eval_coords)}")

        if not jit_warmed:
            probe = eval_coords[:4]
            _ = run_vraw_baseline(cube_s, probe, VRAW_WIN, K_EM)
            _ = run_rlrx_woodbury(cube_s, probe, dr_ring, dc_ring, W_IN, RX_REG_LAMBDA)
            _ = run_pca_residual(cube_s, probe, dr_ring, dc_ring, W_IN, K_EM - 1)
            _ = run_archB_all_variants(cube_s, probe, dr_ring, dc_ring, q_ring, W_IN, K_EM, True)
            jit_warmed = True

        t0 = time.perf_counter()
        vraw_v = run_vraw_baseline(cube_s, eval_coords, VRAW_WIN, K_EM)
        runtimes["log10_V_raw"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        sp_f, sq_l2, sq_g, sang0, sanga = run_archB_all_variants(
            cube_s, eval_coords, dr_ring, dc_ring, q_ring, W_IN, K_EM, True
        )
        runtimes["ArchB_all"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        rlrx_v = run_rlrx_woodbury(cube_s, eval_coords, dr_ring, dc_ring, W_IN, RX_REG_LAMBDA)
        runtimes["R_LRX"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        pca_v = run_pca_residual(cube_s, eval_coords, dr_ring, dc_ring, W_IN, K_EM - 1)
        runtimes["PCA_res"] += time.perf_counter() - t0

        # Fail fast on unexpected NaNs
        for name, vec in [
            ("log10_V_raw", vraw_v),
            ("S_perp", sp_f),
            ("S_perp_quad_lmin2", sq_l2),
            ("S_perp_quad_gated", sq_g),
            ("S_angle_quad", sang0),
            ("R_LRX", rlrx_v),
            ("PCA_res", pca_v),
        ]:
            nb = int(np.sum(~np.isfinite(vec)))
            if nb > 0:
                raise RuntimeError(f"Chunk {ci} detector '{name}' produced {nb} non-finite values.")

        gis = eval_coords[:, 0]
        gjs = eval_coords[:, 1]
        valid_grid[gis, gjs] = True
        maps["log10_V_raw"][gis, gjs] = vraw_v
        maps["S_perp"][gis, gjs] = sp_f
        maps["S_perp_quad_lmin2"][gis, gjs] = sq_l2
        maps["S_perp_quad_gated"][gis, gjs] = sq_g
        maps["S_angle_quad"][gis, gjs] = sang0
        maps["S_angle_aff"][gis, gjs] = sanga
        maps["R_LRX"][gis, gjs] = rlrx_v
        maps["PCA_res"][gis, gjs] = pca_v

        del cube_s, valid_px

    print(
        f"\nSweep complete: total valid evaluated pts = {total_eval_pts} "
        f"(V_raw={runtimes['log10_V_raw']:.1f}s, ArchB_all={runtimes['ArchB_all']:.1f}s, "
        f"R_LRX={runtimes['R_LRX']:.1f}s, PCA_res={runtimes['PCA_res']:.1f}s)"
    )

    # Finalize strict 3-regime & brush hunt masks intersected with valid_grid
    regimes = {k: m & valid_grid for k, m in pre_regimes.items()}
    brush_hunt_mask = in_brush_rows[:, None] & valid_grid
    boundary_mask = in_boundary_band[:, None] & valid_grid

    for rn, rm in regimes.items():
        if int(rm.sum()) < 500:
            raise RuntimeError(f"Regime '{rn}' has too few valid grid points: {rm.sum()}")
    print(
        "Regime counts : "
        + " | ".join(f"{rn}={int(rm.sum())}" for rn, rm in regimes.items())
        + f" | Brush Hunt={int(brush_hunt_mask.sum())}"
    )

    # 3-Regime Parity + Dirt–Brush Boundary Peak Table
    parity_stats: dict[str, dict[str, float]] = {}
    combined_bg = regimes["Bare Dirt"] | regimes["Sunlit Brush"] | regimes["Shaded Brush"]
    for mkey in map_keys:
        arr = maps[mkey]
        d_v = arr[regimes["Bare Dirt"]]
        sun_v = arr[regimes["Sunlit Brush"]]
        shd_v = arr[regimes["Shaded Brush"]]
        d_sun_sh, d_sun_w = compute_pairwise_parity(d_v, sun_v)
        sun_shd_sh, sun_shd_w = compute_pairwise_parity(sun_v, shd_v)

        bg_v = arr[combined_bg]
        bg_med = float(np.median(bg_v))
        q25, q75 = np.percentile(bg_v, [25.0, 75.0])
        bg_iqr = max(float(q75 - q25), 1e-12)
        bnd_v = arr[boundary_mask]
        bnd_p99 = (float(np.percentile(bnd_v, 99.0)) - bg_med) / bg_iqr
        bnd_p995 = (float(np.percentile(bnd_v, 99.5)) - bg_med) / bg_iqr

        parity_stats[mkey] = {
            "d_sun_shift": d_sun_sh,
            "d_sun_wass": d_sun_w,
            "sun_shd_shift": sun_shd_sh,
            "sun_shd_wass": sun_shd_w,
            "bnd_p99": bnd_p99,
            "bnd_p995": bnd_p995,
        }

    # -------------------------------------------------------------------------
    # STEP 3: Brush Disagreement Target Hunt & Full-Res 150x150 Chip Analysis
    # -------------------------------------------------------------------------
    candidates, z_maps = discover_brush_candidates(maps, brush_hunt_mask, rows_g, cols_g)
    if len(candidates) == 0:
        raise RuntimeError("No brush anomaly clusters met the selection criteria.")

    print(f"\nRunning full-resolution (EVAL_STRIDE=1) {CHIP_SIZE}x{CHIP_SIZE} chips for {len(candidates)} brush candidates...")
    t_chips = time.perf_counter()
    chip_results = []
    for cand in candidates:
        res = evaluate_fullres_chip(
            H5_PATH, cand, keep_band, wl_kept, dr_ring, dc_ring, q_ring, full_h, full_w
        )
        chip_results.append(res)
        print(
            f"  {cand['id']} [{cand['category']:14s}] global=({cand['r']:4d},{cand['c']:3d}) "
            f"area={cand['area']:2d} | Z_B2g={cand['z_gated']:5.1f} Z_ang={cand['z_angle']:5.1f} "
            f"Z_RX={cand['z_rlrx']:5.1f} Z_PCA={cand['z_pca']:5.1f} | %SWIR={res['spec']['swir_pct']:4.1f}%"
        )
    print(f"Full-res chips done in {time.perf_counter() - t_chips:.2f}s")

    # -------------------------------------------------------------------------
    # GENERATE ALL REQUIRED 300 DPI FIGURES
    # -------------------------------------------------------------------------
    rgb_ext = rgb_full[r0:r1, c0:c1, :]
    f1 = OUT_DIR / "fig1_extended_brush_dirt_maps.png"
    f2 = OUT_DIR / "fig2_three_regime_normalization.png"
    f3 = OUT_DIR / "fig3_brush_target_chips_and_spectra.png"
    f4 = OUT_DIR / "fig4_b2_vs_statistical_disagreement.png"

    print("\nGenerating 300 DPI figures...")
    plot_fig1_extended_maps(rgb_ext, maps, rows_g, cols_g, candidates, EXT_ROI, f1)
    plot_fig2_three_regime_normalization(
        rgb_ext, maps, rows_g, cols_g, regimes, parity_stats, shrink_accum, EXT_ROI, f2
    )
    plot_fig3_brush_chips_and_spectra(chip_results, wl_kept, f3)
    plot_fig4_disagreement(z_maps, brush_hunt_mask, candidates, f4)
    for fp in (f0, f1, f2, f3, f4):
        print(f"  - {fp} ({fp.stat().st_size / 1024:.1f} KB)")

    # -------------------------------------------------------------------------
    # CONSOLE SUMMARY TABLES
    # -------------------------------------------------------------------------
    print("\n" + "=" * 108)
    print(f"1. EXTENDED SWEEP CONFIG & RUNTIMES | ROI={EXT_ROI} | N_bands={len(wl_kept)} | Valid Eval Pts={total_eval_pts}")
    print("=" * 108)
    print(
        f"  V_raw={runtimes['log10_V_raw']:.2f}s | ArchB (all 5 B2 maps)={runtimes['ArchB_all']:.2f}s | "
        f"R_LRX={runtimes['R_LRX']:.2f}s | PCA_res={runtimes['PCA_res']:.2f}s"
    )

    print("\n" + "=" * 108)
    print("2. THREE-REGIME PARITY & DIRT–BRUSH BOUNDARY RIDGE TABLE (Lower = Better Parity / Lower Boundary Spike)")
    print("=" * 108)
    print(
        f"{'Method':<20s} | {'Dirt-Sun |Δ|/IQR':>16s} | {'Dirt-Sun Wass':>13s} | "
        f"{'Sun-Shd |Δ|/IQR':>15s} | {'Sun-Shd Wass':>12s} | {'Bnd P99 Z':>9s} | {'Bnd P99.5 Z':>11s}"
    )
    print("-" * 108)
    for mkey in map_keys:
        ps = parity_stats[mkey]
        print(
            f"{mkey:<20s} | {ps['d_sun_shift']:16.3f} | {ps['d_sun_wass']:13.3f} | "
            f"{ps['sun_shd_shift']:15.3f} | {ps['sun_shd_wass']:12.3f} | "
            f"{ps['bnd_p99']:9.2f} | {ps['bnd_p995']:11.2f}"
        )
    print("-" * 108)
    for rn in ("Bare Dirt", "Sunlit Brush", "Shaded Brush"):
        fl = float(np.median([t[0] for t in shrink_accum[rn]]))
        sw = float(np.median([t[1] for t in shrink_accum[rn]]))
        ni = float(np.median([t[2] for t in shrink_accum[rn]]))
        print(
            f"  RX Shrinkage Diagnostic [{rn:<12s}, N={len(shrink_accum[rn]):3d}]: "
            f"floor={fl:.3e} | SWIR_var={sw:.3e} | NIR_var={ni:.3e} | Floor/SWIR={fl / max(sw, 1e-18):.2f}x"
        )

    print("\n" + "=" * 118)
    print("3. BRUSH ANOMALY CANDIDATE TABLE (Robust Z-Scores Standardized on Brush Background)")
    print("=" * 118)
    print(
        f"{'ID':<3s} | {'Global (r,c)':<13s} | {'Category':<14s} | {'Area':>4s} | "
        f"{'Vis/NDVI/SWIR':<17s} | {'Z_B2g':>6s} | {'Z_ang':>6s} | {'Z_B2l2':>6s} | "
        f"{'Z_RX':>6s} | {'Z_PCA':>6s} | {'Z_Vraw':>6s} | {'%SWIR':>6s}"
    )
    print("-" * 118)
    for res in chip_results:
        c = res["cand"]
        alb_str = f"{res['vis_alb']:.2f}/{res['ndvi']:.2f}/{res['swir1650']:.2f}"
        print(
            f"{c['id']:<3s} | ({c['r']:4d}, {c['c']:3d})  | {c['category']:<14s} | {c['area']:4d} | "
            f"{alb_str:<17s} | {c['z_gated']:6.2f} | {c['z_angle']:6.2f} | {c['z_lmin2']:6.2f} | "
            f"{c['z_rlrx']:6.2f} | {c['z_pca']:6.2f} | {c['z_vraw']:6.2f} | {res['spec']['swir_pct']:5.1f}%"
        )
    print("=" * 118)


if __name__ == "__main__":
    main()
