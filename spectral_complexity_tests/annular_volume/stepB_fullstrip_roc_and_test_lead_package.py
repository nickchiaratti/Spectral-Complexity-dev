"""
Subtask B: Full-Strip Object-Level ROC / Cluster-Level FROC Analysis, Operating
Threshold Selection, and Test-Lead Briefing Package (Full-Annulus B1-Direct)
===============================================================================
Reads precomputed full-strip (7706 x 665, EVAL_STRIDE = 1) HDF5 maps strictly
read-only (ZERO GPU sliding-window recomputation), computes in-memory mask-aware
GaussGM_s1 (sigma = 1.0 px) on W_in = 13 and GaussGM_s2 (sigma = 2.0 px) on
W_in = 17, and produces:
  1. Exact Object-Level ROC (P_D vs. pixel P_FA,upper) and partial AUC (<=0.1%,
     <=1.0%, <=5.0%) across 3 target cohorts (N = 9, N = 15, N = 19) for 7 detectors.
  2. Operational Cluster-Level FROC (8-connected components + 15 px greedy NMS,
     All Unknown Clusters vs. Non-Veg-Glint Unknown Clusters where Veg_Glint =
     3x3 Sat >= 0.995 AND median NDVI > 0.55).
  3. Three Test-Lead Operating Thresholds (Tier 1 High-Confidence, Tier 2 Balanced
     14/15 Confirmed, Tier 3 Full-Recall 15/15 incl. dark pipe L5) for the top
     Full-Annulus B1-Direct variant alongside parallel R_LRX_lit operating points.
  4. `test_lead_candidate_table.csv`, `stepB_run_summary.txt`, and 4 publication-
     ready 300 DPI figures (`figB1` .. `figB4`) in `archB1_roc_outputs/`.
"""

from __future__ import annotations

import csv
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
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
from matplotlib.patches import Circle, Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
from scipy import ndimage

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hyspex_band_mask import (
    EXCLUDED_WINDOWS_NM,
    EXPECTED_CLEAN_BANDS,
    WL_MAX_NM,
    WL_MIN_NM,
    get_hyspex_clean_band_mask,
)
from standard_baselines_319b import (
    DEFAULT_OUT_H5 as STANDARD_BASELINES_H5,
    load_standard_baselines,
)

# Reuse verified 21-object registry, coordinate transform, GaussGM filter, and Tee logger
from stepA_fullstrip_w13_and_target_audit import (
    DIRT_R_NORTH,
    DIRT_R_SOUTH,
    EXISTING_FULLSTRIP_H5,
    FULL_STRIP_WIDTH,
    GM_MIN_VALID_WEIGHT,
    H5_PATH,
    N_STAR,
    OUT_ROC_DIR,
    OUT_W13_H5,
    TeeLogger,
    W_IN_NEW,
    apply_geometric_mean_filter,
    build_4bar_stencil,
    build_object_registry,
    inspect_h5_metadata,
    load_rows_scaled,
    user_xy_to_h5_rc,
)


# =============================================================================
# TOP-OF-FILE CONFIGURATION
# =============================================================================
# Set to 'AUTO' to select the top Full-Annulus B1 variant among
# ('W13_full_GausS1', 'W13_full_Raw', 'W13_full_GausS2') via FROC workload + recall,
# or override explicitly (e.g., 'W13_full_GausS1').
PRIMARY_DETECTOR: str = "AUTO"

OUT_LOG_TXT = OUT_ROC_DIR / "stepB_run_summary.txt"
OUT_CSV = OUT_ROC_DIR / "test_lead_candidate_table.csv"
OUT_FIG_B1 = OUT_ROC_DIR / "figB1_fullstrip_roc_and_froc.png"
OUT_FIG_B2 = OUT_ROC_DIR / "figB2_test_lead_detection_map.png"
OUT_FIG_B3 = OUT_ROC_DIR / "figB3_test_lead_unknown_contact_sheet.png"
OUT_FIG_B4 = OUT_ROC_DIR / "figB4_top_unknown_spectra.png"

# Calibration panel exclusion geometry (excluded from BOTH H0 and unknown detections)
P12_EXCL_HALF_PX = 65                           # +/-65 px box around P1_20pct & P2_80pct
P3_USER_XY = (2732, 460)                        # 3rd calibration panel confirmed in Subtask A
P3_H5_RC = user_xy_to_h5_rc(*P3_USER_XY)        # (2732, 204)
P3_H5_BOX = (2665, 2800, 110, 300)              # [r0, r1, c0, c1] excluding 88x143 body + edges/moat

# Target H0 exclusion half-widths (px)
EXCL_HALF_PRIMARY_PX = 25
EXCL_HALF_LARGER_PX = 32
EXCL_HALF_BRUSH_PX = 25

# FROC clustering & NMS rules
FROC_N_THRESH = 30
FROC_PFA_LO = 1e-5
FROC_PFA_HI = 2e-2
MIN_AREA_RAW_PX = 4         # Raw / R_LRX / PCA
MIN_AREA_GM_PX = 9          # GaussGM maps (sigma = 1, 2, 3)
NMS_RADIUS_PX = 15.0        # Greedy peak-merge distance (prevents double-counting one PSF)

# Physical tagging thresholds
SAT_REFL_THRESH = 0.995
VEG_GLINT_NDVI_THRESH = 0.55
IN_SHADOW_VIS_THRESH = 0.08
CONSENSUS_MATCH_HALF_PX = 12
TIER3_TOP_UNKNOWN_EXPORT = 50


# =============================================================================
# COHORT & MASK BUILDERS
# =============================================================================
def build_cohorts_and_masks(
    registry: dict[str, dict],
    swath_w13: np.ndarray,
) -> tuple[dict[str, list[dict]], np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the 3 target cohorts (N=9, N=15, N=19) plus:
      - cal_excl_mask : all 3 calibration panels (P1, P2, P3)
      - tgt_excl_mask : all 19 identified targets (T1-T9, L1-L5, BC1, BU1-BU4)
      - h0_mask       : swath_eroded_w13 excluding cal panels and all 19 targets
                        (keeps vegetation-glint pixels inside H0 for honest ROC/FROC!)
    """
    H, W = swath_w13.shape
    cohorts: dict[str, list[dict]] = {
        "N9_Primary": [],
        "N15_Confirmed": [],
        "N19_All_Identified": [],
    }
    for oid, rec in registry.items():
        grp = rec["group"]
        if grp == "cal_panel":
            continue
        if grp == "primary_dirt":
            cohorts["N9_Primary"].append(rec)
            cohorts["N15_Confirmed"].append(rec)
            cohorts["N19_All_Identified"].append(rec)
        elif grp in ("larger_dirt", "confirmed_brush"):
            cohorts["N15_Confirmed"].append(rec)
            cohorts["N19_All_Identified"].append(rec)
        elif grp == "unconfirmed_brush":
            cohorts["N19_All_Identified"].append(rec)
        else:
            raise ValueError(f"Unexpected object group '{grp}' for '{oid}'")

    if (
        len(cohorts["N9_Primary"]) != 9
        or len(cohorts["N15_Confirmed"]) != 15
        or len(cohorts["N19_All_Identified"]) != 19
    ):
        raise AssertionError("Cohort sizes do not match (9, 15, 19).")

    # Calibration panel exclusion mask (P1, P2 +/-65 px + P3 [2665:2800, 110:300])
    cal_excl = np.zeros((H, W), dtype=bool)
    for pid in ("P1_20pct", "P2_80pct"):
        pr, pc = registry[pid]["h5_rc"]
        r0, r1 = max(0, pr - P12_EXCL_HALF_PX), min(H, pr + P12_EXCL_HALF_PX + 1)
        c0, c1 = max(0, pc - P12_EXCL_HALF_PX), min(W, pc + P12_EXCL_HALF_PX + 1)
        cal_excl[r0:r1, c0:c1] = True
    p3_r0, p3_r1, p3_c0, p3_c1 = P3_H5_BOX
    cal_excl[p3_r0:p3_r1, p3_c0:p3_c1] = True

    # Target exclusion mask (T1-T9 +/-25, L1-L5 +/-32, BC1 & BU1-BU4 +/-25)
    tgt_excl = np.zeros((H, W), dtype=bool)
    for rec in cohorts["N19_All_Identified"]:
        hr, hc = rec["h5_rc"]
        grp = rec["group"]
        eh = (
            EXCL_HALF_LARGER_PX
            if grp == "larger_dirt"
            else (EXCL_HALF_PRIMARY_PX if grp == "primary_dirt" else EXCL_HALF_BRUSH_PX)
        )
        r0, r1 = max(0, hr - eh), min(H, hr + eh + 1)
        c0, c1 = max(0, hc - eh), min(W, hc + eh + 1)
        tgt_excl[r0:r1, c0:c1] = True

    h0_mask = swath_w13 & (~cal_excl) & (~tgt_excl)
    if int(h0_mask.sum()) < 100_000:
        raise RuntimeError(f"Clean H0 mask unexpectedly small: {int(h0_mask.sum())} px.")
    return cohorts, cal_excl, tgt_excl, h0_mask


# =============================================================================
# PART 1A: EXACT OBJECT-LEVEL ROC & PIECEWISE-EXACT PARTIAL AUC
# =============================================================================
def extract_target_peaks(
    z_map: np.ndarray,
    swath_mask: np.ndarray,
    targets: list[dict],
) -> dict[str, tuple[float, int, int]]:
    """
    For each target in `targets`, return (max_Z, peak_r, peak_c) inside its
    circular match radius intersected with `swath_mask`. Fails fast if all-NaN.
    """
    H, W = z_map.shape
    out: dict[str, tuple[float, int, int]] = {}
    for rec in targets:
        oid = rec["id"]
        hr, hc = rec["h5_rc"]
        mrad = int(rec["match_radius_px"])
        r0, r1 = max(0, hr - mrad), min(H, hr + mrad + 1)
        c0, c1 = max(0, hc - mrad), min(W, hc + mrad + 1)
        yy, xx = np.ogrid[r0 - hr : r1 - hr, c0 - hc : c1 - hc]
        circ = (yy * yy + xx * xx) <= (mrad * mrad)
        patch = z_map[r0:r1, c0:c1]
        ok = circ & swath_mask[r0:r1, c0:c1] & np.isfinite(patch)
        if not np.any(ok):
            raise RuntimeError(f"Target '{oid}' at ({hr},{hc}) has zero finite pixels inside match radius {mrad} px.")
        masked = np.where(ok, patch, -np.inf)
        flat_i = int(np.argmax(masked))
        dr, dc = divmod(flat_i, patch.shape[1])
        out[oid] = (float(masked[dr, dc]), r0 + dr, c0 + dc)
    return out


def compute_exact_pauc(target_pfas: np.ndarray, alpha: float) -> float:
    """
    Exact step-function normalized partial ROC-AUC over P_FA in [0, alpha]:
        pAUC(alpha) = (1 / alpha) * integral_0^alpha P_D(p) dp
    Since each target i turns on at p_i = target_pfas[i] and stays 1 for p >= p_i,
    its exact contribution to the integral over [0, alpha] is max(0, alpha - p_i) / N!
    """
    p = np.asarray(target_pfas, dtype=np.float64)
    if p.size == 0 or alpha <= 0.0:
        return float("nan")
    contrib = np.maximum(0.0, alpha - p)
    return float(np.mean(contrib) / alpha)


def compute_roc_curve_and_paucs(
    h0_sorted: np.ndarray,
    cohort_peaks: list[float],
    pfa_grid: np.ndarray,
) -> dict:
    """
    Compute exact P_D(pfa) on `pfa_grid` plus exact normalized pAUC at 0.1%, 1.0%, 5.0%.
    """
    n_h0 = h0_sorted.size
    peaks = np.asarray(cohort_peaks, dtype=np.float64)
    # Exact pixel-exceedance rate of each target peak inside H0
    idx_hi = np.searchsorted(h0_sorted, peaks, side="right")
    tgt_pfas = (n_h0 - idx_hi).astype(np.float64) / float(n_h0)

    # P_D at each grid P_FA = fraction of targets with tgt_pfa <= pfa
    pd_grid = np.mean(tgt_pfas[:, None] <= pfa_grid[None, :], axis=0)
    return {
        "pfa_grid": pfa_grid,
        "pd_grid": pd_grid,
        "tgt_pfas": tgt_pfas,
        "pauc_0p1": compute_exact_pauc(tgt_pfas, 0.001),
        "pauc_1p0": compute_exact_pauc(tgt_pfas, 0.01),
        "pauc_5p0": compute_exact_pauc(tgt_pfas, 0.05),
    }


# =============================================================================
# PART 1B: CLUSTER-LEVEL FROC (8-CONNECTED + 15 PX GREEDY NMS + VEG-GLINT TAG)
# =============================================================================
def extract_unknown_clusters_at_threshold(
    z_map: np.ndarray,
    h0_mask: np.ndarray,
    sat_bool: np.ndarray,
    ndvi: np.ndarray,
    tau: float,
    min_area: int,
    nms_radius: float = NMS_RADIUS_PX,
) -> list[dict]:
    """
    Extract unknown candidate clusters above `tau` strictly inside `h0_mask`:
      1. 8-connected components with area >= min_area.
      2. Peak (r, c) and peak Z per component (fast vectorized NumPy grouping).
      3. Greedy NMS within `nms_radius` px (merges nearby fragmented peaks into the
         highest-scoring cluster so one target PSF is never double-counted).
      4. Tag Veg_Glint = True iff peak 3x3 core has any sat_bool AND median NDVI > 0.55.
    Returns list of cluster dicts sorted descending by peak Z.
    """
    H, W = z_map.shape
    exc = h0_mask & np.isfinite(z_map) & (z_map >= tau)
    if not np.any(exc):
        return []

    lbl, n_cc = ndimage.label(exc, structure=np.ones((3, 3), dtype=int))
    if n_cc == 0:
        return []

    rr, cc = np.nonzero(exc)
    labs = lbl[rr, cc]
    areas = np.bincount(labs, minlength=n_cc + 1)
    keep_lab = areas >= min_area
    keep_lab[0] = False
    if not np.any(keep_lab):
        return []

    # Filter pixels belonging to components with area >= min_area
    px_ok = keep_lab[labs]
    rr_k = rr[px_ok]
    cc_k = cc[px_ok]
    labs_k = labs[px_ok]
    vals_k = z_map[rr_k, cc_k]

    # Sort by (label, -value) so the first occurrence of each label is its exact peak pixel!
    order = np.lexsort((-vals_k, labs_k))
    labs_s = labs_k[order]
    first_idx = np.empty(labs_s.size, dtype=bool)
    first_idx[0] = True
    first_idx[1:] = labs_s[1:] != labs_s[:-1]
    pk_pos = order[first_idx]

    pk_labs = labs_k[pk_pos]
    pk_r = rr_k[pk_pos]
    pk_c = cc_k[pk_pos]
    pk_z = vals_k[pk_pos]
    pk_area = areas[pk_labs]

    # Sort components descending by peak Z for greedy NMS
    z_ord = np.argsort(-pk_z)
    nms_r2 = nms_radius * nms_radius

    acc_r: list[int] = []
    acc_c: list[int] = []
    acc_z: list[float] = []
    acc_area: list[int] = []

    for idx in z_ord:
        ri = int(pk_r[idx])
        ci = int(pk_c[idx])
        zi = float(pk_z[idx])
        ai = int(pk_area[idx])
        merged = False
        for j in range(len(acc_r)):
            dr = ri - acc_r[j]
            dc = ci - acc_c[j]
            if dr * dr + dc * dc <= nms_r2:
                acc_area[j] += ai
                merged = True
                break
        if not merged:
            acc_r.append(ri)
            acc_c.append(ci)
            acc_z.append(zi)
            acc_area.append(ai)

    # Tag vegetation glint on 3x3 peak core (NEVER suppresses non-glint or low-NDVI saturated objects)
    clusters: list[dict] = []
    for ri, ci, zi, ai in zip(acc_r, acc_c, acc_z, acc_area):
        r0, r1 = max(0, ri - 1), min(H, ri + 2)
        c0, c1 = max(0, ci - 1), min(W, ci + 2)
        any_sat = bool(np.any(sat_bool[r0:r1, c0:c1]))
        ndvi_patch = ndvi[r0:r1, c0:c1]
        med_ndvi = float(np.nanmedian(ndvi_patch)) if np.any(np.isfinite(ndvi_patch)) else float("nan")
        veg_glint = bool(any_sat and np.isfinite(med_ndvi) and (med_ndvi > VEG_GLINT_NDVI_THRESH))
        clusters.append({
            "h5_r": ri,
            "h5_c": ci,
            "user_x": ri,
            "user_y": (W - 1) - ci,
            "z_pk": zi,
            "area_px": ai,
            "any_sat": any_sat,
            "ndvi_3x3": med_ndvi,
            "veg_glint": veg_glint,
        })
    return clusters


def compute_froc_sweep(
    z_map: np.ndarray,
    h0_sorted: np.ndarray,
    h0_mask: np.ndarray,
    sat_bool: np.ndarray,
    ndvi: np.ndarray,
    peaks_n15: np.ndarray,
    peaks_n19: np.ndarray,
    min_area: int,
    pfa_sweep: np.ndarray,
) -> dict:
    """Run 30-threshold cluster-level FROC sweep tracking All and Non-Veg-Glint unknown clusters."""
    n_h0 = h0_sorted.size
    n_all = np.zeros(pfa_sweep.size, dtype=np.int64)
    n_ng = np.zeros(pfa_sweep.size, dtype=np.int64)
    pd15 = np.zeros(pfa_sweep.size, dtype=np.float64)
    pd19 = np.zeros(pfa_sweep.size, dtype=np.float64)
    taus = np.zeros(pfa_sweep.size, dtype=np.float64)

    for i, p in enumerate(pfa_sweep):
        q_idx = min(n_h0 - 1, max(0, int(round((1.0 - float(p)) * (n_h0 - 1)))))
        tau = float(h0_sorted[q_idx])
        taus[i] = tau
        pd15[i] = float(np.mean(peaks_n15 >= tau))
        pd19[i] = float(np.mean(peaks_n19 >= tau))
        cands = extract_unknown_clusters_at_threshold(
            z_map, h0_mask, sat_bool, ndvi, tau, min_area=min_area, nms_radius=NMS_RADIUS_PX
        )
        n_all[i] = len(cands)
        n_ng[i] = sum(1 for c in cands if not c["veg_glint"])

    return {
        "pfa_sweep": pfa_sweep,
        "taus": taus,
        "n_all": n_all,
        "n_nonglint": n_ng,
        "pd15": pd15,
        "pd19": pd19,
    }


# =============================================================================
# PART 2: OPERATING TIERS, SPECTRAL CHARACTERIZATION & CSV EXPORT
# =============================================================================
def compute_tier_thresholds(
    conf_peaks_dict: dict[str, tuple[float, int, int]],
    z_map: np.ndarray,
    h0_sorted: np.ndarray,
    h0_mask: np.ndarray,
    sat_bool: np.ndarray,
    ndvi: np.ndarray,
    unconf_peaks_dict: dict[str, tuple[float, int, int]],
    min_area: int,
) -> list[dict]:
    """
    Compute exact 3 operational threshold tiers based on Confirmed N = 15 target recall:
      - Tier 1 (High-Confidence) : 13 / 15 confirmed (86.7%)
      - Tier 2 (Balanced)        : 14 / 15 confirmed (93.3%)
      - Tier 3 (Full-Recall)     : 15 / 15 confirmed (100.0%)
    """
    ranked_conf = sorted(conf_peaks_dict.items(), key=lambda kv: kv[1][0], reverse=True)
    n_h0 = h0_sorted.size
    tiers_spec = [
        ("Tier 1 (High-Conf)", 13),
        ("Tier 2 (Balanced)", 14),
        ("Tier 3 (Full-Recall)", 15),
    ]
    out: list[dict] = []
    for tname, k_req in tiers_spec:
        tau = float(ranked_conf[k_req - 1][1][0]) - 1e-5
        det_conf = [oid for oid, (zv, _, _) in ranked_conf if zv >= tau]
        miss_conf = [oid for oid, (zv, _, _) in ranked_conf if zv < tau]
        det_unconf = [oid for oid, (zv, _, _) in unconf_peaks_dict.items() if zv >= tau]
        idx_hi = int(np.searchsorted(h0_sorted, tau, side="right"))
        pfa_up = float(n_h0 - idx_hi) / float(n_h0)
        cands = extract_unknown_clusters_at_threshold(
            z_map, h0_mask, sat_bool, ndvi, tau, min_area=min_area, nms_radius=NMS_RADIUS_PX
        )
        n_ng = sum(1 for c in cands if not c["veg_glint"])
        n_vg = len(cands) - n_ng
        out.append({
            "tier_name": tname,
            "tier_num": int(tname.split()[1]),
            "k_req": k_req,
            "tau": tau,
            "pfa_upper": pfa_up,
            "n_conf_det": len(det_conf),
            "miss_conf": miss_conf,
            "det_unconf": det_unconf,
            "n_unk_all": len(cands),
            "n_unk_nonglint": n_ng,
            "n_unk_glint": n_vg,
            "clusters": cands,
        })
    return out


def classify_zone(h5_r: int) -> str:
    if h5_r < DIRT_R_NORTH:
        return "North_Brush"
    if h5_r <= DIRT_R_SOUTH:
        return "Central_Dirt"
    return "South_Brush"


def sample_raw_core_metrics(
    h5_raw_path: Path,
    meta: dict,
    coords_rc: list[tuple[int, int]],
) -> list[dict]:
    """
    Read tiny 3x3 slabs from raw HySpex HDF5 (read-only) for each (r, c) coordinate
    to compute exact unscaled Vis_Refl (450-700 nm), SWIR_Refl (1500-2400 nm),
    Max_Refl (across 416 retained bands), and NDVI without loading the full cube.
    """
    wl = meta["wl_kept"]
    keep_band = meta["keep_band"]
    vis_m = (wl >= 450.0) & (wl <= 700.0)
    swir_m = (wl >= 1500.0) & (wl <= 2400.0)
    b_red = int(np.argmin(np.abs(wl - 660.0)))
    b_nir = int(np.argmin(np.abs(wl - 800.0)))
    full_h, full_w = int(meta["full_h"]), int(meta["full_w"])
    fill_val = float(meta["fillvalue"])

    # Group nearby coordinates into row-contiguous blocks (gap <= 32 rows) so gzipped HDF5
    # chunks are decompressed once per block instead of once per 3x3 slab.
    n_pts = len(coords_rc)
    results: list[dict | None] = [None] * n_pts
    if n_pts == 0:
        return []

    indexed = sorted(enumerate(coords_rc), key=lambda item: (item[1][0], item[1][1]))
    blocks: list[list[tuple[int, int, int]]] = []
    cur_blk: list[tuple[int, int, int]] = []
    blk_end_r = -1
    for orig_i, (hr, hc) in indexed:
        if not cur_blk or (hr <= blk_end_r + 32 and (hr - cur_blk[0][1]) <= 128):
            cur_blk.append((orig_i, hr, hc))
            blk_end_r = max(blk_end_r, hr)
        else:
            blocks.append(cur_blk)
            cur_blk = [(orig_i, hr, hc)]
            blk_end_r = hr
    if cur_blk:
        blocks.append(cur_blk)

    with h5py.File(h5_raw_path, "r") as hf:
        ds = hf["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        if ds.ndim != 4:
            raise ValueError(f"Expected 4D [T,B,H,W] reflectance cube, got {ds.shape}")
        for blk in blocks:
            br0 = max(0, min(b[1] for b in blk) - 1)
            br1 = min(full_h, max(b[1] for b in blk) + 2)
            bc0 = max(0, min(b[2] for b in blk) - 1)
            bc1 = min(full_w, max(b[2] for b in blk) + 2)
            blk_slab = np.asarray(ds[0, :, br0:br1, bc0:bc1], dtype=np.float32)[keep_band]
            for orig_i, hr, hc in blk:
                r0, r1 = max(0, hr - 1) - br0, min(full_h, hr + 2) - br0
                c0, c1 = max(0, hc - 1) - bc0, min(full_w, hc + 2) - bc0
                slab = blk_slab[:, r0:r1, c0:c1]
                valid = np.all(np.isfinite(slab) & (slab != fill_val) & (slab >= 0.0), axis=0)
                if not np.any(valid):
                    results[orig_i] = {
                        "vis_refl": float("nan"),
                        "swir_refl": float("nan"),
                        "max_refl": float("nan"),
                        "ndvi": float("nan"),
                        "core_spec": np.full(wl.size, np.nan, dtype=np.float32),
                    }
                    continue
                pix = slab[:, valid]
                core_mean = pix.mean(axis=1)
                vis_r = float(np.mean(core_mean[vis_m]))
                swir_r = float(np.mean(core_mean[swir_m]))
                max_r = float(np.max(pix))
                red_v = float(core_mean[b_red])
                nir_v = float(core_mean[b_nir])
                ndvi_v = (nir_v - red_v) / (nir_v + red_v + 1e-8)
                results[orig_i] = {
                    "vis_refl": vis_r,
                    "swir_refl": swir_r,
                    "max_refl": max_r,
                    "ndvi": ndvi_v,
                    "core_spec": core_mean.astype(np.float32),
                }
    return [r for r in results if r is not None]


def extract_local_4bar_endmembers_cpu(
    h5_raw_path: Path,
    meta: dict,
    hr: int,
    hc: int,
    w_in: int = W_IN_NEW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract exact 3x3 core spectrum and local W_in=13 full 4-bar (n_bar=23, |Omega|=92)
    Max-D endmembers E_bg (5 x 416, unscaled reflectance) plus annulus min/max envelope
    for a single candidate (hr, hc) using a tiny 35x35 HDF5 slab read.
    """
    full_h, full_w = int(meta["full_h"]), int(meta["full_w"])
    half_slab = 18
    r0, r1 = max(0, hr - half_slab), min(full_h, hr + half_slab + 1)
    c0, c1 = max(0, hc - half_slab), min(full_w, hc + half_slab + 1)
    cube_s, v_px, _ = load_rows_scaled(h5_raw_path, r0, r1, c0, c1, meta)
    scale_back = math.sqrt(float(meta["n_bands"]))
    cube_u = cube_s * np.float32(scale_back)  # unscaled reflectance (416, h, w)

    lr, lc = hr - r0, hc - c0
    # 3x3 core mean spectrum
    cr0, cr1 = max(0, lr - 1), min(cube_u.shape[1], lr + 2)
    cc0, cc1 = max(0, lc - 1), min(cube_u.shape[2], lc + 2)
    vc = v_px[cr0:cr1, cc0:cc1]
    core_spec = cube_u[:, cr0:cr1, cc0:cc1][:, vc].mean(axis=1)

    # Full 4-bar stencil (W_in = 13, n_bar = 23 -> 92 pixels)
    L_bar = w_in + 10
    dr, dc = build_4bar_stencil(w_in, L_bar, bar_thickness=1)
    rr = lr + dr
    cc = lc + dc
    inb = (rr >= 0) & (rr < cube_u.shape[1]) & (cc >= 0) & (cc < cube_u.shape[2])
    rr, cc = rr[inb], cc[inb]
    ok = v_px[rr, cc]
    X = cube_u[:, rr[ok], cc[ok]].astype(np.float64)  # (B, M)
    if X.shape[1] < N_STAR:
        raise RuntimeError(f"Too few valid 4-bar pixels ({X.shape[1]}) at ({hr}, {hc}) for endmember plot.")

    # Exact localized Max-D endmembers matching Vol_5^{3EM} (origin = min norm, EM2 = max norm, EM3..5 = max orth proj)
    mag_sq = np.sum(X * X, axis=0)
    idx_min = int(np.argmin(mag_sq))
    idx_max = int(np.argmax(mag_sq))
    chosen = [idx_min, idx_max]

    R_loc = X - X[:, [idx_min]]
    res_sq = np.sum(R_loc * R_loc, axis=0)
    res_sq[idx_min] = -np.inf
    res_sq[idx_max] = -np.inf

    U = np.zeros((X.shape[0], N_STAR - 1), dtype=np.float64)
    v1 = R_loc[:, idx_max]
    n1 = float(np.linalg.norm(v1))
    if n1 > 1e-12:
        U[:, 0] = v1 / n1
        proj = U[:, 0] @ R_loc
        res_sq -= proj * proj

    for k in range(1, N_STAR - 1):
        j_new = int(np.argmax(res_sq))
        chosen.append(j_new)
        res_sq[j_new] = -np.inf
        v_new = R_loc[:, j_new].copy()
        for pk in range(k):
            v_new -= float(U[:, pk] @ R_loc[:, j_new]) * U[:, pk]
        nj = float(np.linalg.norm(v_new))
        if nj > 1e-12:
            U[:, k] = v_new / nj
            proj = U[:, k] @ R_loc
            res_sq -= proj * proj

    e_bg = X[:, chosen].T.astype(np.float32)  # (5, 416)
    env_lo = np.percentile(X, 5.0, axis=1).astype(np.float32)
    env_hi = np.percentile(X, 95.0, axis=1).astype(np.float32)
    return core_spec.astype(np.float32), e_bg, env_lo, env_hi


# =============================================================================
# PART 3: FOUR 300 DPI TEST-LEAD FIGURES
# =============================================================================
def plot_figB1_roc_and_froc(
    roc_results: dict[str, dict[str, dict]],
    froc_results: dict[str, dict],
    det_order: list[str],
    primary_det: str,
    primary_tiers: list[dict],
    out_path: Path,
) -> None:
    """Fig B1: 2x3 Object-Level ROC (top) & Cluster-Level FROC (bottom)."""
    styles = {
        "W13_full_Raw": ("#1B9E77", "-", 1.9),
        "W13_full_GausS1": ("#0072B2", "-", 2.4),
        "W13_full_GausS2": ("#56B4E9", "--", 1.8),
        "W13_full_GausS3": ("#7570B3", ":", 1.8),
        "W17_full_GausS2": ("#D95F02", "-.", 1.8),
        "LRX_std": ("#E31A1C", "-", 2.1),
        "PCA_res_std": ("#2D3748", "-", 1.8),
        "R_LRX_lit": ("#FB9A99", "--", 1.4),
        "PCA_res_lit": ("#999999", ":", 1.3),
    }

    fig, axes = plt.subplots(2, 3, figsize=(19.2, 11.2), constrained_layout=True)

    # Top row: Object-Level ROC curves
    cohort_panels = [
        ("N9_Primary", "(a) Primary Dirt 9-Grid (N = 9)"),
        ("N15_Confirmed", "(b) All Confirmed Targets (N = 15)"),
        ("N19_All_Identified", "(c) Confirmed + Unconfirmed (N = 19)"),
    ]
    for ci, (ckey, title) in enumerate(cohort_panels):
        ax = axes[0, ci]
        for dn in det_order:
            r = roc_results[dn][ckey]
            clr, ls, lw = styles[dn]
            if dn == primary_det:
                lw = max(lw, 2.6)
            lbl = f"{dn} (pAUC1%={r['pauc_1p0']:.3f})"
            ax.step(r["pfa_grid"], r["pd_grid"], where="post", color=clr, ls=ls, lw=lw, label=lbl)
        ax.set_xscale("log")
        ax.set_xlim(1e-5, 1e-1)
        ax.set_ylim(-0.02, 1.04)
        ax.grid(True, which="both", alpha=0.25)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Pixel $P_{FA,\\mathrm{upper}}$ (Upper Bound: FA + Unknown Brush Targets)", fontsize=8.8)
        if ci == 0:
            ax.set_ylabel("Object Detection Probability $P_D$", fontsize=9.5)
        ax.legend(fontsize=7.3, loc="lower right", framealpha=0.9)

    # Bottom row: Cluster-Level FROC curves
    froc_panels = [
        ("n_all", "pd15", "(d) FROC Confirmed N=15 (All Unknown Clusters)"),
        ("n_nonglint", "pd15", "(e) FROC Confirmed N=15 (Non-Veg-Glint Clusters)"),
        ("n_nonglint", "pd19", "(f) FROC All Identified N=19 (Non-Veg-Glint Clusters)"),
    ]
    for ci, (xkey, ykey, title) in enumerate(froc_panels):
        ax = axes[1, ci]
        for dn in det_order:
            fr = froc_results[dn]
            clr, ls, lw = styles[dn]
            if dn == primary_det:
                lw = max(lw, 2.6)
            # Shift 0 clusters to 0.5 for clean log-x display while annotating x=0.5 as '0'
            xv = np.maximum(fr[xkey].astype(np.float64), 0.5)
            ax.plot(xv, fr[ykey], color=clr, ls=ls, lw=lw, marker="o", ms=3.0, label=dn)

        # Mark Tiers 1, 2, 3 on primary Full-Annulus B1 curve
        tier_mk = [("^", "#FFD600", "T1"), ("*", "#00E676", "T2"), ("s", "#FF1744", "T3")]
        for tr, (mk, mc, tshort) in zip(primary_tiers, tier_mk):
            tx = max(float(tr["n_unk_all"] if xkey == "n_all" else tr["n_unk_nonglint"]), 0.5)
            ty = float(tr["n_conf_det"]) / 15.0 if ykey == "pd15" else float(tr["n_conf_det"] + len(tr["det_unconf"])) / 19.0
            ax.scatter([tx], [ty], s=110 if mk == "*" else 70, marker=mk, facecolor=mc, edgecolor="black", lw=1.0, zorder=10)
            ax.annotate(
                f"{tshort} ({int(round(tx)) if tx >= 1 else 0})",
                (tx, ty), xytext=(6, -10 if tshort != "T3" else -12),
                textcoords="offset points", fontsize=7.6, fontweight="bold",
                bbox=dict(facecolor="white", alpha=0.82, edgecolor="0.4", pad=1.2),
            )

        ax.set_xscale("log")
        xmax_panel = max(
            1500.0,
            max(float(np.max(froc_results[dn][xkey])) for dn in det_order) * 1.35,
            max(float(tr["n_unk_all"] if xkey == "n_all" else tr["n_unk_nonglint"]) for tr in primary_tiers) * 1.35,
        )
        ax.set_xlim(0.45, xmax_panel)
        ax.set_ylim(-0.02, 1.04)
        xticks = [v for v in (0.5, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000) if v <= xmax_panel]
        ax.set_xticks(xticks)
        ax.set_xticklabels(["0" if v == 0.5 else str(int(v)) for v in xticks])
        ax.grid(True, which="both", alpha=0.25)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Unknown Candidate Clusters Across Full 77.1 m Strip (15 px NMS)", fontsize=8.8)
        if ci == 0:
            ax.set_ylabel("Object Detection Probability $P_D$", fontsize=9.5)
        if ci == 2:
            ax.legend(fontsize=7.6, loc="lower right", framealpha=0.9)

    fig.suptitle(
        f"Subtask B: Full-Strip Object-Level ROC & Cluster-Level FROC (Full-Annulus B1-Direct vs. R-LRX / PCA | Primary = {primary_det})",
        fontsize=12.5, fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_figB2_test_lead_map(
    rgb_full: np.ndarray,
    registry: dict[str, dict],
    tier2_info: dict,
    tier1_tau: float,
    unknown_rows_t2: list[dict],
    primary_det: str,
    out_path: Path,
) -> None:
    """
    Fig B2: Full 77.1 m panoramic RGB flight strip (2 stacked 38.5 m horizontal rows,
    rotated to User (x = along-track, y = cross-track) orientation) showing Tier 2
    detections, calibration panel exclusions, and numbered unknown non-glint candidates.
    """
    H, W, _ = rgb_full.shape
    # Rotate (H, W, 3) -> User display orientation: x = row [0..H-1], y = (W-1-col) [0..W-1]
    # So display array has shape (W, H, 3) with display_row = W - 1 - col = user_y, display_col = row = user_x!
    rgb_rot = np.transpose(rgb_full[:, ::-1, :], (1, 0, 2))  # (665, 7706, 3)

    split_x = H // 2  # 3853 px = 38.53 m
    segments = [
        (0, split_x, f"North Half: Along-Track x = 0.00 – {split_x / 100.0:.2f} m (North Brush + Central Dirt + South Edge)"),
        (split_x, H, f"South Half: Along-Track x = {split_x / 100.0:.2f} – {H / 100.0:.2f} m (South Brush + Confirmed Cylinder BC1)"),
    ]

    miss_set = set(tier2_info["miss_conf"])
    det_unconf_set = set(tier2_info["det_unconf"])

    fig, axes = plt.subplots(2, 1, figsize=(22.0, 9.6), constrained_layout=True)

    for si, (x0, x1, title) in enumerate(segments):
        ax = axes[si]
        ax.imshow(rgb_rot[:, x0:x1, :], extent=[x0 / 100.0, x1 / 100.0, W / 100.0, 0.0], aspect="auto")
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left")
        ax.set_xlabel("Along-Track User x (m)", fontsize=9.2)
        ax.set_ylabel("Cross-Track User y (m)", fontsize=9.2)
        ax.tick_params(labelsize=8.2)

        # Calibration panel exclusion boxes (P1, P2, P3)
        cal_boxes_user = []
        for pid in ("P1_20pct", "P2_80pct"):
            ux, uy = registry[pid]["user_xy"]
            cal_boxes_user.append((ux - P12_EXCL_HALF_PX, ux + P12_EXCL_HALF_PX, uy - P12_EXCL_HALF_PX, uy + P12_EXCL_HALF_PX, pid))
        p3_r0, p3_r1, p3_c0, p3_c1 = P3_H5_BOX
        cal_boxes_user.append((p3_r0, p3_r1, (W - 1) - p3_c1, (W - 1) - p3_c0, "P3_panel"))
        for bx0, bx1, by0, by1, plbl in cal_boxes_user:
            if bx1 >= x0 and bx0 <= x1:
                rect = Rectangle(
                    (bx0 / 100.0, by0 / 100.0), (bx1 - bx0) / 100.0, (by1 - by0) / 100.0,
                    facecolor="gray", alpha=0.28, edgecolor="#E0E0E0", hatch="///", lw=1.1,
                )
                ax.add_patch(rect)
                ax.text(
                    (bx0 + bx1) / 200.0, max(0.25, by0 / 100.0 - 0.12), plbl,
                    color="white", fontsize=7.2, fontweight="bold", ha="center",
                    bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=0.8),
                )

        # Confirmed & Unconfirmed known objects
        for oid, rec in registry.items():
            grp = rec["group"]
            if grp == "cal_panel":
                continue
            ux, uy = rec["user_xy"]
            if not (x0 <= ux < x1):
                continue
            xm, ym = ux / 100.0, uy / 100.0
            if grp in ("primary_dirt", "larger_dirt", "confirmed_brush"):
                if oid in miss_set:
                    ax.scatter([xm], [ym], s=95, marker="x", color="#FF1744", lw=2.3, zorder=9)
                    lbl_clr = "#FF5252"
                else:
                    ax.scatter([xm], [ym], s=78, marker="s", facecolor="none", edgecolor="#00E676", lw=1.9, zorder=8)
                    lbl_clr = "#00E676"
            else:
                mk_edge = "#00E5FF" if oid in det_unconf_set else "#B388FF"
                ax.scatter([xm], [ym], s=75, marker="D", facecolor="none", edgecolor=mk_edge, lw=1.8, zorder=8)
                lbl_clr = mk_edge
            ax.text(
                xm + 0.18, ym - 0.16, oid, color=lbl_clr, fontsize=7.0, fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=0.7), zorder=10,
            )

        # Unknown non-glint Tier 2 candidates
        seg_unk = [u for u in unknown_rows_t2 if (not u["Veg_Glint"]) and (x0 <= u["User_x"] < x1)]
        for u_i, u in enumerate(seg_unk):
            xm, ym = u["User_x"] / 100.0, u["User_y"] / 100.0
            is_t1 = u["Z_B1_primary"] >= tier1_tau
            ax.scatter(
                [xm], [ym], s=85 if is_t1 else 62, marker="o",
                facecolor="none", edgecolor="#FFD600", lw=2.1 if is_t1 else 1.5, zorder=9,
            )
            if u["Consensus_B1_RX"]:
                ax.scatter([xm], [ym], s=145, marker="o", facecolor="none", edgecolor="#FFD600", lw=1.1, zorder=8)
            if u["In_Shadow"]:
                ax.scatter([xm], [ym], s=185, marker="o", facecolor="none", edgecolor="#00E5FF", ls="--", lw=1.1, zorder=8)
            # Label top 35 non-glint unknown candidates clearly without cluttering the strip
            uid_num = int(u["ID"][1:])
            if uid_num <= 35:
                y_off = 0.28 if (u_i % 2 == 0) else -0.32
                ax.text(
                    xm + 0.14, np.clip(ym + y_off, 0.25, W / 100.0 - 0.25), u["ID"],
                    color="#FFD600", fontsize=6.9, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.70, edgecolor="none", pad=0.6), zorder=11,
                )

    # Legend proxy artists on top panel
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="none", markeredgecolor="#00E676", ms=8, lw=0, mew=2, label="Confirmed Detected"),
        Line2D([0], [0], marker="x", color="w", markeredgecolor="#FF1744", ms=8, lw=0, mew=2.2, label="Confirmed Missed"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="none", markeredgecolor="#00E5FF", ms=7, lw=0, mew=1.8, label="Unconfirmed (BU1–BU4)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#FFD600", ms=8, lw=0, mew=1.9, label="Unknown Non-Glint (Tier 2; double-ring=B1+RX)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#00E5FF", ms=9, lw=0, mew=1.3, label="Dashed Cyan Ring = In-Shadow (Vis < 0.08)"),
    ]
    axes[0].legend(handles=handles, loc="upper right", fontsize=8.0, ncol=3, framealpha=0.88)

    fig.suptitle(
        f"Test-Lead Detection Map (Full 77.1 m Strip) — {primary_det} at Tier 2 Balanced Threshold "
        f"(Z >= {tier2_info['tau']:.2f} | Confirmed {tier2_info['n_conf_det']}/15 | Non-Glint Unknown = {tier2_info['n_unk_nonglint']})",
        fontsize=12.4, fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_figB3_unknown_contact_sheet(
    rgb_full: np.ndarray,
    z_primary: np.ndarray,
    unknown_nonglint_ranked: list[dict],
    primary_det: str,
    out_path: Path,
) -> None:
    """Fig B3: 4 x 6 visual review contact sheet of top 24 non-glint unknown candidates (U1..U24)."""
    H, W, _ = rgb_full.shape
    top24 = unknown_nonglint_ranked[:24]
    hw = 40  # 81 x 81 px = 80 x 80 cm

    fig, axes = plt.subplots(4, 6, figsize=(20.0, 14.0), constrained_layout=True)
    for idx in range(24):
        ax = axes[idx // 6, idx % 6]
        if idx >= len(top24):
            ax.axis("off")
            continue
        u = top24[idx]
        hr, hc = int(u["H5_r"]), int(u["H5_c"])
        y0, y1 = max(0, hr - hw), min(H, hr + hw + 1)
        x0, x1 = max(0, hc - hw), min(W, hc + hw + 1)

        patch_rgb = rgb_full[y0:y1, x0:x1]
        patch_z = z_primary[y0:y1, x0:x1]
        ax.imshow(patch_rgb, extent=[x0 - hc, x1 - hc, y1 - hr, y0 - hr])

        # Overlay B1-Direct 50%-peak contour
        pk_local = float(np.nanmax(patch_z)) if np.any(np.isfinite(patch_z)) else float("nan")
        if np.isfinite(pk_local) and pk_local > 0.5:
            xs = np.arange(x0 - hc, x1 - hc)
            ys = np.arange(y0 - hr, y1 - hr)
            ax.contour(xs, ys, np.nan_to_num(patch_z, nan=-999.0), levels=[0.5 * pk_local], colors=["#FFD600"], linewidths=1.3)

        ax.axhline(0, color="#00E5FF", lw=0.7, ls=":")
        ax.axvline(0, color="#00E5FF", lw=0.7, ls=":")

        flags = []
        if u["Consensus_B1_RX"]:
            flags.append("B1+RX")
        if u["In_Shadow"]:
            flags.append("SHAD")
        flag_str = "|".join(flags) if flags else "B1-only"
        z_short = u["Zone"].replace("North_Brush", "N-Br").replace("South_Brush", "S-Br").replace("Central_Dirt", "Dirt")
        ax.set_title(
            f"{u['ID']} (T{u['Tier']}) u({u['User_x']},{u['User_y']}) {z_short}\n"
            f"Z_B1={u['Z_B1_primary']:.2f} | Z_RX={u['Z_RX']:.1f} | {flag_str}",
            fontsize=7.7, fontweight="bold", pad=2.5,
        )
        ax.set_xlim(-hw, hw)
        ax.set_ylim(hw, -hw)
        ax.set_xticks([-30, 0, 30])
        ax.set_yticks([-30, 0, 30])
        ax.tick_params(labelsize=6.6)

    fig.suptitle(
        f"Test-Lead Visual Review Contact Sheet: Top 24 Non-Glint Unknown Candidates (80×80 cm RGB + {primary_det} 50%-Peak Contour)",
        fontsize=12.6, fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_figB4_top_unknown_spectra(
    h5_raw_path: Path,
    meta: dict,
    rgb_full: np.ndarray,
    unknown_nonglint_ranked: list[dict],
    out_path: Path,
) -> None:
    """
    Fig B4: 2 x 4 VNIR+SWIR reflectance spectra (3x3 core vs. local W_in=13 4-bar
    Max-D endmembers E_bg) + inset RGB chip for 8 prioritized non-glint brush candidates
    (mixing top overall, top B1-only, and top In-Shadow brush candidates).
    """
    brush_ng = [u for u in unknown_nonglint_ranked if u["Zone"] != "Central_Dirt"]
    selected: list[dict] = []
    seen: set[str] = set()

    def _add_from(pool: list[dict], limit: int) -> None:
        for item in pool:
            if len(selected) >= limit:
                break
            if item["ID"] not in seen:
                selected.append(item)
                seen.add(item["ID"])

    # Prioritize: top 4 overall brush, top 2 B1-only brush, top 2 In-Shadow brush, then fill to 8
    _add_from(brush_ng, 4)
    _add_from([u for u in brush_ng if not u["Consensus_B1_RX"]], 6)
    _add_from([u for u in brush_ng if u["In_Shadow"]], 8)
    _add_from(brush_ng, 8)
    _add_from(unknown_nonglint_ranked, 8)

    wl = meta["wl_kept"]
    H, W, _ = rgb_full.shape

    fig, axes = plt.subplots(2, 4, figsize=(20.5, 10.2), constrained_layout=True)
    for idx in range(8):
        ax = axes[idx // 4, idx % 4]
        if idx >= len(selected):
            ax.axis("off")
            continue
        u = selected[idx]
        hr, hc = int(u["H5_r"]), int(u["H5_c"])
        core_spec, e_bg, env_lo, env_hi = extract_local_4bar_endmembers_cpu(h5_raw_path, meta, hr, hc)

        # Break plot across all excluded atmospheric/splice gaps so lines don't bridge gaps
        gaps = sorted(EXCLUDED_WINDOWS_NM, key=lambda g: g[0])
        segs: list[np.ndarray] = []
        prev_hi = -np.inf
        for lo_w, hi_w in gaps:
            segs.append((wl > prev_hi) & (wl < lo_w))
            prev_hi = hi_w
        segs.append(wl > prev_hi)
        for s_i, sm in enumerate(segs):
            if not np.any(sm):
                continue
            ax.fill_between(
                wl[sm], env_lo[sm], env_hi[sm], color="#B0BEC5", alpha=0.35,
                label="Local 4-bar 5–95%" if s_i == 0 else None,
            )
            for em_i in range(e_bg.shape[0]):
                ax.plot(
                    wl[sm], e_bg[em_i, sm], color="#546E7A", lw=0.85, alpha=0.65,
                    label="Local E_bg (n*=5)" if (s_i == 0 and em_i == 0) else None,
                )
            ax.plot(
                wl[sm], core_spec[sm], color="#D50000", lw=1.9,
                label="Candidate 3×3 core" if s_i == 0 else None,
            )

        for lo_w, hi_w in gaps:
            ax.axvspan(lo_w, hi_w, color="0.90", alpha=0.8, zorder=0)

        tag_bits = []
        if u["Consensus_B1_RX"]:
            tag_bits.append("B1+RX")
        else:
            tag_bits.append("B1-only")
        if u["In_Shadow"]:
            tag_bits.append("Shadow")
        ax.set_title(
            f"{u['ID']} | u({u['User_x']},{u['User_y']}) | {u['Zone'].replace('_Brush',' Br')}\n"
            f"Z_B1={u['Z_B1_primary']:.2f}, Z_RX={u['Z_RX']:.1f} | {' + '.join(tag_bits)}",
            fontsize=8.6, fontweight="bold",
        )
        ax.set_xlim(WL_MIN_NM - 5.0, WL_MAX_NM + 10.0)
        ymax = max(0.35, min(1.08, float(max(np.nanmax(core_spec), np.nanmax(e_bg))) * 1.15))
        ax.set_ylim(0.0, ymax)
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7.5)
        if idx // 4 == 1:
            ax.set_xlabel("Wavelength (nm)", fontsize=8.5)
        if idx % 4 == 0:
            ax.set_ylabel("Surface Reflectance", fontsize=8.5)
        if idx == 0:
            ax.legend(fontsize=7.2, loc="upper left", framealpha=0.88)

        # Inset 60x60 cm RGB chip in upper-right corner
        ax_in = inset_axes(ax, width="30%", height="34%", loc="upper right", borderpad=0.6)
        hw_i = 30
        y0, y1 = max(0, hr - hw_i), min(H, hr + hw_i + 1)
        x0, x1 = max(0, hc - hw_i), min(W, hc + hw_i + 1)
        ax_in.imshow(rgb_full[y0:y1, x0:x1])
        ax_in.axhline(hr - y0, color="#FFD600", lw=0.7, ls=":")
        ax_in.axvline(hc - x0, color="#FFD600", lw=0.7, ls=":")
        ax_in.set_xticks([])
        ax_in.set_yticks([])
        for sp in ax_in.spines.values():
            sp.set_edgecolor("#FFD600")
            sp.set_linewidth(1.1)

    fig.suptitle(
        "Top 8 Non-Glint Unknown Brush Candidates: VNIR+SWIR Core Reflectance vs. Local W_in=13 4-Bar Endmembers (E_bg)",
        fontsize=12.4, fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
def main() -> None:
    t0_all = time.perf_counter()
    OUT_ROC_DIR.mkdir(parents=True, exist_ok=True)

    tee = TeeLogger(OUT_LOG_TXT)
    sys.stdout = tee
    try:
        print("=" * 118)
        print("Subtask B: Full-Strip ROC / Cluster-Level FROC Analysis & Test-Lead Briefing Package (Full-Annulus B1-Direct)")
        print("=" * 118)
        print(f"W13 Companion HDF5 (RO) : {OUT_W13_H5}")
        print(f"Reference HDF5 (RO)     : {EXISTING_FULLSTRIP_H5}")
        print(f"Standard Baselines (RO) : {STANDARD_BASELINES_H5}")
        print(f"Raw HySpex HDF5 (RO)    : {H5_PATH}")
        print(f"Output Directory        : {OUT_ROC_DIR}")

        for req_p in (OUT_W13_H5, EXISTING_FULLSTRIP_H5, STANDARD_BASELINES_H5, H5_PATH):
            if not req_p.exists():
                raise FileNotFoundError(f"Required input file not found: {req_p}")

        # 1. Load precomputed maps & masks strictly read-only (ZERO GPU recompute)
        t_ld = time.perf_counter()
        with h5py.File(OUT_W13_H5, "r") as hf13:
            w13_raw = hf13["maps/B1_w13_fullbar"][:]
            w13_s2 = hf13["maps/B1_w13_fullbar_GaussGM_s2"][:]
            w13_s3 = hf13["maps/B1_w13_fullbar_GaussGM_s3"][:]
            swath_w13 = hf13["masks/swath_eroded_w13"][:] == 1
            swath_w17 = hf13["masks/swath_eroded_w17"][:] == 1

        with h5py.File(EXISTING_FULLSTRIP_H5, "r") as hf_ref:
            w17_raw = hf_ref["maps/B1_direct_fullbar"][:]
            rx_lit = hf_ref["maps/R_LRX_lit"][:]
            pca_lit = hf_ref["maps/PCA_res_lit"][:]
            sat_bool = hf_ref["masks/saturation_mask"][:] == 1
            ndvi = hf_ref["masks/ndvi"][:]
            rgb_full = hf_ref["masks/truecolor_rgb"][:]

        std_bl = load_standard_baselines(STANDARD_BASELINES_H5, include_lw=False)
        lrx_std = std_bl["LRX_std"]
        pca_res_std = std_bl["PCA_res_std"]

        # Compute in-memory GaussGM_s1 (W_in=13) and GaussGM_s2 (W_in=17)
        t_gm = time.perf_counter()
        w13_s1 = apply_geometric_mean_filter(
            w13_raw, "gauss", 1.0, valid_override=swath_w13, min_valid_weight=GM_MIN_VALID_WEIGHT
        )
        w17_s2 = apply_geometric_mean_filter(
            w17_raw, "gauss", 2.0, valid_override=swath_w17, min_valid_weight=GM_MIN_VALID_WEIGHT
        )
        del w17_raw
        print(
            f"Loaded HDF5 layers in {t_gm - t_ld:.2f}s | Computed in-memory W13_GausS1 & W17_GausS2 in "
            f"{time.perf_counter() - t_gm:.2f}s"
        )

        # 2. Build cohorts & H0 masks
        H, W = swath_w13.shape
        if W != FULL_STRIP_WIDTH:
            raise ValueError(f"Expected strip width {FULL_STRIP_WIDTH}, got {W}.")
        registry = build_object_registry(W)
        cohorts, cal_excl, tgt_excl, h0_mask = build_cohorts_and_masks(registry, swath_w13)
        print(
            f"Spatial domain (swath_eroded_w13) : {int(swath_w13.sum()):,} px | "
            f"Cal panel excl (P1+P2+P3): {int(cal_excl.sum()):,} px | "
            f"Target excl (19 objs): {int(tgt_excl.sum()):,} px | "
            f"Clean H0 pixels: {int(h0_mask.sum()):,} px"
        )

        # 3. Standardize all detectors globally using clean non-saturated H0 median & IQR
        det_raw_map: dict[str, tuple[np.ndarray, int]] = {
            "W13_full_Raw": (w13_raw, MIN_AREA_RAW_PX),
            "W13_full_GausS1": (w13_s1, MIN_AREA_GM_PX),
            "W13_full_GausS2": (w13_s2, MIN_AREA_GM_PX),
            "W13_full_GausS3": (w13_s3, MIN_AREA_GM_PX),
            "W17_full_GausS2": (w17_s2, MIN_AREA_GM_PX),
            "LRX_std": (lrx_std, MIN_AREA_RAW_PX),
            "PCA_res_std": (pca_res_std, MIN_AREA_RAW_PX),
            "R_LRX_lit": (rx_lit, MIN_AREA_RAW_PX),
            "PCA_res_lit": (pca_lit, MIN_AREA_RAW_PX),
        }
        det_order = list(det_raw_map.keys())

        z_maps: dict[str, np.ndarray] = {}
        h0_sorted_map: dict[str, np.ndarray] = {}
        target_peaks_all: dict[str, dict[str, tuple[float, int, int]]] = {}

        t_roc0 = time.perf_counter()
        pfa_grid = np.geomspace(1e-5, 1e-1, 400)
        pfa_froc = np.geomspace(FROC_PFA_LO, FROC_PFA_HI, FROC_N_THRESH)

        roc_results: dict[str, dict[str, dict]] = {}
        froc_results: dict[str, dict] = {}

        for dn in det_order:
            arr, min_area = det_raw_map[dn]
            arr64 = arr.astype(np.float64, copy=False)
            fin_h0 = h0_mask & np.isfinite(arr64)
            # Robust global standardization on non-saturated H0 pixels
            bg_ref = arr64[fin_h0 & (~sat_bool)]
            med = float(np.median(bg_ref))
            iqr = max(float(np.percentile(bg_ref, 75.0) - np.percentile(bg_ref, 25.0)), 1e-12)
            z_arr = ((arr64 - med) / iqr).astype(np.float32)
            z_maps[dn] = z_arr

            # Keep ALL valid H0 pixels (including vegetation glint) for honest ROC / FROC exceedance
            h0_s = np.sort(z_arr[fin_h0].astype(np.float64))
            h0_sorted_map[dn] = h0_s

            pk19 = extract_target_peaks(z_arr, swath_w13, cohorts["N19_All_Identified"])
            target_peaks_all[dn] = pk19

            roc_results[dn] = {}
            for ckey, clist in cohorts.items():
                c_pks = [pk19[r["id"]][0] for r in clist]
                roc_results[dn][ckey] = compute_roc_curve_and_paucs(h0_s, c_pks, pfa_grid)

            pks_15 = np.asarray([pk19[r["id"]][0] for r in cohorts["N15_Confirmed"]], dtype=np.float64)
            pks_19 = np.asarray([pk19[r["id"]][0] for r in cohorts["N19_All_Identified"]], dtype=np.float64)
            froc_results[dn] = compute_froc_sweep(
                z_arr, h0_s, h0_mask, sat_bool, ndvi, pks_15, pks_19, min_area=min_area, pfa_sweep=pfa_froc
            )

        print(f"Computed exact ROC + 30-threshold Cluster-Level FROC for {len(det_order)} detectors in {time.perf_counter() - t_roc0:.2f}s")

        # Print Part 1 ROC pAUC Summary Table
        print("\n--- PART 1A: Object-Level Partial ROC-AUC Summary (Normalized to [0, 1]) ---")
        print(
            f"{'Detector':18s} | {'N9 <=0.1%':>9s} {'N9 <=1%':>8s} {'N9 <=5%':>8s} | "
            f"{'N15 <=0.1%':>10s} {'N15 <=1%':>8s} {'N15 <=5%':>8s} | "
            f"{'N19 <=0.1%':>10s} {'N19 <=1%':>8s} {'N19 <=5%':>8s}"
        )
        print("-" * 116)
        for dn in det_order:
            r9 = roc_results[dn]["N9_Primary"]
            r15 = roc_results[dn]["N15_Confirmed"]
            r19 = roc_results[dn]["N19_All_Identified"]
            print(
                f"{dn:18s} | {r9['pauc_0p1']:9.4f} {r9['pauc_1p0']:8.4f} {r9['pauc_5p0']:8.4f} | "
                f"{r15['pauc_0p1']:10.4f} {r15['pauc_1p0']:8.4f} {r15['pauc_5p0']:8.4f} | "
                f"{r19['pauc_0p1']:10.4f} {r19['pauc_1p0']:8.4f} {r19['pauc_5p0']:8.4f}"
            )

        # 4. Evaluate Operating Tiers for candidate primary B1 detectors & R_LRX_lit
        conf_ids = {r["id"] for r in cohorts["N15_Confirmed"]}
        unconf_ids = {r["id"] for r in cohorts["N19_All_Identified"] if r["group"] == "unconfirmed_brush"}
        cand_primary_list = ["W13_full_GausS1", "W13_full_Raw", "W13_full_GausS2"]
        eval_tiers_list = list(dict.fromkeys(cand_primary_list + ([PRIMARY_DETECTOR] if PRIMARY_DETECTOR != "AUTO" else []) + ["LRX_std", "R_LRX_lit"]))

        tiers_by_det: dict[str, list[dict]] = {}
        for dn in eval_tiers_list:
            pk19 = target_peaks_all[dn]
            conf_pk = {k: v for k, v in pk19.items() if k in conf_ids}
            unconf_pk = {k: v for k, v in pk19.items() if k in unconf_ids}
            tiers_by_det[dn] = compute_tier_thresholds(
                conf_pk, z_maps[dn], h0_sorted_map[dn], h0_mask, sat_bool, ndvi,
                unconf_pk, min_area=det_raw_map[dn][1],
            )

        # Select PRIMARY_DETECTOR
        if PRIMARY_DETECTOR == "AUTO":
            print("\n--- PRIMARY FULL-ANNULUS B1 SELECTION RUBRIC (Tier 2 = 14/15 Confirmed Workload & BU1-BU4 Recall) ---")
            print(f"{'Candidate':18s} | {'T2 NonGlint':>11s} | {'T2 AllUnk':>9s} | {'T2 BU/4':>7s} | {'N15 pAUC1%':>10s} | {'N19 pAUC1%':>10s}")
            print("-" * 80)
            scored = []
            for cn in cand_primary_list:
                t2 = tiers_by_det[cn][1]
                n_ng = t2["n_unk_nonglint"]
                n_bu = len(t2["det_unconf"])
                p15 = roc_results[cn]["N15_Confirmed"]["pauc_1p0"]
                p19 = roc_results[cn]["N19_All_Identified"]["pauc_1p0"]
                print(f"{cn:18s} | {n_ng:11d} | {t2['n_unk_all']:9d} | {n_bu:5d}/4 | {p15:10.4f} | {p19:10.4f}")
                scored.append((cn, n_ng, n_bu, p19, p15))
            # Prefer lowest Tier-2 non-glint workload (within 15% tolerance, break ties by higher N19 pAUC1% & BU recall)
            min_ng = min(s[1] for s in scored)
            near_best = [s for s in scored if s[1] <= max(min_ng + 2, int(round(min_ng * 1.15)))]
            near_best.sort(key=lambda s: (s[3], s[2], -s[1]), reverse=True)
            primary_det = near_best[0][0]
            print(f"-> Auto-selected Primary Briefing Detector: {primary_det}")
        else:
            if PRIMARY_DETECTOR not in det_raw_map:
                raise ValueError(f"Invalid PRIMARY_DETECTOR='{PRIMARY_DETECTOR}'")
            primary_det = PRIMARY_DETECTOR
            print(f"\n-> User-selected Primary Briefing Detector: {primary_det}")

        # Print Operating Threshold Comparison Table (Primary B1 vs. LRX_std & R_LRX_lit)
        print(f"\n--- PART 2: Operating Threshold Tiers ({primary_det} vs. LRX_std & R_LRX_lit) ---")
        print(
            f"{'Detector':16s} | {'Tier':20s} | {'Tau Z':>7s} | {'P_FA,up':>9s} | {'Conf':>5s} | "
            f"{'Unconf':>6s} | {'Unk All':>7s} | {'NonGlint':>8s} | {'VegGlint':>8s} | Missed Confirmed"
        )
        print("-" * 124)
        for dn in (primary_det, "LRX_std", "R_LRX_lit"):
            for tr in tiers_by_det[dn]:
                miss_s = ",".join(tr["miss_conf"]) if tr["miss_conf"] else "None"
                print(
                    f"{dn:16s} | {tr['tier_name']:20s} | {tr['tau']:7.2f} | {tr['pfa_upper']:9.5f} | "
                    f"{tr['n_conf_det']:2d}/15 | {len(tr['det_unconf']):4d}/4 | {tr['n_unk_all']:7d} | "
                    f"{tr['n_unk_nonglint']:8d} | {tr['n_unk_glint']:8d} | {miss_s}"
                )

        # 5. Build Test-Lead Candidate Table (all 19 known + all Tier 2 unknown + top 50 Tier 3 unknown)
        p_tiers = tiers_by_det[primary_det]
        rx_tau2 = tiers_by_det["R_LRX_lit"][1]["tau"]
        tau1, tau2, tau3 = p_tiers[0]["tau"], p_tiers[1]["tau"], p_tiers[2]["tau"]

        def _local_max(z_arr: np.ndarray, hr: int, hc: int, hw: int = CONSENSUS_MATCH_HALF_PX) -> float:
            sub = z_arr[max(0, hr - hw) : min(H, hr + hw + 1), max(0, hc - hw) : min(W, hc + hw + 1)]
            return float(np.nanmax(sub)) if np.any(np.isfinite(sub)) else float("nan")

        # Assign exact consistent Tier 1 / Tier 2 / Tier 3 cluster sets matching compute_tier_thresholds:
        #   - Tier 1/2 clusters come directly from p_tiers[1]["clusters"] (tau2, min_area >= 9 -> exact 245 non-glint),
        #     tagged Tier 1 iff within NMS_RADIUS_PX of a p_tiers[0]["clusters"] peak (or z_pk >= tau1), else Tier 2.
        #   - Tier 3 adds up to 50 newly emerging clusters from p_tiers[2]["clusters"] outside NMS_RADIUS_PX of any Tier 1/2 peak.
        t1_clusters = p_tiers[0]["clusters"]
        t2_clusters = p_tiers[1]["clusters"]
        t3_clusters = p_tiers[2]["clusters"]

        t1_rc = np.asarray([(c["h5_r"], c["h5_c"]) for c in t1_clusters], dtype=np.float64)
        t2_rc = np.asarray([(c["h5_r"], c["h5_c"]) for c in t2_clusters], dtype=np.float64)
        nms_r2 = NMS_RADIUS_PX * NMS_RADIUS_PX

        unk_export_cands: list[tuple[str, int, dict]] = []
        u_cnt, vg_cnt = 0, 0
        for cl in t2_clusters:
            if cl["veg_glint"]:
                vg_cnt += 1
                cid = f"VG{vg_cnt}"
            else:
                u_cnt += 1
                cid = f"U{u_cnt}"
            in_t1 = False
            if t1_rc.size > 0 and cl["z_pk"] >= tau1:
                d2 = (t1_rc[:, 0] - cl["h5_r"]) ** 2 + (t1_rc[:, 1] - cl["h5_c"]) ** 2
                in_t1 = bool(np.any(d2 <= nms_r2))
            unk_export_cands.append((cid, 1 if in_t1 else 2, cl))

        # Fail-fast deduplication invariant: exported Tier 1+2 non-glint count must equal Part 2 / figB2 count
        n_exp_t12_ng = sum(1 for _, tn, cl in unk_export_cands if (tn in (1, 2)) and (not cl["veg_glint"]))
        if n_exp_t12_ng != p_tiers[1]["n_unk_nonglint"]:
            raise AssertionError(
                f"Tier 1/2 deduplication mismatch: exported {n_exp_t12_ng} non-glint rows vs "
                f"Part 2 count {p_tiers[1]['n_unk_nonglint']}"
            )

        t3_added = 0
        for cl in t3_clusters:
            if t3_added >= TIER3_TOP_UNKNOWN_EXPORT:
                break
            if t2_rc.size > 0:
                d2 = (t2_rc[:, 0] - cl["h5_r"]) ** 2 + (t2_rc[:, 1] - cl["h5_c"]) ** 2
                if np.any(d2 <= nms_r2):
                    continue
            if cl["veg_glint"]:
                vg_cnt += 1
                cid = f"VG{vg_cnt}"
            else:
                u_cnt += 1
                cid = f"U{u_cnt}"
            unk_export_cands.append((cid, 3, cl))
            t3_added += 1

        # Collect coordinates for raw HySpex 3x3 spectral sampling (19 known + exported unknowns)
        known_19 = cohorts["N19_All_Identified"]
        known_coords = [target_peaks_all[primary_det][r["id"]][1:] for r in known_19]
        unk_coords = [(cl["h5_r"], cl["h5_c"]) for _, _, cl in unk_export_cands]

        meta = inspect_h5_metadata(H5_PATH)
        if int(meta["n_bands"]) != EXPECTED_CLEAN_BANDS:
            raise RuntimeError(f"Expected {EXPECTED_CLEAN_BANDS} retained bands, got {meta['n_bands']}.")
        t_sp0 = time.perf_counter()
        raw_metrics_all = sample_raw_core_metrics(H5_PATH, meta, known_coords + unk_coords)
        raw_known = raw_metrics_all[: len(known_coords)]
        raw_unk = raw_metrics_all[len(known_coords) :]
        print(f"\nSampled raw {meta['n_bands']}-band 3x3 reflectance metrics for {len(raw_metrics_all)} objects/candidates in {time.perf_counter() - t_sp0:.2f}s")

        csv_rows: list[dict] = []
        # A) Known 19 objects
        for rec, rm in zip(known_19, raw_known):
            oid = rec["id"]
            zp, pr, pc = target_peaks_all[primary_det][oid]
            z_raw_v = target_peaks_all["W13_full_Raw"][oid][0]
            z_s2_v = target_peaks_all["W13_full_GausS2"][oid][0]
            z_rx_v = target_peaks_all["R_LRX_lit"][oid][0]
            z_pca_v = target_peaks_all["PCA_res_lit"][oid][0]
            tier_val = 1 if zp >= tau1 else (2 if zp >= tau2 else (3 if zp >= tau3 else 0))
            in_shad = bool(np.isfinite(rm["vis_refl"]) and (rm["vis_refl"] < IN_SHADOW_VIS_THRESH))
            veg_gl = bool(np.isfinite(rm["max_refl"]) and (rm["max_refl"] >= SAT_REFL_THRESH) and np.isfinite(rm["ndvi"]) and (rm["ndvi"] > VEG_GLINT_NDVI_THRESH))
            csv_rows.append({
                "ID": oid,
                "Status": "Confirmed" if oid in conf_ids else "Unconfirmed",
                "Zone": classify_zone(rec["h5_rc"][0]),
                "Tier": tier_val if tier_val > 0 else "Below_T3",
                "User_x": rec["user_xy"][0],
                "User_y": rec["user_xy"][1],
                "H5_r": rec["h5_rc"][0],
                "H5_c": rec["h5_rc"][1],
                "Area_px": -1,
                "Z_B1_primary": zp,
                "Z_B1_raw": z_raw_v,
                "Z_B1_s2": z_s2_v,
                "Z_RX": z_rx_v,
                "Z_PCA": z_pca_v,
                "Vis_Refl": rm["vis_refl"],
                "NDVI": rm["ndvi"],
                "SWIR_Refl": rm["swir_refl"],
                "Max_Refl": rm["max_refl"],
                "In_Shadow": in_shad,
                "Veg_Glint": veg_gl,
                "Consensus_B1_RX": bool(z_rx_v >= rx_tau2),
            })

        # B) Exported unknown candidates
        unknown_rows_all: list[dict] = []
        for (cid, tnum, cl), rm in zip(unk_export_cands, raw_unk):
            hr, hc = cl["h5_r"], cl["h5_c"]
            z_raw_v = _local_max(z_maps["W13_full_Raw"], hr, hc, hw=6)
            z_s2_v = _local_max(z_maps["W13_full_GausS2"], hr, hc, hw=6)
            z_rx_v = _local_max(z_maps["R_LRX_lit"], hr, hc, hw=CONSENSUS_MATCH_HALF_PX)
            z_pca_v = _local_max(z_maps["PCA_res_lit"], hr, hc, hw=CONSENSUS_MATCH_HALF_PX)
            in_shad = bool(np.isfinite(rm["vis_refl"]) and (rm["vis_refl"] < IN_SHADOW_VIS_THRESH))
            row = {
                "ID": cid,
                "Status": "Unknown",
                "Zone": classify_zone(hr),
                "Tier": tnum,
                "User_x": cl["user_x"],
                "User_y": cl["user_y"],
                "H5_r": hr,
                "H5_c": hc,
                "Area_px": cl["area_px"],
                "Z_B1_primary": cl["z_pk"],
                "Z_B1_raw": z_raw_v,
                "Z_B1_s2": z_s2_v,
                "Z_RX": z_rx_v,
                "Z_PCA": z_pca_v,
                "Vis_Refl": rm["vis_refl"],
                "NDVI": rm["ndvi"],
                "SWIR_Refl": rm["swir_refl"],
                "Max_Refl": rm["max_refl"],
                "In_Shadow": in_shad,
                "Veg_Glint": cl["veg_glint"],
                "Consensus_B1_RX": bool(np.isfinite(z_rx_v) and (z_rx_v >= rx_tau2)),
            }
            csv_rows.append(row)
            unknown_rows_all.append(row)

        # Save CSV
        fieldnames = [
            "ID", "Status", "Zone", "Tier", "User_x", "User_y", "H5_r", "H5_c", "Area_px",
            "Z_B1_primary", "Z_B1_raw", "Z_B1_s2", "Z_RX", "Z_PCA",
            "Vis_Refl", "NDVI", "SWIR_Refl", "Max_Refl", "In_Shadow", "Veg_Glint", "Consensus_B1_RX",
        ]
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in csv_rows:
                fmt = dict(r)
                for fk in ("Z_B1_primary", "Z_B1_raw", "Z_B1_s2", "Z_RX", "Z_PCA", "Vis_Refl", "NDVI", "SWIR_Refl", "Max_Refl"):
                    fmt[fk] = f"{r[fk]:.4f}" if np.isfinite(r[fk]) else "NaN"
                w.writerow(fmt)

        # Print Top 24 Non-Glint Unknown Candidates Summary + Tier 3 Priority Counts
        unk_ng_ranked = [r for r in unknown_rows_all if not r["Veg_Glint"]]
        unk_t2_rows = [r for r in unknown_rows_all if r["Tier"] in (1, 2)]
        unk_t2_ng = [r for r in unk_t2_rows if not r["Veg_Glint"]]
        n_t2_cons = sum(1 for r in unk_t2_ng if r["Consensus_B1_RX"])
        n_t2_shad = sum(1 for r in unk_t2_ng if r["In_Shadow"])
        unk_t3_ng_top50 = [r for r in unknown_rows_all if (r["Tier"] == 3) and (not r["Veg_Glint"])]
        n_t3_cons = sum(1 for r in unk_t3_ng_top50 if r["Consensus_B1_RX"])
        n_t3_shad = sum(1 for r in unk_t3_ng_top50 if r["In_Shadow"])

        print(
            f"\nTier 2 Non-Glint Unknown Summary : {len(unk_t2_ng)} clusters "
            f"(Consensus B1+RX = {n_t2_cons}, In-Shadow = {n_t2_shad})"
        )
        print(
            f"Tier 3 Top-50 Export Subset      : {len(unk_t3_ng_top50)} non-glint clusters "
            f"(Consensus B1+RX = {n_t3_cons}, In-Shadow = {n_t3_shad})"
        )

        print(f"\n--- TOP 24 NON-GLINT UNKNOWN CANDIDATES ({primary_det}) ---")
        print(
            f"{'ID':5s} | {'T':>1s} | {'Zone':12s} | {'User(x,y)':11s} | {'H5(r,c)':11s} | {'Area':>4s} | "
            f"{'Z_B1':>6s} | {'Z_RX':>8s} | {'Vis':>5s} | {'NDVI':>5s} | {'SWIR':>5s} | {'Shad':>4s} | {'Cons':>4s}"
        )
        print("-" * 116)
        for u in unk_ng_ranked[:24]:
            print(
                f"{u['ID']:5s} | {u['Tier']:>1} | {u['Zone']:12s} | ({u['User_x']:4d},{u['User_y']:3d}) | "
                f"({u['H5_r']:4d},{u['H5_c']:3d}) | {u['Area_px']:4d} | {u['Z_B1_primary']:6.2f} | "
                f"{u['Z_RX']:8.1f} | {u['Vis_Refl']:5.3f} | {u['NDVI']:5.2f} | {u['SWIR_Refl']:5.3f} | "
                f"{'Y' if u['In_Shadow'] else 'N':>4s} | {'Y' if u['Consensus_B1_RX'] else 'N':>4s}"
            )

        # 6. Generate all 4 300 DPI Test-Lead Figures
        t_f0 = time.perf_counter()
        plot_figB1_roc_and_froc(roc_results, froc_results, det_order, primary_det, p_tiers, OUT_FIG_B1)
        plot_figB2_test_lead_map(rgb_full, registry, p_tiers[1], tau1, unk_t2_rows, primary_det, OUT_FIG_B2)
        plot_figB3_unknown_contact_sheet(rgb_full, z_maps[primary_det], unk_ng_ranked, primary_det, OUT_FIG_B3)
        plot_figB4_top_unknown_spectra(H5_PATH, meta, rgb_full, unk_ng_ranked, OUT_FIG_B4)

        print(f"\nGenerated 4 publication-ready 300 DPI figures in {time.perf_counter() - t_f0:.2f}s:")
        for fp in (OUT_FIG_B1, OUT_FIG_B2, OUT_FIG_B3, OUT_FIG_B4):
            print(f"  - {fp} ({fp.stat().st_size / 1024:.1f} KB)")
        print(f"Exported Test-Lead CSV : {OUT_CSV} ({len(csv_rows)} rows)")
        print(f"Saved Runtime Summary  : {OUT_LOG_TXT}")
        print(f"Total Subtask B time   : {time.perf_counter() - t0_all:.2f}s")
    finally:
        sys.stdout = tee._terminal
        tee.close()


if __name__ == "__main__":
    main()
