"""
Subtask C: Raw Unfiltered ROC Comparisons, Per-Object Physical Feature
Characterization, and Unreliable GPS Reference Cross-Check
=======================================================================
Read-only analysis script (ZERO GPU sliding-window recomputation) that:
  1. Evaluates raw unfiltered full-strip maps (`B1_w13_fullbar`, `R_LRX_lit`,
     `PCA_res_lit`) on `swath_eroded_w13` (excluding P1-P3 calibration panels
     and the 19 known targets from H0) across four comparable regimes:
       (a) Full-Strip Unfiltered H0 (N=15 Confirmed & N=19 All Identified),
       (b) Non-Veg-Glint H0 (excluding sat >= 0.995 & NDVI > 0.55),
       (c) Dirt-Only H0 (N=14 dirt targets T1-T9 + L1-L5 vs. pure dirt H0),
       (d) Matched 13x13 Spatial Support ROC (raw B1_w13_fullbar vs.
           13x13 box max-pooled R_LRX_lit and PCA_res_lit).
  2. Characterizes what physical/spectral features drive each raw detector
     around the 19 verified objects (T1-T9, L1-L5, BC1, BU1-BU4) using
     35x35 cm raw HySpex reflectance chips, Spearman rank correlations,
     normalized sensitivity profiles, and 6-object 2D spatial response maps.
  3. Projects the unreliable GPS reference Excel sheet
     (`GPS_GE18_Landmine_UXO_locations.xlsx`, header=None) into HySpex H5
     (row, col) and User (x, y) via the HDF5 GeoTransform, performs an R4-only
     alignment calibration check, audits all in-swath GPS points against raw
     detectors (50 cm & 100 cm radii) and Tier-2 U# candidates, exports
     `gps_unreliable_reference_audit.csv`, and saves 3 figures (300 DPI PNGs).
"""

from __future__ import annotations

import csv
import math
import os
import re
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
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy import ndimage, optimize, stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hyspex_band_mask import EXPECTED_CLEAN_BANDS, get_hyspex_clean_band_mask
from standard_baselines_319b import (
    DEFAULT_OUT_H5 as STANDARD_BASELINES_H5,
    load_standard_baselines,
)
from stepA_fullstrip_w13_and_target_audit import (
    DIRT_R_NORTH,
    DIRT_R_SOUTH,
    EXISTING_FULLSTRIP_H5,
    FULL_STRIP_WIDTH,
    H5_PATH,
    OUT_ROC_DIR,
    OUT_W13_H5,
    TeeLogger,
    build_object_registry,
    inspect_h5_metadata,
    load_rows_scaled,
)
from stepB_fullstrip_roc_and_test_lead_package import (
    IN_SHADOW_VIS_THRESH,
    OUT_CSV as STEPB_CANDIDATE_CSV,
    P12_EXCL_HALF_PX,
    P3_H5_BOX,
    P3_H5_RC,
    P3_USER_XY,
    SAT_REFL_THRESH,
    VEG_GLINT_NDVI_THRESH,
    build_cohorts_and_masks,
    compute_roc_curve_and_paucs,
    extract_target_peaks,
)


# =============================================================================
# PATHS & CONSTANTS
# =============================================================================
GPS_XLSX_PATH = Path(r"C:\satelliteImagery\ground_truth\GPS_GE18_Landmine_UXO_locations.xlsx")
OUT_DIR = OUT_ROC_DIR / "raw_feature_analysis"
OUT_LOG_TXT = OUT_DIR / "stepC_run_summary.txt"
OUT_GPS_CSV = OUT_DIR / "gps_unreliable_reference_audit.csv"
OUT_FEAT_CSV = OUT_DIR / "object_feature_characterization.csv"

OUT_FIG_C1 = OUT_DIR / "figC1_raw_comparable_roc.png"
OUT_FIG_C2 = OUT_DIR / "figC2_feature_response_characterization.png"
OUT_FIG_C3 = OUT_DIR / "figC3_unreliable_gps_reference_map.png"

MATCHED_BOX_SIZE = 13           # 13x13 spatial footprint matching W_in = 13
CHIP_HALF_PX = 17               # 35x35 px (= 35x35 cm) chip
ARCHETYPE_IDS = ("T2", "T5", "T8", "L5", "BC1", "BU4")

SWIR_SPLIT_NM = 970.0
VIS_LO_NM = 450.0
VIS_HI_NM = 700.0

GPS_RADIUS_50_PX = 50
GPS_RADIUS_100_PX = 100
R4_MOVED_THRESH_CM = 100.0      # Residual beyond median shift flagged as moved/unmatched
DET_Z_THRESH = 3.0              # Summary threshold for Fig C3 cover/color response bars


# =============================================================================
# PART 1: FAIR RAW UNFILTERED ROC COMPARISONS
# =============================================================================
def standardize_map_h0(
    raw_map: np.ndarray,
    h0_mask: np.ndarray,
    sat_bool: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """
    Robust global standardization on non-saturated finite H0 pixels:
      Z = (x - median(H0_nonsat)) / IQR(H0_nonsat)
    Matches stepB standardization exactly.
    """
    arr64 = raw_map.astype(np.float64, copy=False)
    ref_mask = h0_mask & np.isfinite(arr64) & (~sat_bool)
    if int(ref_mask.sum()) < 10_000:
        raise RuntimeError(f"Insufficient finite non-saturated H0 pixels: {int(ref_mask.sum())}")
    bg_ref = arr64[ref_mask]
    med = float(np.median(bg_ref))
    iqr = max(float(np.percentile(bg_ref, 75.0) - np.percentile(bg_ref, 25.0)), 1e-12)
    z_arr = ((arr64 - med) / iqr).astype(np.float32)
    return z_arr, med, iqr


def box_max_pool_swath(
    z_map: np.ndarray,
    swath_mask: np.ndarray,
    box_size: int = MATCHED_BOX_SIZE,
) -> np.ndarray:
    """
    Apply a `box_size x box_size` local maximum filter strictly over finite
    in-swath pixels, returning NaN outside `swath_mask`.
    """
    valid = swath_mask & np.isfinite(z_map)
    filled = np.where(valid, z_map.astype(np.float32, copy=False), np.float32(-np.inf))
    pooled = ndimage.maximum_filter(filled, size=box_size, mode="constant", cval=-np.inf)
    out = np.where(swath_mask & np.isfinite(pooled), pooled, np.float32(np.nan))
    return out.astype(np.float32)


def identify_dirt_h0_mask(
    regime_mask: np.ndarray,
    h0_mask: np.ndarray,
    registry: dict[str, dict],
) -> tuple[np.ndarray, int]:
    """
    Identify the pure dirt background H0 mask using `masks/regime_mask`
    cross-checked against the verified Central_Dirt row band and T1-T9 locations.
    """
    H, W = h0_mask.shape
    rows = np.arange(H, dtype=np.int32)[:, None]
    dirt_band = (rows >= DIRT_R_NORTH) & (rows <= DIRT_R_SOUTH)

    # Sample regime_mask in local 21x21 background rings around T1-T9
    samples: list[np.ndarray] = []
    for tid in [f"T{i}" for i in range(1, 10)]:
        hr, hc = registry[tid]["h5_rc"]
        r0, r1 = max(0, hr - 15), min(H, hr + 16)
        c0, c1 = max(0, hc - 15), min(W, hc + 16)
        sub = regime_mask[r0:r1, c0:c1]
        samples.append(sub[np.isfinite(sub)].ravel())
    all_s = np.concatenate(samples)
    vals, cnts = np.unique(all_s, return_counts=True)
    dirt_val = int(vals[int(np.argmax(cnts))])

    h0_dirt = h0_mask & (regime_mask == dirt_val) & dirt_band
    if int(h0_dirt.sum()) < 50_000:
        raise RuntimeError(
            f"Dirt-only H0 mask unexpectedly small ({int(h0_dirt.sum())} px) for regime_val={dirt_val}."
        )
    return h0_dirt, dirt_val


def run_part1_raw_roc(
    z_maps: dict[str, np.ndarray],
    swath_w13: np.ndarray,
    h0_full: np.ndarray,
    h0_nonglint: np.ndarray,
    h0_dirt: np.ndarray,
    cohorts: dict[str, list[dict]],
) -> dict:
    """
    Compute exact object-level ROC curves and pAUC(<=0.1%, <=1.0%, <=5.0%)
    for all four Part 1 comparisons.
    """
    pfa_grid = np.geomspace(1e-5, 1e-1, 400)
    dirt_targets = [r for r in cohorts["N15_Confirmed"] if r["group"] in ("primary_dirt", "larger_dirt")]
    if len(dirt_targets) != 14:
        raise AssertionError(f"Expected 14 dirt targets (T1-T9 + L1-L5), got {len(dirt_targets)}")

    # Precompute 13x13 max-pooled maps for standard & legacy baselines
    z_lrx_std_m13 = box_max_pool_swath(z_maps["LRX_std"], swath_w13, MATCHED_BOX_SIZE)
    z_pca_std_m13 = box_max_pool_swath(z_maps["PCA_res_std"], swath_w13, MATCHED_BOX_SIZE)
    z_rx_m13 = box_max_pool_swath(z_maps["R_LRX_lit"], swath_w13, MATCHED_BOX_SIZE)
    z_pca_m13 = box_max_pool_swath(z_maps["PCA_res_lit"], swath_w13, MATCHED_BOX_SIZE)

    eval_maps = {
        "B1_w13_raw": z_maps["B1_w13_raw"],
        "LRX_std": z_maps["LRX_std"],
        "PCA_res_std": z_maps["PCA_res_std"],
        "R_LRX_lit": z_maps["R_LRX_lit"],
        "PCA_res_lit": z_maps["PCA_res_lit"],
        "LRX_std_max13": z_lrx_std_m13,
        "PCA_res_std_max13": z_pca_std_m13,
        "R_LRX_max13": z_rx_m13,
        "PCA_res_max13": z_pca_m13,
    }

    peaks_all: dict[str, dict[str, tuple[float, int, int]]] = {}
    for dn, zm in eval_maps.items():
        peaks_all[dn] = extract_target_peaks(zm, swath_w13, cohorts["N19_All_Identified"])

    regimes = {
        "Full_Unfiltered": {
            "h0": h0_full,
            "dets": ("B1_w13_raw", "LRX_std", "PCA_res_std", "R_LRX_lit", "PCA_res_lit"),
            "cohorts": {
                "N15_Confirmed": cohorts["N15_Confirmed"],
                "N19_All_Identified": cohorts["N19_All_Identified"],
            },
        },
        "Non_Veg_Glint": {
            "h0": h0_nonglint,
            "dets": ("B1_w13_raw", "LRX_std", "PCA_res_std", "R_LRX_lit", "PCA_res_lit"),
            "cohorts": {
                "N15_Confirmed": cohorts["N15_Confirmed"],
                "N19_All_Identified": cohorts["N19_All_Identified"],
            },
        },
        "Dirt_Only": {
            "h0": h0_dirt,
            "dets": ("B1_w13_raw", "LRX_std", "PCA_res_std", "R_LRX_lit", "PCA_res_lit"),
            "cohorts": {
                "N14_Dirt": dirt_targets,
            },
        },
        "Matched_13x13_Full": {
            "h0": h0_full,
            "dets": ("B1_w13_raw", "LRX_std_max13", "PCA_res_std_max13", "R_LRX_max13", "PCA_res_max13"),
            "cohorts": {
                "N15_Confirmed": cohorts["N15_Confirmed"],
                "N19_All_Identified": cohorts["N19_All_Identified"],
            },
        },
        "Matched_13x13_NonGlint": {
            "h0": h0_nonglint,
            "dets": ("B1_w13_raw", "LRX_std_max13", "PCA_res_std_max13", "R_LRX_max13", "PCA_res_max13"),
            "cohorts": {
                "N15_Confirmed": cohorts["N15_Confirmed"],
                "N19_All_Identified": cohorts["N19_All_Identified"],
            },
        },
    }

    results: dict[str, dict[str, dict[str, dict]]] = {}
    for rname, rcfg in regimes.items():
        h0_m = rcfg["h0"]
        results[rname] = {}
        for dn in rcfg["dets"]:
            zm = eval_maps[dn]
            fin = h0_m & np.isfinite(zm)
            h0_s = np.sort(zm[fin].astype(np.float64))
            results[rname][dn] = {}
            for ckey, clist in rcfg["cohorts"].items():
                c_pks = [peaks_all[dn][rec["id"]][0] for rec in clist]
                results[rname][dn][ckey] = compute_roc_curve_and_paucs(h0_s, c_pks, pfa_grid)

    return {
        "results": results,
        "peaks_all": peaks_all,
        "z_rx_m13": z_rx_m13,
        "z_pca_m13": z_pca_m13,
    }


# =============================================================================
# PART 2: PHYSICAL FEATURE-RESPONSE CHARACTERIZATION (19 KNOWN OBJECTS)
# =============================================================================
def characterize_19_objects(
    h5_raw_path: Path,
    meta: dict,
    known_19: list[dict],
    z_maps: dict[str, np.ndarray],
    vol_omega_w13: np.ndarray,
    sat_bool: np.ndarray,
    rgb_full: np.ndarray,
    peaks_all: dict[str, dict[str, tuple[float, int, int]]],
) -> tuple[list[dict], dict[str, dict], dict[str, dict]]:
    """
    Extract per-object physical descriptors from clean retained-band reflectance
    around each of the 19 verified objects, compute Spearman rank correlations
    with raw detector peaks (Z_B1_raw, Z_RX, Z_PCA), and collect 35x35 cm
    2D spatial response chips for the 6 archetypal objects.
    """
    full_h, full_w = int(meta["full_h"]), int(meta["full_w"])
    wl = meta["wl_kept"]
    scale_back = math.sqrt(float(meta["n_bands"]))
    vis_m = (wl >= VIS_LO_NM) & (wl <= VIS_HI_NM)
    swir_m = wl > SWIR_SPLIT_NM

    rows: list[dict] = []
    archetype_chips: dict[str, dict] = {}

    for rec in known_19:
        oid = rec["id"]
        hr, hc = rec["h5_rc"]
        grp = rec["group"]
        mrad = int(rec["match_radius_px"])

        # Read slab large enough for clean background annulus (larger_dirt uses outer ring 18..24 px)
        bg_outer = 24 if grp == "larger_dirt" else CHIP_HALF_PX
        bg_inner = 18 if grp == "larger_dirt" else 12
        slab_half = max(CHIP_HALF_PX, bg_outer)

        r0, r1 = max(0, hr - slab_half), min(full_h, hr + slab_half + 1)
        c0, c1 = max(0, hc - slab_half), min(full_w, hc + slab_half + 1)
        cube_s, v_px, _ = load_rows_scaled(h5_raw_path, r0, r1, c0, c1, meta)
        cube_u = cube_s * np.float32(scale_back)  # (416, sh, sw) unscaled reflectance

        lr, lc = hr - r0, hc - c0
        sh, sw = v_px.shape
        yy, xx = np.ogrid[0:sh, 0:sw]
        dist = np.hypot(yy - lr, xx - lc)

        # Object interior core: 5x5 px centered on object (fallback to valid pixels in r<=3 if sparse)
        core_mask = (np.abs(yy - lr) <= 2) & (np.abs(xx - lc) <= 2) & v_px
        if int(core_mask.sum()) == 0:
            raise RuntimeError(f"Object '{oid}' has zero valid reflectance pixels in 5x5 core at ({hr},{hc}).")

        bg_mask = (dist >= float(bg_inner)) & (dist <= float(bg_outer)) & v_px
        if int(bg_mask.sum()) < 10:
            raise RuntimeError(f"Object '{oid}' has insufficient valid background annulus pixels ({int(bg_mask.sum())}).")

        obj_pix = cube_u[:, core_mask].astype(np.float64)     # (416, n_core)
        bg_pix = cube_u[:, bg_mask].astype(np.float64)        # (416, n_bg)

        mean_obj = np.mean(obj_pix, axis=1)
        mean_bg = np.mean(bg_pix, axis=1)
        diff_vec = mean_obj - mean_bg

        # 1. Albedo Contrast
        albedo_obj = float(np.mean(mean_obj))
        albedo_bg = float(np.mean(mean_bg))
        albedo_contrast = abs(albedo_obj - albedo_bg)

        # 2. Spectral Angle (SAM, deg)
        n_obj = float(np.linalg.norm(mean_obj))
        n_bg = float(np.linalg.norm(mean_bg))
        cos_ang = float(np.clip(np.dot(mean_obj, mean_bg) / max(n_obj * n_bg, 1e-12), -1.0, 1.0))
        sam_deg = float(math.degrees(math.acos(cos_ang)))

        # 3. SWIR-vs-VNIR Divergence Share (% of ||mean_obj - mean_bg||^2 in SWIR > 970 nm)
        diff_sq_total = float(np.sum(diff_vec * diff_vec))
        swir_share_pct = 100.0 * float(np.sum(diff_vec[swir_m] ** 2)) / max(diff_sq_total, 1e-12)

        # 4. Saturation Flag (max_refl >= 0.995 within object radius min(mrad, 12))
        sat_rad = min(mrad, 12)
        obj_zone_mask = (dist <= float(sat_rad)) & v_px
        max_refl_obj = float(np.max(cube_u[:, obj_zone_mask])) if np.any(obj_zone_mask) else float(np.max(obj_pix))
        sat_flag = int(max_refl_obj >= SAT_REFL_THRESH)

        # 5. In-Shadow Flag (vis < 0.08 on object core)
        vis_obj = float(np.mean(mean_obj[vis_m]))
        shadow_flag = int(vis_obj < IN_SHADOW_VIS_THRESH)

        # 6. Local Background Clutter Vol_5^{3EM}(Omega) from Vol_Omega_w13_fullbar at object center
        v_patch = vol_omega_w13[max(0, hr - 1) : min(full_h, hr + 2), max(0, hc - 1) : min(full_w, hc + 2)]
        if np.isfinite(vol_omega_w13[hr, hc]):
            bg_clutter_v3em = float(vol_omega_w13[hr, hc])
        elif np.any(np.isfinite(v_patch)):
            bg_clutter_v3em = float(np.nanmedian(v_patch))
        else:
            raise RuntimeError(f"Vol_Omega_w13_fullbar is NaN at object '{oid}' ({hr},{hc}).")

        # 7. Unsupervised Spatial Footprint Area (px inside 35x35 chip within match_radius
        #    whose Euclidean spectral distance to mean_bg exceeds bg 95th percentile)
        chip_mask = (np.abs(yy - lr) <= CHIP_HALF_PX) & (np.abs(xx - lc) <= CHIP_HALF_PX) & (dist <= float(mrad)) & v_px
        bg_dists = np.linalg.norm(bg_pix - mean_bg[:, None], axis=0)
        bg_thresh = float(np.percentile(bg_dists, 95.0))
        chip_pix = cube_u[:, chip_mask].astype(np.float64)
        chip_dists = np.linalg.norm(chip_pix - mean_bg[:, None], axis=0)
        footprint_area_px = int(np.sum(chip_dists > bg_thresh))

        # Detector raw peaks
        z_b1, b1_r, b1_c = peaks_all["B1_w13_raw"][oid]
        z_rx, rx_r, rx_c = peaks_all["R_LRX_lit"][oid]
        z_pca, pca_r, pca_c = peaks_all["PCA_res_lit"][oid]

        rows.append({
            "ID": oid,
            "Group": grp,
            "H5_r": hr,
            "H5_c": hc,
            "User_x": rec["user_xy"][0],
            "User_y": rec["user_xy"][1],
            "Z_B1_raw": z_b1,
            "Z_RX": z_rx,
            "Z_PCA": z_pca,
            "Albedo_Obj": albedo_obj,
            "Albedo_Bg": albedo_bg,
            "Albedo_Contrast": albedo_contrast,
            "SAM_deg": sam_deg,
            "SWIR_Share_pct": swir_share_pct,
            "Max_Refl": max_refl_obj,
            "Sat_Flag": sat_flag,
            "Vis_Refl": vis_obj,
            "Shadow_Flag": shadow_flag,
            "Bg_Clutter_V3EM": bg_clutter_v3em,
            "Footprint_Area_px": footprint_area_px,
            "Peak_B1_drc": (b1_r - hr, b1_c - hc),
            "Peak_RX_drc": (rx_r - hr, rx_c - hc),
            "Peak_PCA_drc": (pca_r - hr, pca_c - hc),
            "Peak_B1_on_Sat": bool(sat_bool[b1_r, b1_c]),
            "Peak_RX_on_Sat": bool(sat_bool[rx_r, rx_c]),
            "Peak_PCA_on_Sat": bool(sat_bool[pca_r, pca_c]),
        })

        # Extract 35x35 cm spatial response chips for the 6 archetypal objects
        if oid in ARCHETYPE_IDS:
            cr0, cr1 = hr - CHIP_HALF_PX, hr + CHIP_HALF_PX + 1
            cc0, cc1 = hc - CHIP_HALF_PX, hc + CHIP_HALF_PX + 1
            if cr0 < 0 or cr1 > full_h or cc0 < 0 or cc1 > full_w:
                raise RuntimeError(f"Archetype object '{oid}' 35x35 chip exceeds image bounds.")
            archetype_chips[oid] = {
                "rec": rec,
                "rgb": rgb_full[cr0:cr1, cc0:cc1].copy(),
                "sat": sat_bool[cr0:cr1, cc0:cc1].copy(),
                "B1_w13_raw": z_maps["B1_w13_raw"][cr0:cr1, cc0:cc1].copy(),
                "R_LRX_lit": z_maps["R_LRX_lit"][cr0:cr1, cc0:cc1].copy(),
                "PCA_res_lit": z_maps["PCA_res_lit"][cr0:cr1, cc0:cc1].copy(),
                "peaks": {
                    "B1_w13_raw": (z_b1, b1_r - hr, b1_c - hc),
                    "R_LRX_lit": (z_rx, rx_r - hr, rx_c - hc),
                    "PCA_res_lit": (z_pca, pca_r - hr, pca_c - hc),
                },
            }

    # Compute Spearman rank correlations & normalized relative sensitivity profiles
    descriptors = [
        ("Albedo_Contrast", "Albedo\nContrast"),
        ("SAM_deg", "SAM\n(deg)"),
        ("SWIR_Share_pct", "SWIR\nShare (%)"),
        ("Sat_Flag", "Saturation\nFlag"),
        ("Shadow_Flag", "In-Shadow\nFlag"),
        ("Bg_Clutter_V3EM", "Bg Clutter\nVol_5^3EM"),
        ("Footprint_Area_px", "Footprint\nArea (cm2)"),
    ]
    det_cols = [("Z_B1_raw", "B1_w13_raw"), ("Z_RX", "R_LRX_lit"), ("Z_PCA", "PCA_res_lit")]

    corr_summary: dict[str, dict] = {
        "descriptors": descriptors,
        "detectors": det_cols,
        "rho": np.zeros((len(det_cols), len(descriptors)), dtype=np.float64),
        "pval": np.zeros((len(det_cols), len(descriptors)), dtype=np.float64),
        "rel_sens": np.zeros((len(det_cols), len(descriptors)), dtype=np.float64),
    }

    for di, (dcol, _) in enumerate(det_cols):
        y_vec = np.asarray([r[dcol] for r in rows], dtype=np.float64)
        for fi, (fcol, _) in enumerate(descriptors):
            x_vec = np.asarray([r[fcol] for r in rows], dtype=np.float64)
            res = stats.spearmanr(x_vec, y_vec)
            corr_summary["rho"][di, fi] = float(res.statistic)
            corr_summary["pval"][di, fi] = float(res.pvalue)
        abs_sum = float(np.nansum(np.abs(corr_summary["rho"][di, :])))
        corr_summary["rel_sens"][di, :] = (
            np.abs(corr_summary["rho"][di, :]) / abs_sum if abs_sum > 0.0 else np.nan
        )

    return rows, archetype_chips, corr_summary


# =============================================================================
# PART 3: UNRELIABLE GPS REFERENCE PROJECTION & CROSS-CHECK
# =============================================================================
def read_hyspex_geotransform(h5_raw_path: Path) -> tuple[np.ndarray, str]:
    """Read exact GeoTransform and spatial_ref from HySpex surface_reflectance."""
    with h5py.File(h5_raw_path, "r") as hf:
        ds = hf["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        if "GeoTransform" not in ds.attrs:
            raise KeyError("GeoTransform attribute missing from surface_reflectance.")
        gt = np.asarray(ds.attrs["GeoTransform"], dtype=np.float64).ravel()
        if gt.size != 6:
            raise ValueError(f"Expected 6-element GeoTransform, got shape {gt.shape}")
        sref_raw = ds.attrs.get("spatial_ref", "")
        if isinstance(sref_raw, np.ndarray):
            sref_str = ",".join(str(x) for x in sref_raw.ravel())
        else:
            sref_str = str(sref_raw)
    return gt, sref_str


def utm_to_h5_rc(
    utm_northing: np.ndarray,
    utm_easting: np.ndarray,
    gt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact inverse GDAL GeoTransform (pixel-center convention):
      E = GT[0] + (col + 0.5)*GT[1] + (row + 0.5)*GT[2]
      N = GT[3] + (col + 0.5)*GT[4] + (row + 0.5)*GT[5]
    For axis-aligned ortho (GT[2] == GT[4] == 0, GT[1] = +0.01, GT[5] = -0.01):
      col = (E - GT[0]) / GT[1] - 0.5
      row = (N - GT[3]) / GT[5] - 0.5
    """
    mat = np.array([[gt[1], gt[2]], [gt[4], gt[5]]], dtype=np.float64)
    det = float(np.linalg.det(mat))
    if abs(det) < 1e-18:
        raise ValueError(f"Singular GeoTransform matrix: {gt}")
    inv_m = np.linalg.inv(mat)
    de = np.asarray(utm_easting, dtype=np.float64) - gt[0]
    dn = np.asarray(utm_northing, dtype=np.float64) - gt[3]
    col = inv_m[0, 0] * de + inv_m[0, 1] * dn - 0.5
    row = inv_m[1, 0] * de + inv_m[1, 1] * dn - 0.5
    return row, col


def parse_cover_flag(note_val: object) -> str:
    """Parse cover class (DC / PC / C / Unspecified) from Excel Col 10 notes."""
    if pd.isna(note_val):
        return "Unspecified"
    txt = str(note_val).strip().upper()
    if not txt:
        return "Unspecified"
    # Match word-bounded codes in specificity order (DC -> PC -> C)
    if re.search(r"\bDC\b", txt):
        return "DC"
    if re.search(r"\bPC\b", txt):
        return "PC"
    if re.search(r"\bC\b", txt):
        return "C"
    # Secondary check for spelled-out phrases if present
    if "DEEP" in txt and "COVER" in txt:
        return "DC"
    if "PARTIAL" in txt and "COVER" in txt:
        return "PC"
    if "COVER" in txt:
        return "C"
    return "Unspecified"


def classify_gps_category(label: str) -> str:
    """Classify Excel Col 9 label into standardized GPS reference categories."""
    s = label.strip().lower()
    if "cal_panel" in s or "cal panel" in s:
        return "Cal_Panel"
    if "corner" in s:
        return "Region_Corner"
    if "_fp" in s:
        return "False_Alarm_Object"
    if s.startswith("r4_") and any(
        k in s for k in ("green_mine", "pmn", "mon-50", "mon50", "projectile", "black_tube")
    ):
        return "R4_Large_UXO"
    if "_g" in s:
        return "PFM1_Green"
    if "_b" in s:
        return "PFM1_Brown"
    return "False_Alarm_Object"


def load_and_project_gps_excel(
    xlsx_path: Path,
    gt: np.ndarray,
    strip_width: int,
) -> pd.DataFrame:
    """
    Parse `GPS_GE18_Landmine_UXO_locations.xlsx` (Sheet1, header=None, 167 rows):
      Col 0 = pt_id, Col 1 = UTM_Northing (m), Col 2 = UTM_Easting (m),
      Col 3 = elev, Col 5 = date, Col 9 = label (drop NaN rows -> 139 rows),
      Col 10 = notes (cover flag C / PC / DC).
    """
    if not xlsx_path.exists():
        raise FileNotFoundError(f"GPS Excel file not found: {xlsx_path}")

    df_raw = pd.read_excel(xlsx_path, sheet_name="Sheet1", header=None)
    if df_raw.shape[1] < 11:
        raise ValueError(f"Expected >= 11 columns in Sheet1, got {df_raw.shape}")

    n_total = len(df_raw)
    df = pd.DataFrame({
        "pt_id": df_raw.iloc[:, 0],
        "UTM_Northing": df_raw.iloc[:, 1],
        "UTM_Easting": df_raw.iloc[:, 2],
        "elev": df_raw.iloc[:, 3],
        "date": df_raw.iloc[:, 5],
        "label": df_raw.iloc[:, 9],
        "notes": df_raw.iloc[:, 10],
    })
    df = df[df["label"].notna()].copy().reset_index(drop=True)
    n_dropped = n_total - len(df)
    print(f"Loaded GPS Excel Sheet1 (header=None): {n_total} total rows, dropped {n_dropped} NaN-label rows -> {len(df)} labeled points.")

    df["label"] = df["label"].astype(str).str.strip()
    df["UTM_Northing"] = pd.to_numeric(df["UTM_Northing"], errors="raise").astype(np.float64)
    df["UTM_Easting"] = pd.to_numeric(df["UTM_Easting"], errors="raise").astype(np.float64)
    df["elev"] = pd.to_numeric(df["elev"], errors="coerce").astype(np.float64)
    df["cover_flag"] = [parse_cover_flag(v) for v in df["notes"]]
    df["category"] = [classify_gps_category(s) for s in df["label"]]

    h5_r, h5_c = utm_to_h5_rc(df["UTM_Northing"].to_numpy(), df["UTM_Easting"].to_numpy(), gt)
    df["H5_r"] = h5_r
    df["H5_c"] = h5_c
    df["User_x"] = h5_r
    df["User_y"] = (float(strip_width - 1)) - h5_c
    return df


def run_r4_calibration_check(
    gps_df: pd.DataFrame,
    registry: dict[str, dict],
) -> tuple[list[dict], float, float]:
    """
    Alignment calibration check strictly on R4 objects:
      - R4_G1..G9           <-> T1..T9 (primary_dirt)
      - R4_Green_mine, R4_PMN, R4_MON-50, R4_Projectile_Head, R4_Black_Tube <-> L1..L5 (larger_dirt)
      - R4_Ref_cal_panel_*  <-> P1_20pct, P2_80pct, P3_panel
    Uses optimal 1-to-1 Euclidean assignment within each physical class so
    mismatched numbering conventions (e.g., G1..G9 vs T1..T9) are matched cleanly.
    Returns (calibration_rows, median_dr_px, median_dc_px) where
      dr = gps_r - verified_r, dc = gps_c - verified_c.
    """
    r4_mask = gps_df["label"].str.upper().str.startswith("R4")
    r4_df = gps_df[r4_mask].copy().reset_index(drop=True)

    # Build verified reference pools
    t_pool = [(oid, rec["h5_rc"][0], rec["h5_rc"][1]) for oid, rec in registry.items() if rec["group"] == "primary_dirt"]
    l_pool = [(oid, rec["h5_rc"][0], rec["h5_rc"][1]) for oid, rec in registry.items() if rec["group"] == "larger_dirt"]
    p_pool = [
        ("P1_20pct", registry["P1_20pct"]["h5_rc"][0], registry["P1_20pct"]["h5_rc"][1]),
        ("P2_80pct", registry["P2_80pct"]["h5_rc"][0], registry["P2_80pct"]["h5_rc"][1]),
        ("P3_panel", P3_H5_RC[0], P3_H5_RC[1]),
    ]

    groups_to_match = [
        ("R4_G_targets", r4_df[r4_df["label"].str.match(r"(?i)^R4_G\d+")], t_pool),
        ("R4_Large_UXO", r4_df[r4_df["category"] == "R4_Large_UXO"], l_pool),
        ("R4_Cal_Panels", r4_df[r4_df["category"] == "Cal_Panel"], p_pool),
    ]

    cal_rows: list[dict] = []
    for gname, sub_df, vpool in groups_to_match:
        if len(sub_df) == 0 or len(vpool) == 0:
            continue
        sub_df = sub_df.reset_index(drop=True)
        cost = np.zeros((len(sub_df), len(vpool)), dtype=np.float64)
        for i, row in sub_df.iterrows():
            for j, (_, vr, vc) in enumerate(vpool):
                cost[i, j] = math.hypot(row["H5_r"] - vr, row["H5_c"] - vc)
        ri_arr, ci_arr = optimize.linear_sum_assignment(cost)
        for i, j in zip(ri_arr, ci_arr):
            row = sub_df.iloc[i]
            vid, vr, vc = vpool[j]
            dr = float(row["H5_r"] - vr)
            dc = float(row["H5_c"] - vc)
            cal_rows.append({
                "r4_group": gname,
                "pt_id": row["pt_id"],
                "gps_label": row["label"],
                "verified_id": vid,
                "gps_r": float(row["H5_r"]),
                "gps_c": float(row["H5_c"]),
                "ver_r": float(vr),
                "ver_c": float(vc),
                "dr_px": dr,
                "dc_px": dc,
                "raw_dist_cm": math.hypot(dr, dc),
            })

    if not cal_rows:
        raise RuntimeError("No R4 calibration matches found in GPS Excel sheet.")

    all_dr = np.asarray([r["dr_px"] for r in cal_rows], dtype=np.float64)
    all_dc = np.asarray([r["dc_px"] for r in cal_rows], dtype=np.float64)
    med_dr = float(np.median(all_dr))
    med_dc = float(np.median(all_dc))

    # Flag moved/unmatched R4 points whose residual after median shift exceeds R4_MOVED_THRESH_CM
    for r in cal_rows:
        res_r = r["dr_px"] - med_dr
        res_c = r["dc_px"] - med_dc
        res_cm = math.hypot(res_r, res_c)
        r["post_shift_res_cm"] = res_cm
        r["status"] = "MOVED_OR_UNMATCHED" if res_cm > R4_MOVED_THRESH_CM else "ALIGNED"

    # Refine systematic offset using aligned inliers only (if >= 5 inliers)
    inliers = [r for r in cal_rows if r["status"] == "ALIGNED"]
    if len(inliers) >= 5:
        med_dr = float(np.median([r["dr_px"] for r in inliers]))
        med_dc = float(np.median([r["dc_px"] for r in inliers]))
        for r in cal_rows:
            res_cm = math.hypot(r["dr_px"] - med_dr, r["dc_px"] - med_dc)
            r["post_shift_res_cm"] = res_cm
            r["status"] = "MOVED_OR_UNMATCHED" if res_cm > R4_MOVED_THRESH_CM else "ALIGNED"

    return cal_rows, med_dr, med_dc


def load_tier2_u_candidates(csv_path: Path) -> list[dict]:
    """Load Tier 1/2 non-glint unknown candidates U# from stepB's CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Step B candidate table not found at {csv_path}. Run stepB before stepC."
        )
    cands: list[dict] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row["ID"].strip()
            if row["Status"].strip() == "Unknown" and cid.startswith("U") and row["Tier"].strip() in ("1", "2"):
                cands.append({
                    "ID": cid,
                    "Tier": int(row["Tier"]),
                    "H5_r": int(row["H5_r"]),
                    "H5_c": int(row["H5_c"]),
                    "Z_B1_primary": float(row["Z_B1_primary"]),
                })
    if not cands:
        raise RuntimeError(f"Zero Tier 1/2 U# candidates found in {csv_path}.")
    return cands


def _max_in_circle(z_map: np.ndarray, swath_mask: np.ndarray, r_f: float, c_f: float, rad: int) -> float:
    H, W = z_map.shape
    rc, cc = int(round(r_f)), int(round(c_f))
    r0, r1 = max(0, rc - rad), min(H, rc + rad + 1)
    c0, c1 = max(0, cc - rad), min(W, cc + rad + 1)
    if r0 >= r1 or c0 >= c1:
        return float("nan")
    yy, xx = np.ogrid[r0 - r_f : r1 - r_f, c0 - c_f : c1 - c_f]
    circ = (yy * yy + xx * xx) <= float(rad * rad)
    patch = z_map[r0:r1, c0:c1]
    ok = circ & swath_mask[r0:r1, c0:c1] & np.isfinite(patch)
    if not np.any(ok):
        return float("nan")
    return float(np.max(patch[ok]))


def audit_in_swath_gps_points(
    gps_df: pd.DataFrame,
    swath_w13: np.ndarray,
    z_maps: dict[str, np.ndarray],
    u_cands: list[dict],
    med_dr: float,
    med_dc: float,
) -> list[dict]:
    """
    Filter GPS points falling inside `swath_eroded_w13` (using unshifted OR
    R4-shifted coordinates) and record max raw Z_B1_raw, Z_RX, Z_PCA within
    50 cm and 100 cm radii plus nearest Tier-2 U# candidate.
    """
    H, W = swath_w13.shape
    u_rc = np.asarray([(u["H5_r"], u["H5_c"]) for u in u_cands], dtype=np.float64)

    audit_rows: list[dict] = []
    for _, row in gps_df.iterrows():
        ur, uc = float(row["H5_r"]), float(row["H5_c"])
        sr, sc = ur - med_dr, uc - med_dc

        ur_i, uc_i = int(round(ur)), int(round(uc))
        sr_i, sc_i = int(round(sr)), int(round(sc))
        in_unshifted = (0 <= ur_i < H) and (0 <= uc_i < W) and bool(swath_w13[ur_i, uc_i])
        in_shifted = (0 <= sr_i < H) and (0 <= sc_i < W) and bool(swath_w13[sr_i, sc_i])
        if not (in_unshifted or in_shifted):
            continue

        # Nearest Tier-2 U# candidate (both shifted and unshifted distances)
        d_unsh = np.hypot(u_rc[:, 0] - ur, u_rc[:, 1] - uc)
        d_sh = np.hypot(u_rc[:, 0] - sr, u_rc[:, 1] - sc)
        idx_u = int(np.argmin(d_sh))
        nearest_u = u_cands[idx_u]

        rec = {
            "pt_id": row["pt_id"],
            "label": row["label"],
            "category": row["category"],
            "cover_flag": row["cover_flag"],
            "notes": "" if pd.isna(row["notes"]) else str(row["notes"]).strip(),
            "date": "" if pd.isna(row["date"]) else str(row["date"]).strip(),
            "UTM_Northing": float(row["UTM_Northing"]),
            "UTM_Easting": float(row["UTM_Easting"]),
            "H5_r_unshifted": ur,
            "H5_c_unshifted": uc,
            "H5_r_shifted": sr,
            "H5_c_shifted": sc,
            "User_x_shifted": sr,
            "User_y_shifted": float(W - 1) - sc,
            "In_Swath_Unshifted": in_unshifted,
            "In_Swath_Shifted": in_shifted,
            "Z_B1_raw_50cm_sh": _max_in_circle(z_maps["B1_w13_raw"], swath_w13, sr, sc, GPS_RADIUS_50_PX),
            "Z_RX_50cm_sh": _max_in_circle(z_maps["R_LRX_lit"], swath_w13, sr, sc, GPS_RADIUS_50_PX),
            "Z_PCA_50cm_sh": _max_in_circle(z_maps["PCA_res_lit"], swath_w13, sr, sc, GPS_RADIUS_50_PX),
            "Z_B1_raw_100cm_sh": _max_in_circle(z_maps["B1_w13_raw"], swath_w13, sr, sc, GPS_RADIUS_100_PX),
            "Z_RX_100cm_sh": _max_in_circle(z_maps["R_LRX_lit"], swath_w13, sr, sc, GPS_RADIUS_100_PX),
            "Z_PCA_100cm_sh": _max_in_circle(z_maps["PCA_res_lit"], swath_w13, sr, sc, GPS_RADIUS_100_PX),
            "Z_B1_raw_50cm_unsh": _max_in_circle(z_maps["B1_w13_raw"], swath_w13, ur, uc, GPS_RADIUS_50_PX),
            "Z_RX_50cm_unsh": _max_in_circle(z_maps["R_LRX_lit"], swath_w13, ur, uc, GPS_RADIUS_50_PX),
            "Z_PCA_50cm_unsh": _max_in_circle(z_maps["PCA_res_lit"], swath_w13, ur, uc, GPS_RADIUS_50_PX),
            "Nearest_U_ID": nearest_u["ID"],
            "Dist_Nearest_U_Shifted_cm": float(d_sh[idx_u]),
            "Dist_Nearest_U_Unshifted_cm": float(d_unsh[idx_u]),
        }
        audit_rows.append(rec)

    return audit_rows


# =============================================================================
# FIGURES (300 DPI PNG)
# =============================================================================
def plot_figC1_raw_comparable_roc(roc_pkg: dict, out_path: Path) -> None:
    """Fig C1: 2x2 ROC grid comparing raw B1_w13_fullbar, R_LRX_lit, PCA_res_lit."""
    res = roc_pkg["results"]
    colors = {
        "B1_w13_raw": "#0072B2",
        "LRX_std": "#E31A1C",
        "PCA_res_std": "#2D3748",
        "R_LRX_lit": "#FB9A99",
        "PCA_res_lit": "#999999",
        "LRX_std_max13": "#E31A1C",
        "PCA_res_std_max13": "#2D3748",
        "R_LRX_max13": "#FB9A99",
        "PCA_res_max13": "#999999",
    }
    labels_short = {
        "B1_w13_raw": "B1_w13_raw (13×13)",
        "LRX_std": "LRX_std (3×3)",
        "PCA_res_std": "PCA_res_std (3×3)",
        "R_LRX_lit": "R_LRX_lit (3×3)",
        "PCA_res_lit": "PCA_res_lit (3×3)",
        "LRX_std_max13": "LRX_std (13×13 max)",
        "PCA_res_std_max13": "PCA_res_std (13×13 max)",
        "R_LRX_max13": "R_LRX_lit (13×13 max)",
        "PCA_res_max13": "PCA_res_lit (13×13 max)",
    }

    panels = [
        ("Full_Unfiltered", ("N15_Confirmed", "N19_All_Identified"), "(a) Full-Strip Unfiltered $H_0$ (Incl. Veg Glints)"),
        ("Non_Veg_Glint", ("N15_Confirmed", "N19_All_Identified"), "(b) Non-Veg-Glint $H_0$ (Excl. Sat≥0.995 & NDVI>0.55)"),
        ("Dirt_Only", ("N14_Dirt",), "(c) Pure Dirt-Only $H_0$ (N = 14 Dirt Targets: T1–T9, L1–L5)"),
        ("Matched_13x13_Full", ("N15_Confirmed", "N19_All_Identified"), "(d) Matched 13×13 Spatial Footprint ROC (Full-Strip $H_0$)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.4), constrained_layout=True)
    for idx, (rkey, ckeys, title) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]
        for dn, cdict in res[rkey].items():
            clr = colors[dn]
            for ci, ck in enumerate(ckeys):
                r = cdict[ck]
                ls = "-" if ci == 0 else "--"
                lw = 2.3 if (dn == "B1_w13_raw" and ci == 0) else (1.9 if ci == 0 else 1.4)
                alpha = 0.96 if ci == 0 else 0.72
                ctag = "N=15" if ck == "N15_Confirmed" else ("N=19" if ck == "N19_All_Identified" else "N=14")
                lbl = f"{labels_short[dn]} [{ctag}] pAUC1%={r['pauc_1p0']:.3f}"
                ax.step(r["pfa_grid"], r["pd_grid"], where="post", color=clr, ls=ls, lw=lw, alpha=alpha, label=lbl)

        ax.set_xscale("log")
        ax.set_xlim(1e-5, 1e-1)
        ax.set_ylim(-0.02, 1.04)
        ax.grid(True, which="both", alpha=0.25)
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.set_xlabel("Pixel $P_{FA,\\mathrm{upper}}$", fontsize=9.5)
        ax.set_ylabel("Object Detection Probability $P_D$", fontsize=9.5)
        ax.legend(fontsize=7.6, loc="lower right", framealpha=0.92)

    fig.suptitle(
        "Raw Unfiltered Detector ROC Comparisons: B1_w13_fullbar vs. R_LRX_lit vs. PCA_res_lit",
        fontsize=12.8, fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_figC2_feature_characterization(
    feat_rows: list[dict],
    archetype_chips: dict[str, dict],
    corr_summary: dict,
    out_path: Path,
) -> None:
    """
    Fig C2:
      Top    — 6-object x 4-column 35x35 cm spatial response alignment
               (RGB, raw B1_w13, R_LRX_lit, PCA_res_lit)
      Bottom — Spearman correlation heatmap + key physical descriptor scatter plots
    """
    fig = plt.figure(figsize=(18.5, 19.5), constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[2.35, 1.0], hspace=0.14)

    # Top: 6 x 4 spatial response chips
    top_gs = outer[0].subgridspec(len(ARCHETYPE_IDS), 4, wspace=0.08, hspace=0.18)
    col_titles = ["True-Color RGB (35×35 cm)", "Raw B1_w13_fullbar (norm)", "Raw R_LRX_lit (norm)", "Raw PCA_res_lit (norm)"]
    det_keys = ["B1_w13_raw", "R_LRX_lit", "PCA_res_lit"]

    feat_by_id = {r["ID"]: r for r in feat_rows}
    ext = [-CHIP_HALF_PX, CHIP_HALF_PX, CHIP_HALF_PX, -CHIP_HALF_PX]

    for ri, oid in enumerate(ARCHETYPE_IDS):
        ch = archetype_chips[oid]
        fr = feat_by_id[oid]
        # Col 0: RGB + saturation outline
        ax0 = fig.add_subplot(top_gs[ri, 0])
        ax0.imshow(ch["rgb"], extent=ext)
        if np.any(ch["sat"]):
            ys_s, xs_s = np.nonzero(ch["sat"])
            ax0.scatter(xs_s - CHIP_HALF_PX, ys_s - CHIP_HALF_PX, s=6, c="#00E5FF", marker=".", alpha=0.85)
        ax0.axhline(0, color="white", lw=0.6, ls=":", alpha=0.7)
        ax0.axvline(0, color="white", lw=0.6, ls=":", alpha=0.7)
        tag = f"{oid} ({fr['Group'].replace('_', ' ')})\nSAM={fr['SAM_deg']:.1f}° | ΔAlb={fr['Albedo_Contrast']:.2f}"
        if fr["Sat_Flag"]:
            tag += " | SAT"
        if fr["Shadow_Flag"]:
            tag += " | SHAD"
        ax0.set_ylabel(tag, fontsize=8.2, fontweight="bold")
        if ri == 0:
            ax0.set_title(col_titles[0], fontsize=9.8, fontweight="bold")
        ax0.set_xticks([-10, 0, 10])
        ax0.set_yticks([-10, 0, 10])
        ax0.tick_params(labelsize=7.0)

        # Cols 1-3: Normalized detector heatmaps
        for ci, dk in enumerate(det_keys, start=1):
            ax = fig.add_subplot(top_gs[ri, ci])
            arr = ch[dk].astype(np.float64)
            finite = np.isfinite(arr)
            if np.any(finite):
                lo = float(np.nanpercentile(arr, 5.0))
                hi = max(float(np.nanmax(arr)), lo + 1e-6)
                norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
            else:
                norm = np.zeros_like(arr)
            ax.imshow(norm, cmap="inferno", vmin=0.0, vmax=1.0, extent=ext)
            zpk, pdr, pdc = ch["peaks"][dk]
            ax.scatter([pdc], [pdr], s=65, marker="+", color="#00E5FF", lw=1.8, zorder=6)
            ax.axhline(0, color="white", lw=0.5, ls=":", alpha=0.55)
            ax.axvline(0, color="white", lw=0.5, ls=":", alpha=0.55)
            ax.text(
                0.03, 0.96, f"Z={zpk:.1f} ({pdr:+d},{pdc:+d})",
                transform=ax.transAxes, va="top", ha="left",
                color="white", fontsize=7.6, fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=1.0),
            )
            if ri == 0:
                ax.set_title(col_titles[ci], fontsize=9.8, fontweight="bold")
            ax.set_xticks([-10, 0, 10])
            ax.set_yticks([-10, 0, 10])
            ax.tick_params(labelsize=7.0)

    # Bottom: Left = Spearman correlation heatmap, Right = 3 scatter plots
    bot_gs = outer[1].subgridspec(1, 4, width_ratios=[1.65, 1.0, 1.0, 1.0], wspace=0.22)

    ax_hm = fig.add_subplot(bot_gs[0, 0])
    rho = corr_summary["rho"]
    pval = corr_summary["pval"]
    im = ax_hm.imshow(rho, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    ax_hm.set_yticks(range(len(corr_summary["detectors"])))
    ax_hm.set_yticklabels([d[1] for d in corr_summary["detectors"]], fontsize=9.0, fontweight="bold")
    ax_hm.set_xticks(range(len(corr_summary["descriptors"])))
    ax_hm.set_xticklabels([d[1] for d in corr_summary["descriptors"]], fontsize=8.0)
    for i in range(rho.shape[0]):
        for j in range(rho.shape[1]):
            star = "*" if pval[i, j] < 0.05 else ""
            txt_clr = "white" if abs(rho[i, j]) > 0.55 else "black"
            ax_hm.text(j, i, f"{rho[i, j]:+.2f}{star}", ha="center", va="center", color=txt_clr, fontsize=8.2, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.03)
    cbar.set_label("Spearman ρ (N=19)", fontsize=8.2)
    ax_hm.set_title("Spearman Rank Correlation (* p < 0.05)", fontsize=10.0, fontweight="bold")

    # 3 Scatter plots: SAM_deg, Albedo_Contrast, SWIR_Share_pct vs rank-normalized Z (or log1p(max(Z,0)))
    scatter_specs = [
        ("SAM_deg", "Spectral Angle SAM (deg)"),
        ("Albedo_Contrast", "Albedo Contrast |ΔRefl|"),
        ("Bg_Clutter_V3EM", "Local Clutter Vol_5^3EM(Ω)"),
    ]
    det_plot_cfg = [
        ("Z_B1_raw", "B1_w13_raw", "#0072B2", "o"),
        ("Z_RX", "R_LRX_lit", "#E31A1C", "^"),
        ("Z_PCA", "PCA_res_lit", "#333333", "s"),
    ]
    for si, (xcol, xlabel) in enumerate(scatter_specs):
        ax_s = fig.add_subplot(bot_gs[0, si + 1])
        xvals = np.asarray([r[xcol] for r in feat_rows], dtype=np.float64)
        for dcol, dname, clr, mk in det_plot_cfg:
            zvals = np.asarray([r[dcol] for r in feat_rows], dtype=np.float64)
            # Rank-normalize within each detector [0, 1] so B1, RX, PCA sit on one comparable vertical axis
            rk = stats.rankdata(zvals) / float(len(zvals))
            ax_s.scatter(xvals, rk, c=clr, marker=mk, s=42, alpha=0.82, label=dname)
        # Annotate L5 and T2 on B1_w13_raw points
        z_b1_all = np.asarray([r["Z_B1_raw"] for r in feat_rows], dtype=np.float64)
        rk_b1 = stats.rankdata(z_b1_all) / float(len(z_b1_all))
        for idx_o, r in enumerate(feat_rows):
            if r["ID"] in ("L5", "T2", "BC1", "BU4"):
                ax_s.annotate(
                    r["ID"], (xvals[idx_o], rk_b1[idx_o]),
                    xytext=(4, 3), textcoords="offset points", fontsize=7.2, color="#0072B2", fontweight="bold",
                )
        ax_s.set_xlabel(xlabel, fontsize=8.8)
        ax_s.set_ylabel("Within-Detector Rank Percentile" if si == 0 else "", fontsize=8.5)
        ax_s.set_ylim(-0.04, 1.08)
        ax_s.grid(True, alpha=0.25)
        ax_s.set_title(f"Detector Sensitivity vs. {xlabel.split('(')[0].strip()}", fontsize=9.2, fontweight="bold")
        if si == 2:
            ax_s.legend(fontsize=7.6, loc="lower right", framealpha=0.9)

    fig.suptitle(
        "Physical Feature-Response Characterization Across 19 Verified Objects (Raw Unfiltered Detectors)",
        fontsize=13.0, fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_figC3_unreliable_gps_map(
    rgb_full: np.ndarray,
    audit_rows: list[dict],
    med_dr: float,
    med_dc: float,
    out_path: Path,
) -> None:
    """
    Fig C3:
      Top 2 rows — Panoramic RGB flight strip overlay of projected GPS reference
                   points (colored by category) with a clear warning banner:
                   "UNRELIABLE GPS REFERENCE — SOME OBJECTS MOVED"
      Bottom row — Summary grouped bar charts of raw detector response (Z >= 3.0)
                   across cover classes (C / PC / DC) and PFM-1 color (Green / Brown).
    """
    H, W, _ = rgb_full.shape
    rgb_rot = np.transpose(rgb_full[:, ::-1, :], (1, 0, 2))  # (665, 7706, 3)
    split_x = H // 2

    cat_style = {
        "PFM1_Green": ("#00E676", "o", "PFM1_Green"),
        "PFM1_Brown": ("#FF9100", "o", "PFM1_Brown"),
        "R4_Large_UXO": ("#00E5FF", "s", "R4_Large_UXO"),
        "False_Alarm_Object": ("#FF1744", "^", "False_Alarm_Object"),
        "Cal_Panel": ("#FFFFFF", "D", "Cal_Panel"),
        "Region_Corner": ("#B0BEC5", "P", "Region_Corner"),
    }

    fig = plt.figure(figsize=(22.0, 14.2), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.05, 0.95], hspace=0.22, wspace=0.16)

    # Panoramic North & South strips
    segments = [
        (0, split_x, f"North Half: Along-Track x = 0.00 – {split_x / 100.0:.2f} m (Shifted by R4 median Δr={med_dr:+.1f}, Δc={med_dc:+.1f} cm)"),
        (split_x, H, f"South Half: Along-Track x = {split_x / 100.0:.2f} – {H / 100.0:.2f} m"),
    ]
    for si, (x0, x1, title) in enumerate(segments):
        ax = fig.add_subplot(gs[si, :])
        ax.imshow(rgb_rot[:, x0:x1, :], extent=[x0 / 100.0, x1 / 100.0, W / 100.0, 0.0], aspect="auto")
        ax.set_title(title, fontsize=10.2, fontweight="bold", loc="left")
        ax.set_xlabel("Along-Track User x (m)", fontsize=9.0)
        ax.set_ylabel("Cross-Track User y (m)", fontsize=9.0)

        for r in audit_rows:
            ux = r["User_x_shifted"]
            uy = r["User_y_shifted"]
            if not (x0 <= ux < x1):
                continue
            clr, mk, _ = cat_style.get(r["category"], ("#FFFF00", "o", r["category"]))
            ax.scatter(
                [ux / 100.0], [uy / 100.0],
                s=72, marker=mk, facecolor="none", edgecolor=clr, lw=1.9, zorder=8,
            )
            if r["cover_flag"] in ("C", "PC", "DC"):
                ax.text(
                    ux / 100.0 + 0.14, np.clip(uy / 100.0 - 0.16, 0.25, W / 100.0 - 0.25),
                    r["cover_flag"], color=clr, fontsize=6.5, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.60, edgecolor="none", pad=0.4), zorder=9,
                )

        if si == 0:
            handles = [
                Line2D([0], [0], marker=mk, color="w", markerfacecolor="none", markeredgecolor=clr, ms=8, lw=0, mew=1.9, label=lbl)
                for clr, mk, lbl in cat_style.values()
            ]
            ax.legend(handles=handles, loc="upper right", ncol=5, fontsize=8.2, framealpha=0.88)

    # Bottom Left: Detector hit rate (Z >= 3.0 within 50 cm & 100 cm) by Cover Class (C vs PC vs DC)
    ax_cov = fig.add_subplot(gs[2, 0])
    cov_classes = ["C", "PC", "DC"]
    det_bars = [
        ("Z_B1_raw_50cm_sh", "B1_w13_raw (50cm)", "#0072B2", 1.0),
        ("Z_RX_50cm_sh", "R_LRX_lit (50cm)", "#E31A1C", 1.0),
        ("Z_PCA_50cm_sh", "PCA_res_lit (50cm)", "#444444", 1.0),
        ("Z_B1_raw_100cm_sh", "B1_w13_raw (100cm)", "#56B4E9", 0.85),
    ]
    x_pos = np.arange(len(cov_classes), dtype=np.float64)
    bw = 0.18
    cov_counts = []
    for ci, cv in enumerate(cov_classes):
        sub = [r for r in audit_rows if r["cover_flag"] == cv and r["category"] != "Cal_Panel"]
        cov_counts.append(len(sub))
    for bi, (colk, lbl, clr, alp) in enumerate(det_bars):
        rates = []
        for cv in cov_classes:
            sub = [r for r in audit_rows if r["cover_flag"] == cv and r["category"] != "Cal_Panel"]
            if not sub:
                rates.append(0.0)
            else:
                hits = sum(1 for r in sub if np.isfinite(r[colk]) and r[colk] >= DET_Z_THRESH)
                rates.append(100.0 * hits / float(len(sub)))
        bars = ax_cov.bar(x_pos + (bi - 1.5) * bw, rates, width=bw, color=clr, alpha=alp, label=lbl)
        for b, val in zip(bars, rates):
            ax_cov.text(b.get_x() + b.get_width() / 2.0, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.3)
    ax_cov.set_xticks(x_pos)
    ax_cov.set_xticklabels([f"{cv}\n(n={n})" for cv, n in zip(cov_classes, cov_counts)], fontsize=9.0, fontweight="bold")
    ax_cov.set_ylim(0, 115)
    ax_cov.set_ylabel(f"Fraction with Raw Peak Z ≥ {DET_Z_THRESH:.1f} (%)", fontsize=9.0)
    ax_cov.set_title("Raw Detector Response by Cover Class (Excl. Cal Panels)", fontsize=10.2, fontweight="bold")
    ax_cov.grid(True, axis="y", alpha=0.25)
    ax_cov.legend(fontsize=7.8, loc="upper right", framealpha=0.9)

    # Bottom Right: Detector hit rate (Z >= 3.0) for PFM1_Green vs PFM1_Brown vs False_Alarm_Object
    ax_col = fig.add_subplot(gs[2, 1])
    cat_classes = ["PFM1_Green", "PFM1_Brown", "False_Alarm_Object"]
    x_pos2 = np.arange(len(cat_classes), dtype=np.float64)
    cat_counts = [sum(1 for r in audit_rows if r["category"] == cc) for cc in cat_classes]
    for bi, (colk, lbl, clr, alp) in enumerate(det_bars):
        rates = []
        for cc in cat_classes:
            sub = [r for r in audit_rows if r["category"] == cc]
            if not sub:
                rates.append(0.0)
            else:
                hits = sum(1 for r in sub if np.isfinite(r[colk]) and r[colk] >= DET_Z_THRESH)
                rates.append(100.0 * hits / float(len(sub)))
        bars = ax_col.bar(x_pos2 + (bi - 1.5) * bw, rates, width=bw, color=clr, alpha=alp, label=lbl)
        for b, val in zip(bars, rates):
            ax_col.text(b.get_x() + b.get_width() / 2.0, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.3)
    ax_col.set_xticks(x_pos2)
    ax_col.set_xticklabels([f"{cc}\n(n={n})" for cc, n in zip(cat_classes, cat_counts)], fontsize=8.8, fontweight="bold")
    ax_col.set_ylim(0, 115)
    ax_col.set_ylabel(f"Fraction with Raw Peak Z ≥ {DET_Z_THRESH:.1f} (%)", fontsize=9.0)
    ax_col.set_title("Raw Detector Response: PFM1_Green vs. PFM1_Brown vs. False Alarms", fontsize=10.2, fontweight="bold")
    ax_col.grid(True, axis="y", alpha=0.25)
    ax_col.legend(fontsize=7.8, loc="upper right", framealpha=0.9)

    # Prominent warning banner
    fig.suptitle(
        "UNRELIABLE GPS REFERENCE — SOME OBJECTS MOVED  |  Full-Strip Projected GPS Audit vs. Raw Detectors",
        fontsize=13.5, fontweight="bold", color="#FFFFFF",
        bbox=dict(facecolor="#B71C1C", edgecolor="#FFD600", lw=2.2, pad=6.0),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
def main() -> None:
    t0_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tee = TeeLogger(OUT_LOG_TXT)
    sys.stdout = tee
    try:
        print("=" * 118)
        print("Subtask C: Raw Unfiltered ROC, Physical Feature Characterization & Unreliable GPS Reference Audit")
        print("=" * 118)
        for req_p in (H5_PATH, OUT_W13_H5, EXISTING_FULLSTRIP_H5, STANDARD_BASELINES_H5, GPS_XLSX_PATH, STEPB_CANDIDATE_CSV):
            if not req_p.exists():
                raise FileNotFoundError(f"Required read-only input not found: {req_p}")

        # 1. Load precomputed HDF5 layers strictly read-only
        t_ld = time.perf_counter()
        with h5py.File(OUT_W13_H5, "r") as hf13:
            b1_raw = hf13["maps/B1_w13_fullbar"][:]
            vol_omega_w13 = hf13["maps/Vol_Omega_w13_fullbar"][:]
            swath_w13 = hf13["masks/swath_eroded_w13"][:] == 1

        with h5py.File(EXISTING_FULLSTRIP_H5, "r") as hf_ref:
            rx_lit = hf_ref["maps/R_LRX_lit"][:]
            pca_lit = hf_ref["maps/PCA_res_lit"][:]
            regime_mask = hf_ref["masks/regime_mask"][:]
            sat_bool = hf_ref["masks/saturation_mask"][:] == 1
            ndvi = hf_ref["masks/ndvi"][:]
            rgb_full = hf_ref["masks/truecolor_rgb"][:]

        std_bl = load_standard_baselines(STANDARD_BASELINES_H5, include_lw=False)
        lrx_std = std_bl["LRX_std"]
        pca_res_std = std_bl["PCA_res_std"]

        H, W = swath_w13.shape
        if W != FULL_STRIP_WIDTH:
            raise ValueError(f"Expected strip width {FULL_STRIP_WIDTH}, got {W}.")
        print(f"Loaded HDF5 layers ({H} x {W}) in {time.perf_counter() - t_ld:.2f}s")

        # 2. Build cohorts & H0 masks
        registry = build_object_registry(W)
        cohorts, cal_excl, tgt_excl, h0_full = build_cohorts_and_masks(registry, swath_w13)
        veg_glint_px = sat_bool & np.isfinite(ndvi) & (ndvi > VEG_GLINT_NDVI_THRESH)
        h0_nonglint = h0_full & (~veg_glint_px)
        h0_dirt, dirt_regime_val = identify_dirt_h0_mask(regime_mask, h0_full, registry)

        print(
            f"H0 Pixel Counts | Full Unfiltered: {int(h0_full.sum()):,} | "
            f"Non-Veg-Glint: {int(h0_nonglint.sum()):,} (excl {int((h0_full & veg_glint_px).sum()):,} glint px) | "
            f"Dirt-Only (regime={dirt_regime_val}): {int(h0_dirt.sum()):,}"
        )

        # 3. Standardize raw unfiltered maps on clean non-saturated H0
        z_maps: dict[str, np.ndarray] = {}
        for name, raw_arr in (
            ("B1_w13_raw", b1_raw),
            ("LRX_std", lrx_std),
            ("PCA_res_std", pca_res_std),
            ("R_LRX_lit", rx_lit),
            ("PCA_res_lit", pca_lit),
        ):
            zm, med, iqr = standardize_map_h0(raw_arr, h0_full, sat_bool)
            z_maps[name] = zm
            print(f"Standardized {name:12s} | H0_nonsat median = {med:.6g}, IQR = {iqr:.6g}")

        # 4. PART 1: Fair Raw Unfiltered ROC Comparisons
        t_p1 = time.perf_counter()
        roc_pkg = run_part1_raw_roc(z_maps, swath_w13, h0_full, h0_nonglint, h0_dirt, cohorts)
        print(f"\n--- PART 1: RAW UNFILTERED ROC pAUC SUMMARY ({time.perf_counter() - t_p1:.2f}s) ---")
        print(f"{'Regime':24s} | {'Detector':15s} | {'Cohort':18s} | {'pAUC<=0.1%':>10s} | {'pAUC<=1.0%':>10s} | {'pAUC<=5.0%':>10s}")
        print("-" * 102)
        for rname, ddict in roc_pkg["results"].items():
            for dn, cdict in ddict.items():
                for ckey, rv in cdict.items():
                    print(
                        f"{rname:24s} | {dn:15s} | {ckey:18s} | "
                        f"{rv['pauc_0p1']:10.4f} | {rv['pauc_1p0']:10.4f} | {rv['pauc_5p0']:10.4f}"
                    )

        # 5. PART 2: Feature-Response Characterization Around 19 Known Objects
        t_p2 = time.perf_counter()
        meta = inspect_h5_metadata(H5_PATH)
        if int(meta["n_bands"]) != EXPECTED_CLEAN_BANDS:
            raise RuntimeError(f"Expected {EXPECTED_CLEAN_BANDS} retained bands, got {meta['n_bands']}.")
        feat_rows, archetype_chips, corr_summary = characterize_19_objects(
            H5_PATH, meta, cohorts["N19_All_Identified"], z_maps, vol_omega_w13, sat_bool, rgb_full, roc_pkg["peaks_all"]
        )
        print(f"\n--- PART 2: 19-OBJECT PHYSICAL FEATURE CHARACTERIZATION ({time.perf_counter() - t_p2:.2f}s) ---")
        print(
            f"{'ID':4s} | {'Group':17s} | {'Z_B1':>6s} | {'Z_RX':>7s} | {'Z_PCA':>7s} | "
            f"{'ΔAlb':>5s} | {'SAM°':>5s} | {'SWIR%':>5s} | {'Sat':>3s} | {'Shd':>3s} | {'V3EM':>8s} | {'Area':>4s}"
        )
        print("-" * 106)
        for r in feat_rows:
            print(
                f"{r['ID']:4s} | {r['Group']:17s} | {r['Z_B1_raw']:6.2f} | {r['Z_RX']:7.1f} | {r['Z_PCA']:7.1f} | "
                f"{r['Albedo_Contrast']:5.3f} | {r['SAM_deg']:5.1f} | {r['SWIR_Share_pct']:5.1f} | "
                f"{r['Sat_Flag']:3d} | {r['Shadow_Flag']:3d} | {r['Bg_Clutter_V3EM']:8.2e} | {r['Footprint_Area_px']:4d}"
            )

        print("\n--- SPEARMAN RANK CORRELATIONS (rho / p-value) & NORMALIZED SENSITIVITY ---")
        descs = corr_summary["descriptors"]
        hdr = f"{'Detector':12s} | " + " | ".join(f"{d[0][:11]:>11s}" for d in descs)
        print(hdr)
        print("-" * len(hdr))
        for di, (_, dname) in enumerate(corr_summary["detectors"]):
            rho_s = " | ".join(f"{corr_summary['rho'][di, fi]:+11.3f}" for fi in range(len(descs)))
            pv_s = " | ".join(f"p={corr_summary['pval'][di, fi]:9.3f}" for fi in range(len(descs)))
            rs_s = " | ".join(f"{100.0 * corr_summary['rel_sens'][di, fi]:10.1f}%" for fi in range(len(descs)))
            print(f"{dname:12s} | {rho_s}")
            print(f"{'  (p-val)':12s} | {pv_s}")
            print(f"{'  (rel %)':12s} | {rs_s}")

        # Export feature characterization CSV
        feat_fields = [
            "ID", "Group", "H5_r", "H5_c", "User_x", "User_y",
            "Z_B1_raw", "Z_RX", "Z_PCA", "Albedo_Obj", "Albedo_Bg", "Albedo_Contrast",
            "SAM_deg", "SWIR_Share_pct", "Max_Refl", "Sat_Flag", "Vis_Refl", "Shadow_Flag",
            "Bg_Clutter_V3EM", "Footprint_Area_px", "Peak_B1_on_Sat", "Peak_RX_on_Sat", "Peak_PCA_on_Sat",
        ]
        with open(OUT_FEAT_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=feat_fields)
            w.writeheader()
            for r in feat_rows:
                w.writerow({k: r[k] for k in feat_fields})

        # 6. PART 3: Unreliable GPS Reference Projection, R4 Calibration & Full-Strip Audit
        t_p3 = time.perf_counter()
        gt, sref_str = read_hyspex_geotransform(H5_PATH)
        print(f"\n--- PART 3: UNRELIABLE GPS REFERENCE PROJECTION & AUDIT ---")
        print(f"HySpex GeoTransform : {gt.tolist()}")
        print(f"HySpex spatial_ref  : {sref_str[:160]}...")
        print("Sign verification   : GT[1] > 0 (Easting increases with H5_c), GT[5] < 0 (Northing decreases with H5_r)")

        gps_df = load_and_project_gps_excel(GPS_XLSX_PATH, gt, W)
        print("GPS Category Counts :", gps_df["category"].value_counts().to_dict())
        print("GPS Cover Counts    :", gps_df["cover_flag"].value_counts().to_dict())

        cal_rows, med_dr, med_dc = run_r4_calibration_check(gps_df, registry)
        print(f"\n--- R4 ALIGNMENT CALIBRATION CHECK (Median Shift: Δrow={med_dr:+.2f} cm, Δcol={med_dc:+.2f} cm) ---")
        print(
            f"{'Group':14s} | {'GPS Label':24s} | {'VerID':9s} | {'Δrow(cm)':>9s} | {'Δcol(cm)':>9s} | "
            f"{'RawDist':>8s} | {'PostShift':>9s} | Status"
        )
        print("-" * 108)
        for cr in sorted(cal_rows, key=lambda x: (x["r4_group"], x["verified_id"])):
            print(
                f"{cr['r4_group']:14s} | {cr['gps_label']:24s} | {cr['verified_id']:9s} | "
                f"{cr['dr_px']:+9.1f} | {cr['dc_px']:+9.1f} | {cr['raw_dist_cm']:8.1f} | "
                f"{cr['post_shift_res_cm']:9.1f} | {cr['status']}"
            )

        u_cands = load_tier2_u_candidates(STEPB_CANDIDATE_CSV)
        audit_rows = audit_in_swath_gps_points(gps_df, swath_w13, z_maps, u_cands, med_dr, med_dc)
        print(
            f"\nIn-Swath GPS Reference Points: {len(audit_rows)} / {len(gps_df)} "
            f"(computed in {time.perf_counter() - t_p3:.2f}s)"
        )

        # Print summary by category & cover class
        print(f"{'Group':20s} | {'N':>4s} | {'B1>=3(50cm)':>11s} | {'RX>=3(50cm)':>11s} | {'PCA>=3(50cm)':>12s} | {'B1>=3(100cm)':>12s}")
        print("-" * 82)
        for cat in ("PFM1_Green", "PFM1_Brown", "R4_Large_UXO", "False_Alarm_Object", "Cal_Panel", "Region_Corner"):
            sub = [r for r in audit_rows if r["category"] == cat]
            if not sub:
                continue
            b50 = sum(1 for r in sub if np.isfinite(r["Z_B1_raw_50cm_sh"]) and r["Z_B1_raw_50cm_sh"] >= DET_Z_THRESH)
            r50 = sum(1 for r in sub if np.isfinite(r["Z_RX_50cm_sh"]) and r["Z_RX_50cm_sh"] >= DET_Z_THRESH)
            p50 = sum(1 for r in sub if np.isfinite(r["Z_PCA_50cm_sh"]) and r["Z_PCA_50cm_sh"] >= DET_Z_THRESH)
            b100 = sum(1 for r in sub if np.isfinite(r["Z_B1_raw_100cm_sh"]) and r["Z_B1_raw_100cm_sh"] >= DET_Z_THRESH)
            print(f"{cat:20s} | {len(sub):4d} | {b50:11d} | {r50:11d} | {p50:12d} | {b100:12d}")

        # Export GPS audit CSV
        if audit_rows:
            gps_fields = list(audit_rows[0].keys())
            with open(OUT_GPS_CSV, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=gps_fields)
                w.writeheader()
                for r in audit_rows:
                    fmt = dict(r)
                    for k, v in r.items():
                        if isinstance(v, float):
                            fmt[k] = f"{v:.4f}" if np.isfinite(v) else "NaN"
                    w.writerow(fmt)

        # 7. Generate all 3 300 DPI PNG figures
        t_fig = time.perf_counter()
        plot_figC1_raw_comparable_roc(roc_pkg, OUT_FIG_C1)
        plot_figC2_feature_characterization(feat_rows, archetype_chips, corr_summary, OUT_FIG_C2)
        plot_figC3_unreliable_gps_map(rgb_full, audit_rows, med_dr, med_dc, OUT_FIG_C3)
        print(f"\nGenerated 3 figures (300 DPI) in {time.perf_counter() - t_fig:.2f}s:")
        for fp in (OUT_FIG_C1, OUT_FIG_C2, OUT_FIG_C3):
            print(f"  - {fp} ({fp.stat().st_size / 1024:.1f} KB)")
        print(f"Exported GPS Audit CSV : {OUT_GPS_CSV} ({len(audit_rows)} rows)")
        print(f"Exported Features CSV  : {OUT_FEAT_CSV} ({len(feat_rows)} rows)")
        print(f"Total Subtask C time   : {time.perf_counter() - t0_all:.2f}s")
    finally:
        sys.stdout = tee._terminal
        tee.close()


if __name__ == "__main__":
    main()
