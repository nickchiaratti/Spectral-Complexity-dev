"""
3-Way Unknown Anomaly Contrast & Forensic Triage (Read-Only, 319-Band HySpex)
=============================================================================
Contrasts unknown clusters flagged by `ArchC_g7_dD24_n8` against `R_LRX_lit`
and `PCA_res_lit` across the full 7,706 x 665 319-band HySpex strip.

ZERO GPU RECOMPUTE:
  Reads ONLY precomputed full-strip HDF5 caches and small local spectral slabs
  around the 19 verified targets and the merged unknown cluster peaks.

Outputs saved under:
    spectral_complexity_tests/annular_volume/archC_methodology/fullstrip_roc/unknown_forensics/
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
import numpy as np
from scipy import ndimage

ARCHC_DIR = Path(__file__).resolve().parent
ANNULAR_DIR = ARCHC_DIR.parent
for _p in (ARCHC_DIR, ANNULAR_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_archB1_3em_fullstrip import (
    DIRT_R_NORTH,
    DIRT_R_SOUTH,
    H5_PATH as RAW_H5_PATH,
    inspect_h5_metadata,
    load_rows_scaled,
)
from standard_baselines_319b import (
    DEFAULT_OUT_H5 as STANDARD_BASELINES_H5,
    load_standard_baselines,
)
from stepA_fullstrip_w13_and_target_audit import (
    EXISTING_FULLSTRIP_H5,
    OUT_W13_H5,
    TeeLogger,
    build_object_registry,
)
from stepB_fullstrip_roc_and_test_lead_package import (
    IN_SHADOW_VIS_THRESH,
    MIN_AREA_RAW_PX,
    NMS_RADIUS_PX,
    SAT_REFL_THRESH,
    VEG_GLINT_NDVI_THRESH,
    build_cohorts_and_masks,
)
from run_archC_fullstrip_roc_benchmark import (
    CACHE_H5 as ARCHC_CACHE_H5,
    PX_AREA_M2,
    extract_target_peaks_physical,
)
from stepC_raw_roc_feature_characterization_and_gps_ref import (
    GPS_XLSX_PATH,
    load_and_project_gps_excel,
    read_hyspex_geotransform,
    run_r4_calibration_check,
)


# =============================================================================
# PATHS & ANALYSIS CONSTANTS
# =============================================================================
OUT_DIR: Path = ARCHC_DIR / "fullstrip_roc" / "unknown_forensics"
OUT_LOG_TXT: Path = OUT_DIR / "unknown_forensics_summary.txt"
OUT_MASTER_CSV: Path = OUT_DIR / "unknown_3way_master_catalog.csv"
OUT_GPS11_CSV: Path = OUT_DIR / "unknown_gps11_unverified_audit.csv"
OUT_SUMMARY_CSV: Path = OUT_DIR / "unknown_forensic_summary_table.csv"

DET_NAMES: tuple[str, ...] = ("ArchC_g7_dD24_n8", "LRX_std", "PCA_res_std")
DET_LABELS: dict[str, str] = {
    "ArchC_g7_dD24_n8": "ArchC g7 ΔD24 n*=8",
    "LRX_std": "LRX_std (319b)",
    "PCA_res_std": "PCA_res_std (319b)",
}

TOP_K: int = 100
ASSOC_RADIUS_PX: float = 15.0          # 15 cm cluster-association radius
CHIP_HALF_PX: int = 20                 # 41x41 cm display & morphology chip
BG_INNER_PX: int = 13                  # 27x27 inner exclusion
BG_OUTER_PX: int = 24                  # 49x49 outer annulus boundary
SWIR_SPLIT_NM: float = 1000.0
GPS_MATCH_50_CM: float = 50.0
GPS_MATCH_100_CM: float = 100.0

VENN_ORDER: tuple[str, ...] = (
    "ALL_3",
    "ArchC_only",
    "ArchC_and_RX",
    "ArchC_and_PCA",
    "RX_and_PCA",
    "RX_only",
    "PCA_only",
)

FORENSIC_CLASSES: tuple[str, ...] = (
    "1_GPS_Ref_Match",
    "2_Probable_ManMade_Object",
    "3_Veg_Specular_Glint",
    "4_Natural_Veg_Or_ShadowEdge",
    "5_Soil_Micro_Or_BrightnessClutter",
)

FORENSIC_COLORS: dict[str, str] = {
    "1_GPS_Ref_Match": "#00B894",
    "2_Probable_ManMade_Object": "#1D4E89",
    "3_Veg_Specular_Glint": "#E67E22",
    "4_Natural_Veg_Or_ShadowEdge": "#2E8B57",
    "5_Soil_Micro_Or_BrightnessClutter": "#718096",
}


# =============================================================================
# 1. CLUSTER EXTRACTION (8-CONNECTED + 15 PX NMS) & EXACT P_FA RANKING
# =============================================================================
def extract_clusters_at_threshold(
    raw_map: np.ndarray,
    h0_mask: np.ndarray,
    veg_glint_px: np.ndarray,
    tau: float,
    min_area: int = MIN_AREA_RAW_PX,
    nms_radius: int = NMS_RADIUS_PX,
) -> list[dict]:
    """
    Extract 8-connected clusters above `tau` on `h0_mask`, filter by `min_area`,
    and apply greedy Euclidean NMS with `nms_radius`.
    """
    active = h0_mask & np.isfinite(raw_map) & (raw_map >= tau)
    if not np.any(active):
        return []

    lbl, n_cc = ndimage.label(active, structure=np.ones((3, 3), dtype=np.int8))
    if n_cc == 0:
        return []

    areas = np.bincount(lbl.ravel())
    keep_ids = np.flatnonzero(areas >= min_area)
    keep_ids = keep_ids[keep_ids > 0]
    if keep_ids.size == 0:
        return []

    # Vectorized slice lookup per surviving connected component
    slices = ndimage.find_objects(lbl)
    raw_cands: list[dict] = []
    for cid in keep_ids:
        sl = slices[cid - 1]
        if sl is None:
            continue
        r0, r1 = sl[0].start, sl[0].stop
        c0, c1 = sl[1].start, sl[1].stop
        comp_mask = lbl[r0:r1, c0:c1] == cid
        patch = np.where(comp_mask, raw_map[r0:r1, c0:c1], -np.inf)
        flat_i = int(np.argmax(patch))
        dr, dc = divmod(flat_i, patch.shape[1])
        pr, pc = r0 + dr, c0 + dc
        pk_val = float(patch[dr, dc])
        is_glint = bool(veg_glint_px[pr, pc] or np.any(veg_glint_px[r0:r1, c0:c1] & comp_mask))
        raw_cands.append({
            "H5_r": int(pr),
            "H5_c": int(pc),
            "peak_raw": pk_val,
            "cc_area_px": int(areas[cid]),
            "veg_glint": is_glint,
        })

    raw_cands.sort(key=lambda d: d["peak_raw"], reverse=True)
    kept: list[dict] = []
    kept_rc: list[tuple[int, int]] = []
    r2_lim = float(nms_radius * nms_radius)
    for c in raw_cands:
        pr, pc = c["H5_r"], c["H5_c"]
        if any((pr - kr) ** 2 + (pc - kc) ** 2 <= r2_lim for kr, kc in kept_rc):
            continue
        kept.append(c)
        kept_rc.append((pr, pc))
    return kept


def extract_top_k_clusters(
    raw_map: np.ndarray,
    h0_common: np.ndarray,
    veg_glint_px: np.ndarray,
    h0_sorted_full: np.ndarray,
    h0_sorted_ng: np.ndarray,
    top_k: int = TOP_K,
    nonglint_only: bool = False,
) -> list[dict]:
    """
    Adaptively lower the tail threshold until at least `top_k` NMS-separated
    unknown clusters (either Unfiltered or Non-Glint) are recovered.
    """
    ref_arr = h0_sorted_ng if nonglint_only else h0_sorted_full
    for q in (99.8, 99.5, 99.0, 98.0, 96.0, 92.0, 85.0):
        tau = float(np.percentile(ref_arr, q))
        cands = extract_clusters_at_threshold(raw_map, h0_common, veg_glint_px, tau)
        if nonglint_only:
            cands = [c for c in cands if not c["veg_glint"]]
        if len(cands) >= top_k:
            cands = cands[:top_k]
            break

    n_f = float(h0_sorted_full.size)
    n_ng = float(h0_sorted_ng.size)
    for rank_i, c in enumerate(cands, start=1):
        pk = c["peak_raw"]
        c["rank_in_budget"] = rank_i
        c["pfa_full"] = float(h0_sorted_full.size - np.searchsorted(h0_sorted_full, pk, side="left")) / n_f
        c["pfa_nonglint"] = float(h0_sorted_ng.size - np.searchsorted(h0_sorted_ng, pk, side="left")) / n_ng
    return cands


# =============================================================================
# 2. 3-WAY SPATIAL MATCHING (15 CM RADIUS) & VENN PARTITIONING
# =============================================================================
def _local_peak_and_pfa(
    raw_map: np.ndarray,
    h0_common: np.ndarray,
    h0_sorted_full: np.ndarray,
    h0_sorted_ng: np.ndarray,
    r: int,
    c: int,
    rad: int = int(ASSOC_RADIUS_PX),
) -> tuple[float, float, float]:
    """Return (max_raw, pfa_full, pfa_nonglint) within `rad` px of (r, c)."""
    H, W = raw_map.shape
    r0, r1 = max(0, r - rad), min(H, r + rad + 1)
    c0, c1 = max(0, c - rad), min(W, c + rad + 1)
    yy, xx = np.ogrid[r0 - r : r1 - r, c0 - c : c1 - c]
    circ = (yy * yy + xx * xx) <= (rad * rad)
    patch = raw_map[r0:r1, c0:c1]
    ok = circ & h0_common[r0:r1, c0:c1] & np.isfinite(patch)
    if not np.any(ok):
        return float("nan"), float("nan"), float("nan")
    pk = float(np.max(patch[ok]))
    pfa_f = float(h0_sorted_full.size - np.searchsorted(h0_sorted_full, pk, side="left")) / float(h0_sorted_full.size)
    pfa_ng = float(h0_sorted_ng.size - np.searchsorted(h0_sorted_ng, pk, side="left")) / float(h0_sorted_ng.size)
    return pk, pfa_f, pfa_ng


def merge_3way_clusters(
    per_det_lists: dict[str, list[dict]],
    det_maps: dict[str, np.ndarray],
    h0_common: np.ndarray,
    h0_sorted_full: dict[str, np.ndarray],
    h0_sorted_ng: dict[str, np.ndarray],
    id_prefix: str = "A",
    assoc_radius: float = ASSOC_RADIUS_PX,
) -> list[dict]:
    """
    Merge 3 detector Top-K catalogs using a `15 cm` Euclidean radius into unique
    objects and tag each into one of the 7 exact Venn sets.
    """
    pool: list[dict] = []
    for dn in DET_NAMES:
        for c in per_det_lists[dn]:
            pool.append({"detector": dn, **c})

    # Process highest-ranked candidates first so strong consensus peaks anchor clusters
    pool.sort(key=lambda d: (d["rank_in_budget"], DET_NAMES.index(d["detector"])))

    clusters: list[dict] = []
    for cand in pool:
        dn = cand["detector"]
        cr, cc = cand["H5_r"], cand["H5_c"]
        best_idx = -1
        best_dist = assoc_radius + 1e-6
        for idx, cl in enumerate(clusters):
            if dn in cl["matched"]:
                continue
            d = math.hypot(cr - cl["H5_r"], cc - cl["H5_c"])
            if d <= assoc_radius and d < best_dist:
                best_dist = d
                best_idx = idx
        if best_idx >= 0:
            clusters[best_idx]["matched"][dn] = cand
        else:
            clusters.append({
                "H5_r": cr,
                "H5_c": cc,
                "matched": {dn: cand},
            })

    # Recompute anchor position (mean of matched peaks, rounded) & assign Venn tag
    W = h0_common.shape[1]
    merged: list[dict] = []
    for cl in clusters:
        m = cl["matched"]
        in_a = "ArchC_g7_dD24_n8" in m
        in_r = "LRX_std" in m
        in_p = "PCA_res_std" in m
        if in_a and in_r and in_p:
            venn = "ALL_3"
        elif in_a and in_r:
            venn = "ArchC_and_RX"
        elif in_a and in_p:
            venn = "ArchC_and_PCA"
        elif in_r and in_p:
            venn = "RX_and_PCA"
        elif in_a:
            venn = "ArchC_only"
        elif in_r:
            venn = "RX_only"
        else:
            venn = "PCA_only"

        ar = int(round(float(np.mean([v["H5_r"] for v in m.values()]))))
        ac = int(round(float(np.mean([v["H5_c"] for v in m.values()]))))
        best_rank = min(v["rank_in_budget"] for v in m.values())
        any_glint = any(v["veg_glint"] for v in m.values())

        rec: dict = {
            "H5_r": ar,
            "H5_c": ac,
            "User_x": ar,
            "User_y": (W - 1) - ac,
            "Venn_Group": venn,
            "N_Dets_Top100": int(in_a) + int(in_r) + int(in_p),
            "Best_Rank_Top100": best_rank,
            "Any_Veg_Glint": int(any_glint),
        }
        for dn, short in (("ArchC_g7_dD24_n8", "ArchC"), ("LRX_std", "RX"), ("PCA_res_std", "PCA")):
            if dn in m:
                rec[f"In_{short}_Top100"] = 1
                rec[f"Rank_{short}_Top100"] = int(m[dn]["rank_in_budget"])
                rec[f"Score_{short}"] = float(m[dn]["peak_raw"])
                rec[f"PFA_Full_{short}"] = float(m[dn]["pfa_full"])
                rec[f"PFA_NG_{short}"] = float(m[dn]["pfa_nonglint"])
                rec[f"CC_Area_{short}"] = int(m[dn]["cc_area_px"])
            else:
                pk, pf, png = _local_peak_and_pfa(
                    det_maps[dn], h0_common, h0_sorted_full[dn], h0_sorted_ng[dn], ar, ac
                )
                rec[f"In_{short}_Top100"] = 0
                rec[f"Rank_{short}_Top100"] = -1
                rec[f"Score_{short}"] = pk
                rec[f"PFA_Full_{short}"] = pf
                rec[f"PFA_NG_{short}"] = png
                rec[f"CC_Area_{short}"] = 0
        merged.append(rec)

    # Sort deterministically: ALL_3 first, then by N_Dets desc & Best_Rank asc
    merged.sort(key=lambda r: (-r["N_Dets_Top100"], r["Best_Rank_Top100"], r["H5_r"]))
    for i, r in enumerate(merged, start=1):
        r["Obj_ID"] = f"{id_prefix}{i:03d}"
    return merged


# =============================================================================
# 3. 319-BAND SPECTRAL LIBRARY, MORPHOLOGY, GPS MATCHING & 5-CLASS FORENSICS
# =============================================================================
def _sam_deg(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return float("nan")
    cos_v = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_v)))


def build_known19_spectral_library(
    h5_raw_path: Path,
    meta: dict,
    known_19: list[dict],
) -> dict[str, np.ndarray]:
    """Read tiny 5x5 slabs around the 19 verified targets to extract 3x3 core spectra."""
    full_h, full_w = int(meta["full_h"]), int(meta["full_w"])
    scale_back = math.sqrt(float(meta["n_bands"]))
    lib: dict[str, np.ndarray] = {}
    for rec in known_19:
        oid = rec["id"]
        hr, hc = rec["h5_rc"]
        r0, r1 = max(0, hr - 2), min(full_h, hr + 3)
        c0, c1 = max(0, hc - 2), min(full_w, hc + 3)
        cube_s, v_px, _ = load_rows_scaled(h5_raw_path, r0, r1, c0, c1, meta)
        cube_u = cube_s * np.float32(scale_back)
        lr, lc = hr - r0, hc - c0
        sh, sw = v_px.shape
        yy, xx = np.ogrid[0:sh, 0:sw]
        core = (np.abs(yy - lr) <= 1) & (np.abs(xx - lc) <= 1) & v_px
        if not np.any(core):
            core = v_px
        lib[oid] = np.mean(cube_u[:, core].astype(np.float64), axis=1)
    return lib


def classify_regime_name(regime_val: int, row: int) -> str:
    if regime_val == 1 and DIRT_R_NORTH <= row <= DIRT_R_SOUTH:
        return "Central_Dirt"
    if regime_val == 2:
        return "Sunlit_Brush"
    if regime_val == 3:
        return "Shaded_Brush"
    return "Dirt_Brush_Edge"


def characterize_unknown_clusters(
    clusters: list[dict],
    h5_raw_path: Path,
    meta: dict,
    known19_lib: dict[str, np.ndarray],
    det_maps: dict[str, np.ndarray],
    regime_u8: np.ndarray,
    unver_gps: list[dict],
    store_slabs: bool = False,
) -> dict[str, dict]:
    """
    Compute 319-band spectral forensics, local spatial morphology, unreliable-GPS
    proximity, and 5-class forensic tags for every merged unknown cluster.
    """
    full_h, full_w = int(meta["full_h"]), int(meta["full_w"])
    wl = meta["wl_kept"]
    scale_back = math.sqrt(float(meta["n_bands"]))

    b_red = int(np.argmin(np.abs(wl - 670.0)))
    b_nir = int(np.argmin(np.abs(wl - 800.0)))
    vis_m = (wl >= 450.0) & (wl <= 700.0)
    swir_m = wl > SWIR_SPLIT_NM

    gps_rc = (
        np.asarray([(g["H5_r_shifted"], g["H5_c_shifted"]) for g in unver_gps], dtype=np.float64)
        if unver_gps else np.zeros((0, 2), dtype=np.float64)
    )

    slabs_out: dict[str, dict] = {}
    for cl in clusters:
        hr, hc = int(cl["H5_r"]), int(cl["H5_c"])
        r0, r1 = max(0, hr - BG_OUTER_PX), min(full_h, hr + BG_OUTER_PX + 1)
        c0, c1 = max(0, hc - BG_OUTER_PX), min(full_w, hc + BG_OUTER_PX + 1)
        cube_s, v_px, _ = load_rows_scaled(h5_raw_path, r0, r1, c0, c1, meta)
        cube_u = cube_s * np.float32(scale_back)

        lr, lc = hr - r0, hc - c0
        sh, sw = v_px.shape
        yy, xx = np.ogrid[0:sh, 0:sw]
        dist = np.hypot(yy - lr, xx - lc)

        core_m = (np.abs(yy - lr) <= 1) & (np.abs(xx - lc) <= 1) & v_px
        if not np.any(core_m):
            core_m = (dist <= 3.0) & v_px
        bg_m = (dist >= float(BG_INNER_PX)) & (dist <= float(BG_OUTER_PX)) & v_px
        if int(np.sum(bg_m)) < 10:
            bg_m = (dist >= 10.0) & v_px

        core_pix = cube_u[:, core_m].astype(np.float64)
        bg_pix = cube_u[:, bg_m].astype(np.float64)
        mean_core = np.mean(core_pix, axis=1)
        mean_bg = np.mean(bg_pix, axis=1)
        diff_vec = mean_core - mean_bg

        # Spectral signatures
        r_red = float(mean_core[b_red])
        r_nir = float(mean_core[b_nir])
        ndvi_core = (r_nir - r_red) / max(r_nir + r_red, 1e-6)
        max_refl = float(np.max(core_pix))
        sat_flag = int(max_refl >= SAT_REFL_THRESH)
        alb_obj = float(np.mean(mean_core))
        alb_bg = float(np.mean(mean_bg))
        alb_contrast = alb_obj - alb_bg
        sam_bg = _sam_deg(mean_core, mean_bg)
        swir_share = 100.0 * float(np.sum(diff_vec[swir_m] ** 2)) / max(float(np.sum(diff_vec ** 2)), 1e-12)
        in_shadow = int(float(np.mean(mean_core[vis_m])) < IN_SHADOW_VIS_THRESH)

        best_ref_id = ""
        min_sam_known = float("inf")
        for tid, tspec in known19_lib.items():
            ang = _sam_deg(mean_core, tspec)
            if ang < min_sam_known:
                min_sam_known = ang
                best_ref_id = tid

        # Spatial morphology on primary detector (or spectral distance if needed) inside 41x41 chip
        chip_m = (np.abs(yy - lr) <= CHIP_HALF_PX) & (np.abs(xx - lc) <= CHIP_HALF_PX)
        if cl["In_ArchC_Top100"]:
            prim_key = "ArchC_g7_dD24_n8"
        elif cl["In_RX_Top100"]:
            prim_key = "R_LRX_lit"
        else:
            prim_key = "PCA_res_lit"
        dpatch = det_maps[prim_key][r0:r1, c0:c1].astype(np.float64)
        dpatch_bg = dpatch[bg_m & np.isfinite(dpatch)]
        bg_med = float(np.median(dpatch_bg)) if dpatch_bg.size else float(np.nanmedian(dpatch))
        obj_zone = chip_m & (dist <= 12.0) & np.isfinite(dpatch)
        pk_local = float(np.max(dpatch[obj_zone])) if np.any(obj_zone) else bg_med
        half_lvl = bg_med + 0.5 * max(pk_local - bg_med, 1e-12)
        above_half = chip_m & np.isfinite(dpatch) & (dpatch >= half_lvl)
        lbl_loc, _ = ndimage.label(above_half, structure=np.ones((3, 3), dtype=np.int8))
        seed_lbl = int(lbl_loc[lr, lc])
        if seed_lbl > 0:
            comp = lbl_loc == seed_lbl
        else:
            comp = (dist <= 2.0) & above_half
        area_px = int(np.sum(comp))
        if area_px >= 3:
            rr_c, cc_c = np.nonzero(comp)
            cov = np.cov(np.vstack([rr_c, cc_c]))
            eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
            ecc = float(math.sqrt(max(0.0, 1.0 - eigvals[1] / max(eigvals[0], 1e-9))))
        else:
            ecc = 0.0

        regime_name = classify_regime_name(int(regime_u8[hr, hc]), hr)

        # Unreliable GPS cross-check
        if gps_rc.shape[0] > 0:
            dists_g = np.hypot(gps_rc[:, 0] - hr, gps_rc[:, 1] - hc)
            gi = int(np.argmin(dists_g))
            dist_gps = float(dists_g[gi])
            gps_lbl = unver_gps[gi]["label"]
        else:
            dist_gps = float("inf")
            gps_lbl = ""

        # 5-Class Forensic Tag
        if dist_gps <= GPS_MATCH_50_CM:
            fclass = "1_GPS_Ref_Match"
        elif sat_flag == 0 and ndvi_core < 0.35 and area_px >= 6 and (sam_bg >= 12.0 or min_sam_known <= 12.0):
            fclass = "2_Probable_ManMade_Object"
        elif sat_flag == 1 and ndvi_core > 0.55:
            fclass = "3_Veg_Specular_Glint"
        elif ndvi_core >= 0.45 or (ndvi_core >= 0.35 and regime_name != "Central_Dirt"):
            fclass = "4_Natural_Veg_Or_ShadowEdge"
        else:
            fclass = "5_Soil_Micro_Or_BrightnessClutter"

        cl.update({
            "NDVI": ndvi_core,
            "Max_Refl": max_refl,
            "Sat_Flag": sat_flag,
            "Albedo_Obj": alb_obj,
            "Albedo_Bg": alb_bg,
            "Albedo_Contrast": alb_contrast,
            "SAM_bg_deg": sam_bg,
            "SWIR_Energy_Share_pct": swir_share,
            "Best_Ref_ID": best_ref_id,
            "Min_SAM_Known19_deg": min_sam_known,
            "Area_px": area_px,
            "Eccentricity": ecc,
            "Regime": regime_name,
            "In_Shadow_Flag": in_shadow,
            "Dist_GPS_cm": dist_gps,
            "Nearest_GPS_Label": gps_lbl,
            "GPS_Match_50cm": int(dist_gps <= GPS_MATCH_50_CM),
            "GPS_Match_100cm": int(dist_gps <= GPS_MATCH_100_CM),
            "Forensic_Class": fclass,
        })

        if store_slabs:
            slabs_out[cl["Obj_ID"]] = {
                "mean_core": mean_core,
                "bg_p10": np.percentile(bg_pix, 10.0, axis=1),
                "bg_p90": np.percentile(bg_pix, 90.0, axis=1),
            }
    return slabs_out


# =============================================================================
# 4. UNVERIFIED IN-SWATH GPS AUDIT (11 POINTS)
# =============================================================================
def audit_unverified_gps_points(
    unver_gps: list[dict],
    det_maps: dict[str, np.ndarray],
    h0_common: np.ndarray,
    h0_sorted_full: dict[str, np.ndarray],
    h0_sorted_ng: dict[str, np.ndarray],
    merged_ng: list[dict],
) -> list[dict]:
    """Audit all unverified in-swath GPS points across the 3 detectors within 50 & 100 cm."""
    rows: list[dict] = []
    m_rc = np.asarray([(m["H5_r"], m["H5_c"]) for m in merged_ng], dtype=np.float64) if merged_ng else np.zeros((0, 2))
    for g in unver_gps:
        sr, sc = g["H5_r_shifted"], g["H5_c_shifted"]
        sr_i, sc_i = int(round(sr)), int(round(sc))
        rec = {
            "pt_id": g["pt_id"],
            "label": g["label"],
            "category": g["category"],
            "cover_flag": g["cover_flag"],
            "H5_r_shifted": sr,
            "H5_c_shifted": sc,
            "User_x_shifted": g["User_x_shifted"],
            "User_y_shifted": g["User_y_shifted"],
        }
        for dn, short in (("ArchC_g7_dD24_n8", "ArchC"), ("LRX_std", "RX"), ("PCA_res_std", "PCA")):
            pk50, pf50, png50 = _local_peak_and_pfa(
                det_maps[dn], h0_common, h0_sorted_full[dn], h0_sorted_ng[dn], sr_i, sc_i, rad=50
            )
            pk100, pf100, png100 = _local_peak_and_pfa(
                det_maps[dn], h0_common, h0_sorted_full[dn], h0_sorted_ng[dn], sr_i, sc_i, rad=100
            )
            rec[f"{short}_peak_50cm"] = pk50
            rec[f"{short}_PFA_NG_50cm"] = png50
            rec[f"{short}_peak_100cm"] = pk100
            rec[f"{short}_PFA_NG_100cm"] = png100

        if m_rc.shape[0] > 0:
            ds = np.hypot(m_rc[:, 0] - sr, m_rc[:, 1] - sc)
            mi = int(np.argmin(ds))
            rec["Nearest_Master_ID"] = merged_ng[mi]["Obj_ID"]
            rec["Nearest_Master_Venn"] = merged_ng[mi]["Venn_Group"]
            rec["Dist_Nearest_Master_cm"] = float(ds[mi])
        else:
            rec["Nearest_Master_ID"] = ""
            rec["Nearest_Master_Venn"] = ""
            rec["Dist_Nearest_Master_cm"] = float("nan")
        rows.append(rec)
    return rows


# =============================================================================
# 5. PUBLICATION-GRADE 300 DPI TRIAGE FIGURES (U1 - U5)
# =============================================================================
def plot_figU1_venn_and_composition(
    merged_ng: list[dict],
    merged_unf: list[dict],
    out_path: Path,
) -> None:
    """2x2: (a) Venn/UpSet bars, (b) 100% forensic class composition, (c) SAM vs Albedo, (d) Regime dist."""
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5), constrained_layout=True)

    # (a) 3-Way Venn / UpSet Bar Chart on Top-100 Non-Glint
    ax_a = axes[0, 0]
    counts_v = [sum(1 for r in merged_ng if r["Venn_Group"] == v) for v in VENN_ORDER]
    v_clrs = ["#00B894", "#1D4E89", "#4A90D9", "#7F9CF5", "#805AD5", "#D63B3B", "#2D3748"]
    bars = ax_a.bar(np.arange(len(VENN_ORDER)), counts_v, color=v_clrs, edgecolor="black", lw=0.6)
    for b, cnt in zip(bars, counts_v):
        ax_a.text(b.get_x() + b.get_width() / 2.0, cnt + 1.0, str(cnt), ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax_a.set_xticks(np.arange(len(VENN_ORDER)))
    ax_a.set_xticklabels([v.replace("_", "\n") for v in VENN_ORDER], fontsize=8.2)
    ax_a.set_ylabel("Unique Unknown Clusters (15 cm Merge)", fontsize=9.0)
    ax_a.set_title(f"(a) 3-Way Top-{TOP_K} Non-Glint Overlap (Total = {len(merged_ng)} Unique Objects)", fontsize=10.0, fontweight="bold")
    ax_a.grid(True, axis="y", color="#E2E8F0", lw=0.6)

    # (b) Stacked 100% Forensic Class Composition (Unfiltered vs Non-Glint per detector)
    ax_b = axes[0, 1]
    groups_b = [
        ("ArchC\nUnfilt", merged_unf, "In_ArchC_Top100"),
        ("RX\nUnfilt", merged_unf, "In_RX_Top100"),
        ("PCA\nUnfilt", merged_unf, "In_PCA_Top100"),
        ("ArchC\nNonGlint", merged_ng, "In_ArchC_Top100"),
        ("RX\nNonGlint", merged_ng, "In_RX_Top100"),
        ("PCA\nNonGlint", merged_ng, "In_PCA_Top100"),
    ]
    xb = np.arange(len(groups_b))
    bottoms = np.zeros(len(groups_b), dtype=np.float64)
    for fc in FORENSIC_CLASSES:
        vals = []
        for _, mlist, flag in groups_b:
            sub = [r for r in mlist if r[flag] == 1]
            n_sub = max(len(sub), 1)
            vals.append(100.0 * sum(1 for r in sub if r["Forensic_Class"] == fc) / float(n_sub))
        vals_arr = np.asarray(vals, dtype=np.float64)
        ax_b.bar(xb, vals_arr, bottom=bottoms, width=0.62, color=FORENSIC_COLORS[fc], edgecolor="white", lw=0.5, label=fc)
        bottoms += vals_arr
    ax_b.axvline(2.5, color="black", ls="--", lw=1.1)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([g[0] for g in groups_b], fontsize=8.2)
    ax_b.set_ylim(0, 102)
    ax_b.set_ylabel("Share of Top-100 Detections (%)", fontsize=9.0)
    ax_b.set_title("(b) 5-Class Forensic Composition: Unfiltered vs. Non-Glint Top-100", fontsize=10.0, fontweight="bold")
    ax_b.legend(fontsize=7.2, loc="upper right", framealpha=0.92)

    # (c) Feature-space scatter: SAM_bg_deg vs signed Albedo_Contrast
    ax_c = axes[1, 0]
    for vkey, lbl, clr, mk in (
        ("ALL_3", "ALL_3 Consensus", "#00B894", "o"),
        ("ArchC_only", "ArchC_only", "#1D4E89", "^"),
        ("RX_and_PCA", "RX_and_PCA", "#D63B3B", "s"),
    ):
        sub = [r for r in merged_ng if r["Venn_Group"] == vkey]
        if not sub:
            continue
        ax_c.scatter(
            [r["Albedo_Contrast"] for r in sub],
            [r["SAM_bg_deg"] for r in sub],
            s=[max(18.0, min(220.0, 2.2 * r["Area_px"])) for r in sub],
            c=clr, marker=mk, edgecolor="black", lw=0.5, alpha=0.82, label=f"{lbl} (n={len(sub)})",
        )
    ax_c.axvline(0.0, color="#4A5568", ls=":", lw=1.0)
    ax_c.axhline(12.0, color="#4A5568", ls="--", lw=0.9)
    ax_c.set_xlabel("Signed Albedo Contrast (Obj − Bg)", fontsize=9.0)
    ax_c.set_ylabel("Spectral Angle vs. Local Bg SAM (deg)", fontsize=9.0)
    ax_c.set_title("(c) Physical Feature Space (Size = Footprint Area, Non-Glint Top-100)", fontsize=10.0, fontweight="bold")
    ax_c.grid(True, color="#E2E8F0", lw=0.55)
    ax_c.legend(fontsize=8.0, loc="upper left")

    # (d) Regime distribution of Top-100 Non-Glint unknowns per detector
    ax_d = axes[1, 1]
    regimes = ("Central_Dirt", "Sunlit_Brush", "Shaded_Brush", "Dirt_Brush_Edge")
    reg_clrs = ("#D69E2E", "#2E8B57", "#1D4E89", "#805AD5")
    xd = np.arange(3)
    bot_d = np.zeros(3)
    det_flags = (("ArchC_g7", "In_ArchC_Top100"), ("LRX_std", "In_RX_Top100"), ("PCA_res_std", "In_PCA_Top100"))
    for reg, rclr in zip(regimes, reg_clrs):
        pcts = []
        for _, flg in det_flags:
            sub = [r for r in merged_ng if r[flg] == 1]
            pcts.append(100.0 * sum(1 for r in sub if r["Regime"] == reg) / max(len(sub), 1))
        ax_d.bar(xd, pcts, bottom=bot_d, width=0.52, color=rclr, edgecolor="white", lw=0.6, label=reg)
        bot_d += np.asarray(pcts)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([d[0] for d in det_flags], fontsize=9.2, fontweight="bold")
    ax_d.set_ylim(0, 102)
    ax_d.set_ylabel("Share of Top-100 Non-Glint (%)", fontsize=9.0)
    ax_d.set_title("(d) Scene Regime Distribution of Top-100 Non-Glint Unknowns", fontsize=10.0, fontweight="bold")
    ax_d.legend(fontsize=8.0, loc="upper right")

    fig.suptitle("3-Way Unknown Anomaly Overlap, Forensic Triage & Physical Feature Contrast", fontsize=12.2, fontweight="bold")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_contact_sheet(
    items: list[dict],
    rgb_full: np.ndarray,
    det_maps: dict[str, np.ndarray],
    title: str,
    out_path: Path,
    ncols: int = 4,
    nrows: int = 6,
) -> None:
    """
    Render a 4x6 contact sheet where each cell is a 2x2 mini-tile:
      [RGB (41x41 cm) | ArchC_g7]
      [R_LRX_lit      | PCA_res_lit]
    """
    H, W, _ = rgb_full.shape
    fig = plt.figure(figsize=(18.0, 24.5), constrained_layout=True)
    outer = fig.add_gridspec(nrows, ncols, wspace=0.14, hspace=0.28)
    max_cells = ncols * nrows

    for idx, cl in enumerate(items[:max_cells]):
        ri, ci = divmod(idx, ncols)
        sub_gs = outer[ri, ci].subgridspec(2, 2, wspace=0.04, hspace=0.04)
        hr, hc = int(cl["H5_r"]), int(cl["H5_c"])
        r0, r1 = max(0, hr - CHIP_HALF_PX), min(H, hr + CHIP_HALF_PX + 1)
        c0, c1 = max(0, hc - CHIP_HALF_PX), min(W, hc + CHIP_HALF_PX + 1)

        # Top-Left: RGB
        ax0 = fig.add_subplot(sub_gs[0, 0])
        ax0.imshow(rgb_full[r0:r1, c0:c1, :])
        ax0.scatter([hc - c0], [hr - r0], s=32, marker="+", color="#00E5FF", lw=1.2)
        ax0.set_xticks([])
        ax0.set_yticks([])

        # Other 3 mini-tiles: detector heatmaps (per-chip 5th-max normalized)
        for pos, dk, tag in (
            ((0, 1), "ArchC_g7_dD24_n8", "ArchC"),
            ((1, 0), "LRX_std", "RX"),
            ((1, 1), "PCA_res_std", "PCA"),
        ):
            ax = fig.add_subplot(sub_gs[pos[0], pos[1]])
            patch = det_maps[dk][r0:r1, c0:c1].astype(np.float64)
            fin = np.isfinite(patch)
            if np.any(fin):
                lo = float(np.nanpercentile(patch, 5.0))
                hi = max(float(np.nanmax(patch)), lo + 1e-9)
                norm = np.clip((patch - lo) / (hi - lo), 0.0, 1.0)
            else:
                norm = np.zeros_like(patch)
            ax.imshow(norm, cmap="inferno", vmin=0.0, vmax=1.0)
            ax.scatter([hc - c0], [hr - r0], s=24, marker="+", color="#00E5FF", lw=1.0)
            ax.text(0.04, 0.94, tag, transform=ax.transAxes, va="top", ha="left",
                    color="white", fontsize=6.4, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=0.6))
            ax.set_xticks([])
            ax.set_yticks([])

        gps_s = f"{cl['Dist_GPS_cm']:.0f}cm" if np.isfinite(cl["Dist_GPS_cm"]) else "NA"
        fc_short = cl["Forensic_Class"].split("_", 1)[1][:14]
        lbl = (
            f"{cl['Obj_ID']} ({cl['User_x']},{cl['User_y']}) | {fc_short}\n"
            f"GPS:{gps_s} NDVI:{cl['NDVI']:.2f} SAM:{cl['SAM_bg_deg']:.0f}° Ref:{cl['Best_Ref_ID']}"
        )
        ax0.set_title(lbl, fontsize=6.9, fontweight="bold", loc="left", pad=3.0)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figU5_spectral_forensics(
    selected: list[tuple[str, dict]],
    slabs: dict[str, dict],
    known19_lib: dict[str, np.ndarray],
    wl: np.ndarray,
    out_path: Path,
) -> None:
    """3x4 grid of 319-band core spectra vs. local background P10-P90 envelope."""
    fig, axes = plt.subplots(3, 4, figsize=(18.5, 11.8), constrained_layout=True)
    for idx, (grp_tag, cl) in enumerate(selected[:12]):
        ax = axes[idx // 4, idx % 4]
        sb = slabs[cl["Obj_ID"]]
        ax.fill_between(wl, sb["bg_p10"], sb["bg_p90"], color="#63B3ED", alpha=0.35, label="Bg P10–P90")
        ax.plot(wl, sb["mean_core"], color="#C53030", lw=1.6, label="Core 3×3")
        if cl["Min_SAM_Known19_deg"] <= 15.0 and cl["Best_Ref_ID"] in known19_lib:
            ax.plot(wl, known19_lib[cl["Best_Ref_ID"]], color="#2F855A", ls="--", lw=1.3,
                    label=f"Ref {cl['Best_Ref_ID']} ({cl['Min_SAM_Known19_deg']:.1f}°)")
        ax.set_title(
            f"[{grp_tag}] {cl['Obj_ID']} ({cl['Forensic_Class'][:11]})\n"
            f"SAM_bg={cl['SAM_bg_deg']:.1f}° NDVI={cl['NDVI']:.2f} ΔAlb={cl['Albedo_Contrast']:+.2f}",
            fontsize=8.2, fontweight="bold",
        )
        ax.grid(True, color="#E2E8F0", lw=0.5)
        ax.legend(fontsize=6.8, loc="upper right")
        if idx // 4 == 2:
            ax.set_xlabel("Wavelength (nm)", fontsize=8.5)
        if idx % 4 == 0:
            ax.set_ylabel("Reflectance", fontsize=8.5)

    fig.suptitle("319-Band Spectral Forensics: Top Divergent Unknown Objects vs. Local Background & Verified Library",
                 fontsize=12.0, fontweight="bold")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# 6. MAIN READ-ONLY PIPELINE
# =============================================================================
def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tee = TeeLogger(OUT_LOG_TXT)
    sys.stdout = tee

    try:
        print("=" * 108)
        print("3-Way Unknown Anomaly Contrast & Forensic Triage (Read-Only CPU, Zero GPU Recompute)")
        print("=" * 108)

        for req in (ARCHC_CACHE_H5, EXISTING_FULLSTRIP_H5, STANDARD_BASELINES_H5, OUT_W13_H5, RAW_H5_PATH, GPS_XLSX_PATH):
            if not req.exists():
                raise FileNotFoundError(f"Required read-only input not found: {req}")

        meta = inspect_h5_metadata(RAW_H5_PATH)
        full_h, full_w = int(meta["full_h"]), int(meta["full_w"])

        # Load precomputed full-strip maps & masks strictly read-only
        with h5py.File(ARCHC_CACHE_H5, "r") as hf:
            archc_g7 = hf["maps/ArchC_g7_dD24_n8_raw"][:]
            ndvi = hf["masks/ndvi"][:]
        with h5py.File(EXISTING_FULLSTRIP_H5, "r") as hf:
            sat_bool = hf["masks/saturation_mask"][:] == 1
            regime_u8 = hf["masks/regime_mask"][:]
            rgb_full = hf["masks/truecolor_rgb"][:]
        std_bl = load_standard_baselines(STANDARD_BASELINES_H5, include_lw=False)
        lrx_std = std_bl["LRX_std"]
        pca_res_std = std_bl["PCA_res_std"]
        with h5py.File(OUT_W13_H5, "r") as hf:
            swath_w13 = hf["masks/swath_eroded_w13"][:] == 1

        det_maps = {"ArchC_g7_dD24_n8": archc_g7, "LRX_std": lrx_std, "PCA_res_std": pca_res_std}

        # Exact common valid H0 mask (excluding 19 known targets + P1-P3 panels)
        registry = build_object_registry(full_w)
        cohorts, _, _, h0_base = build_cohorts_and_masks(registry, swath_w13)
        common_fin = np.isfinite(archc_g7) & np.isfinite(lrx_std) & np.isfinite(pca_res_std)
        h0_common = h0_base & common_fin
        veg_glint_px = sat_bool & np.isfinite(ndvi) & (ndvi > VEG_GLINT_NDVI_THRESH)
        h0_nonglint = h0_common & (~veg_glint_px)
        swath_area_m2 = float(h0_common.sum()) * PX_AREA_M2

        h0_sorted_full = {dn: np.sort(det_maps[dn][h0_common].astype(np.float64)) for dn in DET_NAMES}
        h0_sorted_ng = {dn: np.sort(det_maps[dn][h0_nonglint].astype(np.float64)) for dn in DET_NAMES}

        # Mode A: Equal-Budget Top-100 Unfiltered & Non-Glint
        top100_unf = {
            dn: extract_top_k_clusters(det_maps[dn], h0_common, veg_glint_px, h0_sorted_full[dn], h0_sorted_ng[dn], TOP_K, False)
            for dn in DET_NAMES
        }
        top100_ng = {
            dn: extract_top_k_clusters(det_maps[dn], h0_common, veg_glint_px, h0_sorted_full[dn], h0_sorted_ng[dn], TOP_K, True)
            for dn in DET_NAMES
        }

        # Mode B: Operational Thresholds (14/15, 15/15, 18/19, 19/19)
        known_19 = cohorts["N19_All_Identified"]
        print("\n--- Mode B: Operational Threshold Unknown Cluster Counts ---")
        for dn in DET_NAMES:
            p15 = extract_target_peaks_physical(det_maps[dn], swath_w13, cohorts["N15_Confirmed"])
            p19 = extract_target_peaks_physical(det_maps[dn], swath_w13, known_19)
            s15 = sorted((v[0] for v in p15.values()), reverse=True)
            s19 = sorted((v[0] for v in p19.values()), reverse=True)
            c14 = [c for c in extract_clusters_at_threshold(det_maps[dn], h0_common, veg_glint_px, s15[13]) if not c["veg_glint"]]
            c15 = [c for c in extract_clusters_at_threshold(det_maps[dn], h0_common, veg_glint_px, s15[14]) if not c["veg_glint"]]
            c18 = [c for c in extract_clusters_at_threshold(det_maps[dn], h0_common, veg_glint_px, s19[17]) if not c["veg_glint"]]
            print(f"  {dn:18s}: 14/15 NG={len(c14):4d} ({len(c14)/swath_area_m2:5.2f}/m²) | "
                  f"15/15 NG={len(c15):4d} | 18/19 NG={len(c18):4d}")

        # Step 2: 3-Way Spatial Merging (15 cm radius)
        merged_ng = merge_3way_clusters(top100_ng, det_maps, h0_common, h0_sorted_full, h0_sorted_ng, id_prefix="A")
        merged_unf = merge_3way_clusters(top100_unf, det_maps, h0_common, h0_sorted_full, h0_sorted_ng, id_prefix="U")

        # Step 3: GPS Calibration + 319-Band Spectral & Morphological Forensics
        gt, _ = read_hyspex_geotransform(RAW_H5_PATH)
        gps_df = load_and_project_gps_excel(GPS_XLSX_PATH, gt, full_w)
        _, med_dr, med_dc = run_r4_calibration_check(gps_df, registry)

        unver_gps: list[dict] = []
        for _, row in gps_df.iterrows():
            if str(row["label"]).upper().startswith("R4"):
                continue
            sr, sc = float(row["H5_r"]) - med_dr, float(row["H5_c"]) - med_dc
            sr_i, sc_i = int(round(sr)), int(round(sc))
            if 0 <= sr_i < full_h and 0 <= sc_i < full_w and bool(swath_w13[sr_i, sc_i]):
                unver_gps.append({
                    "pt_id": row["pt_id"],
                    "label": row["label"],
                    "category": row["category"],
                    "cover_flag": row["cover_flag"],
                    "H5_r_shifted": sr,
                    "H5_c_shifted": sc,
                    "User_x_shifted": sr,
                    "User_y_shifted": float(full_w - 1) - sc,
                })
        print(f"\nIn-swath unverified GPS points (non-R4): {len(unver_gps)} (R4 median shift Δr={med_dr:+.2f}, Δc={med_dc:+.2f} cm)")

        known19_lib = build_known19_spectral_library(RAW_H5_PATH, meta, known_19)
        slabs_ng = characterize_unknown_clusters(
            merged_ng, RAW_H5_PATH, meta, known19_lib, det_maps, regime_u8, unver_gps, store_slabs=True
        )
        characterize_unknown_clusters(
            merged_unf, RAW_H5_PATH, meta, known19_lib, det_maps, regime_u8, unver_gps, store_slabs=False
        )

        # Audit unverified GPS points
        gps11_rows = audit_unverified_gps_points(unver_gps, det_maps, h0_common, h0_sorted_full, h0_sorted_ng, merged_ng)

        # Build summary table
        summary_rows: list[dict] = []
        for v in VENN_ORDER:
            sub = [r for r in merged_ng if r["Venn_Group"] == v]
            row_s = {"Group_Type": "Venn_NonGlint", "Group_Name": v, "Count": len(sub)}
            for fc in FORENSIC_CLASSES:
                row_s[fc] = sum(1 for r in sub if r["Forensic_Class"] == fc)
            summary_rows.append(row_s)

        # Save CSVs
        for cp, rows in (
            (OUT_MASTER_CSV, merged_ng),
            (OUT_GPS11_CSV, gps11_rows),
            (OUT_SUMMARY_CSV, summary_rows),
        ):
            if rows:
                with open(cp, "w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
                print(f"Saved CSV : {cp} ({len(rows)} rows)")

        # Render 5 publication-grade 300 DPI figures
        plot_figU1_venn_and_composition(merged_ng, merged_unf, OUT_DIR / "figU1_3way_venn_and_forensic_composition.png")

        consensus_and_gps = [
            r for r in merged_ng if r["Venn_Group"] == "ALL_3" or r["Forensic_Class"] == "1_GPS_Ref_Match"
        ]
        if len(consensus_and_gps) < 24:
            seen = {r["Obj_ID"] for r in consensus_and_gps}
            extras = [r for r in merged_ng if r["Obj_ID"] not in seen and r["N_Dets_Top100"] == 2]
            consensus_and_gps.extend(extras[: 24 - len(consensus_and_gps)])
        plot_contact_sheet(
            consensus_and_gps, rgb_full, det_maps,
            "Top 24 Consensus (ALL_3) & GPS-Matched Unverified Objects (41×41 cm)",
            OUT_DIR / "figU2_contact_sheet_consensus_and_gps_matches.png",
        )

        archc_only = sorted(
            [r for r in merged_ng if r["Venn_Group"] == "ArchC_only"],
            key=lambda r: r["Rank_ArchC_Top100"],
        )
        plot_contact_sheet(
            archc_only, rgb_full, det_maps,
            "Top 24 ArchC_g7-Only Non-Glint Detections (Missed by R_LRX/PCA Top-100)",
            OUT_DIR / "figU3_contact_sheet_archC_only_top24.png",
        )

        rx_pca_ng = sorted(
            [r for r in merged_ng if r["Venn_Group"] in ("RX_and_PCA", "RX_only", "PCA_only")],
            key=lambda r: r["Best_Rank_Top100"],
        )[:12]
        rx_pca_glint = sorted(
            [r for r in merged_unf if r["Venn_Group"] in ("RX_and_PCA", "RX_only", "PCA_only") and r["Any_Veg_Glint"] == 1],
            key=lambda r: r["Best_Rank_Top100"],
        )[:12]
        plot_contact_sheet(
            rx_pca_ng + rx_pca_glint, rgb_full, det_maps,
            "Top 24 R_LRX / PCA-Only Detections (Rows 1–3: Non-Glint | Rows 4–6: Veg Glint/Brush)",
            OUT_DIR / "figU4_contact_sheet_rx_pca_only_top24.png",
        )

        sel_u5: list[tuple[str, dict]] = []
        for gtag, pred in (
            ("ALL_3", lambda r: r["Venn_Group"] == "ALL_3"),
            ("ArchC_only", lambda r: r["Venn_Group"] == "ArchC_only"),
            ("RX+PCA_only", lambda r: r["Venn_Group"] in ("RX_and_PCA", "RX_only", "PCA_only")),
        ):
            cands = sorted([r for r in merged_ng if pred(r)], key=lambda r: (-r["SAM_bg_deg"], r["Best_Rank_Top100"]))
            for c in cands[:4]:
                sel_u5.append((gtag, c))
        plot_figU5_spectral_forensics(
            sel_u5, slabs_ng, known19_lib, meta["wl_kept"],
            OUT_DIR / "figU5_spectral_forensics_top_divergent_objects.png",
        )

        print(f"\nCompleted in {time.perf_counter() - t0:.2f}s. All outputs in: {OUT_DIR}")
    finally:
        sys.stdout = tee._terminal
        tee.close()


if __name__ == "__main__":
    main()
