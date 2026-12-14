"""
Subtask A: Full-Strip (7706 x 665, EVAL_STRIDE = 1) Full-Annulus B1-Direct (W_in = 13)
& 21-Object Target Audit
=======================================================================================
Computes full-resolution Full-Annulus B1-Direct (Vol_5^{3EM}, fixed n* = 5, W_in = 13,
t_guard = 5 -> W_guard = 23, W_out = 25) for Regime B (budget sparse, n_bar = 9) and
Regime C (full unthinned 1-px 4-bar, n_bar = 23), persists raw + GaussGM (sigma = 2, 3)
maps and strict swath-eroded masks to a new companion HDF5 file (`archB1_w13_fullstrip.h5`),
evaluates 3-regime parity vs. precomputed W_in = 17/25 and R_LRX_lit/PCA_res_lit baselines
(opened strictly read-only), checks rows 2680:2780 for any 3rd calibration panel, and
audits all 21 known targets/panels/brush objects on a single global background scale.
"""

from __future__ import annotations

import csv
import math
import os
import sys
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

# Import PyTorch first so CUDA & bundled OpenMP initialize cleanly
import torch

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy import ndimage
from scipy.stats import wasserstein_distance

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hyspex_band_mask import (
    EXPECTED_CLEAN_BANDS,
    get_hyspex_clean_band_mask,
    write_band_mask_attrs,
)

# Reuse verified GPU Vol_5^{3EM} (n*=5) kernel, 319-band clean mask, and 4-bar builders
from run_archB1_3em_fullstrip import (
    B1_EPS,
    CHUNK_EVAL_ROWS,
    DIRT_R_NORTH,
    DIRT_R_SOUTH,
    H5_PATH,
    MIN_VALID_FRAC_IN,
    MIN_VALID_FRAC_OMEGA,
    N_STAR,
    T_GUARD,
    TRANSITION_HALF_PX,
    build_4bar_stencil,
    build_dense_square_stencil,
    gpu_vol3em_stencil,
    inspect_h5_metadata,
    load_rows_scaled,
    resolve_regime_nbar,
)

# Reuse verified mask-aware Gaussian Geometric Mean filter & User(x,y) -> H5(r,c) converter
from test_b1_9target_narrow_win_and_gm import (
    FULL_STRIP_WIDTH,
    GM_MIN_VALID_WEIGHT,
    apply_geometric_mean_filter,
    user_xy_to_h5_rc,
)


# =============================================================================
# TOP-OF-FILE PATHS, GEOMETRY & 21-OBJECT COORDINATE REGISTRY
# =============================================================================
EXISTING_FULLSTRIP_H5 = (
    SCRIPT_DIR / "archB1_3em_outputs_319b" / "archB1_3em_fullstrip_results_319b.h5"
)
OUT_W13_H5 = SCRIPT_DIR / "archB1_3em_outputs_319b" / "archB1_w13_fullstrip_319b.h5"
OUT_ROC_DIR = SCRIPT_DIR / "archB1_roc_outputs_319b"
OUT_LOG_TXT = OUT_ROC_DIR / "stepA_run_summary.txt"
OUT_CSV = OUT_ROC_DIR / "stepA_21object_audit.csv"
OUT_FIG = OUT_ROC_DIR / "figA_21object_verification_and_w13_parity.png"

# W_in = 13 Full-Annulus Geometry (t_guard = 5 -> W_guard = 23, W_out = 25)
W_IN_NEW = 13
W_GUARD_NEW = W_IN_NEW + 2 * T_GUARD           # 23
W_OUT_NEW = W_IN_NEW + 2 * T_GUARD + 2         # 25

# Strict Chebyshev swath-edge erosion radii: (W_out + 1) // 2
ERODE_W13_PX = (W_OUT_NEW + 1) // 2            # 13 px (clears +/-12 bar offset)
ERODE_W17_PX = ((17 + 2 * T_GUARD + 2) + 1) // 2  # 15 px (clears +/-14 bar offset)
ERODE_W25_PX = ((25 + 2 * T_GUARD + 2) + 1) // 2  # 19 px (clears +/-18 bar offset)

CAL_SCAN_R0 = 2680
CAL_SCAN_R1 = 2780
CAL_EXCL_PX = 45

# Exact 21-Object Coordinate Registry: User (x, y) -> H5 (r = x, c = 664 - y)
_RAW_21_OBJECTS: list[tuple[str, str, str, int, int, int]] = [
    # Primary Dirt Targets (T1-T9, match radius = 12 px)
    ("T1", "primary_dirt", "Primary Dirt (E-N)", 2108, 140, 12),
    ("T2", "primary_dirt", "Primary Dirt (E-M)", 2233, 123, 12),
    ("T3", "primary_dirt", "Primary Dirt (E-S)", 2389, 122, 12),
    ("T4", "primary_dirt", "Primary Dirt (C-N)", 2115, 314, 12),
    ("T5", "primary_dirt", "Primary Dirt (C-M)", 2232, 310, 12),
    ("T6", "primary_dirt", "Primary Dirt (C-S)", 2393, 297, 12),
    ("T7", "primary_dirt", "Primary Dirt (W-N)", 2149, 472, 12),
    ("T8", "primary_dirt", "Primary Dirt (W-M)", 2262, 467, 12),
    ("T9", "primary_dirt", "Primary Dirt (W-S)", 2407, 462, 12),
    # Larger Dirt Objects (L1-L5, match radius = 18 px)
    ("L1", "larger_dirt", "Larger Dirt Obj 1", 2499, 94, 18),
    ("L2", "larger_dirt", "Larger Dirt Obj 2", 2496, 175, 18),
    ("L3", "larger_dirt", "Larger Dirt Obj 3", 2499, 228, 18),
    ("L4", "larger_dirt", "Larger Dirt Obj 4", 2503, 304, 18),
    ("L5", "larger_dirt", "Larger Dirt Obj 5", 2502, 383, 18),
    # Calibration Panels in Dirt (P1-P2, exclusion = +/-45 px, match radius = 18 px)
    ("P1_20pct", "cal_panel", "20% Cal Panel", 2712, 98, 18),
    ("P2_80pct", "cal_panel", "80% Cal Panel", 2733, 275, 18),
    # Confirmed Brush Cylinder (BC1, match radius = 12 px)
    ("BC1", "confirmed_brush", "Confirmed Cylinder", 4942, 369, 12),
    # Unconfirmed Brush Targets (BU1-BU4, match radius = 12 px)
    ("BU1", "unconfirmed_brush", "Unconfirmed Brush 1", 3946, 227, 12),
    ("BU2", "unconfirmed_brush", "Unconfirmed Brush 2", 3956, 280, 12),
    ("BU3", "unconfirmed_brush", "Unconfirmed Brush 3", 4878, 201, 12),
    ("BU4", "unconfirmed_brush", "Unconfirmed Brush 4", 5133, 184, 12),
]


def build_object_registry(full_w: int = FULL_STRIP_WIDTH) -> dict[str, dict]:
    """Build ordered dictionary of all 21 objects preserving User (x,y) and H5 (r,c)."""
    reg: dict[str, dict] = {}
    for oid, grp, desc, ux, uy, mrad in _RAW_21_OBJECTS:
        hr, hc = user_xy_to_h5_rc(ux, uy, full_w)
        reg[oid] = {
            "id": oid,
            "group": grp,
            "desc": desc,
            "user_xy": (ux, uy),
            "h5_rc": (hr, hc),
            "match_radius_px": mrad,
            "excl_radius_px": CAL_EXCL_PX if grp == "cal_panel" else (30 if grp == "larger_dirt" else 25),
        }
    if len(reg) != 21:
        raise AssertionError(f"Expected 21 registered objects, got {len(reg)}")
    return reg


# =============================================================================
# DUAL-STREAM STDOUT + LOG FILE WRITER
# =============================================================================
class TeeLogger:
    """Mirror stdout to both terminal and a persistent UTF-8 log file."""

    def __init__(self, log_path: Path):
        self._terminal = sys.stdout
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(log_path, "w", encoding="utf-8")

    def write(self, msg: str) -> int:
        self._terminal.write(msg)
        self._file.write(msg)
        return len(msg)

    def flush(self) -> None:
        self._terminal.flush()
        self._file.flush()

    def close(self) -> None:
        self._file.close()


# =============================================================================
# PART 1: FULL-STRIP EVAL_STRIDE = 1 COMPUTE FOR W_in = 13 (GPU CHUNKED)
# =============================================================================
def compute_and_save_w13_fullstrip(
    h5_raw_path: Path,
    existing_h5_path: Path,
    out_w13_h5: Path,
    meta: dict,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    """
    Evaluate Full-Annulus B1-Direct at W_in = 13, t_guard = 5 across all 7706 x 665
    pixels (EVAL_STRIDE = 1) for Regime B (budget sparse) and Regime C (full unthinned),
    apply mask-aware GaussGM (sigma = 2, 3), build strict swath-eroded masks for
    W_in = 13/17/25, and persist to a new companion HDF5 file.
    """
    full_h, full_w = int(meta["full_h"]), int(meta["full_w"])

    # Load valid_mask from existing full-strip results (STRICTLY READ-ONLY)
    if not existing_h5_path.exists():
        raise FileNotFoundError(f"Reference full-strip HDF5 not found: {existing_h5_path}")
    with h5py.File(existing_h5_path, "r") as hf_ref:
        if "masks/valid_mask" not in hf_ref:
            raise KeyError(f"Missing 'masks/valid_mask' in {existing_h5_path}")
        ref_valid_u8 = hf_ref["masks/valid_mask"][:]
        if ref_valid_u8.shape != (full_h, full_w):
            raise ValueError(
                f"Shape mismatch: reference valid_mask {ref_valid_u8.shape} vs raw HDF5 ({full_h}, {full_w})"
            )

    # Build W_in = 13 stencils
    dr_in, dc_in = build_dense_square_stencil(W_IN_NEW)
    nb_B, L_new, sp_B = resolve_regime_nbar(W_IN_NEW, "B")
    nb_C, _, sp_C = resolve_regime_nbar(W_IN_NEW, "C")
    dr_omB, dc_omB = build_4bar_stencil(W_IN_NEW, nb_B, bar_thickness=1)
    dr_omC, dc_omC = build_4bar_stencil(W_IN_NEW, nb_C, bar_thickness=1)

    if L_new != W_GUARD_NEW or nb_B != 9 or int(dr_omB.size) != 36 or nb_C != 23 or int(dr_omC.size) != 92:
        raise AssertionError(
            f"Unexpected W_in=13 4-bar geometry: L={L_new}, B=({nb_B},{dr_omB.size}), C=({nb_C},{dr_omC.size})"
        )

    print(
        f"W_in = {W_IN_NEW}, t_guard = {T_GUARD} -> W_guard = {W_GUARD_NEW}, W_out = {W_OUT_NEW}, |W_in| = {dr_in.size}\n"
        f"  Regime B (Budget Sparse)  : n_bar = {nb_B:2d}, |Omega| = {dr_omB.size:2d}, "
        f"|Omega|/|W_in| = {dr_omB.size / dr_in.size:.4f}, spacing = {sp_B:.2f} px\n"
        f"  Regime C (Full Unthinned) : n_bar = {nb_C:2d}, |Omega| = {dr_omC.size:2d}, "
        f"|Omega|/|W_in| = {dr_omC.size / dr_in.size:.4f}, spacing = {sp_C:.2f} px"
    )

    def _to_gpu_pair(dr: np.ndarray, dc: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(dr).to(device=device, dtype=torch.long),
            torch.from_numpy(dc).to(device=device, dtype=torch.long),
        )

    st_in = _to_gpu_pair(dr_in, dc_in)
    st_omB = _to_gpu_pair(dr_omB, dc_omB)
    st_omC = _to_gpu_pair(dr_omC, dc_omC)

    max_halo = ERODE_W13_PX + 2  # 15 px (> max bar offset g = 12)

    w13_maps: dict[str, np.ndarray] = {
        "V_raw_3em_w13": np.full((full_h, full_w), np.nan, dtype=np.float32),
        "Vol_omega_w13_budget": np.full((full_h, full_w), np.nan, dtype=np.float32),
        "Vol_Omega_w13_fullbar": np.full((full_h, full_w), np.nan, dtype=np.float32),
        "B1_w13_budget": np.full((full_h, full_w), np.nan, dtype=np.float32),
        "B1_w13_fullbar": np.full((full_h, full_w), np.nan, dtype=np.float32),
    }
    valid_check = np.zeros((full_h, full_w), dtype=np.uint8)

    runtimes = {
        "load_h5": 0.0,
        "V_raw_3em_w13": 0.0,
        "B1_w13_budget": 0.0,
        "B1_w13_fullbar": 0.0,
        "gauss_gm_w13": 0.0,
        "save_h5": 0.0,
    }

    chunks: list[tuple[int, int, int, int]] = []
    for ev_r0 in range(0, full_h, CHUNK_EVAL_ROWS):
        ev_r1 = min(full_h, ev_r0 + CHUNK_EVAL_ROWS)
        ld_r0 = max(0, ev_r0 - max_halo)
        ld_r1 = min(full_h, ev_r1 + max_halo)
        chunks.append((ld_r0, ld_r1, ev_r0, ev_r1))

    print(f"\n--- PART 1: Full-Strip GPU Compute (W_in = 13, EVAL_STRIDE = 1, {len(chunks)} chunks) ---")
    t_sweep0 = time.perf_counter()
    for ci, (ld_r0, ld_r1, ev_r0, ev_r1) in enumerate(chunks, start=1):
        t0 = time.perf_counter()
        cube_s, v_px, _ = load_rows_scaled(h5_raw_path, ld_r0, ld_r1, 0, full_w, meta)
        runtimes["load_h5"] += time.perf_counter() - t0

        sl_l0 = ev_r0 - ld_r0
        sl_l1 = ev_r1 - ld_r0
        v_ev = v_px[sl_l0:sl_l1]
        valid_check[ev_r0:ev_r1] = v_ev.astype(np.uint8)

        # Pad chunk by max_halo on all 4 sides with valid=False so stencil indexing is always in-bounds
        cube_pad = np.pad(
            cube_s,
            ((0, 0), (max_halo, max_halo), (max_halo, max_halo)),
            mode="constant",
            constant_values=0.0,
        )
        valid_pad = np.pad(
            v_px,
            ((max_halo, max_halo), (max_halo, max_halo)),
            mode="constant",
            constant_values=False,
        )
        del cube_s
        cube_t = torch.from_numpy(cube_pad).to(device)
        valid_t = torch.from_numpy(valid_pad).to(device)
        del cube_pad, valid_pad

        ev_rr, ev_cc = np.where(v_ev)
        r_pad_t = torch.from_numpy(ev_rr + sl_l0 + max_halo).to(device=device, dtype=torch.long)
        c_pad_t = torch.from_numpy(ev_cc + max_halo).to(device=device, dtype=torch.long)
        gr_idx = ev_rr + ev_r0
        gc_idx = ev_cc

        # 1) Shared W_in = 13 inner volume
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        vin = gpu_vol3em_stencil(cube_t, valid_t, r_pad_t, c_pad_t, st_in[0], st_in[1], MIN_VALID_FRAC_IN)
        torch.cuda.synchronize()
        runtimes["V_raw_3em_w13"] += time.perf_counter() - t0

        # 2) Regime B (Budget Sparse, n_bar = 9)
        t0 = time.perf_counter()
        vom_B = gpu_vol3em_stencil(cube_t, valid_t, r_pad_t, c_pad_t, st_omB[0], st_omB[1], MIN_VALID_FRAC_OMEGA)
        b1_B = torch.sqrt(vin / (vom_B + B1_EPS))
        torch.cuda.synchronize()
        runtimes["B1_w13_budget"] += time.perf_counter() - t0

        # 3) Regime C (Full Unthinned, n_bar = 23)
        t0 = time.perf_counter()
        vom_C = gpu_vol3em_stencil(cube_t, valid_t, r_pad_t, c_pad_t, st_omC[0], st_omC[1], MIN_VALID_FRAC_OMEGA)
        b1_C = torch.sqrt(vin / (vom_C + B1_EPS))
        torch.cuda.synchronize()
        runtimes["B1_w13_fullbar"] += time.perf_counter() - t0

        w13_maps["V_raw_3em_w13"][gr_idx, gc_idx] = vin.to(torch.float32).cpu().numpy()
        w13_maps["Vol_omega_w13_budget"][gr_idx, gc_idx] = vom_B.to(torch.float32).cpu().numpy()
        w13_maps["Vol_Omega_w13_fullbar"][gr_idx, gc_idx] = vom_C.to(torch.float32).cpu().numpy()
        w13_maps["B1_w13_budget"][gr_idx, gc_idx] = b1_B.to(torch.float32).cpu().numpy()
        w13_maps["B1_w13_fullbar"][gr_idx, gc_idx] = b1_C.to(torch.float32).cpu().numpy()

        del vin, vom_B, b1_B, vom_C, b1_C, cube_t, valid_t
        torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t_sweep0
        frac = ev_r1 / float(full_h)
        eta = elapsed * (1.0 - frac) / max(frac, 1e-6)
        print(
            f"  [Chunk {ci}/{len(chunks)}] rows {ev_r0:4d}:{ev_r1:4d} ({len(ev_rr):6d} valid px) | "
            f"elapsed={elapsed:5.1f}s | ETA={eta:5.1f}s"
        )

    # Fail-fast verification: raw valid_mask matches reference HDF5 valid_mask identically
    if not np.array_equal(valid_check, ref_valid_u8):
        diff_cnt = int(np.sum(valid_check != ref_valid_u8))
        raise RuntimeError(
            f"Valid mask mismatch vs. {existing_h5_path.name}: {diff_cnt} differing pixels."
        )

    # Build strict swath-edge eroded masks (Chebyshev 3x3 square erosion, border_value=0)
    valid_bool = ref_valid_u8 == 1
    struct3 = np.ones((3, 3), dtype=bool)
    eroded_masks: dict[str, np.ndarray] = {
        "swath_eroded_w13": ndimage.binary_erosion(valid_bool, structure=struct3, iterations=ERODE_W13_PX),
        "swath_eroded_w17": ndimage.binary_erosion(valid_bool, structure=struct3, iterations=ERODE_W17_PX),
        "swath_eroded_w25": ndimage.binary_erosion(valid_bool, structure=struct3, iterations=ERODE_W25_PX),
    }

    # Apply strictly mask-aware GaussGM (sigma = 2.0, 3.0) to W_in = 13 maps using swath_eroded_w13
    t_gm0 = time.perf_counter()
    sw13 = eroded_masks["swath_eroded_w13"]
    w13_maps["B1_w13_budget_GaussGM_s2"] = apply_geometric_mean_filter(
        w13_maps["B1_w13_budget"], "gauss", 2.0, valid_override=sw13, min_valid_weight=GM_MIN_VALID_WEIGHT
    )
    w13_maps["B1_w13_budget_GaussGM_s3"] = apply_geometric_mean_filter(
        w13_maps["B1_w13_budget"], "gauss", 3.0, valid_override=sw13, min_valid_weight=GM_MIN_VALID_WEIGHT
    )
    w13_maps["B1_w13_fullbar_GaussGM_s2"] = apply_geometric_mean_filter(
        w13_maps["B1_w13_fullbar"], "gauss", 2.0, valid_override=sw13, min_valid_weight=GM_MIN_VALID_WEIGHT
    )
    w13_maps["B1_w13_fullbar_GaussGM_s3"] = apply_geometric_mean_filter(
        w13_maps["B1_w13_fullbar"], "gauss", 3.0, valid_override=sw13, min_valid_weight=GM_MIN_VALID_WEIGHT
    )
    runtimes["gauss_gm_w13"] = time.perf_counter() - t_gm0

    # Fail-fast NaN check inside swath_eroded_w13
    for k in (
        "V_raw_3em_w13",
        "B1_w13_budget",
        "B1_w13_fullbar",
        "B1_w13_budget_GaussGM_s2",
        "B1_w13_fullbar_GaussGM_s2",
    ):
        n_fin = int(np.isfinite(w13_maps[k][sw13]).sum())
        if n_fin < 0.90 * int(sw13.sum()):
            raise RuntimeError(
                f"Unexpected NaN loss in '{k}': only {n_fin}/{int(sw13.sum())} finite inside swath_eroded_w13."
            )

    # Persist to NEW companion HDF5 (never modifies archB1_3em_fullstrip_results.h5)
    t_h5 = time.perf_counter()
    out_w13_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_w13_h5, "w") as hf:
        hf.attrs["source_hdf5"] = str(h5_raw_path)
        hf.attrs["reference_fullstrip_h5"] = str(existing_h5_path)
        hf.attrs["eval_stride"] = 1
        write_band_mask_attrs(hf, meta["wl_all"], raw_fill_invalid_mask=meta.get("raw_fill_invalid_mask"))
        hf.attrs["n_star"] = int(N_STAR)
        hf.attrs["W_in"] = int(W_IN_NEW)
        hf.attrs["t_guard_px"] = int(T_GUARD)
        hf.attrs["W_guard"] = int(W_GUARD_NEW)
        hf.attrs["W_out"] = int(W_OUT_NEW)
        hf.attrs["regime_B_nbar"] = int(nb_B)
        hf.attrs["regime_B_omega_cnt"] = int(dr_omB.size)
        hf.attrs["regime_C_nbar"] = int(nb_C)
        hf.attrs["regime_C_omega_cnt"] = int(dr_omC.size)
        hf.attrs["gm_min_valid_weight"] = float(GM_MIN_VALID_WEIGHT)
        hf.attrs["erode_w13_px"] = int(ERODE_W13_PX)
        hf.attrs["erode_w17_px"] = int(ERODE_W17_PX)
        hf.attrs["erode_w25_px"] = int(ERODE_W25_PX)
        if meta["geotransform"] is not None:
            hf.attrs["GeoTransform"] = meta["geotransform"]
        if meta["spatial_ref"] is not None:
            hf.attrs["spatial_ref"] = meta["spatial_ref"]

        grp = hf.create_group("maps")
        chk_2d = (min(512, full_h), full_w)
        for name, arr in w13_maps.items():
            ds = grp.create_dataset(
                name, data=arr, dtype="float32", chunks=chk_2d, compression="gzip", compression_opts=4
            )
            if meta["geotransform"] is not None:
                ds.attrs["GeoTransform"] = meta["geotransform"]

        mgrp = hf.create_group("masks")
        for mname, marr in eroded_masks.items():
            mgrp.create_dataset(
                mname,
                data=marr.astype(np.uint8),
                dtype="uint8",
                chunks=chk_2d,
                compression="gzip",
                compression_opts=4,
            )

        for rk, rv in runtimes.items():
            hf.attrs[f"runtime_{rk}_sec"] = float(rv)

    runtimes["save_h5"] = time.perf_counter() - t_h5
    # Update save_h5 runtime attr
    with h5py.File(out_w13_h5, "r+") as hf:
        hf.attrs["runtime_save_h5_sec"] = float(runtimes["save_h5"])

    print(
        f"  Saved Companion HDF5 : {out_w13_h5} ({out_w13_h5.stat().st_size / (1024**2):.1f} MB) "
        f"in {runtimes['save_h5']:.1f}s"
    )
    print(
        f"  Runtimes (s)         : load={runtimes['load_h5']:.1f} | V_in(13)={runtimes['V_raw_3em_w13']:.1f} | "
        f"RegB={runtimes['B1_w13_budget']:.1f} | RegC={runtimes['B1_w13_fullbar']:.1f} | "
        f"GaussGM={runtimes['gauss_gm_w13']:.1f} | save={runtimes['save_h5']:.1f}"
    )
    return w13_maps, eroded_masks, runtimes


# =============================================================================
# 3RD CALIBRATION PANEL RECONNAISSANCE IN ROWS [2680:2780]
# =============================================================================
def check_third_calibration_panel(
    h5_raw_path: Path,
    meta: dict,
    registry: dict[str, dict],
    rx_map: np.ndarray,
    b1_w13_full: np.ndarray,
    valid_bool: np.ndarray,
) -> list[dict]:
    """
    Scan rows [2680:2780] across the full swath width excluding +/-45 px around
    P1_20pct and P2_80pct to report whether a 3rd calibration panel (dark or bright)
    exists near the swath bottom edge (low H5 col / high user y).
    """
    full_w = int(meta["full_w"])
    cube_s, v_sub, _ = load_rows_scaled(h5_raw_path, CAL_SCAN_R0, CAL_SCAN_R1, 0, full_w, meta)
    scale_back = math.sqrt(float(meta["n_bands"]))
    wl = meta["wl_kept"]
    vis_mask = (wl >= 450.0) & (wl <= 700.0)

    # Unscaled mean full-spectrum reflectance & mean VIS reflectance
    mean_refl = np.where(v_sub, cube_s.mean(axis=0) * scale_back, np.nan)
    vis_refl = np.where(v_sub, cube_s[vis_mask].mean(axis=0) * scale_back, np.nan)

    rx_sub = rx_map[CAL_SCAN_R0:CAL_SCAN_R1, :].astype(np.float64)
    b1_sub = b1_w13_full[CAL_SCAN_R0:CAL_SCAN_R1, :].astype(np.float64)

    # Exclude +/-45 px around P1_20pct and P2_80pct and 6 px swath rim
    rr, cc = np.meshgrid(np.arange(CAL_SCAN_R0, CAL_SCAN_R1), np.arange(full_w), indexing="ij")
    excl_p12 = np.ones_like(v_sub, dtype=bool)
    for pid in ("P1_20pct", "P2_80pct"):
        pr, pc = registry[pid]["h5_rc"]
        excl_p12 &= (np.abs(rr - pr) > CAL_EXCL_PX) | (np.abs(cc - pc) > CAL_EXCL_PX)

    sw_safe = ndimage.binary_erosion(valid_bool[CAL_SCAN_R0:CAL_SCAN_R1, :], structure=np.ones((3, 3)), iterations=6)
    scan_ok = v_sub & sw_safe & excl_p12

    # Flag candidate panel pixels: very dark (<0.065), very bright (>0.34), or strong RX/B1 anomaly
    cand_px = scan_ok & (
        (mean_refl < 0.065)
        | (mean_refl > 0.34)
        | (np.isfinite(rx_sub) & (rx_sub > 150.0))
        | (np.isfinite(b1_sub) & (b1_sub > 2.2))
    )
    lbl, n_cc = ndimage.label(cand_px, structure=np.ones((3, 3), dtype=int))

    candidates: list[dict] = []
    for lab in range(1, n_cc + 1):
        m = lbl == lab
        area = int(m.sum())
        if area < 25:
            continue
        pts = np.argwhere(m)
        r_ctr = int(round(float(pts[:, 0].mean()))) + CAL_SCAN_R0
        c_ctr = int(round(float(pts[:, 1].mean())))
        ux = r_ctr
        uy = (full_w - 1) - c_ctr
        h_ext = int(pts[:, 0].max() - pts[:, 0].min() + 1)
        w_ext = int(pts[:, 1].max() - pts[:, 1].min() + 1)
        candidates.append({
            "h5_rc": (r_ctr, c_ctr),
            "user_xy": (ux, uy),
            "area_px": area,
            "extent_px": (h_ext, w_ext),
            "mean_refl": float(np.nanmean(mean_refl[m])),
            "vis_refl": float(np.nanmean(vis_refl[m])),
            "rx_peak": float(np.nanmax(rx_sub[m])) if np.any(np.isfinite(rx_sub[m])) else float("nan"),
            "b1_peak": float(np.nanmax(b1_sub[m])) if np.any(np.isfinite(b1_sub[m])) else float("nan"),
        })

    candidates.sort(key=lambda d: (d["area_px"], d["rx_peak"] if np.isfinite(d["rx_peak"]) else 0.0), reverse=True)
    return candidates[:8]


# =============================================================================
# PART 2: FULL-STRIP 3-REGIME PARITY CHECK
# =============================================================================
def compute_parity_table(
    detectors_parity: list[tuple[str, np.ndarray, np.ndarray]],
    reg_u8: np.ndarray,
    sat_bool: np.ndarray,
) -> list[dict]:
    """
    Compare 3-regime parity, brush tail volatility, boundary P99.5 Z, and % saturated
    in top 0.2% brush pixels across W_in = 13, W_in = 17, W_in = 25, R_LRX_lit, PCA_res_lit.
    """
    H = reg_u8.shape[0]
    rows_vec = np.arange(H)[:, None]
    in_brush_zone = (rows_vec < DIRT_R_NORTH - TRANSITION_HALF_PX) | (
        rows_vec > DIRT_R_SOUTH + TRANSITION_HALF_PX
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

    rows_out: list[dict] = []
    for name, arr, sw_mask in detectors_parity:
        arr64 = arr.astype(np.float64, copy=False)
        fin = np.isfinite(arr64) & sw_mask

        vd = arr64[(reg_u8 == 1) & fin]
        vs = arr64[(reg_u8 == 2) & fin]
        vh = arr64[(reg_u8 == 3) & fin]
        vbnd = arr64[(reg_u8 == 4) & fin]
        if vd.size < 1000 or vs.size < 1000 or vh.size < 1000:
            raise RuntimeError(f"Insufficient valid regime pixels for parity detector '{name}'.")

        ds_sh, ds_w = _pw(vd, vs)
        ss_sh, ss_w = _pw(vs, vh)

        bg_all = arr64[((reg_u8 == 1) | (reg_u8 == 2) | (reg_u8 == 3)) & fin & (~sat_bool)]
        bg_med = float(np.median(bg_all))
        bg_iqr = max(float(np.percentile(bg_all, 75.0) - np.percentile(bg_all, 25.0)), 1e-12)

        br_clean = arr64[in_brush_zone & fin & (~sat_bool)]
        br_vol = float(np.percentile(br_clean, 99.5) / max(float(np.median(br_clean)), 1e-12))
        bnd_p995 = (float(np.percentile(vbnd, 99.5)) - bg_med) / bg_iqr

        # % saturated (>= 0.995) among top 0.2% of ALL valid brush pixels (including saturated)
        br_all_mask = in_brush_zone & fin
        br_all_vals = arr64[br_all_mask]
        br_all_sat = sat_bool[br_all_mask]
        thr_top02 = float(np.percentile(br_all_vals, 99.8))
        top02 = br_all_vals >= thr_top02
        pct_sat_top02 = 100.0 * float(np.sum(br_all_sat & top02)) / max(int(np.sum(top02)), 1)

        rows_out.append({
            "name": name,
            "d_sun_shift": ds_sh,
            "d_sun_wass": ds_w,
            "sun_shd_shift": ss_sh,
            "sun_shd_wass": ss_w,
            "brush_vol": br_vol,
            "bnd_p995": bnd_p995,
            "pct_sat_top02": pct_sat_top02,
        })
    return rows_out


# =============================================================================
# PART 3: COMPLETE 21-OBJECT GLOBAL AUDIT & ROC TAIL EXCEEDANCE PREVIEW
# =============================================================================
def compute_21object_global_audit(
    registry: dict[str, dict],
    detectors_audit: list[tuple[str, np.ndarray, np.ndarray]],
    valid_bool: np.ndarray,
    reg_u8: np.ndarray,
    sat_bool: np.ndarray,
) -> tuple[list[dict], list[str]]:
    """
    Compute local maximum globally-standardized Z-score and global clean-background
    tail exceedance (%BG > Peak) within each object's circular match radius across
    all 8 detectors on a single unified global scale (Dirt + Brush combined).
    """
    H, W = valid_bool.shape
    cheb_dist = ndimage.distance_transform_cdt(valid_bool, metric="chessboard")

    # Build clean global background exclusion mask (excludes all 21 known objects + cal panel row band)
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    away_all = np.ones((H, W), dtype=bool)
    for rec in registry.values():
        hr, hc = rec["h5_rc"]
        er = rec["excl_radius_px"]
        away_all &= (np.abs(rr - hr) > er) | (np.abs(cc - hc) > er)

    # Exclude calibration panel zone (regime == 5) and saturated pixels from clean global background
    base_clean_bg = away_all & (~sat_bool) & (reg_u8 != 5)

    det_names = [d[0] for d in detectors_audit]
    # Precompute global clean-background median, IQR, and sorted vector for exact O(log N) exceedance
    det_stats: dict[str, tuple[float, float, np.ndarray, np.ndarray]] = {}
    for dname, arr, sw_mask in detectors_audit:
        arr64 = arr.astype(np.float64, copy=False)
        bg_mask = base_clean_bg & sw_mask & np.isfinite(arr64)
        bg_vals = arr64[bg_mask]
        if bg_vals.size < 10000:
            raise RuntimeError(f"Insufficient clean global background pixels for '{dname}': {bg_vals.size}")
        med = float(np.median(bg_vals))
        iqr = max(float(np.percentile(bg_vals, 75.0) - np.percentile(bg_vals, 25.0)), 1e-12)
        bg_sorted = np.sort(bg_vals)
        det_stats[dname] = (med, iqr, bg_sorted, arr64)

    audit_rows: list[dict] = []
    for oid, rec in registry.items():
        hr, hc = rec["h5_rc"]
        mrad = int(rec["match_radius_px"])
        r0, r1 = max(0, hr - mrad), min(H, hr + mrad + 1)
        c0, c1 = max(0, hc - mrad), min(W, hc + mrad + 1)
        yy, xx = np.ogrid[r0 - hr : r1 - hr, c0 - hc : c1 - hc]
        circ = (yy * yy + xx * xx) <= (mrad * mrad)

        # Check saturation inside inner 5x5 core of object
        s_r0, s_r1 = max(0, hr - 2), min(H, hr + 3)
        s_c0, s_c1 = max(0, hc - 2), min(W, hc + 3)
        any_sat = bool(np.any(sat_bool[s_r0:s_r1, s_c0:s_c1]))

        row_rec = {
            "id": oid,
            "group": rec["group"],
            "desc": rec["desc"],
            "user_xy": rec["user_xy"],
            "h5_rc": (hr, hc),
            "match_radius_px": mrad,
            "cheb_dist_px": int(cheb_dist[hr, hc]),
            "sat_core": any_sat,
            "Z": {},
            "pct_bg_gt": {},
            "raw_pk": {},
        }

        for dname, _, sw_mask in detectors_audit:
            med, iqr, bg_sorted, arr64 = det_stats[dname]
            patch = arr64[r0:r1, c0:c1]
            sw_patch = sw_mask[r0:r1, c0:c1]
            ok = circ & sw_patch & np.isfinite(patch)
            if not np.any(ok):
                row_rec["Z"][dname] = float("nan")
                row_rec["pct_bg_gt"][dname] = float("nan")
                row_rec["raw_pk"][dname] = float("nan")
            else:
                pk = float(np.max(patch[ok]))
                row_rec["raw_pk"][dname] = pk
                row_rec["Z"][dname] = (pk - med) / iqr
                # Exact fraction of clean full-strip background pixels strictly exceeding peak
                idx_hi = int(np.searchsorted(bg_sorted, pk, side="right"))
                n_gt = bg_sorted.size - idx_hi
                row_rec["pct_bg_gt"][dname] = 100.0 * float(n_gt) / float(bg_sorted.size)

        audit_rows.append(row_rec)

    return audit_rows, det_names


def save_audit_csv(audit_rows: list[dict], det_names: list[str], out_csv: Path) -> None:
    """Save 21-object audit table to CSV for downstream Subtask B ROC verification."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id", "group", "desc", "user_x", "user_y", "h5_r", "h5_c",
        "match_radius_px", "cheb_dist_px", "sat_core",
    ]
    for d in det_names:
        fieldnames.append(f"Z_{d}")
    for d in det_names:
        fieldnames.append(f"pctBG_gt_{d}")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in audit_rows:
            row_dict = {
                "id": r["id"],
                "group": r["group"],
                "desc": r["desc"],
                "user_x": r["user_xy"][0],
                "user_y": r["user_xy"][1],
                "h5_r": r["h5_rc"][0],
                "h5_c": r["h5_rc"][1],
                "match_radius_px": r["match_radius_px"],
                "cheb_dist_px": r["cheb_dist_px"],
                "sat_core": int(r["sat_core"]),
            }
            for d in det_names:
                row_dict[f"Z_{d}"] = f"{r['Z'][d]:.4f}" if np.isfinite(r["Z"][d]) else "NaN"
                row_dict[f"pctBG_gt_{d}"] = (
                    f"{r['pct_bg_gt'][d]:.6f}" if np.isfinite(r["pct_bg_gt"][d]) else "NaN"
                )
            w.writerow(row_dict)


# =============================================================================
# PART 4: 300 DPI VERIFICATION FIGURE
# =============================================================================
def plot_figA_verification(
    rgb_full: np.ndarray,
    audit_rows: list[dict],
    out_path: Path,
) -> None:
    """
    Fig A:
      Top    : 3 x 7 grid of 40 x 40 cm RGB thumbnails centered on all 21 objects with
               match-radius circles to visually confirm exact coordinates.
      Bottom : (Left) Grouped global Z-scores for B1 GaussGM variants across all 21 objects;
               (Right) Scale-free Global Tail Exceedance (%BG > Peak) heatmap across
               W13_full_GausS2, W13_full_GausS3, W17_full_GausS2, W25_med_GausS2, R_LRX_lit.
    """
    H, W, _ = rgb_full.shape
    grp_colors = {
        "primary_dirt": "#00E5FF",
        "larger_dirt": "#FF9100",
        "cal_panel": "#FFD600",
        "confirmed_brush": "#00E676",
        "unconfirmed_brush": "#FF4081",
    }

    fig = plt.figure(figsize=(20.0, 13.8), constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.18, 1.0], hspace=0.18)

    # Top: 3 x 7 RGB thumbnails (40 x 40 cm -> +/-20 px)
    thumb_gs = outer[0].subgridspec(3, 7, wspace=0.10, hspace=0.30)
    hw = 20
    for idx, r in enumerate(audit_rows):
        ax = fig.add_subplot(thumb_gs[idx // 7, idx % 7])
        hr, hc = r["h5_rc"]
        y0, y1 = max(0, hr - hw), min(H, hr + hw + 1)
        x0, x1 = max(0, hc - hw), min(W, hc + hw + 1)
        patch = rgb_full[y0:y1, x0:x1]
        ax.imshow(patch, extent=[x0 - hc, x1 - hc, y1 - hr, y0 - hr])
        col = grp_colors[r["group"]]
        ax.axhline(0, color=col, lw=0.7, ls=":", alpha=0.85)
        ax.axvline(0, color=col, lw=0.7, ls=":", alpha=0.85)
        ax.add_patch(
            Circle((0.0, 0.0), radius=float(r["match_radius_px"]), fill=False, edgecolor=col, lw=1.4, ls="--")
        )
        ux, uy = r["user_xy"]
        ax.set_title(
            f"{r['id']} | u({ux},{uy})\nh5({hr},{hc}) r={r['match_radius_px']}px",
            fontsize=7.6, fontweight="bold", pad=2.5,
        )
        ax.set_xlim(-hw, hw)
        ax.set_ylim(hw, -hw)
        ax.set_xticks([-15, 0, 15])
        ax.set_yticks([-15, 0, 15])
        ax.tick_params(labelsize=6.5)

    # Bottom: 2-column analytical summary
    bot_gs = outer[1].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.16)

    # Bottom-Left: Grouped Global Z-score bar chart for B1-Direct GaussGM models
    ax_bar = fig.add_subplot(bot_gs[0])
    b1_plot_keys = [
        ("W13_full_GausS2", "W13 Full GaussS2", "#1B9E77"),
        ("W13_full_GausS3", "W13 Full GaussS3", "#2B8CBE"),
        ("W17_full_GausS2", "W17 Full GaussS2", "#D95F02"),
        ("W25_med_GausS2", "W25 Med GaussS2", "#7570B3"),
    ]
    ids = [r["id"] for r in audit_rows]
    x = np.arange(len(ids))
    bw = 0.20
    for k_i, (dk, lbl, clr) in enumerate(b1_plot_keys):
        vals = [r["Z"][dk] if np.isfinite(r["Z"][dk]) else 0.0 for r in audit_rows]
        ax_bar.bar(x + (k_i - 1.5) * bw, vals, width=bw, color=clr, label=lbl, alpha=0.92)

    # Vertical group separators
    for sep_x in (8.5, 13.5, 15.5, 16.5):
        ax_bar.axvline(sep_x, color="0.45", ls="--", lw=0.9)
    ax_bar.axhline(3.0, color="crimson", ls=":", lw=1.0, alpha=0.8, label="Ref Z = 3.0")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(ids, rotation=45, ha="right", fontsize=8.0)
    ax_bar.set_ylabel("Global Standardized Peak Z-Score (Dirt + Brush Combined)", fontsize=9.2)
    ax_bar.set_title("(a) 21-Object Global Z-Scores Across B1-Direct Scales (Full-Annulus + GaussGM)", fontsize=10.2, fontweight="bold")
    ax_bar.grid(True, axis="y", alpha=0.28)
    ax_bar.legend(fontsize=8.0, loc="upper left", ncol=2)

    # Highlight L5, BC1, BU1, BU4 along x-axis labels
    hi_set = {"L5", "BC1", "BU1", "BU4"}
    for tick_lbl in ax_bar.get_xticklabels():
        if tick_lbl.get_text() in hi_set:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#B71C1C")

    # Bottom-Right: Scale-free Global Tail Exceedance (%BG > Peak) Heatmap (includes R_LRX_lit!)
    ax_hm = fig.add_subplot(bot_gs[1])
    hm_keys = [
        ("W13_full_GausS2", "W13\nGausS2"),
        ("W13_full_GausS3", "W13\nGausS3"),
        ("W17_full_GausS2", "W17\nGausS2"),
        ("W25_med_GausS2", "W25\nGausS2"),
        ("R_LRX_lit", "R_LRX\nlit"),
    ]
    mat_pct = np.full((len(ids), len(hm_keys)), np.nan, dtype=np.float64)
    for i, r in enumerate(audit_rows):
        for j, (dk, _) in enumerate(hm_keys):
            mat_pct[i, j] = r["pct_bg_gt"][dk]

    # Display -log10(pct + 1e-4): higher (brighter yellow-green) = lower FAR = better ROC rank
    mat_disp = -np.log10(np.clip(mat_pct, 0.0, 100.0) + 1e-4)
    im = ax_hm.imshow(mat_disp, aspect="auto", cmap="viridis", vmin=0.0, vmax=4.0)
    ax_hm.set_xticks(np.arange(len(hm_keys)))
    ax_hm.set_xticklabels([lbl for _, lbl in hm_keys], fontsize=8.5)
    ax_hm.set_yticks(np.arange(len(ids)))
    ax_hm.set_yticklabels(ids, fontsize=8.0)
    for i in range(len(ids)):
        for j in range(len(hm_keys)):
            v = mat_pct[i, j]
            if not np.isfinite(v):
                txt, tc = "NaN", "red"
            elif v < 0.001:
                txt = f"{v:.4f}%"
                tc = "black"
            elif v < 0.1:
                txt = f"{v:.3f}%"
                tc = "black" if mat_disp[i, j] > 2.2 else "white"
            else:
                txt = f"{v:.2f}%"
                tc = "black" if mat_disp[i, j] > 2.2 else "white"
            ax_hm.text(j, i, txt, ha="center", va="center", fontsize=6.8, color=tc, fontweight="bold" if v < 0.05 else "normal")

    for sep_y in (8.5, 13.5, 15.5, 16.5):
        ax_hm.axhline(sep_y, color="white", lw=1.2, ls="--")

    cb = plt.colorbar(im, ax=ax_hm, pad=0.02, shrink=0.92)
    cb.set_label(r"$-\log_{10}(\%\mathrm{BG}>\mathrm{Peak} + 10^{-4})$  (Higher = Lower FAR)", fontsize=8.2)
    ax_hm.set_title("(b) Global ROC Tail Preview: % Clean Background Exceeding Object Peak", fontsize=10.2, fontweight="bold")

    fig.suptitle(
        "Subtask A: 21-Object Ground-Truth Verification (User x,y -> H5 r,c) & Full-Strip W_in = 13 Global Audit",
        fontsize=12.8, fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
def main() -> None:
    t_all0 = time.perf_counter()
    OUT_ROC_DIR.mkdir(parents=True, exist_ok=True)

    tee = TeeLogger(OUT_LOG_TXT)
    sys.stdout = tee
    try:
        print("=" * 120)
        print("Subtask A: Full-Strip Full-Annulus B1-Direct (W_in = 13, t_guard = 5) & 21-Object Global Target Audit")
        print("=" * 120)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for full-strip EVAL_STRIDE = 1 W_in = 13 compute.")
        device = torch.device("cuda")
        print(f"GPU Device           : {torch.cuda.get_device_name(0)}")
        print(f"Raw HySpex HDF5      : {H5_PATH}")
        print(f"Reference HDF5 (RO)  : {EXISTING_FULLSTRIP_H5}")
        print(f"New Companion HDF5   : {OUT_W13_H5}")
        print(f"Log & Figure Output  : {OUT_ROC_DIR}")

        meta = inspect_h5_metadata(H5_PATH)
        if int(meta["n_bands"]) != EXPECTED_CLEAN_BANDS:
            raise RuntimeError(f"Expected {EXPECTED_CLEAN_BANDS} retained bands, got {meta['n_bands']}.")
        registry = build_object_registry(int(meta["full_w"]))

        # Part 1: Full-strip W_in = 13 compute & companion HDF5 persistence
        w13_maps, eroded_masks, runtimes = compute_and_save_w13_fullstrip(
            H5_PATH, EXISTING_FULLSTRIP_H5, OUT_W13_H5, meta, device
        )

        # Load read-only reference maps & masks from archB1_3em_fullstrip_results.h5
        print("\nLoading reference maps & masks (read-only) from archB1_3em_fullstrip_results.h5 ...")
        with h5py.File(EXISTING_FULLSTRIP_H5, "r") as hf_ref:
            req_keys = (
                "maps/B1_direct_fullbar",
                "maps/B1_direct_medobj",
                "maps/R_LRX_lit",
                "maps/PCA_res_lit",
                "masks/valid_mask",
                "masks/saturation_mask",
                "masks/regime_mask",
                "masks/truecolor_rgb",
            )
            for rk in req_keys:
                if rk not in hf_ref:
                    raise KeyError(f"Missing required dataset '{rk}' in {EXISTING_FULLSTRIP_H5}")
            b1_w17_full = hf_ref["maps/B1_direct_fullbar"][:]
            b1_w25_med = hf_ref["maps/B1_direct_medobj"][:]
            rx_lit = hf_ref["maps/R_LRX_lit"][:]
            pca_lit = hf_ref["maps/PCA_res_lit"][:]
            valid_bool = hf_ref["masks/valid_mask"][:] == 1
            sat_bool = hf_ref["masks/saturation_mask"][:] == 1
            reg_u8 = hf_ref["masks/regime_mask"][:]
            rgb_full = hf_ref["masks/truecolor_rgb"][:]

        # Compute GaussGM_s2 in-memory for reference W_in = 17 & W_in = 25 (zero raw recompute)
        t_ref_gm = time.perf_counter()
        sw13 = eroded_masks["swath_eroded_w13"]
        sw17 = eroded_masks["swath_eroded_w17"]
        sw25 = eroded_masks["swath_eroded_w25"]
        b1_w17_full_s2 = apply_geometric_mean_filter(
            b1_w17_full, "gauss", 2.0, valid_override=sw17, min_valid_weight=GM_MIN_VALID_WEIGHT
        )
        b1_w25_med_s2 = apply_geometric_mean_filter(
            b1_w25_med, "gauss", 2.0, valid_override=sw25, min_valid_weight=GM_MIN_VALID_WEIGHT
        )
        print(f"  Computed W17 & W25 GaussGM_s2 in-memory in {time.perf_counter() - t_ref_gm:.2f}s")

        # 3rd Calibration Panel Check in rows 2680:2780
        print(f"\n--- CALIBRATION ZONE CHECK: Rows [{CAL_SCAN_R0}:{CAL_SCAN_R1}] (excl. +/-{CAL_EXCL_PX} px around P1/P2) ---")
        cal_cands = check_third_calibration_panel(
            H5_PATH, meta, registry, rx_lit, w13_maps["B1_w13_fullbar"], valid_bool
        )
        if not cal_cands:
            print("  No anomalous candidate clusters (>= 25 px) detected outside P1/P2 in rows 2680:2780.")
        else:
            print("  # | User (x,y)  | H5 (r,c)    | Area | Ext(H×W) | MeanRefl | VisRefl |  R_LRX pk | W13_B1 pk")
            print("  " + "-" * 96)
            for ci, c in enumerate(cal_cands, start=1):
                ux, uy = c["user_xy"]
                hr, hc = c["h5_rc"]
                he, we = c["extent_px"]
                print(
                    f"  {ci} | ({ux:4d},{uy:3d}) | ({hr:4d},{hc:3d}) | {c['area_px']:4d} | "
                    f"{he:3d}×{we:<3d}  | {c['mean_refl']:8.4f} | {c['vis_refl']:7.4f} | "
                    f"{c['rx_peak']:9.1f} | {c['b1_peak']:9.3f}"
                )

        # Part 2: Full-Strip 3-Regime Parity Table
        detectors_parity = [
            ("B1_w13_budget_Raw", w13_maps["B1_w13_budget"], sw13),
            ("B1_w13_budget_GausS2", w13_maps["B1_w13_budget_GaussGM_s2"], sw13),
            ("B1_w13_budget_GausS3", w13_maps["B1_w13_budget_GaussGM_s3"], sw13),
            ("B1_w13_fullbar_Raw", w13_maps["B1_w13_fullbar"], sw13),
            ("B1_w13_fullbar_GausS2", w13_maps["B1_w13_fullbar_GaussGM_s2"], sw13),
            ("B1_w13_fullbar_GausS3", w13_maps["B1_w13_fullbar_GaussGM_s3"], sw13),
            ("B1_w17_fullbar_Raw", b1_w17_full, sw17),
            ("B1_w17_fullbar_GausS2", b1_w17_full_s2, sw17),
            ("B1_w25_medobj_Raw", b1_w25_med, sw25),
            ("B1_w25_medobj_GausS2", b1_w25_med_s2, sw25),
            ("R_LRX_lit", rx_lit, sw17),
            ("PCA_res_lit", pca_lit, sw17),
        ]
        parity_rows = compute_parity_table(detectors_parity, reg_u8, sat_bool)

        print("\n--- PART 2: Full-Strip 3-Regime Parity Table (Strict Swath-Eroded Masks) ---")
        print(
            f"{'Detector':22s} | {'D-Sun |Δ|':>9s} | {'D-Sun W':>7s} | {'Sun-Shd |Δ|':>11s} | "
            f"{'Sun-Shd W':>9s} | {'Br P99.5/M':>10s} | {'Bnd P99.5Z':>10s} | {'%Sat Top0.2%':>12s}"
        )
        print("-" * 110)
        for pr in parity_rows:
            print(
                f"{pr['name']:22s} | {pr['d_sun_shift']:9.3f} | {pr['d_sun_wass']:7.3f} | "
                f"{pr['sun_shd_shift']:11.3f} | {pr['sun_shd_wass']:9.3f} | "
                f"{pr['brush_vol']:10.3f} | {pr['bnd_p995']:10.2f} | {pr['pct_sat_top02']:11.2f}%"
            )

        # Part 3: 21-Object Global Audit & Tail Exceedance Preview
        detectors_audit = [
            ("W13_full_Raw", w13_maps["B1_w13_fullbar"], sw13),
            ("W13_full_GausS2", w13_maps["B1_w13_fullbar_GaussGM_s2"], sw13),
            ("W13_full_GausS3", w13_maps["B1_w13_fullbar_GaussGM_s3"], sw13),
            ("W13_bud_GausS2", w13_maps["B1_w13_budget_GaussGM_s2"], sw13),
            ("W17_full_GausS2", b1_w17_full_s2, sw17),
            ("W25_med_GausS2", b1_w25_med_s2, sw25),
            ("R_LRX_lit", rx_lit, sw17),
            ("PCA_res_lit", pca_lit, sw17),
        ]
        audit_rows, det_names = compute_21object_global_audit(
            registry, detectors_audit, valid_bool, reg_u8, sat_bool
        )
        save_audit_csv(audit_rows, det_names, OUT_CSV)

        print("\n--- PART 3A: 21-Object Global Standardized Peak Z-Scores (Single Global Dirt+Brush Scale) ---")
        hdr_z = (
            f"{'ID':8s} | {'User(x,y)':11s} | {'H5(r,c)':11s} | {'R':>2s} | {'Dsw':>3s} | {'Sat':>3s} | "
            + " | ".join(f"{dn[:9]:>9s}" for dn in det_names)
        )
        print(hdr_z)
        print("-" * len(hdr_z))
        for ar in audit_rows:
            ux, uy = ar["user_xy"]
            hr, hc = ar["h5_rc"]
            z_str = " | ".join(
                f"{ar['Z'][dn]:9.2f}" if np.isfinite(ar["Z"][dn]) else f"{'NaN':>9s}" for dn in det_names
            )
            print(
                f"{ar['id']:8s} | ({ux:4d},{uy:3d}) | ({hr:4d},{hc:3d}) | {ar['match_radius_px']:2d} | "
                f"{ar['cheb_dist_px']:3d} | {'Y' if ar['sat_core'] else 'N':>3s} | {z_str}"
            )

        print("\n--- PART 3B: 21-Object Global ROC Tail Preview (% Clean Full-Strip BG > Object Peak; Lower = Better) ---")
        hdr_p = (
            f"{'ID':8s} | {'Group':17s} | "
            + " | ".join(f"{dn[:9]:>9s}" for dn in det_names)
        )
        print(hdr_p)
        print("-" * len(hdr_p))
        for ar in audit_rows:
            p_str = " | ".join(
                f"{ar['pct_bg_gt'][dn]:8.4f}%" if np.isfinite(ar["pct_bg_gt"][dn]) else f"{'NaN':>9s}"
                for dn in det_names
            )
            print(f"{ar['id']:8s} | {ar['group']:17s} | {p_str}")

        # Part 4: Generate 300 DPI Verification Figure
        t_fig0 = time.perf_counter()
        plot_figA_verification(rgb_full, audit_rows, OUT_FIG)
        print(f"\nSaved 300 DPI verification figure : {OUT_FIG} ({OUT_FIG.stat().st_size / 1024:.1f} KB) in {time.perf_counter() - t_fig0:.2f}s")
        print(f"Saved 21-object audit CSV         : {OUT_CSV}")
        print(f"Saved full runtime log            : {OUT_LOG_TXT}")
        print(f"Total Subtask A wall time         : {time.perf_counter() - t_all0:.2f}s")
    finally:
        sys.stdout = tee._terminal
        tee.close()


if __name__ == "__main__":
    main()
