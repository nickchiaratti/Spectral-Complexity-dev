"""
Architecture C Guard-Spacing Sweep & PSF/Profile Evaluation on 19 Verified Target Chips
=======================================================================================
GPU-accelerated (EVAL_STRIDE = 1) evaluation of Architecture C (Vol_5^{3EM} 3x3 inner
core union with 5 outer-annulus geometries C0, C1a, C1b, C2, C3 plus optional fixed-|Omega|
controls C2_fix24, C3_fix16) across 11 symmetric guard widths W_guard in {15, 17, ..., 35}
(t_guard = 6..16 px/side) on 51 x 51 cm chips centered on all 19 verified objects:
  - Cohort A (Primary Dirt Grid) : T1-T9 (N = 9; non-saturated N = 7 excl. T2, T3)
  - Cohort B (Larger Dirt)       : L1-L5 (N = 5)
  - Cohort C (Brush Targets)     : BC1, BU1-BU4 (N = 5)

Reads ONLY 95 x 95 slabs around the 19 target centroids from the clean 319-band HySpex
cube (never loads the full strip), enforces strict no-fill masking (logging BU3 near-swath
partial-annulus valid fractions), computes PSF/FWHM/moat/self-contamination metrics, and
exports CSV tables + 4 publication-grade 300 DPI figures under:
    spectral_complexity_tests/annular_volume/archC_methodology/guard_sweep/
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

# Prevent OpenMP duplicate-library abort and BLAS thread oversubscription on Windows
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
from matplotlib.colors import Normalize
import numpy as np

ARCHC_DIR = Path(__file__).resolve().parent
ANNULAR_DIR = ARCHC_DIR.parent
if str(ANNULAR_DIR) not in sys.path:
    sys.path.insert(0, str(ANNULAR_DIR))

from hyspex_band_mask import (
    BAND_MASK_TAG,
    EXPECTED_CLEAN_BANDS,
    get_hyspex_clean_band_mask,
)
from run_archB1_3em_fullstrip import (
    B1_EPS,
    H5_PATH as VERIFIED_RAW_H5_PATH,
    N_STAR,
    SAT_THRESH,
    build_dense_square_stencil,
    gpu_vol3em_stencil,
)
from stepA_fullstrip_w13_and_target_audit import _RAW_21_OBJECTS


# =============================================================================
# TOP-OF-FILE CONFIGURATION, PATHS & PHYSICAL CONSTANTS
# =============================================================================
# Default raw HySpex HDF5 path imported from verified run_archB1_3em_fullstrip.py
# (can be overridden via CLI --h5 if using an alternate ortho stack filename).
RAW_H5_PATH: Path = VERIFIED_RAW_H5_PATH

# Read-only 319-band reference full-strip HDF5s (for optional PSF/profile overlays)
REF_FULLSTRIP_H5: Path = (
    ANNULAR_DIR / "archB1_3em_outputs_319b" / "archB1_3em_fullstrip_results_319b.h5"
)
REF_W13_H5: Path = (
    ANNULAR_DIR / "archB1_3em_outputs_319b" / "archB1_w13_fullstrip_319b.h5"
)

OUT_DIR: Path = ARCHC_DIR / "guard_sweep"
OUT_LOG_TXT: Path = OUT_DIR / "archC_guard_sweep_summary.txt"
OUT_CSV_TARGET: Path = OUT_DIR / "archC_guard_sweep_per_target.csv"
OUT_CSV_COHORT: Path = OUT_DIR / "archC_guard_sweep_cohort_summary.csv"

FULL_STRIP_WIDTH: int = 665
W_IN: int = 3                          # Fixed 3x3 inner core (9 px)
CHIP_HALF_PX: int = 25                 # 51 x 51 cm evaluation chip (+/-25 cm)
CHIP_SIZE: int = 2 * CHIP_HALF_PX + 1  # 51
HALO_PX: int = 22                      # >= 22 px halo (supports C1a at W_guard=35, r_max=20)
SLAB_HALF_PX: int = CHIP_HALF_PX + HALO_PX  # 47 -> 95 x 95 slab

GUARD_SWEEP_LIST: tuple[int, ...] = (15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35)
# Single source-of-truth baseline guard spacing (cm = px, odd integer in GUARD_SWEEP_LIST).
# Changing this value updates figG1-figG4 reference lines/bottom strips AND all
# cohort/per-object baseline panels & filenames in plot_archC_figG3_all19_objects.py.
BASELINE_W_GUARD: int = 35


def get_figG3_guard_widths(baseline_wg: int = BASELINE_W_GUARD) -> tuple[int, ...]:
    """
    Return the 5 guard widths displayed in figG3's 5x5 top evolution grid,
    guaranteeing `baseline_wg` is included in sorted order.
    """
    if baseline_wg not in GUARD_SWEEP_LIST:
        raise ValueError(
            f"BASELINE_W_GUARD={baseline_wg} must be in GUARD_SWEEP_LIST={GUARD_SWEEP_LIST}"
        )
    base = [15, 21, 25, 31, 35]
    if baseline_wg in base:
        return tuple(base)
    interior_idx = min((1, 2, 3), key=lambda idx: abs(base[idx] - baseline_wg))
    base[interior_idx] = baseline_wg
    return tuple(sorted(base))

PRIMARY_CONFIGS: tuple[str, ...] = ("C0", "C1a", "C1b", "C2", "C3")
INCLUDE_FIXED_N_CONTROL: bool = True
CONTROL_CONFIGS: tuple[str, ...] = ("C2_fix24", "C3_fix16")

MIN_OMEGA_VALID_FRAC: float = 0.75     # Require >= 75% valid Omega pixels
MIN_OMEGA_VALID_CNT: int = 6           # and >= 6 valid Omega pixels
ARCHC_EPS: float = B1_EPS              # 1e-30 underflow-only guard

SATURATED_PRIMARY_IDS: frozenset[str] = frozenset({"T2", "T3"})
BG_COLLAR_R_MIN: float = 18.0          # Clean outer chip collar [18, 25] cm
BG_COLLAR_R_MAX: float = 25.0

CONFIG_COLORS: dict[str, str] = {
    "C0": "#1D4E89",
    "C1a": "#D63B3B",
    "C1b": "#E67E22",
    "C2": "#2E8B57",
    "C3": "#7B2CBF",
    "C2_fix24": "#66BB6A",
    "C3_fix16": "#BA68C8",
}
CONFIG_MARKERS: dict[str, str] = {
    "C0": "o",
    "C1a": "s",
    "C1b": "^",
    "C2": "D",
    "C3": "P",
    "C2_fix24": "d",
    "C3_fix16": "X",
}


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
# 1. VERIFIED 19-OBJECT REGISTRY (EXCLUDING P1/P2 CALIBRATION PANELS)
# =============================================================================
def user_xy_to_h5_rc(ux: int, uy: int, full_w: int = FULL_STRIP_WIDTH) -> tuple[int, int]:
    """Exact verified coordinate transform User (x, y) -> H5 (r = x, c = full_w - 1 - y)."""
    return int(ux), int((full_w - 1) - uy)


def build_19object_registry(full_w: int = FULL_STRIP_WIDTH) -> list[dict]:
    """
    Build ordered list of the 19 verified target objects from stepA's registry
    (T1-T9, L1-L5, BC1, BU1-BU4), excluding P1_20pct / P2_80pct calibration panels.
    """
    objs: list[dict] = []
    for oid, grp, desc, ux, uy, _ in _RAW_21_OBJECTS:
        if grp == "cal_panel":
            continue
        hr, hc = user_xy_to_h5_rc(ux, uy, full_w)
        if grp == "primary_dirt":
            cohort = "primary_dirt"
            match_r = 10
        elif grp == "larger_dirt":
            cohort = "larger_dirt"
            match_r = 14
        else:
            cohort = "brush"
            match_r = 10
        objs.append({
            "id": oid,
            "group": grp,
            "cohort": cohort,
            "desc": desc,
            "user_xy": (ux, uy),
            "h5_rc": (hr, hc),
            "match_radius_px": match_r,
            "is_sat_primary": oid in SATURATED_PRIMARY_IDS,
        })
    if len(objs) != 19:
        raise AssertionError(f"Expected 19 verified target objects, got {len(objs)}")
    return objs


# =============================================================================
# 2. CLEAN 319-BAND HDF5 METADATA & SLAB-ONLY CHIP LOADER
# =============================================================================
def inspect_h5_metadata_319(h5_path: Path) -> dict:
    """
    Inspect HySpex HDF5 metadata and derive the verified 319-band clean mask.
    Supports both 487-band raw cubes (masked via hyspex_band_mask.py) and
    pre-cleaned 319-band cubes; strictly asserts N_bands == 319.
    """
    if not h5_path.exists():
        raise FileNotFoundError(f"HySpex HDF5 dataset not found: {h5_path}")
    with h5py.File(h5_path, "r") as f:
        ds_path = "HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"
        if ds_path not in f:
            raise KeyError(f"Missing dataset '{ds_path}' in {h5_path}")
        sr = f[ds_path]
        if sr.ndim != 4:
            raise ValueError(f"Expected 4D [T,B,H,W] reflectance cube, got {sr.shape}")
        _, n_wl, full_h, full_w = sr.shape
        wl_all = np.asarray(sr.attrs["wavelengths"], dtype=np.float32)
        fillvalue = float(sr.fillvalue)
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
    if n_bands != EXPECTED_CLEAN_BANDS:
        raise AssertionError(f"Expected {EXPECTED_CLEAN_BANDS} clean bands, got {n_bands}.")

    return {
        "h5_path": h5_path,
        "n_wl_raw": int(n_wl),
        "n_bands": n_bands,
        "full_h": int(full_h),
        "full_w": int(full_w),
        "fillvalue": fillvalue,
        "wl_all": wl_all,
        "wl_kept": wl_all[keep_band].copy(),
        "keep_band": keep_band,
        "band_mask_name": BAND_MASK_TAG,
    }


def load_target_slab_scaled(
    h5_path: Path, r_ctr: int, c_ctr: int, meta: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read ONLY a 95 x 95 slab centered at (r_ctr, c_ctr) from the HDF5 cube (never
    loading the full strip), prune to 319 clean bands, scale valid pixels by
    1 / sqrt(319), and pad out-of-bounds edges strictly with valid=False (value 0.0).
    """
    full_h, full_w = meta["full_h"], meta["full_w"]
    n_b = meta["n_bands"]
    slab_sz = 2 * SLAB_HALF_PX + 1  # 95

    r0_req, r1_req = r_ctr - SLAB_HALF_PX, r_ctr + SLAB_HALF_PX + 1
    c0_req, c1_req = c_ctr - SLAB_HALF_PX, c_ctr + SLAB_HALF_PX + 1

    r0 = max(0, r0_req)
    r1 = min(full_h, r1_req)
    c0 = max(0, c0_req)
    c1 = min(full_w, c1_req)

    with h5py.File(h5_path, "r") as f:
        sr = f["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        raw = sr[0, :, r0:r1, c0:c1]

    cube_u = np.ascontiguousarray(raw[meta["keep_band"]], dtype=np.float32)
    del raw

    fv = meta["fillvalue"]
    v_sub = np.all(np.isfinite(cube_u) & (cube_u != fv) & (cube_u >= 0.0), axis=0)
    max_u = np.where(v_sub, np.max(cube_u, axis=0), 0.0)
    sat_sub = v_sub & (max_u >= SAT_THRESH)

    inv_sqrt_b = np.float32(1.0 / math.sqrt(float(n_b)))
    cube_sub = np.where(v_sub[None, :, :], cube_u * inv_sqrt_b, np.float32(0.0))

    cube_slab = np.zeros((n_b, slab_sz, slab_sz), dtype=np.float32)
    valid_slab = np.zeros((slab_sz, slab_sz), dtype=bool)
    sat_slab = np.zeros((slab_sz, slab_sz), dtype=bool)

    dr0 = r0 - r0_req
    dc0 = c0 - c0_req
    cube_slab[:, dr0:dr0 + (r1 - r0), dc0:dc0 + (c1 - c0)] = cube_sub
    valid_slab[dr0:dr0 + (r1 - r0), dc0:dc0 + (c1 - c0)] = v_sub
    sat_slab[dr0:dr0 + (r1 - r0), dc0:dc0 + (c1 - c0)] = sat_sub

    return cube_slab, valid_slab, sat_slab


def load_reference_chips(
    targets: list[dict], full_h: int, full_w: int
) -> dict[str, dict[str, np.ndarray]]:
    """
    Read ONLY 51 x 51 chips around the 19 targets from the 319-band reference HDF5s
    (R_LRX_lit, PCA_res_lit, B1_w13_raw) if those files exist on disk.
    Returns empty sub-dicts gracefully if a reference file is not yet generated.
    """
    ref_chips: dict[str, dict[str, np.ndarray]] = {
        "R_LRX_lit": {},
        "PCA_res_lit": {},
        "B1_w13_raw": {},
    }

    def _read_chip(ds, r_ctr: int, c_ctr: int) -> np.ndarray:
        out = np.full((CHIP_SIZE, CHIP_SIZE), np.nan, dtype=np.float32)
        r0_req, r1_req = r_ctr - CHIP_HALF_PX, r_ctr + CHIP_HALF_PX + 1
        c0_req, c1_req = c_ctr - CHIP_HALF_PX, c_ctr + CHIP_HALF_PX + 1
        r0, r1 = max(0, r0_req), min(full_h, r1_req)
        c0, c1 = max(0, c0_req), min(full_w, c1_req)
        dr0, dc0 = r0 - r0_req, c0 - c0_req
        out[dr0:dr0 + (r1 - r0), dc0:dc0 + (c1 - c0)] = ds[r0:r1, c0:c1]
        return out

    if REF_FULLSTRIP_H5.exists():
        with h5py.File(REF_FULLSTRIP_H5, "r") as hf:
            for key in ("R_LRX_lit", "PCA_res_lit"):
                dspath = f"maps/{key}"
                if dspath in hf:
                    ds = hf[dspath]
                    for obj in targets:
                        hr, hc = obj["h5_rc"]
                        ref_chips[key][obj["id"]] = _read_chip(ds, hr, hc)
    if REF_W13_H5.exists():
        with h5py.File(REF_W13_H5, "r") as hf:
            dspath = "maps/B1_w13_fullbar"
            if dspath in hf:
                ds = hf[dspath]
                for obj in targets:
                    hr, hc = obj["h5_rc"]
                    ref_chips["B1_w13_raw"][obj["id"]] = _read_chip(ds, hr, hc)

    return ref_chips


# =============================================================================
# 3. ARCHITECTURE C 5-CONFIG (+ FIXED-N CONTROL) OFFSET GENERATORS
# =============================================================================
def _build_8fold_circle_offsets(w_guard: int, n_arc: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct exact 8-fold symmetric integer (dr, dc) coordinates for an iso-radius
    circular ring of size `n_arc` (divisible by 4) strictly clearing circular guard
    R_guard = w_guard / 2.0. Matches the 16-pt Pythagorean ring identically at W_guard=25.
    """
    if n_arc % 4 != 0 or n_arc < 8:
        raise ValueError(f"n_arc must be a multiple of 4 >= 8, got {n_arc}")
    r_a = (w_guard + 1) // 2
    r_guard = w_guard / 2.0

    n_oct = n_arc // 8
    pts_set: set[tuple[int, int]] = set()
    for m in range(n_oct + 1):
        theta = 2.0 * math.pi * m / float(n_arc)
        # Try nominal radius r_a, then bump outward if rounded point <= R_guard or collides
        placed = False
        for r_try in (float(r_a), r_a + 0.5, r_a + 0.75, r_a + 1.0, r_a + 1.25, r_a + 1.5):
            a = int(round(r_try * math.cos(theta)))
            b = int(round(r_try * math.sin(theta)))
            if math.hypot(a, b) <= r_guard + 1e-9:
                continue
            orbit = {
                (a, b), (a, -b), (-a, b), (-a, -b),
                (b, a), (b, -a), (-b, a), (-b, -a),
            }
            if pts_set.isdisjoint(orbit):
                pts_set.update(orbit)
                placed = True
                break
        if not placed:
            raise RuntimeError(
                f"Failed to place 8-fold symmetric circle point m={m}/{n_oct} for W_guard={w_guard}, N_arc={n_arc}"
            )

    if len(pts_set) != n_arc:
        raise AssertionError(
            f"Circular ring count mismatch for W_guard={w_guard}: expected {n_arc}, got {len(pts_set)}."
        )
    pts = sorted(pts_set)
    arr = np.asarray(pts, dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def build_archc_offsets(config: str, w_guard: int) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Return exact integer (dr_om, dc_om, guard_shape) for an Architecture C configuration
    at odd symmetric guard width `w_guard` (W_in = 3x3, t_guard = (w_guard - 3) // 2,
    r_a = (w_guard + 1) // 2).
    """
    if w_guard % 2 != 1 or w_guard < 5:
        raise ValueError(f"w_guard must be an odd integer >= 5, got {w_guard}")
    r_a = (w_guard + 1) // 2

    if config == "C0":
        pts = sorted(
            {(-r_a, v) for v in range(-r_a, r_a + 1)}
            | {(r_a, v) for v in range(-r_a, r_a + 1)}
            | {(v, -r_a) for v in range(-r_a, r_a + 1)}
            | {(v, r_a) for v in range(-r_a, r_a + 1)}
        )
        arr = np.asarray(pts, dtype=np.int64)
        return arr[:, 0], arr[:, 1], "square"

    if config == "C1a":
        pts = []
        for k in (0, 1, 2):
            pts.extend([(-r_a - k, 0), (r_a + k, 0), (0, -r_a - k), (0, r_a + k)])
        arr = np.asarray(sorted(pts), dtype=np.int64)
        return arr[:, 0], arr[:, 1], "square"

    if config == "C1b":
        pts = []
        for d in (-1, 0, 1):
            pts.extend([(-r_a, d), (r_a, d), (d, -r_a), (d, r_a)])
        arr = np.asarray(sorted(pts), dtype=np.int64)
        return arr[:, 0], arr[:, 1], "square"

    if config in ("C2", "C2_fix24"):
        n_half = 3 if config == "C2_fix24" else max(1, int(round(r_a / 4.33)))
        half = np.round(np.linspace(0, r_a, n_half + 1)).astype(int)
        side = sorted(set((-half).tolist()) | set(half.tolist()))
        pts = sorted(
            {(-r_a, v) for v in side}
            | {(r_a, v) for v in side}
            | {(v, -r_a) for v in side}
            | {(v, r_a) for v in side}
        )
        arr = np.asarray(pts, dtype=np.int64)
        return arr[:, 0], arr[:, 1], "square"

    if config in ("C3", "C3_fix16"):
        n_arc = 16 if config == "C3_fix16" else max(8, 4 * int(round((2.0 * math.pi * r_a / 5.0) / 4.0)))
        dr, dc = _build_8fold_circle_offsets(w_guard, n_arc)
        return dr, dc, "circle"

    raise ValueError(f"Unknown Architecture C configuration '{config}'")


def verify_all_sweep_geometries(configs: tuple[str, ...]) -> dict[tuple[str, int], dict]:
    """Fail-fast verification of every (config, W_guard) stencil before GPU execution."""
    dr_in, dc_in = build_dense_square_stencil(W_IN)
    in_set = set(zip(dr_in.tolist(), dc_in.tolist()))
    if len(in_set) != 9:
        raise AssertionError("W_in = 3x3 must contain exactly 9 pixels.")

    stencils: dict[tuple[str, int], dict] = {}
    for cfg in configs:
        for wg in GUARD_SWEEP_LIST:
            dr_om, dc_om, gshape = build_archc_offsets(cfg, wg)
            om_set = set(zip(dr_om.tolist(), dc_om.tolist()))
            if len(om_set) != int(dr_om.size):
                raise AssertionError(f"Duplicate Omega offsets in ({cfg}, W_guard={wg}).")
            if not in_set.isdisjoint(om_set):
                raise AssertionError(f"Omega overlaps W_in in ({cfg}, W_guard={wg}).")

            hg = wg // 2
            if gshape == "square":
                if not np.all(np.maximum(np.abs(dr_om), np.abs(dc_om)) > hg):
                    raise AssertionError(f"({cfg}, W_guard={wg}): Omega intrudes into square guard.")
            else:
                radii = np.hypot(dr_om.astype(np.float64), dc_om.astype(np.float64))
                if not np.all(radii > wg / 2.0):
                    raise AssertionError(f"({cfg}, W_guard={wg}): Omega intrudes into circular guard.")

            max_off = int(max(np.max(np.abs(dr_om)), np.max(np.abs(dc_om))))
            if max_off > HALO_PX:
                raise AssertionError(
                    f"({cfg}, W_guard={wg}): max offset {max_off} exceeds HALO_PX={HALO_PX}."
                )

            # Schematic reference W_guard=25 exact-count checks matching plot_implemented_window_schematics.py
            if wg == 25:
                expected_base = {"C0": 104, "C1a": 12, "C1b": 12, "C2": 24, "C3": 16, "C2_fix24": 24, "C3_fix16": 16}
                if len(om_set) != expected_base[cfg]:
                    raise AssertionError(
                        f"Reference W_guard=25 mismatch for {cfg}: expected {expected_base[cfg]}, got {len(om_set)}."
                    )

            dr_u = np.concatenate([dr_in, dr_om])
            dc_u = np.concatenate([dc_in, dc_om])
            stencils[(cfg, wg)] = {
                "dr_in": dr_in,
                "dc_in": dc_in,
                "dr_om": dr_om,
                "dc_om": dc_om,
                "dr_u": dr_u,
                "dc_u": dc_u,
                "guard_shape": gshape,
                "n_om": int(dr_om.size),
                "n_union": int(dr_u.size),
                "max_off": max_off,
                "w_out": 2 * max_off + 1,
            }
    return stencils


# =============================================================================
# 4. GPU ARCHITECTURE C CHIP EVALUATOR (NO-FILL MASKING + BU3 AUDIT)
# =============================================================================
@torch.no_grad()
def gpu_eval_archc_chip(
    cube_t: torch.Tensor,
    valid_t: torch.Tensor,
    dr_in_t: torch.Tensor,
    dc_in_t: torch.Tensor,
    dr_om_t: torch.Tensor,
    dc_om_t: torch.Tensor,
    dr_u_t: torch.Tensor,
    dc_u_t: torch.Tensor,
) -> tuple[np.ndarray, int, float]:
    """
    Evaluate S_ArchC = sqrt(Vol_5^{3EM}(Omega U W_in) / (Vol_5^{3EM}(Omega) + eps))
    across all 51 x 51 pixels of one 95 x 95 target slab on GPU.

    Masking rules (strict no-fill):
      - If ANY pixel in W_in (3x3, 9 px) is invalid -> NaN.
      - Filter Omega strictly to valid pixels; require >= max(6, ceil(0.75 * |Omega|)).
      - Returns (s_map_51x51_float32, center_valid_om_cnt, center_valid_om_frac).
    """
    device = cube_t.device
    coords = torch.arange(HALO_PX, HALO_PX + CHIP_SIZE, device=device, dtype=torch.long)
    rr, cc = torch.meshgrid(coords, coords, indexing="ij")
    r_idx = rr.reshape(-1)
    c_idx = cc.reshape(-1)

    n_om = int(dr_om_t.shape[0])
    min_om_cnt = max(MIN_OMEGA_VALID_CNT, int(math.ceil(MIN_OMEGA_VALID_FRAC * n_om - 1e-9)))
    eff_om_frac = min_om_cnt / float(n_om)
    eff_u_frac = (9 + min_om_cnt) / float(9 + n_om)

    # Strict W_in (9/9 valid) and Omega valid counts per pixel
    rb_in = r_idx[:, None] + dr_in_t[None, :]
    cb_in = c_idx[:, None] + dc_in_t[None, :]
    in_ok = valid_t[rb_in, cb_in].sum(dim=1) == 9

    rb_om = r_idx[:, None] + dr_om_t[None, :]
    cb_om = c_idx[:, None] + dc_om_t[None, :]
    om_cnt = valid_t[rb_om, cb_om].sum(dim=1)
    om_ok = om_cnt >= min_om_cnt
    both_ok = in_ok & om_ok

    ctr_flat = CHIP_HALF_PX * CHIP_SIZE + CHIP_HALF_PX
    ctr_om_cnt = int(om_cnt[ctr_flat].item())
    ctr_om_frac = ctr_om_cnt / float(n_om)

    s_flat = torch.full((r_idx.shape[0],), float("nan"), dtype=torch.float32, device=device)
    if both_ok.any():
        r_ok = r_idx[both_ok]
        c_ok = c_idx[both_ok]
        vol_om = gpu_vol3em_stencil(
            cube_t, valid_t, r_ok, c_ok, dr_om_t, dc_om_t, min_valid_frac=eff_om_frac
        )
        vol_u = gpu_vol3em_stencil(
            cube_t, valid_t, r_ok, c_ok, dr_u_t, dc_u_t, min_valid_frac=eff_u_frac
        )
        s_ok = torch.sqrt(torch.clamp(vol_u, min=0.0) / (torch.clamp(vol_om, min=0.0) + ARCHC_EPS))
        s_flat[both_ok] = s_ok.to(torch.float32)

    return s_flat.view(CHIP_SIZE, CHIP_SIZE).cpu().numpy(), ctr_om_cnt, ctr_om_frac


# =============================================================================
# 5. PSF, 1D TRANSECT, MOAT-DEPTH & SELF-CONTAMINATION METRICS
# =============================================================================
def _compute_1d_fwhm(profile: np.ndarray, bg_med: float, peak_val: float, center_idx: int) -> float:
    """
    Compute 1D FWHM (cm at 1 cm GSD) at 50% height above `bg_med` to `peak_val`
    around the local peak nearest `center_idx` via linear sub-pixel interpolation.
    """
    if not (np.isfinite(bg_med) and np.isfinite(peak_val)) or peak_val <= bg_med + 1e-9:
        return float("nan")
    half_lvl = bg_med + 0.5 * (peak_val - bg_med)

    # Search for local peak within +/-8 px of center_idx
    lo = max(0, center_idx - 8)
    hi = min(len(profile), center_idx + 9)
    sub = profile[lo:hi]
    if not np.any(np.isfinite(sub)):
        return float("nan")
    pk_i = lo + int(np.nanargmax(sub))
    if not np.isfinite(profile[pk_i]) or profile[pk_i] < half_lvl:
        return float("nan")

    # Walk left from pk_i
    left_pos = float("nan")
    for i in range(pk_i, 0, -1):
        v_cur, v_nxt = profile[i], profile[i - 1]
        if not np.isfinite(v_nxt):
            break
        if v_nxt <= half_lvl:
            frac = (v_cur - half_lvl) / max(v_cur - v_nxt, 1e-12)
            left_pos = float(i) - frac
            break

    # Walk right from pk_i
    right_pos = float("nan")
    for i in range(pk_i, len(profile) - 1):
        v_cur, v_nxt = profile[i], profile[i + 1]
        if not np.isfinite(v_nxt):
            break
        if v_nxt <= half_lvl:
            frac = (v_cur - half_lvl) / max(v_cur - v_nxt, 1e-12)
            right_pos = float(i) + frac
            break

    if np.isfinite(left_pos) and np.isfinite(right_pos):
        return max(0.0, right_pos - left_pos)
    return float("nan")


def extract_chip_metrics(
    s_map: np.ndarray,
    sat_chip: np.ndarray,
    match_radius_px: int,
    w_guard: int,
) -> dict:
    """
    Compute 1D orthogonal profiles, local chip background baseline (clean collar
    r in [18, 25] cm), PSF/FWHM, localization error, and dark-moat metrics.
    """
    yy, xx = np.meshgrid(
        np.arange(-CHIP_HALF_PX, CHIP_HALF_PX + 1, dtype=np.float64),
        np.arange(-CHIP_HALF_PX, CHIP_HALF_PX + 1, dtype=np.float64),
        indexing="ij",
    )
    rr = np.hypot(yy, xx)
    fin = np.isfinite(s_map)

    # 1. 1D orthogonal transects through verified centroid (row = along, col = cross)
    prof_along = s_map[:, CHIP_HALF_PX].copy()
    prof_cross = s_map[CHIP_HALF_PX, :].copy()

    # 2. Clean outer chip collar [18, 25] cm (prefer non-saturated pixels if >= 50 exist)
    collar_clean = fin & (rr >= BG_COLLAR_R_MIN) & (rr <= BG_COLLAR_R_MAX) & (~sat_chip)
    if int(collar_clean.sum()) < 50:
        collar_clean = fin & (rr >= BG_COLLAR_R_MIN) & (rr <= BG_COLLAR_R_MAX)
    if int(collar_clean.sum()) >= 10:
        bg_vals = s_map[collar_clean].astype(np.float64)
        bg_med = float(np.median(bg_vals))
        bg_iqr = max(float(np.percentile(bg_vals, 75.0) - np.percentile(bg_vals, 25.0)), 1e-6)
    else:
        bg_med = float("nan")
        bg_iqr = float("nan")

    # 3. Centroid 3x3 mean at verified center
    c_win = s_map[CHIP_HALF_PX - 1:CHIP_HALF_PX + 2, CHIP_HALF_PX - 1:CHIP_HALF_PX + 2]
    centroid_s = float(np.nanmean(c_win)) if np.any(np.isfinite(c_win)) else float("nan")

    # 4. Peak within match_radius_px & 2D localization error
    match_mask = fin & (rr <= float(match_radius_px))
    if np.any(match_mask):
        masked_s = np.where(match_mask, s_map, -np.inf)
        pk_flat = int(np.argmax(masked_s))
        pk_r, pk_c = divmod(pk_flat, CHIP_SIZE)
        peak_s = float(s_map[pk_r, pk_c])
        loc_err_cm = float(math.hypot(pk_r - CHIP_HALF_PX, pk_c - CHIP_HALF_PX))
    else:
        peak_s = float("nan")
        loc_err_cm = float("nan")

    peak_z = (peak_s - bg_med) / bg_iqr if np.isfinite(peak_s) and np.isfinite(bg_med) else float("nan")
    cent_z = (centroid_s - bg_med) / bg_iqr if np.isfinite(centroid_s) and np.isfinite(bg_med) else float("nan")
    pk_to_c = peak_s / centroid_s if np.isfinite(peak_s) and np.isfinite(centroid_s) and centroid_s > 1e-9 else float("nan")

    # 5. Along-track and cross-track FWHM (cm)
    fwhm_along = _compute_1d_fwhm(prof_along, bg_med, peak_s, CHIP_HALF_PX)
    fwhm_cross = _compute_1d_fwhm(prof_cross, bg_med, peak_s, CHIP_HALF_PX)

    # 6. Dark moat depth & moat radius in surrounding ring [max(5, wg/2 - 5), min(25, wg/2 + 8)]
    r_moat_lo = max(5.0, 0.5 * w_guard - 5.0)
    r_moat_hi = min(float(CHIP_HALF_PX), 0.5 * w_guard + 8.0)
    moat_mask = fin & (rr >= r_moat_lo) & (rr <= r_moat_hi)
    if np.any(moat_mask):
        masked_m = np.where(moat_mask, s_map, np.inf)
        m_flat = int(np.argmin(masked_m))
        m_r, m_c = divmod(m_flat, CHIP_SIZE)
        moat_min_s = float(s_map[m_r, m_c])
        moat_rad_cm = float(math.hypot(m_r - CHIP_HALF_PX, m_c - CHIP_HALF_PX))
        moat_depth = bg_med - moat_min_s if np.isfinite(bg_med) else float("nan")
    else:
        moat_min_s = float("nan")
        moat_rad_cm = float("nan")
        moat_depth = float("nan")

    return {
        "bg_med": bg_med,
        "bg_iqr": bg_iqr,
        "centroid_S": centroid_s,
        "peak_S": peak_s,
        "peak_Z_chip": peak_z,
        "centroid_Z_chip": cent_z,
        "pk_to_centroid": pk_to_c,
        "fwhm_along_cm": fwhm_along,
        "fwhm_cross_cm": fwhm_cross,
        "loc_err_cm": loc_err_cm,
        "moat_min_S": moat_min_s,
        "moat_depth": moat_depth,
        "moat_radius_cm": moat_rad_cm,
        "prof_along": prof_along,
        "prof_cross": prof_cross,
    }


# =============================================================================
# 6. PUBLICATION-GRADE 300 DPI FIGURES (G1, G2, G3, G4)
# =============================================================================
def plot_figG1_guard_sweep_curves(cohort_rows: list[dict], out_path: Path) -> None:
    """3x4 guard-sweep summary curves by cohort across W_guard = 15..35."""
    cohorts = [
        ("primary_dirt_all", "Primary Dirt T1–T9 (N=9; dashed = Non-Sat N=7)", "primary_dirt_nonsat"),
        ("larger_dirt", "Larger Dirt Objects L1–L5 (N=5)", None),
        ("brush", "Brush Targets BC1 + BU1–BU4 (N=5)", None),
    ]
    lut = {(r["cohort"], r["config"], r["W_guard"]): r for r in cohort_rows}
    wgs = np.array(GUARD_SWEEP_LIST, dtype=float)

    fig, axes = plt.subplots(3, 4, figsize=(17.5, 11.2), sharex=True, constrained_layout=True)
    col_titles = [
        "(a) Peak Raw $S_{\\mathrm{ArchC}}$ (median)",
        "(b) Local Chip SNR $Z_{\\mathrm{chip}}$ (median)",
        "(c) Along / Cross FWHM (cm, solid/dashed)",
        "(d) Localization Error (cm) & Moat Depth",
    ]

    for r_i, (coh_key, row_lbl, nonsat_key) in enumerate(cohorts):
        for c_i in range(4):
            ax = axes[r_i, c_i]
            ax.axvline(BASELINE_W_GUARD, color="#4A5568", ls="--", lw=1.0, alpha=0.7, zorder=1)
            ax.grid(True, color="#E2E8F0", lw=0.6, zorder=0)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=10.2, fontweight="bold")
            if r_i == 2:
                ax.set_xlabel("$W_{\\mathrm{guard}}$ (px = cm)", fontsize=9.2)

            for cfg in PRIMARY_CONFIGS:
                clr = CONFIG_COLORS[cfg]
                mk = CONFIG_MARKERS[cfg]
                if c_i == 0:
                    y = [lut[(coh_key, cfg, wg)]["peak_S_med"] for wg in GUARD_SWEEP_LIST]
                    ax.plot(wgs, y, color=clr, marker=mk, ms=4.5, lw=1.7, label=cfg)
                    if nonsat_key is not None:
                        y_ns = [lut[(nonsat_key, cfg, wg)]["peak_S_med"] for wg in GUARD_SWEEP_LIST]
                        ax.plot(wgs, y_ns, color=clr, ls="--", lw=1.1, alpha=0.65)
                elif c_i == 1:
                    y = [lut[(coh_key, cfg, wg)]["peak_Z_med"] for wg in GUARD_SWEEP_LIST]
                    ax.plot(wgs, y, color=clr, marker=mk, ms=4.5, lw=1.7, label=cfg)
                    if nonsat_key is not None:
                        y_ns = [lut[(nonsat_key, cfg, wg)]["peak_Z_med"] for wg in GUARD_SWEEP_LIST]
                        ax.plot(wgs, y_ns, color=clr, ls="--", lw=1.1, alpha=0.65)
                elif c_i == 2:
                    y_a = [lut[(coh_key, cfg, wg)]["fwhm_along_med"] for wg in GUARD_SWEEP_LIST]
                    y_c = [lut[(coh_key, cfg, wg)]["fwhm_cross_med"] for wg in GUARD_SWEEP_LIST]
                    ax.plot(wgs, y_a, color=clr, marker=mk, ms=4.0, lw=1.6, label=f"{cfg}")
                    ax.plot(wgs, y_c, color=clr, ls=":", lw=1.2, alpha=0.8)
                else:
                    y_loc = [lut[(coh_key, cfg, wg)]["loc_err_med"] for wg in GUARD_SWEEP_LIST]
                    y_md = [lut[(coh_key, cfg, wg)]["moat_depth_med"] for wg in GUARD_SWEEP_LIST]
                    ax.plot(wgs, y_loc, color=clr, marker=mk, ms=4.0, lw=1.6, label=cfg)
                    ax.plot(wgs, y_md, color=clr, ls="--", lw=1.1, alpha=0.7)

            if c_i == 0:
                ax.set_ylabel(f"{row_lbl}\nRaw $S_{{\\mathrm{{ArchC}}}}$", fontsize=8.6, fontweight="bold")
            elif c_i == 1:
                ax.set_ylabel("Local Chip $Z$", fontsize=8.6)
            elif c_i == 2:
                ax.set_ylabel("FWHM (cm)", fontsize=8.6)
            else:
                ax.set_ylabel("Loc Err (cm, solid) / Moat (dashed)", fontsize=8.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, fontsize=9.2, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(
        "Architecture C Guard-Spacing Sweep ($W_{\\mathrm{guard}} = 15$–$35$ cm, $W_{\\mathrm{in}} = 3\\times 3$, 319-Band HySpex)",
        fontsize=12.0, fontweight="bold", y=1.06,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figG2_1d_profile_sweeps(
    profiles_store: dict[tuple[str, int, str], tuple[np.ndarray, np.ndarray]],
    ref_chips: dict[str, dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    """5x4 1D orthogonal transect sweeps across W_guard = 15..35 with optional 319b R_LRX/PCA overlays."""
    x_cm = np.arange(-CHIP_HALF_PX, CHIP_HALF_PX + 1, dtype=float)
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=min(GUARD_SWEEP_LIST), vmax=max(GUARD_SWEEP_LIST))

    col_defs = [
        ("Primary Dirt (T1–T9 non-sat) Along-Track", ["T1", "T4", "T5", "T6", "T7", "T8", "T9"], 0, 3.2),
        ("Primary Dirt (T1–T9 non-sat) Cross-Track", ["T1", "T4", "T5", "T6", "T7", "T8", "T9"], 1, 6.0),
        ("Larger Dirt (L1–L4) Along-Track", ["L1", "L2", "L3", "L4"], 0, 10.5),
        ("Brush (BC1, BU2, BU3) Along-Track", ["BC1", "BU2", "BU3"], 0, 4.0),
    ]

    fig, axes = plt.subplots(5, 4, figsize=(17.0, 14.5), sharex=True, constrained_layout=True)

    for r_i, cfg in enumerate(PRIMARY_CONFIGS):
        for c_i, (ctitle, tids, axis_idx, half_span) in enumerate(col_defs):
            ax = axes[r_i, c_i]
            ax.axvspan(-half_span, half_span, color="#F6B8B8", alpha=0.25, zorder=0)
            ax.axhline(1.0, color="#A0AEC0", ls=":", lw=0.8, zorder=1)
            ax.grid(True, color="#EDF2F7", lw=0.6, zorder=0)

            for wg in GUARD_SWEEP_LIST:
                stack = np.array([profiles_store[(cfg, wg, tid)][axis_idx] for tid in tids], dtype=np.float64)
                med_prof = np.nanmedian(stack, axis=0)
                lw = 2.0 if wg == BASELINE_W_GUARD else 1.15
                alpha = 1.0 if wg == BASELINE_W_GUARD else 0.78
                ax.plot(x_cm, med_prof, color=cmap(norm(wg)), lw=lw, alpha=alpha, zorder=3 if wg == BASELINE_W_GUARD else 2)

            # Optional normalized 319-band R_LRX_lit / PCA_res_lit overlay
            y_lo, y_hi = ax.get_ylim()
            for rkey, rls, rclr in (("R_LRX_lit", "--", "#1A202C"), ("PCA_res_lit", "-.", "#718096")):
                if all(tid in ref_chips[rkey] for tid in tids):
                    r_stack = np.array([
                        ref_chips[rkey][tid][:, CHIP_HALF_PX] if axis_idx == 0 else ref_chips[rkey][tid][CHIP_HALF_PX, :]
                        for tid in tids
                    ], dtype=np.float64)
                    r_med = np.nanmedian(r_stack, axis=0)
                    r_min, r_max = np.nanpercentile(r_med, 10.0), np.nanmax(r_med)
                    if np.isfinite(r_min) and np.isfinite(r_max) and r_max > r_min + 1e-9:
                        r_norm = 1.0 + (r_med - r_min) / (r_max - r_min) * (max(y_hi - 1.0, 0.4) * 0.85)
                        ax.plot(x_cm, r_norm, color=rclr, ls=rls, lw=1.0, alpha=0.65, label=rkey if (r_i == 0 and c_i == 0) else None)

            if r_i == 0:
                ax.set_title(ctitle, fontsize=9.8, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"{cfg}\nMedian $S_{{\\mathrm{{ArchC}}}}$", fontsize=9.2, fontweight="bold")
            if r_i == 4:
                ax.set_xlabel("Offset from Centroid (cm)", fontsize=8.8)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, location="right", fraction=0.018, pad=0.015)
    cbar.set_label(f"$W_{{\\mathrm{{guard}}}}$ (cm) [thick curve = {BASELINE_W_GUARD} cm baseline]", fontsize=9.5)
    fig.suptitle(
        "Architecture C 1D Orthogonal PSF & Outward Moat Migration Across $W_{\\mathrm{guard}} = 15$–$35$ cm",
        fontsize=12.0, fontweight="bold",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figG3_2d_psf_evolution(
    maps_store: dict[tuple[str, int, str], np.ndarray],
    ref_chips: dict[str, dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    """
    Top 5x5 block: Non-sat T1-T9 median 51x51 cm 2D PSF for C0..C3 at W_guard in {15,21,25,31,35}.
    Bottom 4x5 strip: W_guard=25 individual objects (T5, L3, L5, BC1) for C0, C2, C3, R_LRX_lit, B1_w13_raw.
    """
    nonsat_tids = ["T1", "T4", "T5", "T6", "T7", "T8", "T9"]
    wg_show = get_figG3_guard_widths(BASELINE_W_GUARD)
    extent = (-CHIP_HALF_PX - 0.5, CHIP_HALF_PX + 0.5, CHIP_HALF_PX + 0.5, -CHIP_HALF_PX - 0.5)

    # Compute ensemble PSF maps and shared color range
    ens_maps: dict[tuple[str, int], np.ndarray] = {}
    all_vals = []
    for cfg in PRIMARY_CONFIGS:
        for wg in wg_show:
            st = np.stack([maps_store[(cfg, wg, tid)] for tid in nonsat_tids], axis=0)
            m = np.nanmedian(st, axis=0)
            ens_maps[(cfg, wg)] = m
            fin = m[np.isfinite(m)]
            if fin.size:
                all_vals.append(fin)
    cat = np.concatenate(all_vals)
    vmin_top = float(np.percentile(cat, 2.0))
    vmax_top = float(np.percentile(cat, 99.5))

    fig = plt.figure(figsize=(15.2, 20.5), constrained_layout=True)
    outer_gs = fig.add_gridspec(2, 1, height_ratios=[5.0, 4.1], hspace=0.12)
    top_gs = outer_gs[0].subgridspec(5, 5, wspace=0.06, hspace=0.10)
    bot_gs = outer_gs[1].subgridspec(4, 6, wspace=0.06, hspace=0.14)

    im_ref = None
    for r_i, cfg in enumerate(PRIMARY_CONFIGS):
        for c_i, wg in enumerate(wg_show):
            ax = fig.add_subplot(top_gs[r_i, c_i])
            m = ens_maps[(cfg, wg)]
            im_ref = ax.imshow(m, cmap="inferno", vmin=vmin_top, vmax=vmax_top, extent=extent, origin="upper")
            # 50% peak contour
            pk = float(np.nanmax(m))
            bg = float(np.nanmedian(m))
            if np.isfinite(pk) and np.isfinite(bg) and pk > bg + 1e-6:
                ax.contour(
                    np.arange(-CHIP_HALF_PX, CHIP_HALF_PX + 1),
                    np.arange(-CHIP_HALF_PX, CHIP_HALF_PX + 1),
                    m, levels=[bg + 0.5 * (pk - bg)], colors=["cyan"], linewidths=0.9,
                )
            if r_i == 0:
                ax.set_title(f"$W_{{\\mathrm{{guard}}}} = {wg}$ cm", fontsize=9.8, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"{cfg}", fontsize=9.8, fontweight="bold")
            ax.set_xticks([-20, 0, 20] if r_i == 4 else [])
            ax.set_yticks([-20, 0, 20] if c_i == 0 else [])

    if im_ref is not None:
        cbar_top = fig.colorbar(im_ref, ax=fig.axes[:25], location="right", fraction=0.018, pad=0.01)
        cbar_top.set_label("Ensemble Median $S_{\\mathrm{ArchC}}$ (T1–T9 non-sat)", fontsize=9.2)

    # Bottom 4 x 6 strip: T5, L3, L5, BC1 across C0, C2, C3, R_LRX_lit, PCA_res_lit, B1_w13_raw
    indiv_ids = ["T5", "L3", "L5", "BC1"]
    bot_methods = [
        (f"C0 (W_g={BASELINE_W_GUARD})", "archc", "C0"),
        (f"C2 (W_g={BASELINE_W_GUARD})", "archc", "C2"),
        (f"C3 (W_g={BASELINE_W_GUARD})", "archc", "C3"),
        ("R_LRX_lit (319b)", "ref", "R_LRX_lit"),
        ("PCA_res_lit (319b)", "ref", "PCA_res_lit"),
        ("B1_w13_raw (319b)", "ref", "B1_w13_raw"),
    ]
    for r_i, tid in enumerate(indiv_ids):
        for c_i, (mtitle, mkind, mkey) in enumerate(bot_methods):
            ax = fig.add_subplot(bot_gs[r_i, c_i])
            if mkind == "archc":
                arr = maps_store[(mkey, BASELINE_W_GUARD, tid)]
            else:
                arr = ref_chips[mkey].get(tid, None)
            if arr is None or not np.any(np.isfinite(arr)):
                ax.set_facecolor("#F7FAFC")
                ax.text(0.5, 0.5, "Ref HDF5\nnot present", ha="center", va="center", transform=ax.transAxes, fontsize=8.5, color="#718096")
            else:
                v0, v1 = float(np.nanpercentile(arr, 2.0)), float(np.nanpercentile(arr, 99.5))
                ax.imshow(arr, cmap="inferno", vmin=v0, vmax=max(v1, v0 + 1e-6), extent=extent, origin="upper")
            if r_i == 0:
                ax.set_title(mtitle, fontsize=9.6, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"{tid}", fontsize=9.8, fontweight="bold")
            ax.set_xticks([-20, 0, 20] if r_i == 3 else [])
            ax.set_yticks([-20, 0, 20] if c_i == 0 else [])

    fig.suptitle(
        f"Architecture C 2D Target PSF Evolution (Top: T1–T9 Non-Sat Median) & Individual Object Comparison at $W_{{\\mathrm{{guard}}}}={BASELINE_W_GUARD}$ cm (Bottom)",
        fontsize=11.8, fontweight="bold",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figG4_decoupling(cohort_rows: list[dict], out_path: Path) -> None:
    """Decouple geometric guard clearance from changing |Omega| (C2 vs C2_fix24, C3 vs C3_fix16, C0)."""
    lut = {(r["cohort"], r["config"], r["W_guard"]): r for r in cohort_rows}
    wgs = np.array(GUARD_SWEEP_LIST, dtype=float)
    cohorts = [
        ("primary_dirt_nonsat", "Primary Dirt Non-Sat (N=7)"),
        ("larger_dirt", "Larger Dirt L1–L5 (N=5)"),
        ("brush", "Brush BC1 + BU1–BU4 (N=5)"),
    ]
    compare_cfgs = [
        ("C0", "C0 (|Ω|=64..144)", "-", 1.8),
        ("C2", "C2 var-|Ω| (16..32)", "-", 1.8),
        ("C2_fix24", "C2_fix24 (|Ω|=24 fixed)", "--", 1.7),
        ("C3", "C3 var-|Ω| (12..24)", "-", 1.8),
        ("C3_fix16", "C3_fix16 (|Ω|=16 fixed)", "--", 1.7),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharex=True, constrained_layout=True)
    for c_i, (ckey, ctitle) in enumerate(cohorts):
        for r_i, (mkey, ylbl) in enumerate((("centroid_S_med", "Centroid Raw $S_{\\mathrm{ArchC}}$"), ("peak_Z_med", "Peak Local Chip $Z$"))):
            ax = axes[r_i, c_i]
            ax.axvline(BASELINE_W_GUARD, color="#4A5568", ls="--", lw=1.0, alpha=0.7)
            ax.grid(True, color="#E2E8F0", lw=0.6)
            for cfg, lbl, ls, lw in compare_cfgs:
                y = [lut[(ckey, cfg, wg)][mkey] for wg in GUARD_SWEEP_LIST]
                ax.plot(wgs, y, color=CONFIG_COLORS[cfg], marker=CONFIG_MARKERS[cfg], ls=ls, lw=lw, ms=4.5, label=lbl)
            if r_i == 0:
                ax.set_title(ctitle, fontsize=10.2, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(ylbl, fontsize=9.2, fontweight="bold")
            if r_i == 1:
                ax.set_xlabel("$W_{\\mathrm{guard}}$ (cm)", fontsize=9.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle(
        "Decoupling Guard Clearance from Sample-Size Ratio $|\\Omega \\cup W_{\\mathrm{in}}|/|\\Omega|$ (Variable vs. Fixed $|\\Omega|$ Controls)",
        fontsize=11.6, fontweight="bold", y=1.08,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# 7. MAIN EXECUTION PIPELINE
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GPU-accelerated Architecture C guard-spacing sweep on 19 verified target chips."
    )
    parser.add_argument(
        "--h5",
        type=Path,
        default=RAW_H5_PATH,
        help="Path to raw 487-band or pre-cleaned 319-band HySpex HDF5 cube.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tee = TeeLogger(OUT_LOG_TXT)
    sys.stdout = tee

    try:
        print("=" * 104)
        print("Architecture C Guard-Spacing Sweep & PSF/Profile Evaluation (19 Verified Chips, 319-Band HySpex)")
        print("=" * 104)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for Architecture C guard-spacing sweep.")
        device = torch.device("cuda:0")
        print(f"GPU Device              : {torch.cuda.get_device_name(device)}")
        print(f"Raw HySpex HDF5         : {args.h5}")
        print(f"Output Directory        : {OUT_DIR}")
        print(f"INCLUDE_FIXED_N_CONTROL : {INCLUDE_FIXED_N_CONTROL}")

        # 1. Verify clean 319-band mask & HDF5 metadata
        meta = inspect_h5_metadata_319(args.h5)
        print(
            f"Spectral Bands          : {meta['n_bands']} retained (from {meta['n_wl_raw']} raw, "
            f"tag='{meta['band_mask_name']}', scaling=1/sqrt({meta['n_bands']}))"
        )
        print(f"Strip Dimensions        : {meta['full_h']} x {meta['full_w']} | fillvalue={meta['fillvalue']}")

        # 2. Verify all (config, W_guard) stencils fail-fast
        active_configs = PRIMARY_CONFIGS + (CONTROL_CONFIGS if INCLUDE_FIXED_N_CONTROL else ())
        stencils = verify_all_sweep_geometries(active_configs)
        print(f"\nVerified {len(stencils)} (Config, W_guard) stencils across W_guard = {GUARD_SWEEP_LIST[0]}..{GUARD_SWEEP_LIST[-1]}:")
        header_wg = " ".join(f"{wg:4d}" for wg in GUARD_SWEEP_LIST)
        print(f"  {'Config':10s} | {header_wg}")
        print("  " + "-" * (13 + len(header_wg)))
        for cfg in active_configs:
            counts_str = " ".join(f"{stencils[(cfg, wg)]['n_om']:4d}" for wg in GUARD_SWEEP_LIST)
            print(f"  {cfg:10s} | {counts_str}")

        # 3. Load 19 verified target slabs (95 x 95 only — never full strip)
        targets = build_19object_registry(meta["full_w"])
        t_ld0 = time.perf_counter()
        target_slabs: dict[str, tuple[torch.Tensor, torch.Tensor, np.ndarray]] = {}
        for obj in targets:
            hr, hc = obj["h5_rc"]
            cube_s, valid_s, sat_s = load_target_slab_scaled(args.h5, hr, hc, meta)
            sat_chip = sat_s[HALO_PX:HALO_PX + CHIP_SIZE, HALO_PX:HALO_PX + CHIP_SIZE]
            target_slabs[obj["id"]] = (
                torch.from_numpy(cube_s).to(device),
                torch.from_numpy(valid_s).to(device),
                sat_chip,
            )
        print(f"\nLoaded 19 x (319, 95, 95) target slabs to GPU in {time.perf_counter() - t_ld0:.2f}s.")

        # Optional read-only 319-band reference chips
        ref_chips = load_reference_chips(targets, meta["full_h"], meta["full_w"])
        for rkey, rdict in ref_chips.items():
            status = f"loaded ({len(rdict)}/19 chips)" if rdict else "not present on disk (skipped)"
            print(f"  Reference 319b {rkey:11s}: {status}")

        # 4. Run GPU Guard-Spacing Sweep across all (Config, W_guard, Target)
        t_gpu0 = time.perf_counter()
        per_target_rows: list[dict] = []
        profiles_store: dict[tuple[str, int, str], tuple[np.ndarray, np.ndarray]] = {}
        maps_store: dict[tuple[str, int, str], np.ndarray] = {}
        bu3_audit_rows: list[tuple[str, int, int, int, float]] = []

        # Pre-upload stencils to GPU once
        gpu_stencils: dict[tuple[str, int], tuple[torch.Tensor, ...]] = {}
        for key, st in stencils.items():
            gpu_stencils[key] = (
                torch.from_numpy(st["dr_in"]).to(device=device, dtype=torch.long),
                torch.from_numpy(st["dc_in"]).to(device=device, dtype=torch.long),
                torch.from_numpy(st["dr_om"]).to(device=device, dtype=torch.long),
                torch.from_numpy(st["dc_om"]).to(device=device, dtype=torch.long),
                torch.from_numpy(st["dr_u"]).to(device=device, dtype=torch.long),
                torch.from_numpy(st["dc_u"]).to(device=device, dtype=torch.long),
            )

        wg_keep_2d = set(get_figG3_guard_widths(BASELINE_W_GUARD))
        for cfg in active_configs:
            t_cfg = time.perf_counter()
            for wg in GUARD_SWEEP_LIST:
                st = stencils[(cfg, wg)]
                dr_in_t, dc_in_t, dr_om_t, dc_om_t, dr_u_t, dc_u_t = gpu_stencils[(cfg, wg)]
                for obj in targets:
                    tid = obj["id"]
                    cube_t, valid_t, sat_chip = target_slabs[tid]
                    s_map, ctr_om_cnt, ctr_om_frac = gpu_eval_archc_chip(
                        cube_t, valid_t, dr_in_t, dc_in_t, dr_om_t, dc_om_t, dr_u_t, dc_u_t
                    )
                    if tid == "BU3":
                        bu3_audit_rows.append((cfg, wg, ctr_om_cnt, st["n_om"], ctr_om_frac))

                    m = extract_chip_metrics(s_map, sat_chip, obj["match_radius_px"], wg)
                    profiles_store[(cfg, wg, tid)] = (m["prof_along"], m["prof_cross"])
                    if cfg in PRIMARY_CONFIGS and wg in wg_keep_2d:
                        maps_store[(cfg, wg, tid)] = s_map

                    per_target_rows.append({
                        "config": cfg,
                        "W_guard": wg,
                        "t_guard": (wg - W_IN) // 2,
                        "n_omega": st["n_om"],
                        "n_union": st["n_union"],
                        "w_out": st["w_out"],
                        "target_id": tid,
                        "cohort": obj["cohort"],
                        "is_sat_primary": int(obj["is_sat_primary"]),
                        "ctr_valid_om_cnt": ctr_om_cnt,
                        "ctr_valid_om_frac": ctr_om_frac,
                        "bg_med": m["bg_med"],
                        "bg_iqr": m["bg_iqr"],
                        "centroid_S": m["centroid_S"],
                        "peak_S": m["peak_S"],
                        "peak_Z_chip": m["peak_Z_chip"],
                        "centroid_Z_chip": m["centroid_Z_chip"],
                        "pk_to_centroid": m["pk_to_centroid"],
                        "fwhm_along_cm": m["fwhm_along_cm"],
                        "fwhm_cross_cm": m["fwhm_cross_cm"],
                        "loc_err_cm": m["loc_err_cm"],
                        "moat_min_S": m["moat_min_S"],
                        "moat_depth": m["moat_depth"],
                        "moat_radius_cm": m["moat_radius_cm"],
                    })
            torch.cuda.synchronize()
            print(f"  Completed {cfg:10s} across 11 guard widths x 19 chips in {time.perf_counter() - t_cfg:.2f}s")
        print(f"Total GPU sweep time: {time.perf_counter() - t_gpu0:.2f}s")

        # 5. Log BU3 near-swath-edge (Dsw = 18 px) valid Omega fraction table
        print("\n--- BU3 Near-Swath-Edge Valid Omega Fraction Audit (Threshold >= 75% and >= 6 px) ---")
        bu3_lut = {(c, wg): (cnt, tot, fr) for c, wg, cnt, tot, fr in bu3_audit_rows}
        print(f"  {'Config':10s} | " + " ".join(f"{wg:6d}" for wg in GUARD_SWEEP_LIST))
        print("  " + "-" * (13 + 7 * len(GUARD_SWEEP_LIST)))
        for cfg in active_configs:
            cells = " ".join(f"{100.0 * bu3_lut[(cfg, wg)][2]:5.1f}%" for wg in GUARD_SWEEP_LIST)
            print(f"  {cfg:10s} | {cells}")

        # 6. Aggregate Cohort Summary & Self-Contamination Clearance Plateau
        cohort_defs = [
            ("primary_dirt_all", lambda r: r["cohort"] == "primary_dirt"),
            ("primary_dirt_nonsat", lambda r: r["cohort"] == "primary_dirt" and r["is_sat_primary"] == 0),
            ("larger_dirt", lambda r: r["cohort"] == "larger_dirt"),
            ("brush", lambda r: r["cohort"] == "brush"),
        ]
        cohort_rows: list[dict] = []
        for ckey, pred in cohort_defs:
            for cfg in active_configs:
                for wg in GUARD_SWEEP_LIST:
                    sub = [r for r in per_target_rows if r["config"] == cfg and r["W_guard"] == wg and pred(r)]
                    def _med(field: str) -> float:
                        vals = np.array([x[field] for x in sub], dtype=np.float64)
                        return float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else float("nan")
                    cohort_rows.append({
                        "cohort": ckey,
                        "config": cfg,
                        "W_guard": wg,
                        "n_targets": len(sub),
                        "n_omega": stencils[(cfg, wg)]["n_om"],
                        "n_union": stencils[(cfg, wg)]["n_union"],
                        "centroid_S_med": _med("centroid_S"),
                        "peak_S_med": _med("peak_S"),
                        "peak_Z_med": _med("peak_Z_chip"),
                        "centroid_Z_med": _med("centroid_Z_chip"),
                        "pk_to_c_med": _med("pk_to_centroid"),
                        "fwhm_along_med": _med("fwhm_along_cm"),
                        "fwhm_cross_med": _med("fwhm_cross_cm"),
                        "loc_err_med": _med("loc_err_cm"),
                        "moat_depth_med": _med("moat_depth"),
                        "moat_radius_med": _med("moat_radius_cm"),
                    })

        # Print self-contamination clearance summary (min W_guard reaching >= 95% of peak centroid_S)
        print("\n--- Self-Contamination Clearance Summary (Min W_guard Reaching >= 95% of Max Centroid S) ---")
        for ckey in ("primary_dirt_nonsat", "larger_dirt", "brush"):
            parts = []
            for cfg in PRIMARY_CONFIGS:
                seq = [r for r in cohort_rows if r["cohort"] == ckey and r["config"] == cfg]
                vals = np.array([r["centroid_S_med"] for r in seq], dtype=np.float64)
                vmax = float(np.nanmax(vals)) if np.any(np.isfinite(vals)) else float("nan")
                wg_clear = next((r["W_guard"] for r in seq if np.isfinite(r["centroid_S_med"]) and r["centroid_S_med"] >= 0.95 * vmax), -1)
                parts.append(f"{cfg}:W_g>={wg_clear}")
            print(f"  {ckey:20s} -> " + " | ".join(parts))

        # 7. Export CSV tables
        for csv_path, rows in ((OUT_CSV_TARGET, per_target_rows), (OUT_CSV_COHORT, cohort_rows)):
            with open(csv_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"Saved CSV : {csv_path}")

        # 8. Export 4 publication-grade 300 DPI figures
        t_fig0 = time.perf_counter()
        f1 = OUT_DIR / "figG1_guard_sweep_curves_by_cohort.png"
        f2 = OUT_DIR / "figG2_1d_profile_sweeps_by_config.png"
        f3 = OUT_DIR / "figG3_2d_psf_evolution_grid.png"
        plot_figG1_guard_sweep_curves(cohort_rows, f1)
        plot_figG2_1d_profile_sweeps(profiles_store, ref_chips, f2)
        plot_figG3_2d_psf_evolution(maps_store, ref_chips, f3)
        print(f"Saved Fig : {f1}")
        print(f"Saved Fig : {f2}")
        print(f"Saved Fig : {f3}")
        if INCLUDE_FIXED_N_CONTROL:
            f4 = OUT_DIR / "figG4_annulus_count_vs_guard_decoupling.png"
            plot_figG4_decoupling(cohort_rows, f4)
            print(f"Saved Fig : {f4}")
        print(f"Figure rendering time: {time.perf_counter() - t_fig0:.2f}s")
        print(f"\nTotal wall-clock runtime: {time.perf_counter() - t_start:.2f}s")
        print(f"Saved runtime summary  : {OUT_LOG_TXT}")
    finally:
        sys.stdout = tee._terminal
        tee.close()


if __name__ == "__main__":
    main()
