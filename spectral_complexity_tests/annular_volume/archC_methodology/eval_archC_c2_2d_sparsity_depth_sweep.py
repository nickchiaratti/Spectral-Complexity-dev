"""
Architecture C2 2D Parameter Sweep: Staggered (C2_stag) & Aligned (C2_aligned) Annuli
=====================================================================================
GPU-accelerated (EVAL_STRIDE = 1) 2D parameter sweep on Architecture C2 across all 19
verified objects (T1-T9, L1-L5, BC1, BU1-BU4) on the clean 319-band HySpex cube,
comparing two 7 x 7 = 49-stencil annulus families on shared 105 x 105 target slabs:

  Family A — Half-Step-Offset Staggered Annulus (`C2_stag`, 7 x 7 = 49 stencils):
    - Skip-gap g in {1, 2, 3, 5, 7, 11, 15} (period T = g + 1 in {2, 3, 4, 6, 8, 12, 16})
    - Concentric 1-px layers L in {1, 2, 3, 4, 6, 8, 12} (r_k = 13 + k, W_out = 27..49)
    - Half-period shift between consecutive layers -> exact 2D checkerboard at g = 1
      ((dr + dc) % 2 == 0 on 100% of pixels), exact 8-fold symmetry, |Omega| >= 8 > n*=5.

  Family B — Aligned Sparse Square Annulus (`C2_aligned`, 7 x 7 = 49 stencils):
    - Sparsity in {s2, s3, s4, s6, s8, comp8, card4} x Delta D in {2, 4, 8, 12, 16, 20, 24}
    - 2-px decorrelated radial stride; (s2, dD=24) == R_LRX_lit (456 px); NaN guard on
      the two |Omega| = 4 < n* = 5 cells ((card4, dD=2), (card4, dD=4)).

  Reference Control:
    - C0_sq1px (r=[13], s=1, |Omega|=104 px) + read-only 319b R_LRX_lit / PCA_res_lit / B1_w13_raw.

CLI:
    python eval_archC_c2_2d_sparsity_depth_sweep.py --mode {all,aligned,staggered}

Outputs saved under:
    spectral_complexity_tests/annular_volume/archC_methodology/c2_2d_sweep/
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
import matplotlib.colors as mcolors
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np

ARCHC_DIR = Path(__file__).resolve().parent
ANNULAR_DIR = ARCHC_DIR.parent
for _p in (ARCHC_DIR, ANNULAR_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_archC_c1a_barwidth_sweep_19chips import (
    ARCHC_EPS,
    CHIP_HALF_PX,
    CHIP_SIZE,
    EXTENT_51,
    GRID_XY,
    MIN_OMEGA_VALID_CNT,
    MIN_OMEGA_VALID_FRAC,
    RAW_H5_PATH,
    TeeLogger,
    W_IN,
    build_19object_registry,
    build_archc_offsets,
    build_dense_square_stencil,
    extract_floor_safe_metrics,
    get_target_radii,
    inspect_h5_metadata_319,
    load_reference_chips,
)
from run_archB1_3em_fullstrip import N_STAR, SAT_THRESH, gpu_vol3em_stencil


# =============================================================================
# TOP-OF-FILE CONFIGURATION, 2D GRIDS & OUTPUT PATHS
# =============================================================================
W_GUARD: int = 25                                # Fixed 25x25 guard (r_g = 12)
R_GUARD: int = (W_GUARD - 1) // 2                # 12

# Configurable endmember-count sweep (n* = 3..13, step 1; extracted in ONE nested GPU pass)
N_STAR_MIN: int = 3                              # Minimum endmember count (>= 3)
N_STAR_MAX: int = 13                             # Maximum endmember count (>= N_STAR_MIN)
N_STAR_STEP: int = 1                             # Step (>= 1)
N_STAR_REF: int = 5                              # Reference n* displayed in figS1-figS5

if N_STAR_MIN < 3 or N_STAR_MAX < N_STAR_MIN or N_STAR_STEP < 1:
    raise ValueError(f"Invalid N_STAR range: min={N_STAR_MIN}, max={N_STAR_MAX}, step={N_STAR_STEP}")
N_STAR_LEVELS: tuple[int, ...] = tuple(range(N_STAR_MIN, N_STAR_MAX + 1, N_STAR_STEP))
if N_STAR_REF not in N_STAR_LEVELS:
    raise ValueError(f"N_STAR_REF={N_STAR_REF} must be in N_STAR_LEVELS={N_STAR_LEVELS}")
N_STAR_REF_IDX: int = N_STAR_LEVELS.index(N_STAR_REF)

# Configurable symmetric outer-diameter expansion range (all even integers: W_out = W_GUARD + dD)
# Modify DELTA_D_MIN / DELTA_D_MAX (and optional DELTA_D_STEP) to focus figures on any range.
DELTA_D_MIN: int = 2                             # Minimum even dD >= 2 (2 -> W_out = 27, r_max = 13)
DELTA_D_MAX: int = 38                            # Maximum even dD >= DELTA_D_MIN (32 -> W_out = 57, r_max = 28)
DELTA_D_STEP: int = 2                            # Even step >= 2 (2 = every symmetric integer radius)

if DELTA_D_MIN < 2 or DELTA_D_MIN % 2 != 0:
    raise ValueError(f"DELTA_D_MIN must be an even integer >= 2, got {DELTA_D_MIN}")
if DELTA_D_MAX < DELTA_D_MIN or DELTA_D_MAX % 2 != 0:
    raise ValueError(f"DELTA_D_MAX must be an even integer >= DELTA_D_MIN ({DELTA_D_MIN}), got {DELTA_D_MAX}")
if DELTA_D_STEP < 2 or DELTA_D_STEP % 2 != 0:
    raise ValueError(f"DELTA_D_STEP must be an even integer >= 2, got {DELTA_D_STEP}")

DELTA_D_LEVELS: tuple[int, ...] = tuple(range(DELTA_D_MIN, DELTA_D_MAX + 1, DELTA_D_STEP))

# Auto-sized raw extraction slab (always >= CHIP_HALF_PX + max_r_out with 2-px spare margin)
MAX_R_OUT: int = R_GUARD + max(DELTA_D_LEVELS) // 2
HALO_PX_2D: int = MAX_R_OUT + 2
SLAB_HALF_PX_2D: int = CHIP_HALF_PX + HALO_PX_2D
SLAB_SIZE_2D: int = 2 * SLAB_HALF_PX_2D + 1

# Family A: Half-Step-Offset Staggered Annulus (C2_stag)
STAG_GAP_LEVELS: tuple[int, ...] = tuple(range(1, 20, 1))
STAG_GAP_LABELS: tuple[str, ...] = tuple(f"g{g} (T={g + 1})" for g in STAG_GAP_LEVELS)
STAG_L_LEVELS: tuple[int, ...] = tuple(dd // 2 for dd in DELTA_D_LEVELS)
STAG_DD_LEVELS: tuple[int, ...] = DELTA_D_LEVELS

# Family B: Aligned Sparse Square Annulus (C2_aligned)
ALIGN_SPARSITY_LEVELS: tuple[str, ...] = ("s2", "s3", "s4", "s6", "s8", "comp8", "card4")
ALIGN_DD_LEVELS: tuple[int, ...] = DELTA_D_LEVELS
ALIGN_DD_RINGS: dict[int, tuple[int, ...]] = {
    dd: tuple(range(13 if (dd // 2) % 2 == 1 else 14, R_GUARD + dd // 2 + 1, 2))
    for dd in ALIGN_DD_LEVELS
}

ISO_OMEGA_CONTOURS_ALIGN: tuple[int, ...] = (24, 60, 104, 200, 360, 560, 800, 1200)
ISO_OMEGA_CONTOURS_STAG: tuple[int, ...] = (24, 60, 104, 200, 400, 700, 1000, 1400, 2000)

OUT_DIR: Path = ARCHC_DIR / "c2_2d_sweep"
OUT_LOG_TXT: Path = OUT_DIR / "c2_2d_sweep_summary.txt"
OUT_NPZ_3D: Path = OUT_DIR / "c2_2d_sweep_3d_results.npz"
OUT_CSV_SURFACE: Path = OUT_DIR / "c2_2d_sweep_cohort_surface.csv"
OUT_CSV_TARGET: Path = OUT_DIR / "c2_2d_sweep_per_target.csv"


def _resolve_stag_milestones(l_levels: tuple[int, ...]) -> tuple[tuple[str, str, int, int], ...]:
    """Select 6 figS5 milestones anchored to the configured STAG_L_LEVELS (exact defaults when in range)."""
    def _nearest_l(target_l: int) -> int:
        return min(l_levels, key=lambda lv: (abs(lv - target_l), lv))

    l1, l2, l4, l6, l12 = (_nearest_l(t) for t in (1, 2, 4, 6, 12))
    return (
        ("C0 ref\n(104 px)", "C0_ref", 0, 1),
        (f"C2_stag Check.\ng=1, L={l1}", "C2_stag", 1, l1),
        (f"C2_stag Check.\ng=1, L={l2}", "C2_stag", 1, l2),
        (f"C2_stag\ng=3, L={l4}", "C2_stag", 3, l4),
        (f"C2_stag\ng=7, L={l6}", "C2_stag", 7, l6),
        (f"C2_stag\ng=15, L={l12}", "C2_stag", 15, l12),
    )


STAG_MILESTONES: tuple[tuple[str, str, int, int], ...] = _resolve_stag_milestones(STAG_L_LEVELS)


# =============================================================================
# 1. 105 x 105 SLAB LOADER (FULL SUPPORT UP TO W_out = 49, r_max = 24)
# =============================================================================
def load_target_slab_105(
    h5_path: Path, r_ctr: int, c_ctr: int, meta: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read ONLY a 105 x 105 slab (half-width 52 px) centered at (r_ctr, c_ctr) from the
    319-band HySpex cube, scale valid pixels by 1/sqrt(319), and pad out-of-bounds
    edges strictly with valid=False (value 0.0, zero fill-value interpolation).
    """
    full_h, full_w = meta["full_h"], meta["full_w"]
    n_b = meta["n_bands"]

    r0_req, r1_req = r_ctr - SLAB_HALF_PX_2D, r_ctr + SLAB_HALF_PX_2D + 1
    c0_req, c1_req = c_ctr - SLAB_HALF_PX_2D, c_ctr + SLAB_HALF_PX_2D + 1
    r0, r1 = max(0, r0_req), min(full_h, r1_req)
    c0, c1 = max(0, c0_req), min(full_w, c1_req)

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

    cube_slab = np.zeros((n_b, SLAB_SIZE_2D, SLAB_SIZE_2D), dtype=np.float32)
    valid_slab = np.zeros((SLAB_SIZE_2D, SLAB_SIZE_2D), dtype=bool)
    sat_slab = np.zeros((SLAB_SIZE_2D, SLAB_SIZE_2D), dtype=bool)

    dr0 = r0 - r0_req
    dc0 = c0 - c0_req
    cube_slab[:, dr0:dr0 + (r1 - r0), dc0:dc0 + (c1 - c0)] = cube_sub
    valid_slab[dr0:dr0 + (r1 - r0), dc0:dc0 + (c1 - c0)] = v_sub
    sat_slab[dr0:dr0 + (r1 - r0), dc0:dc0 + (c1 - c0)] = sat_sub

    return cube_slab, valid_slab, sat_slab


# =============================================================================
# 2. STENCIL BUILDERS & FAIL-FAST SYMMETRY / CHECKERBOARD / R_LRX ASSERTIONS
# =============================================================================
def _assert_8fold_symmetry(pts_set: set[tuple[int, int]], label: str) -> None:
    """Assert exact D4 (8-fold) dihedral symmetry on integer (dr, dc) offsets."""
    for dr, dc in pts_set:
        for sym in ((dr, -dc), (-dr, dc), (-dr, -dc), (dc, dr), (dc, -dr), (-dc, dr), (-dc, -dr)):
            if sym not in pts_set:
                raise AssertionError(f"{label}: broken 8-fold symmetry for ({dr}, {dc}) -> missing {sym}.")


def build_c2_staggered_stencil(gap: int, n_layers: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Build half-step-offset staggered square annulus (`C2_stag`):
      - Concentric 1-px layers k = 0 .. n_layers-1 at Chebyshev radii r_k = 13 + k.
      - Period T = gap + 1; offset = (T // 2) if (k % 2 == 0) else 0.
      - Guarantees exact 2D checkerboard ((dr + dc) % 2 == 0) when gap = 1 (T = 2).
    """
    period = gap + 1
    pts: set[tuple[int, int]] = set()
    for k in range(n_layers):
        r_k = (R_GUARD + 1) + k
        offset = (period // 2) if (k % 2 == 0) else 0
        pos_v = list(range(offset, r_k + 1, period))
        side_v = sorted(set([-v for v in pos_v] + pos_v))
        for v in side_v:
            pts.add((-r_k, v))
            pts.add((+r_k, v))
            pts.add((v, -r_k))
            pts.add((v, +r_k))
    arr = np.asarray(sorted(pts), dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def build_c2_aligned_stencil(sparsity: str, delta_d: int) -> tuple[np.ndarray, np.ndarray]:
    """Build 8-fold symmetric aligned sparse square annulus (`C2_aligned`)."""
    rings = ALIGN_DD_RINGS[delta_d]
    pts: set[tuple[int, int]] = set()
    for r in rings:
        if sparsity.startswith("s"):
            step = int(sparsity[1:])
            vs = [v for v in range(-r, r + 1) if v % step == 0]
        elif sparsity == "comp8":
            vs = [-r, 0, r]
        elif sparsity == "card4":
            vs = [0]
        else:
            raise ValueError(f"Unknown sparsity level '{sparsity}'")
        for v in vs:
            pts.add((-r, v))
            pts.add((+r, v))
            pts.add((v, -r))
            pts.add((v, +r))
    arr = np.asarray(sorted(pts), dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def build_and_verify_all_stencils() -> tuple[
    dict[tuple[int, int], dict],
    dict[tuple[str, int], dict],
    dict,
]:
    """
    Build and fail-fast verify:
      - All 49 `C2_stag` stencils (8-fold symmetry, |Omega| >= 8, exact g=1 checkerboard)
      - All 49 `C2_aligned` stencils (8-fold symmetry, (s2, dD=24) == R_LRX_lit 456 px,
        explicit underdetermined_lt5 masking on (card4, dD=2) & (card4, dD=4))
      - Baseline `C0_sq1px` (104 px)
    """
    dr_in, dc_in = build_dense_square_stencil(W_IN)
    in_set = set(zip(dr_in.tolist(), dc_in.tolist()))

    # Family A: C2_stag (7 x 7)
    stag_grid: dict[tuple[int, int], dict] = {}
    for g in STAG_GAP_LEVELS:
        for L in STAG_L_LEVELS:
            dr_om, dc_om = build_c2_staggered_stencil(g, L)
            om_set = set(zip(dr_om.tolist(), dc_om.tolist()))
            label = f"C2_stag(g={g}, L={L})"
            _assert_8fold_symmetry(om_set, label)
            if len(om_set) < 8:
                raise AssertionError(f"{label}: expected |Omega| >= 8, got {len(om_set)}.")
            if not in_set.isdisjoint(om_set):
                raise AssertionError(f"{label}: Omega overlaps W_in.")
            if not np.all(np.maximum(np.abs(dr_om), np.abs(dc_om)) > R_GUARD):
                raise AssertionError(f"{label}: Omega intrudes into W_guard={W_GUARD}.")
            if g == 1 and not np.all(((dr_om + dc_om) % 2) == 0):
                raise AssertionError(f"{label}: g=1 violated exact 2D checkerboard parity (dr+dc)%2==0.")
            max_off = int(max(np.max(np.abs(dr_om)), np.max(np.abs(dc_om))))
            if max_off > HALO_PX_2D:
                raise AssertionError(f"{label}: max_off={max_off} > HALO_PX_2D={HALO_PX_2D}.")
            dr_u = np.concatenate([dr_in, dr_om])
            dc_u = np.concatenate([dc_in, dc_om])
            stag_grid[(g, L)] = {
                "family": "C2_stag",
                "param_row": f"g{g}",
                "gap": g,
                "period": g + 1,
                "n_layers": L,
                "delta_d": 2 * L,
                "w_out": W_GUARD + 2 * L,
                "n_omega": int(dr_om.size),
                "n_union": int(dr_u.size),
                "status": "active",
                "dr_in": dr_in,
                "dc_in": dc_in,
                "dr_om": dr_om,
                "dc_om": dc_om,
                "dr_u": dr_u,
                "dc_u": dc_u,
            }

    # Family B: C2_aligned (7 x 7)
    align_grid: dict[tuple[str, int], dict] = {}
    for sp in ALIGN_SPARSITY_LEVELS:
        for dd in ALIGN_DD_LEVELS:
            dr_om, dc_om = build_c2_aligned_stencil(sp, dd)
            om_set = set(zip(dr_om.tolist(), dc_om.tolist()))
            label = f"C2_aligned({sp}, dD={dd})"
            _assert_8fold_symmetry(om_set, label)
            if not in_set.isdisjoint(om_set):
                raise AssertionError(f"{label}: Omega overlaps W_in.")
            if not np.all(np.maximum(np.abs(dr_om), np.abs(dc_om)) > R_GUARD):
                raise AssertionError(f"{label}: Omega intrudes into W_guard={W_GUARD}.")
            max_off = int(max(np.max(np.abs(dr_om)), np.max(np.abs(dc_om))))
            if max_off > HALO_PX_2D:
                raise AssertionError(f"{label}: max_off={max_off} > HALO_PX_2D={HALO_PX_2D}.")
            n_om = int(dr_om.size)
            status = "underdetermined_lt_nstar_min" if n_om < N_STAR_MIN else "active"
            dr_u = np.concatenate([dr_in, dr_om])
            dc_u = np.concatenate([dc_in, dc_om])
            align_grid[(sp, dd)] = {
                "family": "C2_aligned",
                "param_row": sp,
                "gap": -1,
                "period": int(sp[1:]) if sp.startswith("s") else -1,
                "n_layers": len(ALIGN_DD_RINGS[dd]),
                "delta_d": dd,
                "w_out": W_GUARD + dd,
                "n_omega": n_om,
                "n_union": int(dr_u.size),
                "status": status,
                "dr_in": dr_in,
                "dc_in": dc_in,
                "dr_om": dr_om,
                "dc_om": dc_om,
                "dr_u": dr_u,
                "dc_u": dc_u,
            }

    # Verify exact pixel-for-pixel equality: (s2, dD=24) == R_LRX_lit (456 px) when dD=24 is in range
    if ("s2", 24) in align_grid:
        rlrx_expected = {
            (dr, dc)
            for dr in range(-24, 25, 2)
            for dc in range(-24, 25, 2)
            if max(abs(dr), abs(dc)) > 12
        }
        s2_d24_set = set(zip(align_grid[("s2", 24)]["dr_om"].tolist(), align_grid[("s2", 24)]["dc_om"].tolist()))
        if len(rlrx_expected) != 456 or s2_d24_set != rlrx_expected:
            raise AssertionError(f"(s2, dD=24) mismatch vs R_LRX_lit (456 px): got {len(s2_d24_set)}.")

    # Note: per-n* under-determination (|Omega| < n*) is enforced dynamically inside gpu_eval_archc_chip_105_multi_nstar.

    # Baseline C0_sq1px (104 px)
    dr_c0, dc_c0, _ = build_archc_offsets("C0", W_GUARD)
    dr_u0 = np.concatenate([dr_in, dr_c0])
    dc_u0 = np.concatenate([dc_in, dc_c0])
    c0_entry = {
        "family": "C0_ref",
        "param_row": "C0_sq1px",
        "gap": 0,
        "period": 1,
        "n_layers": 1,
        "delta_d": 2,
        "w_out": 27,
        "n_omega": int(dr_c0.size),
        "n_union": int(dr_u0.size),
        "status": "active",
        "dr_in": dr_in,
        "dc_in": dc_in,
        "dr_om": dr_c0,
        "dc_om": dc_c0,
        "dr_u": dr_u0,
        "dc_u": dc_u0,
    }
    return stag_grid, align_grid, c0_entry


# =============================================================================
# 3. NESTED MULTI-n* VRAM-SAFE GPU KERNEL (EXTRACTS ALL n* = 3..13 IN ONE PASS)
# =============================================================================
@torch.no_grad()
def gpu_vol3em_stencil_multi_nstar(
    cube_t: torch.Tensor,
    valid_t: torch.Tensor,
    r_idx: torch.Tensor,
    c_idx: torch.Tensor,
    dr_t: torch.Tensor,
    dc_t: torch.Tensor,
    n_star_levels: tuple[int, ...],
    min_valid_cnt: int,
    batch_sz: int = 4096,
) -> torch.Tensor:
    """
    Batched CUDA GPU kernel extracting Vol_{n*}^{3EM}(S) simultaneously for all
    `n_star_levels` (e.g. 3..13) in a single nested Gram-Schmidt pass up to
    n*_max = max(n_star_levels). Matches `gpu_vol3em_stencil` at n* = 5 identically.
    Masks each (pixel, n*) entry to NaN whenever valid pixel count < max(min_valid_cnt, n*).
    Returns float64 tensor of shape (n_pts, len(n_star_levels)).
    """
    device = cube_t.device
    C = cube_t.shape[0]
    N = int(dr_t.shape[0])
    n_pts = int(r_idx.shape[0])
    n_star_max = max(n_star_levels)
    n_lvls = len(n_star_levels)

    out = torch.full((n_pts, n_lvls), float("nan"), dtype=torch.float64, device=device)
    eps = float(math.sqrt(float(C)) * np.finfo(np.float32).eps)
    neg_inf = torch.tensor(-float("inf"), dtype=torch.float32, device=device)
    pos_inf = torch.tensor(float("inf"), dtype=torch.float32, device=device)
    dims = torch.arange(2, n_star_max, dtype=torch.float64, device=device)  # 2 .. n_star_max - 1
    exps = 2.0 / dims
    lvl_idx = torch.tensor([n - 3 for n in n_star_levels], dtype=torch.long, device=device)
    lvl_req = torch.tensor([max(min_valid_cnt, n) for n in n_star_levels], dtype=torch.long, device=device)
    min_base_cnt = max(min_valid_cnt, min(n_star_levels))

    eff_batch = max(128, min(batch_sz, int(400_000 // max(N, 1))))

    for s in range(0, n_pts, eff_batch):
        e = min(s + eff_batch, n_pts)
        rb = r_idx[s:e, None] + dr_t[None, :]
        cb = c_idx[s:e, None] + dc_t[None, :]
        v_mask = valid_t[rb, cb]
        v_cnt = v_mask.sum(dim=1)
        ok = v_cnt >= min_base_cnt
        if not ok.any():
            continue

        rb_ok = rb[ok]
        cb_ok = cb[ok]
        vm_ok = v_mask[ok]
        vc_ok = v_cnt[ok]
        Mb = rb_ok.shape[0]
        b_ar = torch.arange(Mb, device=device)

        X = cube_t[:, rb_ok, cb_ok].permute(1, 0, 2).contiguous()  # (Mb, C, N)
        mag_sq = torch.sum(X * X, dim=1)                           # (Mb, N)
        idx_max = torch.argmax(torch.where(vm_ok, mag_sq, neg_inf), dim=1)
        idx_min = torch.argmin(torch.where(vm_ok, mag_sq, pos_inf), dim=1)

        origin = X[b_ar, :, idx_min]
        orig_sq = mag_sq[b_ar, idx_min].unsqueeze(1)
        dot_orig = torch.bmm(origin.unsqueeze(1), X).squeeze(1)
        res_sq = torch.clamp(mag_sq + orig_sq - 2.0 * dot_orig, min=0.0)
        res_sq = torch.where(vm_ok, res_sq, neg_inf)
        res_sq[b_ar, idx_min] = -float("inf")
        res_sq[b_ar, idx_max] = -float("inf")

        heights = torch.zeros((Mb, n_star_max - 1), dtype=torch.float64, device=device)
        U_basis = torch.zeros((Mb, C, n_star_max - 1), dtype=torch.float32, device=device)

        v1 = X[b_ar, :, idx_max] - origin
        h1 = torch.linalg.vector_norm(v1.to(torch.float64), dim=1)
        act = (h1 > eps) & (idx_max != idx_min)
        heights[:, 0] = torch.where(act, h1, torch.zeros_like(h1))
        safe_h1 = torch.where(act, h1.to(torch.float32), torch.ones_like(h1, dtype=torch.float32))
        u1 = torch.where(act.unsqueeze(1), v1 / safe_h1.unsqueeze(1), torch.zeros_like(v1))
        U_basis[:, :, 0] = u1
        p1 = torch.bmm(u1.unsqueeze(1), X).squeeze(1) - torch.sum(u1 * origin, dim=1, keepdim=True)
        res_sq = res_sq - p1 * p1

        for i in range(2, n_star_max):
            idx_new = torch.argmax(res_sq, dim=1)
            has_cand = res_sq[b_ar, idx_new] > -1e30
            res_sq[b_ar, idx_new] = -float("inf")

            x_new = X[b_ar, :, idx_new] - origin
            k = i - 1
            Uk = U_basis[:, :, :k]
            coeffs = torch.bmm(Uk.transpose(1, 2), x_new.unsqueeze(2))
            v_new = x_new - torch.bmm(Uk, coeffs).squeeze(2)

            hj = torch.linalg.vector_norm(v_new.to(torch.float64), dim=1)
            act = act & has_cand & (hj > eps)
            heights[:, k] = torch.where(act, hj, torch.zeros_like(hj))
            safe_hj = torch.where(act, hj.to(torch.float32), torch.ones_like(hj, dtype=torch.float32))
            uj = torch.where(act.unsqueeze(1), v_new / safe_hj.unsqueeze(1), torch.zeros_like(v_new))
            U_basis[:, :, k] = uj
            if i < n_star_max - 1:
                pj = torch.bmm(uj.unsqueeze(1), X).squeeze(1) - torch.sum(uj * origin, dim=1, keepdim=True)
                res_sq = res_sq - pj * pj

        cp = torch.cumprod(torch.clamp(heights, min=0.0), dim=1)
        terms = torch.pow(cp[:, 1:], exps)                         # (Mb, n_star_max - 2)
        vols_cum = torch.cumsum(terms, dim=1)[:, lvl_idx]          # (Mb, n_lvls)
        enough = vc_ok[:, None] >= lvl_req[None, :]
        vols_masked = torch.where(enough, vols_cum, torch.full_like(vols_cum, float("nan")))

        sub = out[s:e]
        sub[ok] = vols_masked
        out[s:e] = sub

    return out


@torch.no_grad()
def gpu_eval_archc_chip_105_multi_nstar(
    cube_t: torch.Tensor,
    valid_t: torch.Tensor,
    dr_in_t: torch.Tensor,
    dc_in_t: torch.Tensor,
    dr_om_t: torch.Tensor,
    dc_om_t: torch.Tensor,
    dr_u_t: torch.Tensor,
    dc_u_t: torch.Tensor,
    n_star_levels: tuple[int, ...] = N_STAR_LEVELS,
) -> tuple[np.ndarray, int, float, int]:
    """
    Evaluate S_ArchC simultaneously for all `n_star_levels` (3..13) across one
    51 x 51 chip inside a dynamically sized slab (HALO_PX_2D).
    Enforces 9/9 valid W_in and >= max(n*, ceil(0.75 * |Omega|)) per (pixel, n*).
    Returns (s_maps_[n_lvls, 51, 51]_float32, ctr_om_cnt, ctr_om_frac, n_eval_px).
    """
    device = cube_t.device
    coords = torch.arange(HALO_PX_2D, HALO_PX_2D + CHIP_SIZE, device=device, dtype=torch.long)
    rr, cc = torch.meshgrid(coords, coords, indexing="ij")
    r_idx = rr.reshape(-1)
    c_idx = cc.reshape(-1)

    n_om = int(dr_om_t.shape[0])
    n_u = int(dr_u_t.shape[0])
    n_lvls = len(n_star_levels)
    min_om_base = max(min(n_star_levels), int(math.ceil(MIN_OMEGA_VALID_FRAC * n_om - 1e-9)))
    safe_batch = max(128, min(CHIP_SIZE * CHIP_SIZE, int(400_000 // max(n_u, 1))))

    rb_in = r_idx[:, None] + dr_in_t[None, :]
    cb_in = c_idx[:, None] + dc_in_t[None, :]
    in_ok = valid_t[rb_in, cb_in].sum(dim=1) == 9

    rb_om = r_idx[:, None] + dr_om_t[None, :]
    cb_om = c_idx[:, None] + dc_om_t[None, :]
    om_cnt = valid_t[rb_om, cb_om].sum(dim=1)
    om_ok = om_cnt >= min_om_base
    both_ok = in_ok & om_ok

    ctr_flat = CHIP_HALF_PX * CHIP_SIZE + CHIP_HALF_PX
    ctr_om_cnt = int(om_cnt[ctr_flat].item())
    ctr_om_frac = ctr_om_cnt / float(n_om)
    n_eval = int(both_ok.sum().item())

    s_flat = torch.full((r_idx.shape[0], n_lvls), float("nan"), dtype=torch.float32, device=device)
    if n_eval > 0:
        r_ok = r_idx[both_ok]
        c_ok = c_idx[both_ok]
        vol_om = gpu_vol3em_stencil_multi_nstar(
            cube_t, valid_t, r_ok, c_ok, dr_om_t, dc_om_t,
            n_star_levels=n_star_levels, min_valid_cnt=min_om_base, batch_sz=safe_batch,
        )
        vol_u = gpu_vol3em_stencil_multi_nstar(
            cube_t, valid_t, r_ok, c_ok, dr_u_t, dc_u_t,
            n_star_levels=n_star_levels, min_valid_cnt=9 + min_om_base, batch_sz=safe_batch,
        )
        # Mask any (pixel, n*) where Omega has fewer than max(MIN_OMEGA_VALID_CNT_for_n*, n*) valid pixels
        s_ok = torch.sqrt(torch.clamp(vol_u, min=0.0) / (torch.clamp(vol_om, min=0.0) + ARCHC_EPS))
        s_ok = torch.where(torch.isfinite(vol_om) & torch.isfinite(vol_u), s_ok, torch.full_like(s_ok, float("nan")))
        s_flat[both_ok] = s_ok.to(torch.float32)

    s_maps = s_flat.transpose(0, 1).contiguous().view(n_lvls, CHIP_SIZE, CHIP_SIZE).cpu().numpy()
    return s_maps, ctr_om_cnt, ctr_om_frac, n_eval


# =============================================================================
# 4. PUBLICATION-GRADE 300 DPI FIGURES (S1, S2, S3, S4, S5)
# =============================================================================
def _annotate_heatmap(
    ax: plt.Axes,
    mat: np.ndarray,
    n_om_grid: np.ndarray,
    row_labels: tuple[str, ...],
    col_labels: tuple[str, ...],
    iso_levels: tuple[int, ...],
    title: str,
    cmap: str = "gist_rainbow",
    fmt: str = ".2f",
    show_star_max: bool = False,
    show_pk_contour_mat: np.ndarray | None = None,
    highlight_col0: bool = False,
    log_scale: bool = False,
) -> None:
    """Draw annotated heatmap with iso-|Omega| contours, optional log color scaling, and luminance-aware text."""
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(color="#EDF2F7")
    fin_vals = mat[np.isfinite(mat)]
    vmin_f = float(np.min(fin_vals)) if fin_vals.size else 0.0
    vmax_f = float(np.max(fin_vals)) if fin_vals.size else 1.0

    disp_mat = mat.copy()
    if log_scale:
        pos_vals = fin_vals[fin_vals > 0.0]
        if pos_vals.size > 0 and float(np.max(pos_vals)) > float(np.min(pos_vals)) * 1.05:
            lo_pos = max(float(np.min(pos_vals)), 1e-3)
            hi_pos = float(np.max(pos_vals))
            norm = mcolors.LogNorm(vmin=lo_pos, vmax=hi_pos)
            disp_mat = np.where(np.isfinite(mat), np.maximum(mat, lo_pos), np.nan)
        else:
            norm = mcolors.Normalize(vmin=vmin_f, vmax=max(vmax_f, vmin_f + 1e-12))
    else:
        norm = mcolors.Normalize(vmin=vmin_f, vmax=max(vmax_f, vmin_f + 1e-12))

    masked = np.ma.masked_invalid(disp_mat)
    ax.imshow(masked, cmap=cm, norm=norm, aspect="auto", origin="upper")

    n_r, n_c = mat.shape
    nom_lo, nom_hi = float(np.min(n_om_grid)), float(np.max(n_om_grid))
    active_iso = [lv for lv in iso_levels if nom_lo < lv < nom_hi]
    if active_iso and n_r >= 2 and n_c >= 2:
        cs = ax.contour(
            np.arange(n_c), np.arange(n_r), n_om_grid.astype(float),
            levels=active_iso, colors=["white"], linestyles="--", linewidths=0.9, alpha=0.92,
        )
        stroke = [patheffects.withStroke(linewidth=1.8, foreground="black")]
        if hasattr(cs, "set_path_effects"):
            cs.set_path_effects(stroke)
        else:
            for col in cs.collections:
                col.set_path_effects(stroke)
        for lbl in ax.clabel(cs, fmt="%d", fontsize=6.4, inline=True):
            lbl.set_path_effects(stroke)

    if show_pk_contour_mat is not None and np.any(np.isfinite(show_pk_contour_mat)):
        try:
            ax.contour(
                np.arange(n_c), np.arange(n_r),
                np.nan_to_num(show_pk_contour_mat, nan=0.0),
                levels=[1.0], colors=["#FF4D4D"], linestyles="-", linewidths=1.25,
            )
        except ValueError:
            pass

    if highlight_col0:
        ax.add_patch(Rectangle((-0.5, -0.5), float(n_c), 1.0, fill=False, edgecolor="#FFD700", lw=1.6, ls="-", zorder=7))

    for r_i in range(n_r):
        for c_i in range(n_c):
            val = mat[r_i, c_i]
            nom = int(n_om_grid[r_i, c_i])
            if not np.isfinite(val):
                ax.add_patch(Rectangle((c_i - 0.5, r_i - 0.5), 1.0, 1.0, facecolor="#EDF2F7", edgecolor="#A0AEC0", hatch="////", lw=0.6))
                ax.text(c_i, r_i, f"N/A\n({nom})", ha="center", va="center", fontsize=4.6, color="#4A5568")
            else:
                cr, cg, cb, _ = cm(norm(disp_mat[r_i, c_i]))
                lum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb
                txt_clr = "black" if lum > 0.45 else "white"
                ax.text(c_i, r_i, f"{val:{fmt}}\n({nom})", ha="center", va="center", fontsize=4.6, fontweight="bold", color=txt_clr)

    if show_star_max and np.any(np.isfinite(mat)):
        best_flat = int(np.nanargmax(mat))
        br, bc = divmod(best_flat, n_c)
        ax.scatter([bc], [br], marker="*", s=85, facecolor="gold", edgecolor="black", linewidths=0.7, zorder=8)

    ax.set_xticks(range(n_c))
    ax.set_xticklabels(list(col_labels), fontsize=6.2)
    ax.set_yticks(range(n_r))
    ax.set_yticklabels(list(row_labels), fontsize=7.0)
    ax.set_title(title, fontsize=9.2, fontweight="bold")


def plot_family_3d_surfaces(
    prefix: str,
    family_title: str,
    grids: dict[str, np.ndarray],
    n_om_grid: np.ndarray,
    row_labels: tuple[str, ...],
    col_labels: tuple[str, ...],
    x_label: str,
    y_label: str,
    iso_levels: tuple[int, ...],
    c0_all19: dict,
    out_path: Path,
    highlight_checkerboard: bool = False,
) -> None:
    """2x4 All-19 global figure: Row 1 = true 3D surfaces, Row 2 = annotated heatmaps."""
    fig = plt.figure(figsize=(25.0, 11.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], wspace=0.18, hspace=0.22)
    X, Y = np.meshgrid(np.arange(len(col_labels)), np.arange(len(row_labels)))

    panel_specs = [
        (f"{prefix}_all19_active_bg", "(a) Active BG% ($S > 1.001$)", "gist_rainbow_r", ".1f", c0_all19["active_bg_med"], True),
        (f"{prefix}_all19_sbt99", "(b) Median SBT99", "gist_rainbow", ".1f", c0_all19["sbt99_med"], True),
        (f"{prefix}_all19_pk_bgmax", "(c) Median Pk / BgMax", "gist_rainbow", ".2f", c0_all19["pk_bgmax_med"], True),
        (f"{prefix}_all19_clean_sep", "(d) Clean Separation (/19)", "gist_rainbow", ".0f", float(c0_all19["clean_sep_cnt"]), False),
    ]

    for c_i, (gkey, title, cmap, fmt, c0_val, use_log) in enumerate(panel_specs):
        Z = grids[gkey]
        ax3d = fig.add_subplot(gs[0, c_i], projection="3d")
        if use_log:
            pos_z = Z[np.isfinite(Z) & (Z > 0.0)]
            z_floor = max(float(np.min(pos_z)), 1e-2) if pos_z.size else 1e-2
            Z_surf = np.where(np.isfinite(Z), np.log10(np.maximum(Z, z_floor)), np.nan)
            Z_ref_val = math.log10(max(float(c0_val), z_floor))
            z_lbl = "$\\log_{10}$"
        else:
            Z_surf = np.where(np.isfinite(Z), Z, np.nan)
            Z_ref_val = float(c0_val)
            z_lbl = "count"

        ax3d.plot_surface(X, Y, Z_surf, cmap=cmap, edgecolor="#2D3748", linewidth=0.35, alpha=0.90)
        ax3d.plot_wireframe(X, Y, np.full_like(X, Z_ref_val, dtype=float), color="#E53E3E", lw=0.7, alpha=0.55, rstride=3, cstride=3)
        ax3d.set_xticks(range(len(col_labels)))
        ax3d.set_xticklabels(list(col_labels), fontsize=6.8)
        ax3d.set_yticks(range(len(row_labels)))
        ax3d.set_yticklabels(list(row_labels), fontsize=6.6)
        ax3d.set_xlabel(x_label, fontsize=7.8, labelpad=4)
        ax3d.set_ylabel(y_label, fontsize=7.8, labelpad=4)
        ax3d.set_zlabel(z_lbl, fontsize=7.6, labelpad=2)
        scale_tag = " [log]" if use_log else ""
        ax3d.set_title(f"{title}{scale_tag}\n(red grid = C0 ref: {c0_val:{fmt}})", fontsize=9.0, fontweight="bold")
        ax3d.view_init(elev=27, azim=-128)

        ax2d = fig.add_subplot(gs[1, c_i])
        _annotate_heatmap(
            ax2d, Z, n_om_grid, row_labels, col_labels, iso_levels,
            title=f"{title}{scale_tag} [val (|Ω|)]", cmap=cmap, fmt=fmt,
            show_star_max=(c_i > 0), highlight_col0=highlight_checkerboard,
            log_scale=use_log,
        )
        ax2d.set_xlabel(x_label, fontsize=8.4)
        if c_i == 0:
            ax2d.set_ylabel(y_label, fontsize=8.6, fontweight="bold")

    fig.suptitle(family_title, fontsize=12.2, fontweight="bold")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figS3_staggered_vs_aligned(
    grids: dict[str, np.ndarray],
    stag_nom: np.ndarray,
    align_nom: np.ndarray | None,
    stag_pt_sbt99: np.ndarray,
    stag_pt_pk_bgmax: np.ndarray,
    target_ids: list[str],
    c0_cohorts: dict[str, dict],
    out_path: Path,
) -> None:
    """
    Row 1: Direct curves vs |Omega| (log scale) comparing C2_stag vs C2_aligned vs C0 (104 px)
           on Active BG%, All-19 SBT99, All-19 Pk/BgMax, and Brush SBT99.
    Row 2: C2_stag 7x7 SBT99 heatmaps (with Pk/BgMax = 1.0 red contour) for T8, L5, BU1, BU4.
    """
    fig, axes = plt.subplots(2, 4, figsize=(24.5, 10.2), constrained_layout=True)
    stag_col_lbls = tuple(f"{L}" for L in STAG_L_LEVELS)

    top_specs = [
        ("all19_active_bg", "(a) All-19 Active BG%", "Active BG (%)", c0_cohorts["all_19"]["active_bg_med"]),
        ("all19_sbt99", "(b) All-19 Median SBT99", "Median SBT99", c0_cohorts["all_19"]["sbt99_med"]),
        ("all19_pk_bgmax", "(c) All-19 Median Pk/BgMax", "Pk / BgMax", c0_cohorts["all_19"]["pk_bgmax_med"]),
        ("brush_sbt99", "(d) Brush Median SBT99", "Brush SBT99", c0_cohorts["brush"]["sbt99_med"]),
    ]

    for c_i, (mkey, title, ylbl, c0_val) in enumerate(top_specs):
        ax = axes[0, c_i]
        ax.axvline(104, color="#718096", ls=":", lw=1.0)
        if "pk_bgmax" in mkey:
            ax.axhline(1.0, color="#1A202C", ls="--", lw=0.9)

        # C2_stag envelope & points
        zs = grids[f"stag_{mkey}"].ravel()
        xs = stag_nom.ravel().astype(float)
        ok_s = np.isfinite(zs)
        ax.scatter(xs[ok_s], zs[ok_s], s=22, color="#D63B3B", alpha=0.65, label=f"C2_stag ({int(ok_s.sum())})", zorder=4)
        # Binned median curve for C2_stag
        bins = np.geomspace(max(4.0, float(xs[ok_s].min())), float(xs[ok_s].max()) * 1.01, 14)
        bx_s, by_s = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = ok_s & (xs >= b0) & (xs < b1)
            if np.any(m):
                bx_s.append(float(np.median(xs[m])))
                by_s.append(float(np.median(zs[m])))
        ax.plot(bx_s, by_s, "-", color="#B91C1C", lw=2.0, label="C2_stag trend", zorder=5)

        if align_nom is not None and f"align_{mkey}" in grids:
            za = grids[f"align_{mkey}"].ravel()
            xa = align_nom.ravel().astype(float)
            ok_a = np.isfinite(za)
            ax.scatter(xa[ok_a], za[ok_a], s=20, marker="s", color="#2B6CB0", alpha=0.55, label=f"C2_aligned ({int(ok_a.sum())})", zorder=3)
            bx_a, by_a = [], []
            for b0, b1 in zip(bins[:-1], bins[1:]):
                m = ok_a & (xa >= b0) & (xa < b1)
                if np.any(m):
                    bx_a.append(float(np.median(xa[m])))
                    by_a.append(float(np.median(za[m])))
            ax.plot(bx_a, by_a, "--", color="#1D4E89", lw=1.8, label="C2_aligned trend", zorder=4)

        ax.scatter([104], [c0_val], marker="*", s=165, color="gold", edgecolor="black", lw=0.7, zorder=8, label="C0 (104 px)")
        ax.set_xscale("log")
        if "active_bg" in mkey:
            ax.set_yscale("symlog", linthresh=0.5)
        else:
            ax.set_yscale("log")
        ax.set_title(f"{title} (log y)", fontsize=9.6, fontweight="bold")
        ax.set_xlabel("$|\\Omega|$ (log scale)", fontsize=8.6)
        ax.set_ylabel(ylbl, fontsize=8.6)
        ax.grid(True, which="both", color="#E2E8F0", lw=0.55)
        if c_i == 0:
            ax.legend(fontsize=7.0, loc="lower left")

    for c_i, tid in enumerate(("T8", "L5", "BU1", "BU4")):
        ax = axes[1, c_i]
        ti = target_ids.index(tid)
        _annotate_heatmap(
            ax, stag_pt_sbt99[ti], stag_nom, STAG_GAP_LABELS, stag_col_lbls, ISO_OMEGA_CONTOURS_STAG,
            title=f"C2_stag {tid} SBT99 [log] (red = Pk/BgMax=1.0)",
            cmap="gist_rainbow", fmt=".1f", show_star_max=True,
            show_pk_contour_mat=stag_pt_pk_bgmax[ti],
            log_scale=True,
        )
        ax.set_xlabel("Concentric Layers $L$ ($\\Delta D = 2L$)", fontsize=8.2)
        if c_i == 0:
            ax.set_ylabel("Skip-Gap $g$ (Period $T$)", fontsize=8.4, fontweight="bold")

    fig.suptitle(
        "Staggered (`C2_stag`) vs. Aligned (`C2_aligned`) vs. `C0` (Top) & Limiting Targets T8, L5, BU1, BU4 (Bottom)",
        fontsize=12.0, fontweight="bold",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figS4_cohort_matrices_staggered(
    grids: dict[str, np.ndarray],
    stag_nom: np.ndarray,
    out_path: Path,
) -> None:
    """3x4 annotated 7x7 cohort heatmaps for C2_stag."""
    cohorts = [
        ("primary_dirt_nonsat", "Primary Dirt Non-Sat (N=7)"),
        ("larger_dirt", "Larger Dirt L1–L5 (N=5)"),
        ("brush", "Brush BC1 + BU1–BU4 (N=5)"),
    ]
    cols = [
        ("active_bg", "Active BG% ($S > 1.001$) [log]", "gist_rainbow_r", ".1f", False, True),
        ("sbt99", "Median SBT99 [log]", "gist_rainbow", ".1f", True, True),
        ("pk_bgmax", "Median Pk / BgMax [log]", "gist_rainbow", ".2f", True, True),
        ("clean_sep", "Clean Sep Count", "gist_rainbow", ".0f", True, False),
    ]
    col_lbls = tuple(f"{L}" for L in STAG_L_LEVELS)
    fig, axes = plt.subplots(3, 4, figsize=(24.5, 13.8), constrained_layout=True)
    for r_i, (ckey, clbl) in enumerate(cohorts):
        for c_i, (mkey, mtitle, cmap, fmt, star, use_log) in enumerate(cols):
            ax = axes[r_i, c_i]
            _annotate_heatmap(
                ax, grids[f"stag_{ckey}_{mkey}"], stag_nom, STAG_GAP_LABELS, col_lbls,
                ISO_OMEGA_CONTOURS_STAG, title=mtitle if r_i == 0 else "",
                cmap=cmap, fmt=fmt, show_star_max=star, highlight_col0=True,
                log_scale=use_log,
            )
            if c_i == 0:
                ax.set_ylabel(f"{clbl}\nSkip-Gap", fontsize=8.4, fontweight="bold")
            if r_i == 2:
                ax.set_xlabel("Concentric Layers $L$", fontsize=8.6)
    fig.suptitle(
        "Staggered Annulus (`C2_stag`) Cohort 2D Response Matrices with Iso-$|\\Omega|$ Contours & Peak Optima (★)",
        fontsize=12.2, fontweight="bold",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _draw_mini_stencil(ax: plt.Axes, dr_om: np.ndarray, dc_om: np.ndarray, title: str) -> None:
    """Pixel-exact mini schematic on fixed [-26.5, +26.5] physical scale."""
    hw_in = W_IN / 2.0
    hw_gd = W_GUARD / 2.0
    ax.set_facecolor("white")
    ax.set_aspect("equal", adjustable="box")
    ax.add_patch(Rectangle((-hw_gd, -hw_gd), W_GUARD, W_GUARD, facecolor="#EDF0F2", edgecolor="#7F8C99", hatch="////", lw=0.9, zorder=2))
    ax.add_patch(Rectangle((-hw_in, -hw_in), W_IN, W_IN, facecolor="#F6B8B8", edgecolor="#D63B3B", lw=1.1, zorder=5))
    ax.scatter(dc_om, -dr_om, s=3.5 if dr_om.size > 110 else 5.2, color="#1D4E89", zorder=4, linewidths=0)
    ax.set_xlim(-26.5, 26.5)
    ax.set_ylim(-26.5, 26.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=8.4, fontweight="bold", pad=3.5)


def plot_figS5_staggered_schematics_and_psf(
    milestone_stencils: list[tuple[str, np.ndarray, np.ndarray]],
    milestone_chips: np.ndarray,
    target_ids: list[str],
    out_path: Path,
    n_star_label: int = N_STAR_REF,
) -> None:
    """Top 1x6 C2_stag milestone schematics + Bottom 4x6 2D PSF chips for T5, L3, BC1, BU4."""
    rep_ids = ("T5", "L3", "BC1", "BU4")
    fig = plt.figure(figsize=(15.8, 13.4), constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.05, 4.0], hspace=0.10)
    top_gs = outer[0].subgridspec(1, 6, wspace=0.06)
    bot_gs = outer[1].subgridspec(4, 6, wspace=0.06, hspace=0.10)

    for c_i, (mtitle, dr_om, dc_om) in enumerate(milestone_stencils):
        ax_s = fig.add_subplot(top_gs[0, c_i])
        _draw_mini_stencil(ax_s, dr_om, dc_om, mtitle)

    for r_i, tid in enumerate(rep_ids):
        ti = target_ids.index(tid)
        ref_vals = []
        for mi in (0, 2):
            m = milestone_chips[mi, ti]
            fin = m[np.isfinite(m)]
            if fin.size:
                ref_vals.append(fin)
        vmax_row = max(1.5, min(5.5, float(np.nanpercentile(np.concatenate(ref_vals), 99.8)) * 1.15)) if ref_vals else 2.5

        for c_i in range(6):
            ax = fig.add_subplot(bot_gs[r_i, c_i])
            arr = milestone_chips[c_i, ti]
            if not np.any(np.isfinite(arr)):
                ax.set_facecolor("#F7FAFC")
                ax.text(0.5, 0.5, "All NaN", ha="center", va="center", transform=ax.transAxes, fontsize=7.5)
            else:
                ax.imshow(arr, cmap="inferno", vmin=1.0, vmax=vmax_row, extent=EXTENT_51, origin="upper")
                pk = float(np.nanmax(arr))
                if np.isfinite(pk) and pk > 1.15:
                    ax.contour(GRID_XY, GRID_XY, arr, levels=[1.0 + 0.5 * (pk - 1.0)], colors=["cyan"], linewidths=0.8)
                ax.plot([-2.5, 2.5], [0.0, 0.0], color="white", lw=0.6, alpha=0.55)
                ax.plot([0.0, 0.0], [-2.5, 2.5], color="white", lw=0.6, alpha=0.55)
                ax.text(
                    0.04, 0.96, f"pk={pk:.2f}", transform=ax.transAxes, ha="left", va="top",
                    fontsize=6.5, fontweight="bold", color="white",
                    bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.1),
                )
            if c_i == 0:
                ax.set_ylabel(f"{tid}\n[1.0, {vmax_row:.2f}]", fontsize=9.0, fontweight="bold")
            ax.set_xticks([-20, 0, 20] if r_i == 3 else [])
            ax.set_yticks([-20, 0, 20] if c_i == 0 else [])
            ax.tick_params(labelsize=7.0)

    fig.suptitle(
        f"Half-Step-Offset Staggered Annulus (`C2_stag`, $n^*={n_star_label}$) Milestone Schematics (Top) & 51×51 cm 2D PSF Comparison (Bottom)",
        fontsize=11.8, fontweight="bold",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figS6_nstar_sweep(
    c0_nstar_cohorts: dict[str, dict[str, np.ndarray]],
    c0_nstar_pt_sbt: np.ndarray,
    grids_3d: dict[str, np.ndarray],
    stag_nom: np.ndarray,
    target_ids: list[str],
    out_path: Path,
) -> None:
    """
    2x4 Endmember-Count Sweep Figure (n* = 3..13):
      Row 1: All-19 curves vs n* comparing C0 (104 px), best C2_stag, best C2_aligned,
             and key milestones on Active BG%, Median SBT99, Median Pk/BgMax, Clean Sep (/19).
      Row 2: Cohort SBT99 vs n* (C0 & best C2_stag), Cohort Clean Sep % vs n*,
             Limiting targets (T8, L5, BU1, BU4) SBT99 vs n* on C0, and Optimal n* heatmap on C2_stag.
    """
    ns = np.array(N_STAR_LEVELS, dtype=float)
    fig, axes = plt.subplots(2, 4, figsize=(21.5, 10.2), constrained_layout=True)

    has_stag = "stag_nstar_all19_sbt99" in grids_3d
    has_align = "align_nstar_all19_sbt99" in grids_3d

    # Helper to grab max/min across (n_r, n_c) for each n*
    def _best_curve(key: str, take_min: bool = False) -> np.ndarray:
        arr = grids_3d[key]  # (n_nstar, n_r, n_c)
        fn = np.nanmin if take_min else np.nanmax
        return np.array([float(fn(arr[k])) if np.any(np.isfinite(arr[k])) else float("nan") for k in range(len(N_STAR_LEVELS))])

    # Row 1: All-19 metrics vs n*
    r1_specs = [
        ("active_bg", "(a) All-19 Active BG%", "Active BG (%)", "symlog", True),
        ("sbt99", "(b) All-19 Median SBT99", "Median SBT99", "log", False),
        ("pk_bgmax", "(c) All-19 Median Pk/BgMax", "Pk / BgMax", "log", False),
        ("clean_sep", "(d) All-19 Clean Sep (/19)", "Clean Sep (/19)", "linear", False),
    ]
    for c_i, (mk, title, ylbl, yscale, is_min) in enumerate(r1_specs):
        ax = axes[0, c_i]
        ax.axvline(N_STAR_REF, color="#718096", ls=":", lw=1.0)
        if mk == "pk_bgmax":
            ax.axhline(1.0, color="#1A202C", ls="--", lw=0.9)

        ax.plot(ns, c0_nstar_cohorts["all_19"][mk], "o-", color="#1D4E89", lw=2.0, ms=5.0, label="C0 (104 px)")
        if has_stag:
            ax.plot(ns, _best_curve(f"stag_nstar_all19_{mk}", is_min), "s-", color="#D63B3B", lw=1.8, ms=4.5, label="Best C2_stag")
            # Also plot g=1, L=2 (108 px checkerboard) if L=2 in STAG_L_LEVELS
            if 2 in STAG_L_LEVELS:
                l2_i = STAG_L_LEVELS.index(2)
                ax.plot(ns, grids_3d[f"stag_nstar_all19_{mk}"][:, 0, l2_i], "^--", color="#E67E22", lw=1.4, ms=4.0, label="C2_stag g1_L2 (108)")
        if has_align:
            ax.plot(ns, _best_curve(f"align_nstar_all19_{mk}", is_min), "D-.", color="#2E8B57", lw=1.6, ms=4.2, label="Best C2_aligned")
            if 24 in ALIGN_DD_LEVELS:
                d24_i = ALIGN_DD_LEVELS.index(24)
                ax.plot(ns, grids_3d[f"align_nstar_all19_{mk}"][:, 0, d24_i], "v:", color="#7B2CBF", lw=1.3, ms=4.0, label="C2_align s2_d24 (456)")

        if yscale == "symlog":
            ax.set_yscale("symlog", linthresh=0.5)
        elif yscale == "log":
            ax.set_yscale("log")
        ax.set_xticks(list(N_STAR_LEVELS))
        ax.set_title(title, fontsize=9.6, fontweight="bold")
        ax.set_xlabel("Endmembers $n^*$", fontsize=8.8)
        ax.set_ylabel(ylbl, fontsize=8.8)
        ax.grid(True, which="both", color="#E2E8F0", lw=0.55)
        if c_i == 0:
            ax.legend(fontsize=7.2, loc="best")

    # Row 2 (e): Cohort Median SBT99 vs n* on C0
    ax_e = axes[1, 0]
    ax_e.axvline(N_STAR_REF, color="#718096", ls=":", lw=1.0)
    for ckey, clbl, clr, mk in (
        ("primary_dirt_nonsat", "Primary Dirt Non-Sat (N=7)", "#D63B3B", "o"),
        ("larger_dirt", "Larger Dirt L1–L5 (N=5)", "#2E8B57", "s"),
        ("brush", "Brush BC1+BU1–BU4 (N=5)", "#7B2CBF", "^"),
    ):
        ax_e.plot(ns, c0_nstar_cohorts[ckey]["sbt99"], f"{mk}-", color=clr, lw=1.8, ms=4.8, label=clbl)
    ax_e.set_yscale("log")
    ax_e.set_xticks(list(N_STAR_LEVELS))
    ax_e.set_title("(e) Cohort Median SBT99 vs. $n^*$ (C0)", fontsize=9.4, fontweight="bold")
    ax_e.set_xlabel("Endmembers $n^*$", fontsize=8.8)
    ax_e.set_ylabel("Median SBT99 (log)", fontsize=8.8)
    ax_e.grid(True, which="both", color="#E2E8F0", lw=0.55)
    ax_e.legend(fontsize=7.3, loc="best")

    # Row 2 (f): Cohort Clean Separation % vs n* on C0
    ax_f = axes[1, 1]
    ax_f.axvline(N_STAR_REF, color="#718096", ls=":", lw=1.0)
    for ckey, n_tot, clbl, clr, mk in (
        ("primary_dirt_nonsat", 7, "Primary Non-Sat (/7)", "#D63B3B", "o"),
        ("larger_dirt", 5, "Larger Dirt (/5)", "#2E8B57", "s"),
        ("brush", 5, "Brush (/5)", "#7B2CBF", "^"),
        ("all_19", 19, "All 19 (/19)", "#1D4E89", "D"),
    ):
        ax_f.plot(ns, 100.0 * c0_nstar_cohorts[ckey]["clean_sep"] / float(n_tot), f"{mk}-", color=clr, lw=1.7, ms=4.5, label=clbl)
    ax_f.set_ylim(-2, 105)
    ax_f.set_xticks(list(N_STAR_LEVELS))
    ax_f.set_title("(f) Cohort Clean Separation % vs. $n^*$ (C0)", fontsize=9.4, fontweight="bold")
    ax_f.set_xlabel("Endmembers $n^*$", fontsize=8.8)
    ax_f.set_ylabel("Clean Separation (%)", fontsize=8.8)
    ax_f.grid(True, color="#E2E8F0", lw=0.55)
    ax_f.legend(fontsize=7.3, loc="lower right")

    # Row 2 (g): Limiting targets T8, L5, BU1, BU4 SBT99 vs n* on C0
    ax_g = axes[1, 2]
    ax_g.axvline(N_STAR_REF, color="#718096", ls=":", lw=1.0)
    for tid, clr, mk in (("T8", "#D63B3B", "o"), ("L5", "#2E8B57", "s"), ("BU1", "#E67E22", "^"), ("BU4", "#7B2CBF", "D")):
        ti = target_ids.index(tid)
        ax_g.plot(ns, c0_nstar_pt_sbt[:, ti], f"{mk}-", color=clr, lw=1.7, ms=4.5, label=tid)
    ax_g.set_yscale("log")
    ax_g.set_xticks(list(N_STAR_LEVELS))
    ax_g.set_title("(g) Limiting Targets SBT99 vs. $n^*$ (C0)", fontsize=9.4, fontweight="bold")
    ax_g.set_xlabel("Endmembers $n^*$", fontsize=8.8)
    ax_g.set_ylabel("Target SBT99 (log)", fontsize=8.8)
    ax_g.grid(True, which="both", color="#E2E8F0", lw=0.55)
    ax_g.legend(fontsize=7.8, loc="best")

    # Row 2 (h): Optimal n* Heatmap across C2_stag (which n* maximizes All-19 SBT99 per cell)
    ax_h = axes[1, 3]
    if has_stag:
        sbt3d = grids_3d["stag_nstar_all19_sbt99"]  # (n_nstar, n_r, n_c)
        opt_n = np.full(sbt3d.shape[1:], np.nan, dtype=np.float64)
        for r_i in range(sbt3d.shape[1]):
            for c_i in range(sbt3d.shape[2]):
                col_v = sbt3d[:, r_i, c_i]
                if np.any(np.isfinite(col_v)):
                    opt_n[r_i, c_i] = float(N_STAR_LEVELS[int(np.nanargmax(col_v))])
        _annotate_heatmap(
            ax_h, opt_n, stag_nom, STAG_GAP_LABELS, tuple(str(L) for L in STAG_L_LEVELS),
            ISO_OMEGA_CONTOURS_STAG, title="(h) Optimal $n^*$ Maximizing All-19 SBT99 (C2_stag)",
            cmap="gist_rainbow", fmt=".0f", show_star_max=False, log_scale=False,
        )
        ax_h.set_xlabel("Concentric Layers $L$", fontsize=8.6)
        ax_h.set_ylabel("Skip-Gap $g$", fontsize=8.4)
    else:
        ax_h.axis("off")

    fig.suptitle(
        f"Endmember-Count Sweep ($n^* = {N_STAR_MIN}$–${N_STAR_MAX}$, step {N_STAR_STEP}) Across Architecture C Geometries (319-Band HySpex)",
        fontsize=12.0, fontweight="bold",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# 5. MAIN EXECUTION PIPELINE
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GPU-accelerated Architecture C2 2D Sweep: Staggered (C2_stag) & Aligned (C2_aligned)."
    )
    parser.add_argument(
        "--mode",
        choices=["all", "aligned", "staggered"],
        default="all",
        help="Run both families ('all'), aligned only ('aligned'), or staggered only ('staggered').",
    )
    parser.add_argument(
        "--h5",
        type=Path,
        default=RAW_H5_PATH,
        help="Path to raw 487-band or pre-cleaned 319-band HySpex HDF5 cube.",
    )
    parser.add_argument(
        "--nstar-ref",
        type=int,
        default=N_STAR_REF,
        help="Endmember count n* used for figS5 (and --only-figS5 fast path).",
    )
    parser.add_argument(
        "--only-figS5",
        action="store_true",
        help="Fast path: compute only the 6 milestone stencils on T5, L3, BC1, BU4 at --nstar-ref and save figS5.",
    )
    return parser.parse_args()


def _run_only_figS5(h5_path: Path, n_star: int) -> Path:
    """Fast GPU path reproducing figS5_staggered_schematics_and_2d_psf at any endmember count n*."""
    if n_star < 3:
        raise ValueError(f"--nstar-ref must be >= 3, got {n_star}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for figS5 reproduction.")
    device = torch.device("cuda:0")
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = inspect_h5_metadata_319(h5_path)
    stag_grid, _, c0_entry = build_and_verify_all_stencils()
    targets = build_19object_registry(meta["full_w"])
    rep_ids = ("T5", "L3", "BC1", "BU4")
    rep_objs = [o for o in targets if o["id"] in rep_ids]
    rep_order = [o["id"] for o in rep_objs]

    slabs_gpu: list[tuple[torch.Tensor, torch.Tensor]] = []
    for obj in rep_objs:
        hr, hc = obj["h5_rc"]
        cube_s, valid_s, _ = load_target_slab_105(h5_path, hr, hc, meta)
        slabs_gpu.append((torch.from_numpy(cube_s).to(device), torch.from_numpy(valid_s).to(device)))

    milestone_chips = np.full((len(STAG_MILESTONES), len(rep_objs), CHIP_SIZE, CHIP_SIZE), np.nan, dtype=np.float32)
    milestone_stencils: list[tuple[str, np.ndarray, np.ndarray]] = []
    for mi, (mtitle, fam, g, L) in enumerate(STAG_MILESTONES):
        st = c0_entry if fam == "C0_ref" else stag_grid[(g, L)]
        lbl = mtitle if fam == "C0_ref" else f"{mtitle} ({st['n_omega']} px)"
        milestone_stencils.append((lbl, st["dr_om"], st["dc_om"]))

        dr_in_t = torch.from_numpy(st["dr_in"]).to(device=device, dtype=torch.long)
        dc_in_t = torch.from_numpy(st["dc_in"]).to(device=device, dtype=torch.long)
        dr_om_t = torch.from_numpy(st["dr_om"]).to(device=device, dtype=torch.long)
        dc_om_t = torch.from_numpy(st["dc_om"]).to(device=device, dtype=torch.long)
        dr_u_t = torch.from_numpy(st["dr_u"]).to(device=device, dtype=torch.long)
        dc_u_t = torch.from_numpy(st["dc_u"]).to(device=device, dtype=torch.long)

        for ti, (cube_t, valid_t) in enumerate(slabs_gpu):
            s_maps, _, _, _ = gpu_eval_archc_chip_105_multi_nstar(
                cube_t, valid_t, dr_in_t, dc_in_t, dr_om_t, dc_om_t, dr_u_t, dc_u_t,
                n_star_levels=(n_star,),
            )
            milestone_chips[mi, ti] = s_maps[0]

    torch.cuda.synchronize()
    out_png = OUT_DIR / f"figS5_staggered_schematics_and_2d_psf_nstar{n_star}.png"
    plot_figS5_staggered_schematics_and_psf(
        milestone_stencils, milestone_chips, rep_order, out_png, n_star_label=n_star
    )
    print(f"Saved figS5 (n*={n_star}): {out_png} in {time.perf_counter() - t0:.2f}s")
    return out_png


def main() -> None:
    args = parse_args()
    if args.only_figS5:
        _run_only_figS5(args.h5, args.nstar_ref)
        return
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tee = TeeLogger(OUT_LOG_TXT)
    sys.stdout = tee

    try:
        print("=" * 108)
        print(f"Architecture C2 2D Sweep (mode='{args.mode}') — Staggered & Aligned Annuli on 19 Chips (319-Band HySpex)")
        print("=" * 108)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for Architecture C2 2D sweep.")
        device = torch.device("cuda:0")
        print(f"GPU Device         : {torch.cuda.get_device_name(device)}")
        print(f"Raw HySpex HDF5    : {args.h5}")
        print(f"Output Directory   : {OUT_DIR}")
        print(
            f"Slab Geometry      : {SLAB_SIZE_2D}x{SLAB_SIZE_2D} px "
            f"(half={SLAB_HALF_PX_2D}, halo={HALO_PX_2D} >= r_max={R_GUARD + max(DELTA_D_LEVELS) // 2})"
        )
        print(f"Endmember Sweep    : n* in {N_STAR_LEVELS} (ref n*={N_STAR_REF} for figS1-figS5)")

        # 1. Verify 319-band metadata
        meta = inspect_h5_metadata_319(args.h5)
        print(
            f"Spectral Bands     : {meta['n_bands']} retained (from {meta['n_wl_raw']} raw, "
            f"tag='{meta['band_mask_name']}', scaling=1/sqrt({meta['n_bands']}))"
        )

        # 2. Build & fail-fast verify both 7x7 stencil families + C0_sq1px
        stag_grid, align_grid, c0_entry = build_and_verify_all_stencils()
        stag_nom = np.array([[stag_grid[(g, L)]["n_omega"] for L in STAG_L_LEVELS] for g in STAG_GAP_LEVELS], dtype=np.int64)
        align_nom = np.array([[align_grid[(sp, dd)]["n_omega"] for dd in ALIGN_DD_LEVELS] for sp in ALIGN_SPARSITY_LEVELS], dtype=np.int64)

        print(f"\n--- Verified C2_stag {len(STAG_GAP_LEVELS)}x{len(STAG_L_LEVELS)} |Omega| Matrix (all >= 8, exact 8-fold sym, g=1 exact checkerboard) ---")
        print(f"  {'Gap (T)':10s} | " + " ".join(f" L={L:2d}" for L in STAG_L_LEVELS))
        print("  " + "-" * (13 + 6 * len(STAG_L_LEVELS)))
        for r_i, g in enumerate(STAG_GAP_LEVELS):
            print(f"  {STAG_GAP_LABELS[r_i]:10s} | " + " ".join(f"{stag_nom[r_i, c_i]:5d}" for c_i in range(len(STAG_L_LEVELS))))

        print(f"\n--- Verified C2_aligned {len(ALIGN_SPARSITY_LEVELS)}x{len(ALIGN_DD_LEVELS)} |Omega| Matrix (* = underdetermined_lt5; (s2,dD=24) == R_LRX_lit 456) ---")
        print(f"  {'Sparsity':10s} | " + " ".join(f"dD={dd:2d}" for dd in ALIGN_DD_LEVELS))
        print("  " + "-" * (13 + 6 * len(ALIGN_DD_LEVELS)))
        for r_i, sp in enumerate(ALIGN_SPARSITY_LEVELS):
            cells = [
                f"{align_nom[r_i, c_i]:4d}{'*' if align_grid[(sp, dd)]['status'] == 'underdetermined_lt5' else ' '}"
                for c_i, dd in enumerate(ALIGN_DD_LEVELS)
            ]
            print(f"  {sp:10s} | " + " ".join(cells))

        # 3. Load 19 x (319, 105, 105) target slabs to GPU once (shared by both families)
        targets = build_19object_registry(meta["full_w"])
        target_ids = [o["id"] for o in targets]
        t_ld = time.perf_counter()
        target_slabs: dict[str, tuple[torch.Tensor, torch.Tensor, np.ndarray]] = {}
        for obj in targets:
            hr, hc = obj["h5_rc"]
            cube_s, valid_s, sat_s = load_target_slab_105(args.h5, hr, hc, meta)
            sat_chip = sat_s[HALO_PX_2D:HALO_PX_2D + CHIP_SIZE, HALO_PX_2D:HALO_PX_2D + CHIP_SIZE]
            target_slabs[obj["id"]] = (
                torch.from_numpy(cube_s).to(device),
                torch.from_numpy(valid_s).to(device),
                sat_chip,
            )
        print(f"\nLoaded 19 x (319, {SLAB_SIZE_2D}, {SLAB_SIZE_2D}) slabs to GPU in {time.perf_counter() - t_ld:.2f}s.")

        # Read-only 319b reference benchmarks
        ref_chips = load_reference_chips(targets, meta["full_h"], meta["full_w"])
        for rkey in ("R_LRX_lit", "PCA_res_lit", "B1_w13_raw"):
            if len(ref_chips[rkey]) == len(targets):
                rm = [
                    extract_floor_safe_metrics(ref_chips[rkey][o["id"]], target_slabs[o["id"]][2], *get_target_radii(o), is_ratio_floor_one=False)
                    for o in targets
                ]
                print(
                    f"  Ref 319b {rkey:11s}: Clean_Sep={sum(x['Clean_Sep'] for x in rm):2d}/19 | "
                    f"med SBT99={np.nanmedian([x['SBT99'] for x in rm]):.2f} | "
                    f"med Pk/BgMax={np.nanmedian([x['Pk_to_BgMax'] for x in rm]):.2f}"
                )

        # 4. Evaluate C0_sq1px + requested families across ALL n* = 3..13 in one nested GPU pass
        n_t = len(targets)
        n_ns = len(N_STAR_LEVELS)
        per_target_rows: list[dict] = []
        edge_audit_ids = ("BU3", "BU4", "L1")
        edge_audit: list[tuple[str, str, int, str, int, int, float]] = []

        milestone_lookup = {(fam, g, L): idx for idx, (_, fam, g, L) in enumerate(STAG_MILESTONES)}
        milestone_chips = np.full((len(STAG_MILESTONES), n_t, CHIP_SIZE, CHIP_SIZE), np.nan, dtype=np.float32)

        def _eval_stencil_multi_nstar(st: dict) -> tuple[list[list[dict]], float]:
            """Evaluate one stencil across all 19 targets and all n* in N_STAR_LEVELS simultaneously."""
            dr_in_t = torch.from_numpy(st["dr_in"]).to(device=device, dtype=torch.long)
            dc_in_t = torch.from_numpy(st["dc_in"]).to(device=device, dtype=torch.long)
            dr_om_t = torch.from_numpy(st["dr_om"]).to(device=device, dtype=torch.long)
            dc_om_t = torch.from_numpy(st["dc_om"]).to(device=device, dtype=torch.long)
            dr_u_t = torch.from_numpy(st["dr_u"]).to(device=device, dtype=torch.long)
            dc_u_t = torch.from_numpy(st["dc_u"]).to(device=device, dtype=torch.long)

            m_idx = milestone_lookup.get((st["family"], st["gap"], st["n_layers"]), None)
            torch.cuda.synchronize()
            t_s = time.perf_counter()
            tot_px = 0
            rows_by_nstar: list[list[dict]] = [[] for _ in range(n_ns)]

            for ti, obj in enumerate(targets):
                tid = obj["id"]
                cube_t, valid_t, sat_chip = target_slabs[tid]
                s_maps_all, c_cnt, c_fr, n_ev = gpu_eval_archc_chip_105_multi_nstar(
                    cube_t, valid_t, dr_in_t, dc_in_t, dr_om_t, dc_om_t, dr_u_t, dc_u_t,
                    n_star_levels=N_STAR_LEVELS,
                )
                tot_px += n_ev
                if tid in edge_audit_ids and (
                    (st["family"] == "C2_stag" and st["gap"] in (1, 3, 15))
                    or (st["family"] == "C2_aligned" and st["param_row"] in ("s2", "s4"))
                ):
                    edge_audit.append((tid, st["family"], st["delta_d"], st["param_row"], c_cnt, st["n_omega"], c_fr))
                if m_idx is not None:
                    milestone_chips[m_idx, ti] = s_maps_all[N_STAR_REF_IDX]

                r_m, r_bg = get_target_radii(obj)
                for ni, n_star in enumerate(N_STAR_LEVELS):
                    st_n = "underdetermined_lt_nstar" if st["n_omega"] < n_star else "active"
                    m = extract_floor_safe_metrics(s_maps_all[ni], sat_chip, r_m, r_bg, is_ratio_floor_one=True)
                    rows_by_nstar[ni].append({
                        "n_star": n_star, "family": st["family"], "param_row": st["param_row"],
                        "delta_d": st["delta_d"], "w_out": st["w_out"], "n_layers": st["n_layers"],
                        "n_omega": st["n_omega"], "n_union": st["n_union"], "status": st_n,
                        "target_id": tid, "cohort": obj["cohort"], "is_sat_primary": int(obj["is_sat_primary"]),
                        "ctr_valid_om_cnt": c_cnt, "ctr_valid_om_frac": c_fr, **m,
                    })

            torch.cuda.synchronize()
            dt = time.perf_counter() - t_s
            ms10k = 1000.0 * dt / max(tot_px / 10_000.0, 1e-9)
            torch.cuda.empty_cache()
            return rows_by_nstar, ms10k

        t_gpu0 = time.perf_counter()
        c0_rows_by_ns, c0_ms = _eval_stencil_multi_nstar(c0_entry)
        for ni in range(n_ns):
            per_target_rows.extend(c0_rows_by_ns[ni])

        cohort_defs = [
            ("all_19", lambda r: True),
            ("primary_dirt_all", lambda r: r["cohort"] == "primary_dirt"),
            ("primary_dirt_nonsat", lambda r: r["cohort"] == "primary_dirt" and r["is_sat_primary"] == 0),
            ("larger_dirt", lambda r: r["cohort"] == "larger_dirt"),
            ("brush", lambda r: r["cohort"] == "brush"),
        ]

        def _agg(sub: list[dict], status: str) -> dict:
            if status != "active":
                return {
                    "active_bg_med": float("nan"), "sbt99_med": float("nan"), "sbt95_med": float("nan"),
                    "pk_bgmax_med": float("nan"), "peak_S_med": float("nan"), "clean_sep_cnt": float("nan"),
                    "fwhm_along_med": float("nan"), "loc_err_med": float("nan"),
                }
            def _m(k: str) -> float:
                v = np.array([x[k] for x in sub], dtype=np.float64)
                return float(np.nanmedian(v)) if np.any(np.isfinite(v)) else float("nan")
            return {
                "active_bg_med": _m("active_bg_pct"), "sbt99_med": _m("SBT99"), "sbt95_med": _m("SBT95"),
                "pk_bgmax_med": _m("Pk_to_BgMax"), "peak_S_med": _m("peak_S"),
                "clean_sep_cnt": float(sum(x["Clean_Sep"] for x in sub)),
                "fwhm_along_med": _m("fwhm_along_cm"), "loc_err_med": _m("loc_err_cm"),
            }

        c0_nstar_cohorts: dict[str, dict[str, np.ndarray]] = {}
        for ck, pred in cohort_defs:
            c0_nstar_cohorts[ck] = {mk: np.full(n_ns, np.nan, dtype=np.float64) for mk in ("active_bg", "sbt99", "pk_bgmax", "clean_sep")}
            for ni in range(n_ns):
                agg = _agg([r for r in c0_rows_by_ns[ni] if pred(r)], "active")
                c0_nstar_cohorts[ck]["active_bg"][ni] = agg["active_bg_med"]
                c0_nstar_cohorts[ck]["sbt99"][ni] = agg["sbt99_med"]
                c0_nstar_cohorts[ck]["pk_bgmax"][ni] = agg["pk_bgmax_med"]
                c0_nstar_cohorts[ck]["clean_sep"][ni] = agg["clean_sep_cnt"]
        c0_cohorts = {ck: _agg([r for r in c0_rows_by_ns[N_STAR_REF_IDX] if pred(r)], "active") for ck, pred in cohort_defs}
        c0_nstar_pt_sbt = np.array([[rw["SBT99"] for rw in c0_rows_by_ns[ni]] for ni in range(n_ns)], dtype=np.float64)

        grids_2d: dict[str, np.ndarray] = {}
        grids_3d: dict[str, np.ndarray] = {}
        npz_payload: dict[str, np.ndarray] = {
            "target_ids": np.array(target_ids),
            "n_star_levels": np.array(N_STAR_LEVELS, dtype=np.int64),
            "n_star_ref": np.array(N_STAR_REF, dtype=np.int64),
            "stag_gaps": np.array(STAG_GAP_LEVELS, dtype=np.int64),
            "stag_L": np.array(STAG_L_LEVELS, dtype=np.int64),
            "stag_delta_D": np.array(STAG_DD_LEVELS, dtype=np.int64),
            "stag_n_omega_grid": stag_nom,
            "align_sparsity_labels": np.array(ALIGN_SPARSITY_LEVELS),
            "align_delta_D": np.array(ALIGN_DD_LEVELS, dtype=np.int64),
            "align_n_omega_grid": align_nom,
            "c0_all19_sbt99": np.array(c0_cohorts["all_19"]["sbt99_med"], dtype=np.float64),
            "c0_all19_pk_bgmax": np.array(c0_cohorts["all_19"]["pk_bgmax_med"], dtype=np.float64),
            "c0_all19_active_bg": np.array(c0_cohorts["all_19"]["active_bg_med"], dtype=np.float64),
            "c0_all19_clean_sep": np.array(c0_cohorts["all_19"]["clean_sep_cnt"], dtype=np.float64),
            "c0_nstar_all19_sbt99": c0_nstar_cohorts["all_19"]["sbt99"],
            "c0_nstar_all19_pk_bgmax": c0_nstar_cohorts["all_19"]["pk_bgmax"],
            "c0_nstar_all19_active_bg": c0_nstar_cohorts["all_19"]["active_bg"],
            "c0_nstar_all19_clean_sep": c0_nstar_cohorts["all_19"]["clean_sep"],
            "c0_gpu_ms_per_10k": np.array(c0_ms, dtype=np.float64),
        }
        surface_rows: list[dict] = []

        def _run_family(
            prefix: str,
            row_keys: tuple,
            col_keys: tuple,
            st_dict: dict,
        ) -> tuple[np.ndarray, np.ndarray]:
            n_r, n_c = len(row_keys), len(col_keys)
            pt_peak_4d = np.full((n_ns, n_t, n_r, n_c), np.nan, dtype=np.float32)
            pt_sbt_4d = np.full((n_ns, n_t, n_r, n_c), np.nan, dtype=np.float32)
            pt_pkbg_4d = np.full((n_ns, n_t, n_r, n_c), np.nan, dtype=np.float32)
            pt_act_4d = np.full((n_ns, n_t, n_r, n_c), np.nan, dtype=np.float32)
            pt_cln_4d = np.full((n_ns, n_t, n_r, n_c), np.nan, dtype=np.float32)
            ms_grid = np.full((n_r, n_c), np.nan, dtype=np.float32)

            for ck, _ in cohort_defs:
                cpref = "all19" if ck == "all_19" else ck
                for mk in ("active_bg", "sbt99", "pk_bgmax", "clean_sep"):
                    grids_3d[f"{prefix}_nstar_{cpref}_{mk}"] = np.full((n_ns, n_r, n_c), np.nan, dtype=np.float64)
                    grids_2d[f"{prefix}_{cpref}_{mk}"] = np.full((n_r, n_c), np.nan, dtype=np.float64)

            t_fam = time.perf_counter()
            for r_i, rk in enumerate(row_keys):
                t_row = time.perf_counter()
                for c_i, ck_val in enumerate(col_keys):
                    st = st_dict[(rk, ck_val)]
                    rows_by_ns, ms10k = _eval_stencil_multi_nstar(st)
                    ms_grid[r_i, c_i] = ms10k
                    for ni, n_star in enumerate(N_STAR_LEVELS):
                        rows_cell = rows_by_ns[ni]
                        per_target_rows.extend(rows_cell)
                        st_n = "underdetermined_lt_nstar" if st["n_omega"] < n_star else "active"
                        if st_n == "active":
                            for ti, rw in enumerate(rows_cell):
                                pt_peak_4d[ni, ti, r_i, c_i] = rw["peak_S"]
                                pt_sbt_4d[ni, ti, r_i, c_i] = rw["SBT99"]
                                pt_pkbg_4d[ni, ti, r_i, c_i] = rw["Pk_to_BgMax"]
                                pt_act_4d[ni, ti, r_i, c_i] = rw["active_bg_pct"]
                                pt_cln_4d[ni, ti, r_i, c_i] = float(rw["Clean_Sep"])

                        for ckey, pred in cohort_defs:
                            agg = _agg([r for r in rows_cell if pred(r)], st_n)
                            cpref = "all19" if ckey == "all_19" else ckey
                            grids_3d[f"{prefix}_nstar_{cpref}_active_bg"][ni, r_i, c_i] = agg["active_bg_med"]
                            grids_3d[f"{prefix}_nstar_{cpref}_sbt99"][ni, r_i, c_i] = agg["sbt99_med"]
                            grids_3d[f"{prefix}_nstar_{cpref}_pk_bgmax"][ni, r_i, c_i] = agg["pk_bgmax_med"]
                            grids_3d[f"{prefix}_nstar_{cpref}_clean_sep"][ni, r_i, c_i] = agg["clean_sep_cnt"]
                            if ni == N_STAR_REF_IDX:
                                grids_2d[f"{prefix}_{cpref}_active_bg"][r_i, c_i] = agg["active_bg_med"]
                                grids_2d[f"{prefix}_{cpref}_sbt99"][r_i, c_i] = agg["sbt99_med"]
                                grids_2d[f"{prefix}_{cpref}_pk_bgmax"][r_i, c_i] = agg["pk_bgmax_med"]
                                grids_2d[f"{prefix}_{cpref}_clean_sep"][r_i, c_i] = agg["clean_sep_cnt"]
                            surface_rows.append({
                                "n_star": n_star, "family": st["family"], "cohort": ckey,
                                "param_row": st["param_row"], "delta_d": st["delta_d"],
                                "w_out": st["w_out"], "n_layers": st["n_layers"],
                                "n_omega": st["n_omega"], "n_union": st["n_union"], "status": st_n,
                                "gpu_ms_per_10k": float(ms10k), **agg,
                            })
                print(f"  [{prefix:5s}] row {str(rk):5s} done in {time.perf_counter() - t_row:.2f}s (all {n_ns} n* levels)")
            print(f"Completed '{prefix}' {n_r}x{n_c} x {n_ns}-n* GPU sweep in {time.perf_counter() - t_fam:.2f}s")

            npz_payload[f"{prefix}_gpu_ms_per_10k_grid"] = ms_grid
            npz_payload[f"{prefix}_nstar_pt_peak_S"] = pt_peak_4d
            npz_payload[f"{prefix}_nstar_pt_sbt99"] = pt_sbt_4d
            npz_payload[f"{prefix}_nstar_pt_pk_bgmax"] = pt_pkbg_4d
            npz_payload[f"{prefix}_nstar_pt_active_bg"] = pt_act_4d
            npz_payload[f"{prefix}_nstar_pt_clean_sep"] = pt_cln_4d
            # Keep N_STAR_REF slices under original keys for backwards compatibility
            npz_payload[f"{prefix}_pt_peak_S"] = pt_peak_4d[N_STAR_REF_IDX]
            npz_payload[f"{prefix}_pt_sbt99"] = pt_sbt_4d[N_STAR_REF_IDX]
            npz_payload[f"{prefix}_pt_pk_bgmax"] = pt_pkbg_4d[N_STAR_REF_IDX]
            npz_payload[f"{prefix}_pt_active_bg"] = pt_act_4d[N_STAR_REF_IDX]
            npz_payload[f"{prefix}_pt_clean_sep"] = pt_cln_4d[N_STAR_REF_IDX]
            return pt_sbt_4d[N_STAR_REF_IDX], pt_pkbg_4d[N_STAR_REF_IDX]

        run_stag = args.mode in ("all", "staggered")
        run_align = args.mode in ("all", "aligned")
        stag_pt_sbt = stag_pt_pkbg = None

        if run_stag:
            stag_pt_sbt, stag_pt_pkbg = _run_family("stag", STAG_GAP_LEVELS, STAG_L_LEVELS, stag_grid)
        if run_align:
            _run_family("align", ALIGN_SPARSITY_LEVELS, ALIGN_DD_LEVELS, align_grid)
        print(f"Total GPU sweep time: {time.perf_counter() - t_gpu0:.2f}s")

        # 5a. C0_sq1px n* = 3..13 summary table
        print(f"\n--- C0_sq1px (104 px) Endmember-Count Sweep (n* = {N_STAR_MIN}..{N_STAR_MAX}, All-19 Cohort) ---")
        print(f"  {'n*':>3s} | {'ActBG%':>7s} | {'SBT99':>8s} | {'Pk/BgM':>7s} | {'Clean':>5s}")
        print("  " + "-" * 42)
        for ni, n_star in enumerate(N_STAR_LEVELS):
            print(
                f"  {n_star:3d} | {c0_nstar_cohorts['all_19']['active_bg'][ni]:7.2f} | "
                f"{c0_nstar_cohorts['all_19']['sbt99'][ni]:8.2f} | "
                f"{c0_nstar_cohorts['all_19']['pk_bgmax'][ni]:7.2f} | "
                f"{int(c0_nstar_cohorts['all_19']['clean_sep'][ni]):2d}/19"
            )

        # 5b. Iso-count comparison table at N_STAR_REF (|Omega| in 84..124 px vs C0 104 px)
        print(f"\n--- Iso-Count Comparison at n*={N_STAR_REF} (|Omega| in 84..124 px vs. C0 104 px, All-19 Cohort) ---")
        print(f"  {'Family':10s} | {'Config':14s} | {'|Omega|':>7s} | {'W_out':>5s} | {'ActBG%':>6s} | {'SBT99':>6s} | {'Pk/BgM':>6s} | {'Clean':>5s}")
        print("  " + "-" * 79)
        c0a = c0_cohorts["all_19"]
        print(
            f"  {'C0_ref':10s} | {'sq1px (dD=2)':14s} | {104:7d} | {27:5d} | {c0a['active_bg_med']:6.2f} | "
            f"{c0a['sbt99_med']:6.2f} | {c0a['pk_bgmax_med']:6.2f} | {int(c0a['clean_sep_cnt']):2d}/19"
        )
        iso_rows = sorted(
            [
                r for r in surface_rows
                if r["n_star"] == N_STAR_REF and r["cohort"] == "all_19"
                and 84 <= r["n_omega"] <= 124 and r["status"] == "active"
            ],
            key=lambda z: (z["n_omega"], z["family"], z["delta_d"]),
        )
        for r in iso_rows:
            cfg_lbl = f"{r['param_row']}, dD={r['delta_d']}"
            print(
                f"  {r['family']:10s} | {cfg_lbl:14s} | {r['n_omega']:7d} | {r['w_out']:5d} | "
                f"{r['active_bg_med']:6.2f} | {r['sbt99_med']:6.2f} | {r['pk_bgmax_med']:6.2f} | {int(r['clean_sep_cnt']):2d}/19"
            )

        # 6. Swath-edge audit log for BU3, BU4, L1
        audit_dds = {DELTA_D_LEVELS[0], DELTA_D_LEVELS[len(DELTA_D_LEVELS) // 2], DELTA_D_LEVELS[-1]}
        print("\n--- Swath-Edge Valid Omega Fraction Audit (BU3, BU4, L1; Threshold >= 75% and >= n*) ---")
        for tid, fam, dd, prow, cnt, tot, fr in edge_audit:
            if dd in audit_dds:
                print(f"  {tid:3s} | {fam:10s} | {prow:5s} dD={dd:2d} | {cnt:3d}/{tot:3d} ({100.0 * fr:5.1f}%)")

        # 7. Save 4D .npz + CSVs
        npz_payload["stag_milestone_chips"] = milestone_chips
        npz_payload.update(grids_2d)
        npz_payload.update(grids_3d)
        np.savez_compressed(OUT_NPZ_3D, **npz_payload)
        print(f"\nSaved 4D NPZ : {OUT_NPZ_3D} ({OUT_NPZ_3D.stat().st_size / (1024**2):.2f} MB)")

        for cp, rows in ((OUT_CSV_SURFACE, surface_rows), (OUT_CSV_TARGET, per_target_rows)):
            if rows:
                with open(cp, "w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
                print(f"Saved CSV    : {cp}")

        # 8. Render Publication-Grade 300 DPI Figures (S1-S6)
        t_fig = time.perf_counter()
        if run_align:
            f1 = OUT_DIR / "figS1_aligned_3d_surfaces.png"
            plot_family_3d_surfaces(
                "align",
                f"Aligned Sparse Square Annulus (`C2_aligned`, $n^*={N_STAR_REF}$): All-19 3D Surfaces & Iso-$|\\Omega|$ Heatmaps (319-Band HySpex)",
                grids_2d, align_nom, ALIGN_SPARSITY_LEVELS, tuple(str(d) for d in ALIGN_DD_LEVELS),
                "$\\Delta D$ (px)", "Sparsity", ISO_OMEGA_CONTOURS_ALIGN, c0_cohorts["all_19"], f1,
            )
            print(f"Saved Fig    : {f1}")

        if run_stag and stag_pt_sbt is not None and stag_pt_pkbg is not None:
            f2 = OUT_DIR / "figS2_staggered_3d_surfaces.png"
            plot_family_3d_surfaces(
                "stag",
                f"Half-Step-Offset Staggered Annulus (`C2_stag`, $n^*={N_STAR_REF}$): All-19 3D Surfaces & Iso-$|\\Omega|$ Heatmaps (Gold Box = Checkerboard $g=1$)",
                grids_2d, stag_nom, STAG_GAP_LABELS, tuple(f"L={L}" for L in STAG_L_LEVELS),
                "Layers $L$ ($\\Delta D = 2L$)", "Skip-Gap $g$ (Period $T$)", ISO_OMEGA_CONTOURS_STAG,
                c0_cohorts["all_19"], f2, highlight_checkerboard=True,
            )
            f3 = OUT_DIR / "figS3_staggered_vs_aligned_3d_delta.png"
            plot_figS3_staggered_vs_aligned(
                grids_2d, stag_nom, align_nom if run_align else None,
                stag_pt_sbt, stag_pt_pkbg, target_ids, c0_cohorts, f3,
            )
            f4 = OUT_DIR / "figS4_cohort_2d_matrices_staggered.png"
            plot_figS4_cohort_matrices_staggered(grids_2d, stag_nom, f4)

            milestone_stencils = []
            for mtitle, fam, g, L in STAG_MILESTONES:
                st = c0_entry if fam == "C0_ref" else stag_grid[(g, L)]
                lbl = mtitle if fam == "C0_ref" else f"{mtitle} ({st['n_omega']} px)"
                milestone_stencils.append((lbl, st["dr_om"], st["dc_om"]))
            f5 = OUT_DIR / "figS5_staggered_schematics_and_2d_psf.png"
            plot_figS5_staggered_schematics_and_psf(milestone_stencils, milestone_chips, target_ids, f5)
            for fp in (f2, f3, f4, f5):
                print(f"Saved Fig    : {fp}")

        f6 = OUT_DIR / "figS6_nstar_endmember_sweep.png"
        plot_figS6_nstar_sweep(c0_nstar_cohorts, c0_nstar_pt_sbt, grids_3d, stag_nom, target_ids, f6)
        print(f"Saved Fig    : {f6}")

        print(f"Figure rendering time : {time.perf_counter() - t_fig:.2f}s")
        print(f"\nTotal wall-clock time : {time.perf_counter() - t0:.2f}s")
        print(f"Saved runtime summary : {OUT_LOG_TXT}")
    finally:
        sys.stdout = tee._terminal
        tee.close()


if __name__ == "__main__":
    main()
