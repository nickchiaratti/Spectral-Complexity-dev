"""
Architecture C Annulus Pixel-Count Sweep (Expanded C1a Bar Width b = 1..25)
===========================================================================
GPU-accelerated (EVAL_STRIDE = 1) sweep expanding `C1a` (4 radial-depth-3 cardinal
bars at fixed W_in = 3x3, W_guard = 25) symmetrically in tangential width
b in {1, 3, 5, ..., 25} (|Omega| = 12 .. 300 px, |Omega U W_in| = 21 .. 309 px)
across all 19 verified objects (T1-T9, L1-L5, BC1, BU1-BU4) on the clean 319-band
HySpex cube.

Includes:
  - Baseline `C0` (1-px closed square, |Omega| = 104 px) for direct comparison
    against `C1a (b = 9, |Omega| = 108 px)` at matched pixel count.
  - Optional `INCLUDE_DEPTH1_CONTROL = True` expanding 1-px-deep bars (d = 1,
    b in {3, 5, ..., 25}, |Omega| = 12 .. 100 px) to decouple radial depth vs. |Omega|.
  - Floor-safe target-to-background separation metrics (Active_BG%, SBT99, SBT95,
    Pk_to_BgMax, Clean_Sep, BG_Exceed%) that never degenerate when bg_IQR -> 0.
  - Strict no-fill swath-edge masking (>= 75% valid Omega, 9/9 valid W_in) with
    BU3 valid-fraction audit and per-width GPU throughput instrumentation.

Outputs saved under:
    spectral_complexity_tests/annular_volume/archC_methodology/annulus_count_sweep/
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ARCHC_DIR = Path(__file__).resolve().parent
ANNULAR_DIR = ARCHC_DIR.parent
for _p in (ARCHC_DIR, ANNULAR_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_archC_guard_sweep_19chips import (
    ARCHC_EPS,
    CHIP_HALF_PX,
    CHIP_SIZE,
    HALO_PX,
    MIN_OMEGA_VALID_CNT,
    MIN_OMEGA_VALID_FRAC,
    RAW_H5_PATH,
    TeeLogger,
    W_IN,
    _compute_1d_fwhm,
    build_19object_registry,
    build_archc_offsets,
    build_dense_square_stencil,
    inspect_h5_metadata_319,
    load_reference_chips,
    load_target_slab_scaled,
)
from run_archB1_3em_fullstrip import gpu_vol3em_stencil


# =============================================================================
# TOP-OF-FILE CONFIGURATION, SWEEP GRIDS & OUTPUT PATHS
# =============================================================================
W_GUARD: int = 25                                      # Fixed symmetric guard width (odd integer)
C1A_BAR_WIDTHS: tuple[int, ...] = tuple(range(1, W_GUARD + 1, 2))   # 1, 3, ..., 25 (13 widths)
INCLUDE_DEPTH1_CONTROL: bool = True                    # Also run 1-px-deep bars d=1, b=3..25
DEPTH1_BAR_WIDTHS: tuple[int, ...] = tuple(range(3, W_GUARD + 1, 2))  # 3, 5, ..., 25 (12 widths; b=1 has 4 < n*=5)

CACHE_BAR_WIDTHS: tuple[int, ...] = (1, 3, 5, 9, 13, 17, 25)
FIGP4_BAR_WIDTHS: tuple[int, ...] = (1, 3, 5, 9, 17, 25)

OUT_DIR: Path = ARCHC_DIR / "annulus_count_sweep"
OUT_LOG_TXT: Path = OUT_DIR / "c1a_barwidth_sweep_summary.txt"
OUT_CSV_TARGET: Path = OUT_DIR / "c1a_barwidth_per_target.csv"
OUT_CSV_COHORT: Path = OUT_DIR / "c1a_barwidth_cohort_summary.csv"
OUT_CACHE_NPZ: Path = OUT_DIR / "c1a_barwidth_chips_cache.npz"

ACTIVE_BG_THRESH: float = 1.001        # Outer-collar pixel counted active if S > 1.001
SBT_DENOM_FLOOR: float = 1e-4          # Floor for (bg_P99 - 1.0) in SBT99 / SBT95

EXTENT_51 = (-CHIP_HALF_PX - 0.5, CHIP_HALF_PX + 0.5, CHIP_HALF_PX + 0.5, -CHIP_HALF_PX - 0.5)
GRID_XY = np.arange(-CHIP_HALF_PX, CHIP_HALF_PX + 1, dtype=np.float64)


# =============================================================================
# 1. STENCIL BUILDERS & FAIL-FAST GEOMETRY VERIFICATION
# =============================================================================
def build_expanded_bar_stencil(w_guard: int, bar_width: int, radial_depth: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Build 4 cardinal bars of tangential width `bar_width` (odd, <= w_guard) and
    radial depth `radial_depth` (1 or 3) starting at r_a = (w_guard + 1) // 2.
    Because half_b <= (w_guard - 1) // 2 < r_a, all 4 bars are strictly pairwise disjoint.
    """
    if w_guard % 2 != 1 or w_guard < 5:
        raise ValueError(f"w_guard must be odd >= 5, got {w_guard}")
    if bar_width % 2 != 1 or bar_width < 1 or bar_width > w_guard:
        raise ValueError(f"bar_width must be odd in [1, {w_guard}], got {bar_width}")
    if radial_depth not in (1, 3):
        raise ValueError(f"radial_depth must be 1 or 3, got {radial_depth}")

    r_g = (w_guard - 1) // 2
    r_a = r_g + 1
    half_b = (bar_width - 1) // 2
    t_span = range(-half_b, half_b + 1)
    r_span = range(r_a, r_a + radial_depth)

    pts: list[tuple[int, int]] = []
    for r in r_span:
        for t in t_span:
            pts.append((-r, t))  # North bar
            pts.append((+r, t))  # South bar
            pts.append((t, -r))  # West bar
            pts.append((t, +r))  # East bar

    expected_n = 4 * radial_depth * bar_width
    if len(pts) != expected_n or len(set(pts)) != expected_n:
        raise AssertionError(
            f"Bar overlap/count mismatch (d={radial_depth}, b={bar_width}): "
            f"len={len(pts)}, unique={len(set(pts))}, expected={expected_n}."
        )
    arr = np.asarray(sorted(pts), dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def build_sweep_stencil_registry(w_guard: int = W_GUARD) -> list[dict]:
    """
    Construct and fail-fast verify all stencils for:
      1. Primary sweep: C1a_b* (d=3, b in 1..25, |Omega|=12..300)
      2. Baseline reference: C0 (1-px closed square, |Omega|=104)
      3. Optional depth-1 control: D1_b* (d=1, b in 3..25, |Omega|=12..100)
    """
    dr_in, dc_in = build_dense_square_stencil(W_IN)
    in_set = set(zip(dr_in.tolist(), dc_in.tolist()))
    if len(in_set) != 9:
        raise AssertionError("W_in = 3x3 must contain exactly 9 pixels.")

    r_g = (w_guard - 1) // 2
    entries: list[dict] = []

    def _register(key: str, family: str, depth: int, bar_w: int, dr_om: np.ndarray, dc_om: np.ndarray) -> None:
        om_set = set(zip(dr_om.tolist(), dc_om.tolist()))
        if len(om_set) != int(dr_om.size):
            raise AssertionError(f"{key}: duplicate offsets detected.")
        if not in_set.isdisjoint(om_set):
            raise AssertionError(f"{key}: Omega overlaps W_in.")
        if not np.all(np.maximum(np.abs(dr_om), np.abs(dc_om)) > r_g):
            raise AssertionError(f"{key}: Omega intrudes into W_guard={w_guard}x{w_guard}.")
        max_off = int(max(np.max(np.abs(dr_om)), np.max(np.abs(dc_om))))
        if max_off > HALO_PX:
            raise AssertionError(f"{key}: max_off={max_off} exceeds HALO_PX={HALO_PX}.")
        dr_u = np.concatenate([dr_in, dr_om])
        dc_u = np.concatenate([dc_in, dc_om])
        entries.append({
            "key": key,
            "family": family,
            "radial_depth": depth,
            "bar_width": bar_w,
            "n_omega": int(dr_om.size),
            "n_union": int(dr_u.size),
            "w_out": 2 * max_off + 1,
            "dr_in": dr_in,
            "dc_in": dc_in,
            "dr_om": dr_om,
            "dc_om": dc_om,
            "dr_u": dr_u,
            "dc_u": dc_u,
        })

    # 1. Primary expanded C1a sweep (d = 3)
    for b in C1A_BAR_WIDTHS:
        dr_om, dc_om = build_expanded_bar_stencil(w_guard, b, radial_depth=3)
        _register(f"C1a_b{b:02d}", "C1a_d3", 3, b, dr_om, dc_om)

    # 2. Baseline C0 (closed 1-px square, |Omega| = 104 at W_guard = 25)
    dr_c0, dc_c0, _ = build_archc_offsets("C0", w_guard)
    _register("C0_sq1px", "C0_ref", 1, w_guard, dr_c0, dc_c0)

    # 3. Optional 1-px-deep bar control (d = 1)
    if INCLUDE_DEPTH1_CONTROL:
        for b in DEPTH1_BAR_WIDTHS:
            dr_om, dc_om = build_expanded_bar_stencil(w_guard, b, radial_depth=1)
            _register(f"D1_b{b:02d}", "D1_ctrl", 1, b, dr_om, dc_om)

    return entries


# =============================================================================
# 2. VRAM-SAFE GPU CHIP EVALUATOR WITH BATCH-SIZE SCALING
# =============================================================================
@torch.no_grad()
def gpu_eval_archc_chip_vram_safe(
    cube_t: torch.Tensor,
    valid_t: torch.Tensor,
    dr_in_t: torch.Tensor,
    dc_in_t: torch.Tensor,
    dr_om_t: torch.Tensor,
    dc_om_t: torch.Tensor,
    dr_u_t: torch.Tensor,
    dc_u_t: torch.Tensor,
) -> tuple[np.ndarray, int, float, int]:
    """
    Evaluate S_ArchC across all 51 x 51 pixels of one 95 x 95 target slab on GPU
    with batch_sz scaled inversely with |Union| (caps peak tensor allocation < 0.6 GB
    even at |Union| = 309). Enforces 9/9 valid W_in and >= max(6, ceil(0.75 * |Omega|)).
    Returns (s_map_51x51, ctr_valid_om_cnt, ctr_valid_om_frac, n_eval_px).
    """
    device = cube_t.device
    coords = torch.arange(HALO_PX, HALO_PX + CHIP_SIZE, device=device, dtype=torch.long)
    rr, cc = torch.meshgrid(coords, coords, indexing="ij")
    r_idx = rr.reshape(-1)
    c_idx = cc.reshape(-1)

    n_om = int(dr_om_t.shape[0])
    n_u = int(dr_u_t.shape[0])
    min_om_cnt = max(MIN_OMEGA_VALID_CNT, int(math.ceil(MIN_OMEGA_VALID_FRAC * n_om - 1e-9)))
    eff_om_frac = min_om_cnt / float(n_om)
    eff_u_frac = (9 + min_om_cnt) / float(n_u)

    # Inverse-N VRAM safeguard: <= 400k (px * N) elements per batch (~510 MB float32 at B=319)
    safe_batch = max(256, min(CHIP_SIZE * CHIP_SIZE, int(400_000 // max(n_u, 1))))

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
    n_eval = int(both_ok.sum().item())

    s_flat = torch.full((r_idx.shape[0],), float("nan"), dtype=torch.float32, device=device)
    if n_eval > 0:
        r_ok = r_idx[both_ok]
        c_ok = c_idx[both_ok]
        vol_om = gpu_vol3em_stencil(
            cube_t, valid_t, r_ok, c_ok, dr_om_t, dc_om_t,
            min_valid_frac=eff_om_frac, batch_sz=safe_batch,
        )
        vol_u = gpu_vol3em_stencil(
            cube_t, valid_t, r_ok, c_ok, dr_u_t, dc_u_t,
            min_valid_frac=eff_u_frac, batch_sz=safe_batch,
        )
        s_ok = torch.sqrt(torch.clamp(vol_u, min=0.0) / (torch.clamp(vol_om, min=0.0) + ARCHC_EPS))
        s_flat[both_ok] = s_ok.to(torch.float32)

    return s_flat.view(CHIP_SIZE, CHIP_SIZE).cpu().numpy(), ctr_om_cnt, ctr_om_frac, n_eval


# =============================================================================
# 3. FLOOR-SAFE TARGET-TO-BACKGROUND SEPARATION METRICS
# =============================================================================
def get_target_radii(obj: dict) -> tuple[int, float]:
    """
    Verified physical match radius and outer background collar inner radius:
      - T1-T9, BU1-BU4 : r_match = 10 px, r_bg_min = 18.0 px
      - L1-L5          : r_match = 14 px, r_bg_min = 18.0 px
      - BC1 (25 cm)    : r_match = 16 px, r_bg_min = 19.0 px (captures bright end-caps at +/-12 cm)
    """
    if obj["id"] == "BC1":
        return 16, 19.0
    if obj["cohort"] == "larger_dirt":
        return 14, 18.0
    return 10, 18.0


def extract_floor_safe_metrics(
    s_map: np.ndarray,
    sat_chip: np.ndarray,
    r_match: int,
    r_bg_min: float,
    is_ratio_floor_one: bool = True,
) -> dict:
    """
    Compute floor-safe target-to-background separation metrics (strictly finite
    even when >75% of outer background hits S = 1.000 and bg_IQR == 0).
    """
    yy, xx = np.meshgrid(GRID_XY, GRID_XY, indexing="ij")
    rr = np.hypot(yy, xx)
    fin = np.isfinite(s_map)

    # Outer background collar (prefer non-saturated pixels if >= 50 exist)
    collar = fin & (rr >= r_bg_min) & (rr <= float(CHIP_HALF_PX)) & (~sat_chip)
    if int(collar.sum()) < 50:
        collar = fin & (rr >= r_bg_min) & (rr <= float(CHIP_HALF_PX))

    if int(collar.sum()) >= 10:
        bg_vals = s_map[collar].astype(np.float64)
        active_bg_pct = 100.0 * float(np.mean(bg_vals > ACTIVE_BG_THRESH))
        bg_med = float(np.median(bg_vals))
        bg_p95 = float(np.percentile(bg_vals, 95.0))
        bg_p99 = float(np.percentile(bg_vals, 99.0))
        bg_max = float(np.max(bg_vals))
    else:
        bg_vals = np.array([], dtype=np.float64)
        active_bg_pct = bg_med = bg_p95 = bg_p99 = bg_max = float("nan")

    # Target centroid 3x3 mean & peak inside r_match
    c_win = s_map[CHIP_HALF_PX - 1:CHIP_HALF_PX + 2, CHIP_HALF_PX - 1:CHIP_HALF_PX + 2]
    centroid_s = float(np.nanmean(c_win)) if np.any(np.isfinite(c_win)) else float("nan")

    match_mask = fin & (rr <= float(r_match))
    if np.any(match_mask):
        masked_s = np.where(match_mask, s_map, -np.inf)
        pk_flat = int(np.argmax(masked_s))
        pk_r, pk_c = divmod(pk_flat, CHIP_SIZE)
        peak_s = float(s_map[pk_r, pk_c])
        loc_err_cm = float(math.hypot(pk_r - CHIP_HALF_PX, pk_c - CHIP_HALF_PX))
    else:
        peak_s = float("nan")
        loc_err_cm = float("nan")

    # Floor-safe separation ratios
    floor_ref = 1.0 if is_ratio_floor_one else bg_med
    if np.isfinite(peak_s) and np.isfinite(bg_p99) and np.isfinite(floor_ref):
        sbt99 = (peak_s - floor_ref) / max(bg_p99 - floor_ref, SBT_DENOM_FLOOR)
        sbt95 = (peak_s - floor_ref) / max(bg_p95 - floor_ref, SBT_DENOM_FLOOR)
    else:
        sbt99 = sbt95 = float("nan")

    if np.isfinite(peak_s) and np.isfinite(bg_max) and abs(bg_max) > 1e-12:
        pk_to_bgmax = peak_s / bg_max
        clean_sep = int(peak_s > bg_max)
        bg_exceed_pct = 100.0 * float(np.mean(bg_vals >= peak_s)) if bg_vals.size else float("nan")
    else:
        pk_to_bgmax = bg_exceed_pct = float("nan")
        clean_sep = 0

    prof_along = s_map[:, CHIP_HALF_PX]
    prof_cross = s_map[CHIP_HALF_PX, :]
    fwhm_along = _compute_1d_fwhm(prof_along, bg_med, peak_s, CHIP_HALF_PX)
    fwhm_cross = _compute_1d_fwhm(prof_cross, bg_med, peak_s, CHIP_HALF_PX)

    return {
        "active_bg_pct": active_bg_pct,
        "bg_med": bg_med,
        "bg_P95": bg_p95,
        "bg_P99": bg_p99,
        "bg_max": bg_max,
        "centroid_S": centroid_s,
        "peak_S": peak_s,
        "SBT99": sbt99,
        "SBT95": sbt95,
        "Pk_to_BgMax": pk_to_bgmax,
        "Clean_Sep": clean_sep,
        "BG_Exceed_pct": bg_exceed_pct,
        "fwhm_along_cm": fwhm_along,
        "fwhm_cross_cm": fwhm_cross,
        "loc_err_cm": loc_err_cm,
    }


# =============================================================================
# 4. PUBLICATION-GRADE 300 DPI FIGURES (P1, P2, P3, P4)
# =============================================================================
def _draw_mini_c1a_schematic(ax: plt.Axes, bar_width: int, w_guard: int = W_GUARD) -> None:
    """Pixel-exact mini schematic of expanded C1a (d=3) at tangential width `bar_width`."""
    dr_om, dc_om = build_expanded_bar_stencil(w_guard, bar_width, radial_depth=3)
    hw_in = W_IN / 2.0
    hw_gd = w_guard / 2.0
    hw_lim = hw_gd + 4.5

    ax.set_facecolor("white")
    ax.set_aspect("equal", adjustable="box")
    ax.add_patch(Rectangle((-hw_gd, -hw_gd), w_guard, w_guard, facecolor="#EDF0F2", edgecolor="#7F8C99", hatch="////", lw=1.0, zorder=2))
    ax.add_patch(Rectangle((-hw_in, -hw_in), W_IN, W_IN, facecolor="#F6B8B8", edgecolor="#D63B3B", lw=1.3, zorder=5))

    half_b = (bar_width - 1) // 2
    r_a = (w_guard + 1) // 2
    rects = [
        (-half_b - 0.5, r_a - 0.5, float(bar_width), 3.0),
        (-half_b - 0.5, -(r_a + 2.5), float(bar_width), 3.0),
        (-(r_a + 2.5), -half_b - 0.5, 3.0, float(bar_width)),
        (r_a - 0.5, -half_b - 0.5, 3.0, float(bar_width)),
    ]
    for rx, ry, rw, rh in rects:
        ax.add_patch(Rectangle((rx, ry), rw, rh, facecolor="#D7E6F5", edgecolor="#2B6CB0", lw=1.1, zorder=3))
    ax.scatter(dc_om, -dr_om, s=2.2 if bar_width >= 17 else 4.5, color="#1D4E89", zorder=4, linewidths=0)

    ax.set_xlim(-hw_lim, hw_lim)
    ax.set_ylim(-hw_lim, hw_lim)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    n_om = int(dr_om.size)
    ax.set_title(f"$b = {bar_width}$ px ($|\\Omega| = {n_om}$ px)", fontsize=9.6, fontweight="bold", pad=4.0)


def plot_figP1_schematics_and_scaling(
    cohort_rows: list[dict],
    timing_rows: list[dict],
    ref_summary: dict[str, dict],
    out_path: Path,
) -> None:
    """
    Top 1x4: mini pixel-exact schematics of C1a at b = 1, 9, 17, 25.
    Bottom 1x3: Active BG%, Clean Sep Count & Median SBT99 (with ref lines), GPU Runtime vs |Omega|.
    """
    fig = plt.figure(figsize=(15.6, 8.6), constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.15], hspace=0.14)
    top_gs = outer[0].subgridspec(1, 4, wspace=0.08)
    bot_gs = outer[1].subgridspec(1, 3, wspace=0.18)

    for ci, b in enumerate((1, 9, 17, 25)):
        ax_s = fig.add_subplot(top_gs[0, ci])
        _draw_mini_c1a_schematic(ax_s, b, W_GUARD)

    all19_d3 = sorted([r for r in cohort_rows if r["cohort"] == "all_19" and r["family"] == "C1a_d3"], key=lambda x: x["n_omega"])
    all19_d1 = sorted([r for r in cohort_rows if r["cohort"] == "all_19" and r["family"] == "D1_ctrl"], key=lambda x: x["n_omega"])
    all19_c0 = [r for r in cohort_rows if r["cohort"] == "all_19" and r["family"] == "C0_ref"][0]

    x_d3 = [r["n_omega"] for r in all19_d3]
    x_d1 = [r["n_omega"] for r in all19_d1]

    # (a) Active BG%
    ax0 = fig.add_subplot(bot_gs[0, 0])
    ax0.axvline(all19_c0["n_omega"], color="#718096", ls=":", lw=1.0)
    ax0.plot(x_d3, [r["active_bg_med"] for r in all19_d3], "o-", color="#D63B3B", lw=1.8, ms=4.5, label="C1a expanded (d=3)")
    if all19_d1:
        ax0.plot(x_d1, [r["active_bg_med"] for r in all19_d1], "s--", color="#2E8B57", lw=1.5, ms=4.0, label="Bar control (d=1)")
    ax0.scatter([all19_c0["n_omega"]], [all19_c0["active_bg_med"]], marker="*", s=140, color="#1D4E89", zorder=6, label="C0 closed sq (104)")
    ax0.set_title("(a) Outer-Chip Active BG% ($S > 1.001$)", fontsize=9.8, fontweight="bold")
    ax0.set_xlabel("$|\\Omega|$ (background pixels)", fontsize=9.0)
    ax0.set_ylabel("Median Active BG (%)", fontsize=9.0)
    ax0.grid(True, color="#E2E8F0", lw=0.6)
    ax0.legend(fontsize=8.0, loc="upper right")

    # (b) Clean Sep Count (left) & Median SBT99 (right)
    ax1 = fig.add_subplot(bot_gs[0, 1])
    ax1.axvline(all19_c0["n_omega"], color="#718096", ls=":", lw=1.0)
    ax1.plot(x_d3, [r["clean_sep_cnt"] for r in all19_d3], "o-", color="#D63B3B", lw=1.8, ms=4.5, label="Clean Sep (d=3)")
    if all19_d1:
        ax1.plot(x_d1, [r["clean_sep_cnt"] for r in all19_d1], "s--", color="#2E8B57", lw=1.4, ms=3.8, label="Clean Sep (d=1)")
    ax1.scatter([all19_c0["n_omega"]], [all19_c0["clean_sep_cnt"]], marker="*", s=140, color="#1D4E89", zorder=6, label="C0 Clean Sep")
    for rname, rclr, rls in (("B1_w13_raw", "#805AD5", "--"), ("PCA_res_lit", "#4A5568", "-.")):
        if rname in ref_summary:
            ax1.axhline(ref_summary[rname]["clean_sep_cnt"], color=rclr, ls=rls, lw=1.1, alpha=0.8, label=f"{rname} ({ref_summary[rname]['clean_sep_cnt']}/19)")
    ax1.set_ylim(0, 20.5)
    ax1.set_xlabel("$|\\Omega|$ (background pixels)", fontsize=9.0)
    ax1.set_ylabel("Clean Separation Count (of 19)", fontsize=9.0, color="#1A202C")
    ax1.grid(True, color="#E2E8F0", lw=0.6)

    ax1_r = ax1.twinx()
    ax1_r.plot(x_d3, [r["sbt99_med"] for r in all19_d3], "^:", color="#E67E22", lw=1.3, ms=4.0, alpha=0.85, label="Median SBT99 (d=3)")
    ax1_r.set_ylabel("Median SBT99 (right axis)", fontsize=8.8, color="#C05621")
    ax1_r.tick_params(axis="y", colors="#C05621")
    ax1.set_title("(b) Clean Separation (/19) & Median SBT99", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=7.3, loc="lower right")

    # (c) GPU Runtime (ms / 10k px)
    ax2 = fig.add_subplot(bot_gs[0, 2])
    t_d3 = sorted([t for t in timing_rows if t["family"] == "C1a_d3"], key=lambda x: x["n_omega"])
    t_d1 = sorted([t for t in timing_rows if t["family"] == "D1_ctrl"], key=lambda x: x["n_omega"])
    t_c0 = [t for t in timing_rows if t["family"] == "C0_ref"][0]
    ax2.axvline(t_c0["n_omega"], color="#718096", ls=":", lw=1.0)
    ax2.plot([t["n_omega"] for t in t_d3], [t["ms_per_10k_px"] for t in t_d3], "o-", color="#D63B3B", lw=1.8, ms=4.5, label="C1a expanded (d=3)")
    if t_d1:
        ax2.plot([t["n_omega"] for t in t_d1], [t["ms_per_10k_px"] for t in t_d1], "s--", color="#2E8B57", lw=1.5, ms=4.0, label="Bar control (d=1)")
    ax2.scatter([t_c0["n_omega"]], [t_c0["ms_per_10k_px"]], marker="*", s=140, color="#1D4E89", zorder=6, label="C0 closed sq (104)")
    ax2.set_title("(c) RTX 3090 GPU Throughput (ms / 10k px)", fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("$|\\Omega|$ (background pixels)", fontsize=9.0)
    ax2.set_ylabel("Wall Time (ms / 10k valid px)", fontsize=9.0)
    ax2.grid(True, color="#E2E8F0", lw=0.6)
    ax2.legend(fontsize=8.0, loc="upper left")

    fig.suptitle(
        f"Architecture C Annulus Pixel-Count Sweep (Expanded C1a $b = 1$–${W_GUARD}$, $W_{{\\mathrm{{guard}}}}={W_GUARD}$, 319-Band HySpex)",
        fontsize=12.0, fontweight="bold",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figP2_cohort_separation(cohort_rows: list[dict], out_path: Path) -> None:
    """3x4 cohort separation curves vs |Omega| (Primary Dirt Non-Sat, Larger Dirt, Brush)."""
    cohorts = [
        ("primary_dirt_nonsat", "Primary Dirt Non-Sat (N=7)"),
        ("larger_dirt", "Larger Dirt L1–L5 (N=5)"),
        ("brush", "Brush BC1 + BU1–BU4 (N=5)"),
    ]
    col_defs = [
        ("(a) Peak Raw $S_{\\mathrm{ArchC}}$", "peak_S_med", "Median Peak $S$"),
        ("(b) Median SBT99", "sbt99_med", "Median SBT99"),
        ("(c) Median Pk / BgMax (>1 = clean)", "pk_bgmax_med", "Peak / BgMax"),
        ("(d) Active BG% (solid) & Clean Sep (dashed)", "active_bg_med", "Active BG (%)"),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(17.2, 11.0), sharex=True, constrained_layout=True)

    for r_i, (ckey, clbl) in enumerate(cohorts):
        d3 = sorted([r for r in cohort_rows if r["cohort"] == ckey and r["family"] == "C1a_d3"], key=lambda x: x["n_omega"])
        d1 = sorted([r for r in cohort_rows if r["cohort"] == ckey and r["family"] == "D1_ctrl"], key=lambda x: x["n_omega"])
        c0 = [r for r in cohort_rows if r["cohort"] == ckey and r["family"] == "C0_ref"][0]
        x3 = [r["n_omega"] for r in d3]
        x1 = [r["n_omega"] for r in d1]

        for c_i, (ctitle, field, ylbl) in enumerate(col_defs):
            ax = axes[r_i, c_i]
            ax.axvline(c0["n_omega"], color="#718096", ls="--", lw=1.0, alpha=0.75)
            ax.grid(True, color="#E2E8F0", lw=0.6)
            if c_i == 2:
                ax.axhline(1.0, color="#1A202C", ls=":", lw=1.0)

            ax.plot(x3, [r[field] for r in d3], "o-", color="#D63B3B", lw=1.7, ms=4.2, label="C1a expanded (d=3)")
            if d1:
                ax.plot(x1, [r[field] for r in d1], "s--", color="#2E8B57", lw=1.4, ms=3.8, label="Bar control (d=1)")
            ax.scatter([c0["n_omega"]], [c0[field]], marker="*", s=135, color="#1D4E89", zorder=6, label="C0 closed sq (104)")

            if c_i == 3:
                ax_r = ax.twinx()
                ax_r.plot(x3, [r["clean_sep_cnt"] for r in d3], "^:", color="#805AD5", lw=1.2, ms=3.8)
                ax_r.set_ylabel("Clean Sep Count", fontsize=8.0, color="#6B46C1")
                ax_r.tick_params(axis="y", colors="#6B46C1", labelsize=7.5)

            if r_i == 0:
                ax.set_title(ctitle, fontsize=9.8, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"{clbl}\n{ylbl}", fontsize=8.6, fontweight="bold")
            else:
                ax.set_ylabel(ylbl, fontsize=8.4)
            if r_i == 2:
                ax.set_xlabel("$|\\Omega|$ (background pixels)", fontsize=9.0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=9.2, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(
        "Cohort Target-to-Background Separation vs. Annulus Pixel Count $|\\Omega|$ (Floor-Safe Metrics)",
        fontsize=12.0, fontweight="bold", y=1.06,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figP3_limiting_targets(per_target_rows: list[dict], out_path: Path) -> None:
    """2x4 individual target curves (T5, T7, T8, L3, L5, BC1, BU1, BU4) checking over-population roll-off."""
    diag_ids = ["T5", "T7", "T8", "L3", "L5", "BC1", "BU1", "BU4"]
    fig, axes = plt.subplots(2, 4, figsize=(16.8, 8.2), sharex=True, constrained_layout=True)

    for idx, tid in enumerate(diag_ids):
        ax = axes[idx // 4, idx % 4]
        d3 = sorted([r for r in per_target_rows if r["target_id"] == tid and r["family"] == "C1a_d3"], key=lambda x: x["n_omega"])
        d1 = sorted([r for r in per_target_rows if r["target_id"] == tid and r["family"] == "D1_ctrl"], key=lambda x: x["n_omega"])
        c0 = [r for r in per_target_rows if r["target_id"] == tid and r["family"] == "C0_ref"][0]

        ax.axvline(c0["n_omega"], color="#718096", ls=":", lw=1.0)
        ax.axhline(1.0, color="#A0AEC0", ls="--", lw=0.8)
        ax.grid(True, color="#E2E8F0", lw=0.6)

        ax.plot([r["n_omega"] for r in d3], [r["peak_S"] for r in d3], "o-", color="#D63B3B", lw=1.6, ms=4.0, label="Peak S (d=3)")
        if d1:
            ax.plot([r["n_omega"] for r in d1], [r["peak_S"] for r in d1], "s--", color="#2E8B57", lw=1.3, ms=3.5, label="Peak S (d=1)")
        ax.scatter([c0["n_omega"]], [c0["peak_S"]], marker="*", s=125, color="#1D4E89", zorder=6, label="C0 Peak S")

        ax_r = ax.twinx()
        ax_r.plot([r["n_omega"] for r in d3], [r["Pk_to_BgMax"] for r in d3], "^:", color="#805AD5", lw=1.3, ms=3.8, label="Pk/BgMax (d=3)")
        ax_r.axhline(1.0, color="#805AD5", ls=":", lw=0.8, alpha=0.6)
        ax_r.set_ylabel("Pk / BgMax", fontsize=8.0, color="#6B46C1")
        ax_r.tick_params(axis="y", colors="#6B46C1", labelsize=7.5)

        ax.set_title(f"{tid} ({c0['cohort']})", fontsize=9.8, fontweight="bold")
        if idx % 4 == 0:
            ax.set_ylabel("Peak Raw $S_{\\mathrm{ArchC}}$", fontsize=8.8, fontweight="bold")
        if idx // 4 == 1:
            ax.set_xlabel("$|\\Omega|$ (background pixels)", fontsize=8.8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=9.0, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle(
        "Limiting & Diagnostic Targets: Testing Over-Population Roll-Off as $|\\Omega|$ Scales from 12 to 300 px",
        fontsize=11.8, fontweight="bold", y=1.08,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figP4_2d_psf_progression(
    cached_maps: dict[tuple[str, str], np.ndarray],
    out_path: Path,
) -> None:
    """6x7 2D PSF progression for T5, T8, L3, L5, BC1, BU4 across C1a b=1,3,5,9,17,25 and C0 (104 px)."""
    rep_ids = ["T5", "T8", "L3", "L5", "BC1", "BU4"]
    col_keys = [f"C1a_b{b:02d}" for b in FIGP4_BAR_WIDTHS] + ["C0_sq1px"]
    col_titles = [f"C1a b={b}\n(|Ω|={12 * b})" for b in FIGP4_BAR_WIDTHS] + [f"C0 Closed Sq\n(|Ω|={8 * ((W_GUARD + 1) // 2)})"]

    fig, axes = plt.subplots(len(rep_ids), len(col_keys), figsize=(15.5, 13.6), constrained_layout=True)
    for r_i, tid in enumerate(rep_ids):
        # Anchor per-row vmax cleanly to C0 + C1a_b09 so noise collapse vs target retention is directly comparable
        ref_vals = []
        for k in ("C0_sq1px", "C1a_b09"):
            m_ref = cached_maps[(k, tid)]
            fin = m_ref[np.isfinite(m_ref)]
            if fin.size:
                ref_vals.append(fin)
        vmax_row = max(1.5, min(5.0, float(np.nanpercentile(np.concatenate(ref_vals), 99.8)) * 1.15)) if ref_vals else 2.5

        for c_i, ckey in enumerate(col_keys):
            ax = axes[r_i, c_i]
            arr = cached_maps[(ckey, tid)]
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
                    fontsize=6.6, fontweight="bold", color="white",
                    bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.1),
                )
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=9.0, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"{tid}\n[1.0, {vmax_row:.2f}]", fontsize=9.0, fontweight="bold")
            ax.set_xticks([-20, 0, 20] if r_i == len(rep_ids) - 1 else [])
            ax.set_yticks([-20, 0, 20] if c_i == 0 else [])
            ax.tick_params(labelsize=7.0)

    fig.suptitle(
        "2D PSF Progression Across Expanded C1a Bar Widths ($|\\Omega| = 12$–$300$ px) vs. C0 Closed Square ($104$ px)",
        fontsize=11.8, fontweight="bold",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figP5_primary_dirt_T1_T9_curves(per_target_rows: list[dict], out_path: Path) -> None:
    """3x3 individual curves vs |Omega| for all 9 primary dirt targets (T1-T9, * = saturated T2/T3)."""
    tids = [f"T{k}" for k in range(1, 10)]
    fig, axes = plt.subplots(3, 3, figsize=(14.6, 11.4), sharex=True, constrained_layout=True)

    for idx, tid in enumerate(tids):
        ax = axes[idx // 3, idx % 3]
        d3 = sorted([r for r in per_target_rows if r["target_id"] == tid and r["family"] == "C1a_d3"], key=lambda x: x["n_omega"])
        d1 = sorted([r for r in per_target_rows if r["target_id"] == tid and r["family"] == "D1_ctrl"], key=lambda x: x["n_omega"])
        c0 = [r for r in per_target_rows if r["target_id"] == tid and r["family"] == "C0_ref"][0]

        ax.axvline(c0["n_omega"], color="#718096", ls=":", lw=1.0)
        ax.axhline(1.0, color="#A0AEC0", ls="--", lw=0.8)
        ax.grid(True, color="#E2E8F0", lw=0.6)

        ax.plot([r["n_omega"] for r in d3], [r["peak_S"] for r in d3], "o-", color="#D63B3B", lw=1.6, ms=4.0, label="Peak S (d=3)")
        if d1:
            ax.plot([r["n_omega"] for r in d1], [r["peak_S"] for r in d1], "s--", color="#2E8B57", lw=1.3, ms=3.5, label="Peak S (d=1)")
        ax.scatter([c0["n_omega"]], [c0["peak_S"]], marker="*", s=125, color="#1D4E89", zorder=6, label="C0 Peak S")

        ax_r = ax.twinx()
        ax_r.plot([r["n_omega"] for r in d3], [r["Pk_to_BgMax"] for r in d3], "^:", color="#805AD5", lw=1.3, ms=3.8, label="Pk/BgMax (d=3)")
        ax_r.axhline(1.0, color="#805AD5", ls=":", lw=0.8, alpha=0.6)
        ax_r.set_ylabel("Pk / BgMax", fontsize=8.0, color="#6B46C1")
        ax_r.tick_params(axis="y", colors="#6B46C1", labelsize=7.5)

        sat_tag = " [SAT]" if c0["is_sat_primary"] else ""
        ax.set_title(f"{tid}{sat_tag}", fontsize=9.8, fontweight="bold")
        if idx % 3 == 0:
            ax.set_ylabel("Peak Raw $S_{\\mathrm{ArchC}}$", fontsize=8.8, fontweight="bold")
        if idx // 3 == 2:
            ax.set_xlabel("$|\\Omega|$ (background pixels)", fontsize=8.8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=9.0, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(
        "Primary Dirt Grid T1–T9: Peak Raw $S_{\\mathrm{ArchC}}$ & Pk/BgMax vs. Annulus Pixel Count $|\\Omega|$",
        fontsize=11.8, fontweight="bold", y=1.06,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figP6_primary_dirt_T1_T9_2d_psf(
    cached_maps: dict[tuple[str, str], np.ndarray],
    out_path: Path,
) -> None:
    """9x7 2D PSF progression for all 9 primary dirt targets (T1-T9) across C1a b=1,3,5,9,17,25 and C0."""
    tids = [f"T{k}" for k in range(1, 10)]
    col_keys = [f"C1a_b{b:02d}" for b in FIGP4_BAR_WIDTHS] + ["C0_sq1px"]
    col_titles = [f"C1a b={b}\n(|Ω|={12 * b})" for b in FIGP4_BAR_WIDTHS] + [f"C0 Closed Sq\n(|Ω|={8 * ((W_GUARD + 1) // 2)})"]

    fig, axes = plt.subplots(len(tids), len(col_keys), figsize=(15.5, 19.6), constrained_layout=True)
    for r_i, tid in enumerate(tids):
        ref_vals = []
        for k in ("C0_sq1px", "C1a_b09"):
            m_ref = cached_maps[(k, tid)]
            fin = m_ref[np.isfinite(m_ref)]
            if fin.size:
                ref_vals.append(fin)
        vmax_row = max(1.5, min(6.0, float(np.nanpercentile(np.concatenate(ref_vals), 99.8)) * 1.15)) if ref_vals else 2.5

        for c_i, ckey in enumerate(col_keys):
            ax = axes[r_i, c_i]
            arr = cached_maps[(ckey, tid)]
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
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=9.0, fontweight="bold")
            if c_i == 0:
                sat_mark = "*" if tid in ("T2", "T3") else ""
                ax.set_ylabel(f"{tid}{sat_mark}\n[1.0, {vmax_row:.2f}]", fontsize=8.8, fontweight="bold")
            ax.set_xticks([-20, 0, 20] if r_i == len(tids) - 1 else [])
            ax.set_yticks([-20, 0, 20] if c_i == 0 else [])
            ax.tick_params(labelsize=7.0)

    fig.suptitle(
        "Primary Dirt Grid T1–T9 (* = Saturated T2/T3): 2D PSF Progression Across C1a Bar Widths vs. C0 (104 px)",
        fontsize=11.8, fontweight="bold",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# 5. MAIN EXECUTION PIPELINE
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GPU-accelerated Architecture C expanded C1a bar-width / annulus-count sweep on 19 chips."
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
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tee = TeeLogger(OUT_LOG_TXT)
    sys.stdout = tee

    try:
        print("=" * 104)
        print("Architecture C Annulus Pixel-Count Sweep (Expanded C1a Bar Width b=1..25, 19 Chips, 319-Band HySpex)")
        print("=" * 104)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for Architecture C annulus pixel-count sweep.")
        device = torch.device("cuda:0")
        print(f"GPU Device             : {torch.cuda.get_device_name(device)}")
        print(f"Raw HySpex HDF5        : {args.h5}")
        print(f"Output Directory       : {OUT_DIR}")
        print(f"W_GUARD                : {W_GUARD} px (r_a = {(W_GUARD + 1) // 2})")
        print(f"INCLUDE_DEPTH1_CONTROL : {INCLUDE_DEPTH1_CONTROL}")

        # 1. Verify 319-band metadata
        meta = inspect_h5_metadata_319(args.h5)
        print(
            f"Spectral Bands         : {meta['n_bands']} retained (from {meta['n_wl_raw']} raw, "
            f"tag='{meta['band_mask_name']}', scaling=1/sqrt({meta['n_bands']}))"
        )

        # 2. Verify all sweep stencils fail-fast
        stencils = build_sweep_stencil_registry(W_GUARD)
        print(f"\nVerified {len(stencils)} sweep stencils (all disjoint from W_in=3x3 and outside W_guard={W_GUARD}):")
        print(f"  {'Key':10s} | {'Family':8s} | {'d':>2s} | {'b':>3s} | {'|Omega|':>7s} | {'|Union|':>7s} | {'W_out':>5s}")
        print("  " + "-" * 58)
        for st in stencils:
            print(
                f"  {st['key']:10s} | {st['family']:8s} | {st['radial_depth']:2d} | {st['bar_width']:3d} | "
                f"{st['n_omega']:7d} | {st['n_union']:7d} | {st['w_out']:5d}"
            )

        # 3. Load 19 verified target slabs (95 x 95 only)
        targets = build_19object_registry(meta["full_w"])
        t_ld = time.perf_counter()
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
        print(f"\nLoaded 19 x (319, 95, 95) slabs to GPU in {time.perf_counter() - t_ld:.2f}s.")

        # Optional 319b reference baseline metrics (horizontal lines on figP1)
        ref_chips = load_reference_chips(targets, meta["full_h"], meta["full_w"])
        ref_summary: dict[str, dict] = {}
        for rkey in ("R_LRX_lit", "PCA_res_lit", "B1_w13_raw"):
            if len(ref_chips[rkey]) == len(targets):
                r_metrics = []
                for obj in targets:
                    r_m, r_bg = get_target_radii(obj)
                    _, _, sat_chip = target_slabs[obj["id"]]
                    r_metrics.append(
                        extract_floor_safe_metrics(ref_chips[rkey][obj["id"]], sat_chip, r_m, r_bg, is_ratio_floor_one=False)
                    )
                ref_summary[rkey] = {
                    "clean_sep_cnt": int(sum(m["Clean_Sep"] for m in r_metrics)),
                    "sbt99_med": float(np.nanmedian([m["SBT99"] for m in r_metrics])),
                    "pk_bgmax_med": float(np.nanmedian([m["Pk_to_BgMax"] for m in r_metrics])),
                }
                print(
                    f"  Reference 319b {rkey:11s}: Clean_Sep={ref_summary[rkey]['clean_sep_cnt']:2d}/19 | "
                    f"med SBT99={ref_summary[rkey]['sbt99_med']:.2f} | med Pk/BgMax={ref_summary[rkey]['pk_bgmax_med']:.2f}"
                )
            else:
                print(f"  Reference 319b {rkey:11s}: not present on disk (skipped)")

        # 4. Run GPU Sweep with per-stencil timing & BU3 audit
        t_gpu0 = time.perf_counter()
        per_target_rows: list[dict] = []
        timing_rows: list[dict] = []
        bu3_audit: list[tuple[str, int, int, float]] = []
        cache_keys = {f"C1a_b{b:02d}" for b in CACHE_BAR_WIDTHS} | {"C0_sq1px"}
        cached_maps: dict[tuple[str, str], np.ndarray] = {}

        for st in stencils:
            dr_in_t = torch.from_numpy(st["dr_in"]).to(device=device, dtype=torch.long)
            dc_in_t = torch.from_numpy(st["dc_in"]).to(device=device, dtype=torch.long)
            dr_om_t = torch.from_numpy(st["dr_om"]).to(device=device, dtype=torch.long)
            dc_om_t = torch.from_numpy(st["dc_om"]).to(device=device, dtype=torch.long)
            dr_u_t = torch.from_numpy(st["dr_u"]).to(device=device, dtype=torch.long)
            dc_u_t = torch.from_numpy(st["dc_u"]).to(device=device, dtype=torch.long)

            torch.cuda.synchronize()
            t_st = time.perf_counter()
            total_eval_px = 0
            for obj in targets:
                tid = obj["id"]
                cube_t, valid_t, sat_chip = target_slabs[tid]
                s_map, ctr_om_cnt, ctr_om_frac, n_eval = gpu_eval_archc_chip_vram_safe(
                    cube_t, valid_t, dr_in_t, dc_in_t, dr_om_t, dc_om_t, dr_u_t, dc_u_t
                )
                total_eval_px += n_eval
                if tid == "BU3":
                    bu3_audit.append((st["key"], ctr_om_cnt, st["n_omega"], ctr_om_frac))
                if st["key"] in cache_keys:
                    cached_maps[(st["key"], tid)] = s_map

                r_m, r_bg = get_target_radii(obj)
                m = extract_floor_safe_metrics(s_map, sat_chip, r_m, r_bg, is_ratio_floor_one=True)
                per_target_rows.append({
                    "key": st["key"],
                    "family": st["family"],
                    "radial_depth": st["radial_depth"],
                    "bar_width": st["bar_width"],
                    "n_omega": st["n_omega"],
                    "n_union": st["n_union"],
                    "w_out": st["w_out"],
                    "target_id": tid,
                    "cohort": obj["cohort"],
                    "is_sat_primary": int(obj["is_sat_primary"]),
                    "ctr_valid_om_cnt": ctr_om_cnt,
                    "ctr_valid_om_frac": ctr_om_frac,
                    **m,
                })

            torch.cuda.synchronize()
            dt_st = time.perf_counter() - t_st
            ms_10k = 1000.0 * dt_st / max(total_eval_px / 10_000.0, 1e-9)
            timing_rows.append({
                "key": st["key"],
                "family": st["family"],
                "n_omega": st["n_omega"],
                "n_union": st["n_union"],
                "elapsed_sec": dt_st,
                "total_eval_px": total_eval_px,
                "ms_per_10k_px": ms_10k,
            })
            print(
                f"  [{st['key']:10s}] |Omega|={st['n_omega']:3d} |Union|={st['n_union']:3d} | "
                f"{dt_st:5.2f}s ({ms_10k:6.1f} ms/10k px)"
            )
            torch.cuda.empty_cache()

        print(f"Total GPU sweep time: {time.perf_counter() - t_gpu0:.2f}s")

        # 5. BU3 Swath-Edge Audit Log
        print("\n--- BU3 Near-Swath-Edge Valid Omega Fraction Audit (Threshold >= 75% and >= 6 px) ---")
        for k, cnt, tot, fr in bu3_audit:
            print(f"  {k:10s} : {cnt:3d}/{tot:3d} ({100.0 * fr:5.1f}%)")

        # 6. Aggregate Cohort Summary
        cohort_defs = [
            ("all_19", lambda r: True),
            ("primary_dirt_all", lambda r: r["cohort"] == "primary_dirt"),
            ("primary_dirt_nonsat", lambda r: r["cohort"] == "primary_dirt" and r["is_sat_primary"] == 0),
            ("larger_dirt", lambda r: r["cohort"] == "larger_dirt"),
            ("brush", lambda r: r["cohort"] == "brush"),
        ]
        cohort_rows: list[dict] = []
        for ckey, pred in cohort_defs:
            for st in stencils:
                sub = [r for r in per_target_rows if r["key"] == st["key"] and pred(r)]
                def _med(field: str) -> float:
                    vals = np.array([x[field] for x in sub], dtype=np.float64)
                    return float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else float("nan")
                cohort_rows.append({
                    "cohort": ckey,
                    "key": st["key"],
                    "family": st["family"],
                    "radial_depth": st["radial_depth"],
                    "bar_width": st["bar_width"],
                    "n_omega": st["n_omega"],
                    "n_union": st["n_union"],
                    "n_targets": len(sub),
                    "active_bg_med": _med("active_bg_pct"),
                    "bg_p99_med": _med("bg_P99"),
                    "peak_S_med": _med("peak_S"),
                    "centroid_S_med": _med("centroid_S"),
                    "sbt99_med": _med("SBT99"),
                    "sbt95_med": _med("SBT95"),
                    "pk_bgmax_med": _med("Pk_to_BgMax"),
                    "clean_sep_cnt": int(sum(x["Clean_Sep"] for x in sub)),
                    "bg_exceed_med": _med("BG_Exceed_pct"),
                    "fwhm_along_med": _med("fwhm_along_cm"),
                    "fwhm_cross_med": _med("fwhm_cross_cm"),
                    "loc_err_med": _med("loc_err_cm"),
                })

        # 7. Save CSVs & compact chip cache
        for csv_path, rows in ((OUT_CSV_TARGET, per_target_rows), (OUT_CSV_COHORT, cohort_rows)):
            with open(csv_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"Saved CSV   : {csv_path}")

        ordered_cache_keys = [f"C1a_b{b:02d}" for b in CACHE_BAR_WIDTHS] + ["C0_sq1px"]
        ordered_tids = [o["id"] for o in targets]
        cache_arr = np.stack(
            [np.stack([cached_maps[(ck, tid)] for tid in ordered_tids], axis=0) for ck in ordered_cache_keys],
            axis=0,
        ).astype(np.float32)  # (8, 19, 51, 51)
        np.savez_compressed(
            OUT_CACHE_NPZ,
            config_keys=np.array(ordered_cache_keys),
            target_ids=np.array(ordered_tids),
            w_guard=np.array(W_GUARD, dtype=np.int64),
            chips=cache_arr,
        )
        print(f"Saved Cache : {OUT_CACHE_NPZ} ({OUT_CACHE_NPZ.stat().st_size / (1024**2):.2f} MB)")

        # 8. Render 6 publication-grade 300 DPI figures (P1-P4 + T1-T9 P5/P6)
        t_fig = time.perf_counter()
        f1 = OUT_DIR / "figP1_c1a_barwidth_schematics_and_scaling.png"
        f2 = OUT_DIR / "figP2_cohort_separation_vs_annulus_count.png"
        f3 = OUT_DIR / "figP3_limiting_targets_oversaturation_check.png"
        f4 = OUT_DIR / "figP4_2d_psf_progression_by_barwidth.png"
        f5 = OUT_DIR / "figP5_primary_dirt_T1_T9_curves.png"
        f6 = OUT_DIR / "figP6_primary_dirt_T1_T9_2d_psf_progression.png"
        plot_figP1_schematics_and_scaling(cohort_rows, timing_rows, ref_summary, f1)
        plot_figP2_cohort_separation(cohort_rows, f2)
        plot_figP3_limiting_targets(per_target_rows, f3)
        plot_figP4_2d_psf_progression(cached_maps, f4)
        plot_figP5_primary_dirt_T1_T9_curves(per_target_rows, f5)
        plot_figP6_primary_dirt_T1_T9_2d_psf(cached_maps, f6)
        for fp in (f1, f2, f3, f4, f5, f6):
            print(f"Saved Fig   : {fp}")
        print(f"Figure rendering time : {time.perf_counter() - t_fig:.2f}s")
        print(f"\nTotal wall-clock time : {time.perf_counter() - t0:.2f}s")
        print(f"Saved runtime summary : {OUT_LOG_TXT}")
    finally:
        sys.stdout = tee._terminal
        tee.close()


if __name__ == "__main__":
    main()
