"""
Architecture C 2D PSF Evolution (figG3) Reproduction for All 19 Verified Objects
================================================================================
Standalone GPU-accelerated script reproducing `figG3_2d_psf_evolution_grid.png`
individually for every one of the 19 verified objects (T1-T9, L1-L5, BC1, BU1-BU4)
on the clean 319-band HySpex cube, plus 3 cohort-grouped W_guard = 25 cm overview
comparison sheets.

Minimal GPU compute scope:
  - 19 verified objects x 5 configs (C0, C1a, C1b, C2, C3) x 5 guard widths
    (W_guard in {15, 21, 25, 31, 35}) on 51 x 51 cm chips (EVAL_STRIDE = 1).
  - Caches all (19, 5, 5, 51, 51) float32 Architecture C chips plus (19, 51, 51)
    R_LRX_lit, PCA_res_lit, B1_w13_raw, and (19, 51, 51, 3) RGB chips to
    `archC_19chips_psf_5guards_cache.npz` so plotting iterations re-run in < 3 s
    without touching the GPU (pass `--recompute` to force a fresh GPU pass).

Outputs (300 DPI PNGs) under:
    spectral_complexity_tests/annular_volume/archC_methodology/guard_sweep/figG3_all19_objects/
"""

from __future__ import annotations

import argparse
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
from matplotlib.patches import Rectangle
import numpy as np

ARCHC_DIR = Path(__file__).resolve().parent
ANNULAR_DIR = ARCHC_DIR.parent
for _p in (ARCHC_DIR, ANNULAR_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_archC_guard_sweep_19chips import (
    BASELINE_W_GUARD,
    CHIP_HALF_PX,
    CHIP_SIZE,
    HALO_PX,
    PRIMARY_CONFIGS,
    RAW_H5_PATH,
    REF_FULLSTRIP_H5,
    REF_W13_H5,
    TeeLogger,
    W_IN,
    build_19object_registry,
    build_archc_offsets,
    build_dense_square_stencil,
    get_figG3_guard_widths,
    gpu_eval_archc_chip,
    inspect_h5_metadata_319,
    load_reference_chips,
    load_target_slab_scaled,
)


# =============================================================================
# TOP-OF-FILE CONFIGURATION & OUTPUT PATHS
# =============================================================================
WG_SHOW: tuple[int, ...] = get_figG3_guard_widths(BASELINE_W_GUARD)
WG_BASE_IDX: int = WG_SHOW.index(BASELINE_W_GUARD)

OUT_DIR: Path = ARCHC_DIR / "guard_sweep" / "figG3_all19_objects"
PER_OBJECT_DIR: Path = OUT_DIR / "per_object"
CACHE_NPZ: Path = OUT_DIR / "archC_19chips_psf_5guards_cache.npz"
OUT_LOG_TXT: Path = OUT_DIR / "plot_archC_figG3_all19_summary.txt"

EXTENT_51 = (-CHIP_HALF_PX - 0.5, CHIP_HALF_PX + 0.5, CHIP_HALF_PX + 0.5, -CHIP_HALF_PX - 0.5)
GRID_XY = np.arange(-CHIP_HALF_PX, CHIP_HALF_PX + 1, dtype=np.float64)


# =============================================================================
# 1. TRUE-COLOR RGB CHIP LOADER & 5-GUARD GPU CACHE BUILDER
# =============================================================================
def load_rgb_chips(targets: list[dict], full_h: int, full_w: int) -> tuple[np.ndarray, bool]:
    """
    Read ONLY 51 x 51 true-color RGB chips around the 19 target centroids from
    REF_FULLSTRIP_H5 (`masks/truecolor_rgb`) if present on disk.
    """
    rgb_arr = np.full((len(targets), CHIP_SIZE, CHIP_SIZE, 3), np.nan, dtype=np.float32)
    if not REF_FULLSTRIP_H5.exists():
        return rgb_arr, False

    with h5py.File(REF_FULLSTRIP_H5, "r") as hf:
        if "masks/truecolor_rgb" not in hf:
            return rgb_arr, False
        ds = hf["masks/truecolor_rgb"]
        is_u8 = ds.dtype == np.uint8
        for i, obj in enumerate(targets):
            hr, hc = obj["h5_rc"]
            r0_req, r1_req = hr - CHIP_HALF_PX, hr + CHIP_HALF_PX + 1
            c0_req, c1_req = hc - CHIP_HALF_PX, hc + CHIP_HALF_PX + 1
            r0, r1 = max(0, r0_req), min(full_h, r1_req)
            c0, c1 = max(0, c0_req), min(full_w, c1_req)
            dr0, dc0 = r0 - r0_req, c0 - c0_req
            patch = ds[r0:r1, c0:c1, :].astype(np.float32)
            if is_u8 or float(np.nanmax(patch)) > 1.5:
                patch = patch / 255.0
            rgb_arr[i, dr0:dr0 + (r1 - r0), dc0:dc0 + (c1 - c0), :] = np.clip(patch, 0.0, 1.0)
    return rgb_arr, True


def compute_or_load_cache(
    h5_path: Path,
    targets: list[dict],
    recompute: bool = False,
) -> dict[str, np.ndarray]:
    """
    Load cached 5-guard Architecture C + reference chips from `CACHE_NPZ` if valid,
    otherwise execute the minimal GPU pass (19 objects x 5 configs x 5 guards) and save.
    """
    expected_ids = np.array([o["id"] for o in targets])
    expected_cfgs = np.array(PRIMARY_CONFIGS)
    expected_wgs = np.array(WG_SHOW, dtype=np.int64)

    if CACHE_NPZ.exists() and not recompute:
        t0 = time.perf_counter()
        data = np.load(CACHE_NPZ, allow_pickle=False)
        if (
            np.array_equal(data["target_ids"], expected_ids)
            and np.array_equal(data["configs"], expected_cfgs)
            and np.array_equal(data["w_guards"], expected_wgs)
            and data["archc_chips"].shape == (len(targets), len(PRIMARY_CONFIGS), len(WG_SHOW), CHIP_SIZE, CHIP_SIZE)
        ):
            print(f"Loaded valid chip cache : {CACHE_NPZ} in {time.perf_counter() - t0:.2f}s (skipping GPU)")
            return {k: data[k] for k in data.files}
        print("Existing cache metadata/shape mismatch; recomputing fresh GPU chips ...")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to compute Architecture C 5-guard chips.")
    device = torch.device("cuda:0")
    print(f"GPU Device              : {torch.cuda.get_device_name(device)}")
    print(f"Raw HySpex HDF5         : {h5_path}")

    meta = inspect_h5_metadata_319(h5_path)
    print(
        f"Spectral Bands          : {meta['n_bands']} retained (from {meta['n_wl_raw']} raw, "
        f"tag='{meta['band_mask_name']}', scaling=1/sqrt({meta['n_bands']}))"
    )

    # Build & fail-fast verify 5 x 5 stencils
    dr_in, dc_in = build_dense_square_stencil(W_IN)
    in_set = set(zip(dr_in.tolist(), dc_in.tolist()))
    dr_in_t = torch.from_numpy(dr_in).to(device=device, dtype=torch.long)
    dc_in_t = torch.from_numpy(dc_in).to(device=device, dtype=torch.long)

    gpu_stencils: dict[tuple[str, int], tuple[torch.Tensor, ...]] = {}
    for cfg in PRIMARY_CONFIGS:
        for wg in WG_SHOW:
            dr_om, dc_om, gshape = build_archc_offsets(cfg, wg)
            om_set = set(zip(dr_om.tolist(), dc_om.tolist()))
            if not in_set.isdisjoint(om_set):
                raise AssertionError(f"({cfg}, W_guard={wg}): Omega overlaps W_in.")
            max_off = int(max(np.max(np.abs(dr_om)), np.max(np.abs(dc_om))))
            if max_off > HALO_PX:
                raise AssertionError(f"({cfg}, W_guard={wg}): max_off={max_off} > HALO_PX={HALO_PX}.")
            dr_u = np.concatenate([dr_in, dr_om])
            dc_u = np.concatenate([dc_in, dc_om])
            gpu_stencils[(cfg, wg)] = (
                torch.from_numpy(dr_om).to(device=device, dtype=torch.long),
                torch.from_numpy(dc_om).to(device=device, dtype=torch.long),
                torch.from_numpy(dr_u).to(device=device, dtype=torch.long),
                torch.from_numpy(dc_u).to(device=device, dtype=torch.long),
            )

    # Load 19 x (319, 95, 95) slabs only (never full strip)
    t_ld = time.perf_counter()
    slabs_gpu: list[tuple[torch.Tensor, torch.Tensor]] = []
    for obj in targets:
        hr, hc = obj["h5_rc"]
        cube_s, valid_s, _ = load_target_slab_scaled(h5_path, hr, hc, meta)
        slabs_gpu.append((
            torch.from_numpy(cube_s).to(device),
            torch.from_numpy(valid_s).to(device),
        ))
    print(f"Loaded 19 x (319, 95, 95) slabs to GPU in {time.perf_counter() - t_ld:.2f}s.")

    # Evaluate minimal 19 x 5 x 5 GPU grid
    t_gpu = time.perf_counter()
    archc_chips = np.full(
        (len(targets), len(PRIMARY_CONFIGS), len(WG_SHOW), CHIP_SIZE, CHIP_SIZE),
        np.nan,
        dtype=np.float32,
    )
    for ci, cfg in enumerate(PRIMARY_CONFIGS):
        for wi, wg in enumerate(WG_SHOW):
            dr_om_t, dc_om_t, dr_u_t, dc_u_t = gpu_stencils[(cfg, wg)]
            for ti in range(len(targets)):
                cube_t, valid_t = slabs_gpu[ti]
                s_map, _, _ = gpu_eval_archc_chip(
                    cube_t, valid_t, dr_in_t, dc_in_t, dr_om_t, dc_om_t, dr_u_t, dc_u_t
                )
                archc_chips[ti, ci, wi] = s_map
    torch.cuda.synchronize()
    print(f"Completed 19 x 5 x 5 Architecture C GPU pass in {time.perf_counter() - t_gpu:.2f}s.")

    # Load read-only 319b reference chips + true-color RGB chips
    ref_dict = load_reference_chips(targets, meta["full_h"], meta["full_w"])
    rlrx_chips = np.full((len(targets), CHIP_SIZE, CHIP_SIZE), np.nan, dtype=np.float32)
    pca_chips = np.full((len(targets), CHIP_SIZE, CHIP_SIZE), np.nan, dtype=np.float32)
    b1_w13_chips = np.full((len(targets), CHIP_SIZE, CHIP_SIZE), np.nan, dtype=np.float32)
    for ti, obj in enumerate(targets):
        tid = obj["id"]
        if tid in ref_dict["R_LRX_lit"]:
            rlrx_chips[ti] = ref_dict["R_LRX_lit"][tid]
        if tid in ref_dict["PCA_res_lit"]:
            pca_chips[ti] = ref_dict["PCA_res_lit"][tid]
        if tid in ref_dict["B1_w13_raw"]:
            b1_w13_chips[ti] = ref_dict["B1_w13_raw"][tid]

    rgb_chips, has_rgb = load_rgb_chips(targets, meta["full_h"], meta["full_w"])
    has_rlrx = bool(ref_dict["R_LRX_lit"])
    has_pca = bool(ref_dict["PCA_res_lit"])
    has_b1 = bool(ref_dict["B1_w13_raw"])
    print(
        f"Reference 319b chips    : RGB={has_rgb} | R_LRX_lit={has_rlrx} | "
        f"PCA_res_lit={has_pca} | B1_w13_raw={has_b1}"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "target_ids": expected_ids,
        "configs": expected_cfgs,
        "w_guards": expected_wgs,
        "archc_chips": archc_chips,
        "rlrx_chips": rlrx_chips,
        "pca_chips": pca_chips,
        "b1_w13_chips": b1_w13_chips,
        "rgb_chips": rgb_chips,
        "has_rgb": np.array(has_rgb, dtype=bool),
        "has_rlrx": np.array(has_rlrx, dtype=bool),
        "has_pca": np.array(has_pca, dtype=bool),
        "has_b1_w13": np.array(has_b1, dtype=bool),
    }
    np.savez_compressed(CACHE_NPZ, **payload)
    print(f"Saved chip cache        : {CACHE_NPZ} ({CACHE_NPZ.stat().st_size / (1024**2):.2f} MB)")
    return payload


# =============================================================================
# 2. HELPER DRAWING PRIMITIVES (CROSSHAIR, CONTOUR, RGB PANEL, DYNAMIC RANGE)
# =============================================================================
def _draw_crosshair(ax: plt.Axes) -> None:
    """Subtle center crosshair at verified object centroid (0, 0)."""
    ax.plot([-2.5, 2.5], [0.0, 0.0], color="white", lw=0.65, alpha=0.55, zorder=6)
    ax.plot([0.0, 0.0], [-2.5, 2.5], color="white", lw=0.65, alpha=0.55, zorder=6)


def _stamp_peak(ax: plt.Axes, pk_val: float, fontsize: float = 6.8) -> None:
    """Compact readable peak S badge in upper-left panel corner."""
    if not np.isfinite(pk_val):
        return
    lbl = f"pk={pk_val:.1f}" if pk_val >= 100.0 else f"pk={pk_val:.2f}"
    ax.text(
        0.04, 0.96, lbl,
        transform=ax.transAxes, ha="left", va="top",
        fontsize=fontsize, fontweight="bold", color="white",
        bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.2),
        zorder=8,
    )


def _draw_archc_panel(
    ax: plt.Axes,
    arr: np.ndarray,
    vmin: float,
    vmax: float,
    show_contour: bool = True,
    stamp_pk: bool = True,
    badge_fs: float = 6.8,
) -> matplotlib.image.AxesImage | None:
    """Draw one 51x51 Architecture C chip with optional 50%-above-1.0 cyan contour and crosshair."""
    if not np.any(np.isfinite(arr)):
        ax.set_facecolor("#F7FAFC")
        ax.text(0.5, 0.5, "All NaN", ha="center", va="center", transform=ax.transAxes, fontsize=7.5, color="#718096")
        return None
    im = ax.imshow(arr, cmap="inferno", vmin=vmin, vmax=max(vmax, vmin + 1e-6), extent=EXTENT_51, origin="upper")
    pk = float(np.nanmax(arr))
    if show_contour and np.isfinite(pk) and pk > 1.15:
        lvl = 1.0 + 0.5 * (pk - 1.0)
        ax.contour(GRID_XY, GRID_XY, arr, levels=[lvl], colors=["cyan"], linewidths=0.85, zorder=5)
    _draw_crosshair(ax)
    if stamp_pk:
        _stamp_peak(ax, pk, fontsize=badge_fs)
    return im


def _draw_rgb_panel(ax: plt.Axes, rgb_chip: np.ndarray, show_boxes: bool = True) -> None:
    """Draw 51x51 True-Color RGB chip with subtle 3x3 core and BASELINE_W_GUARD dotted references."""
    if not np.any(np.isfinite(rgb_chip)):
        ax.set_facecolor("#F7FAFC")
        ax.text(0.5, 0.5, "RGB not\navailable", ha="center", va="center", transform=ax.transAxes, fontsize=7.5, color="#718096")
        return
    rgb_disp = np.nan_to_num(rgb_chip, nan=0.0)
    ax.imshow(rgb_disp, extent=EXTENT_51, origin="upper")
    if show_boxes:
        hw_g = BASELINE_W_GUARD / 2.0
        ax.add_patch(Rectangle((-1.5, -1.5), 3.0, 3.0, fill=False, edgecolor="#FF4D4D", lw=0.95, ls="-", zorder=6))
        ax.add_patch(Rectangle((-hw_g, -hw_g), float(BASELINE_W_GUARD), float(BASELINE_W_GUARD), fill=False, edgecolor="cyan", lw=0.85, ls=":", alpha=0.85, zorder=6))


def _compute_per_object_vmax(c0_w25: np.ndarray, c2_w25: np.ndarray) -> float:
    """
    Adaptive per-object vmax anchored to C0(W_g=25) and C2(W_g=25) at p99.8 * 1.15,
    bounded to [1.6, 6.0] so weak targets stay high-contrast and saturated targets
    do not crush C0 to black or saturate C1a/C1b to flat yellow.
    """
    vals = []
    for arr in (c0_w25, c2_w25):
        fin = arr[np.isfinite(arr)]
        if fin.size:
            vals.append(fin)
    if not vals:
        return 2.5
    comb = np.concatenate(vals)
    p998 = float(np.nanpercentile(comb, 99.8))
    return max(1.6, min(6.0, p998 * 1.15))


# =============================================================================
# 3. PER-OBJECT figG3 REPRODUCTION (19 INDIVIDUAL FIGURES)
# =============================================================================
def plot_per_object_figG3(
    idx_1based: int,
    obj: dict,
    archc_obj: np.ndarray,
    rgb_chip: np.ndarray,
    rlrx_chip: np.ndarray,
    pca_chip: np.ndarray,
    b1_w13_chip: np.ndarray,
    out_path: Path,
) -> float:
    """
    Render one self-contained figG3 reproduction for object `obj`:
      - Top 5x5 block: C0..C3 x W_guard = {15, 21, 25, 31, 35} with shared adaptive inferno scale
      - Bottom 1x7 row at W_guard = 25 cm: RGB | C0 | C2 | C3 | R_LRX_lit | PCA_res_lit | B1_w13_raw
    """
    c0_idx = PRIMARY_CONFIGS.index("C0")
    c2_idx = PRIMARY_CONFIGS.index("C2")
    c3_idx = PRIMARY_CONFIGS.index("C3")

    vmin_top = 1.0
    vmax_top = _compute_per_object_vmax(archc_obj[c0_idx, WG_BASE_IDX], archc_obj[c2_idx, WG_BASE_IDX])

    fig = plt.figure(figsize=(14.2, 15.6), constrained_layout=True)
    outer_gs = fig.add_gridspec(2, 1, height_ratios=[5.0, 1.35], hspace=0.14)
    top_gs = outer_gs[0].subgridspec(5, 5, wspace=0.06, hspace=0.08)
    bot_gs = outer_gs[1].subgridspec(1, 7, wspace=0.07)

    top_axes: list[plt.Axes] = []
    im_ref = None
    for r_i, cfg in enumerate(PRIMARY_CONFIGS):
        for c_i, wg in enumerate(WG_SHOW):
            ax = fig.add_subplot(top_gs[r_i, c_i])
            top_axes.append(ax)
            im = _draw_archc_panel(
                ax, archc_obj[r_i, c_i], vmin=vmin_top, vmax=vmax_top, show_contour=True, stamp_pk=True
            )
            if im is not None:
                im_ref = im
            if r_i == 0:
                ax.set_title(f"$W_{{\\mathrm{{guard}}}} = {wg}$ cm", fontsize=9.8, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(cfg, fontsize=9.8, fontweight="bold")
            ax.set_xticks([-20, 0, 20] if r_i == 4 else [])
            ax.set_yticks([-20, 0, 20] if c_i == 0 else [])
            if r_i == 4:
                ax.tick_params(labelsize=7.5)
            if c_i == 0:
                ax.tick_params(labelsize=7.5)

    if im_ref is not None:
        cbar = fig.colorbar(im_ref, ax=top_axes, location="right", fraction=0.018, pad=0.012)
        cbar.set_label(
            f"Raw $S_{{\\mathrm{{ArchC}}}}$ (shared scale: [{vmin_top:.1f}, {vmax_top:.2f}])",
            fontsize=9.2,
        )

    # Bottom 1 x 7 comparison row at W_guard = BASELINE_W_GUARD cm (independent per-detector dynamic range)
    bot_panels = [
        (f"True-Color RGB\n(3×3 & {BASELINE_W_GUARD}×{BASELINE_W_GUARD} ref)", "rgb", rgb_chip),
        (f"C0 (W_g={BASELINE_W_GUARD})", "archc", archc_obj[c0_idx, WG_BASE_IDX]),
        (f"C2 (W_g={BASELINE_W_GUARD})", "archc", archc_obj[c2_idx, WG_BASE_IDX]),
        (f"C3 (W_g={BASELINE_W_GUARD})", "archc", archc_obj[c3_idx, WG_BASE_IDX]),
        ("R_LRX_lit (319b)", "ref", rlrx_chip),
        ("PCA_res_lit (319b)", "ref", pca_chip),
        ("B1_w13_raw (319b)", "ref", b1_w13_chip),
    ]
    for c_i, (label, kind, arr) in enumerate(bot_panels):
        ax = fig.add_subplot(bot_gs[0, c_i])
        if kind == "rgb":
            _draw_rgb_panel(ax, arr, show_boxes=True)
            ax.set_title(label, fontsize=8.4, fontweight="bold")
        else:
            if not np.any(np.isfinite(arr)):
                ax.set_facecolor("#F7FAFC")
                ax.text(0.5, 0.5, "Ref HDF5\nnot present", ha="center", va="center", transform=ax.transAxes, fontsize=7.2, color="#718096")
                ax.set_title(label, fontsize=8.4, fontweight="bold")
            else:
                pk = float(np.nanmax(arr))
                vmin_b = 1.0 if kind == "archc" else float(np.nanmedian(arr))
                vmax_b = max(pk, vmin_b + 0.15 if kind == "archc" else vmin_b + 1e-6)
                ax.imshow(arr, cmap="inferno", vmin=vmin_b, vmax=vmax_b, extent=EXTENT_51, origin="upper")
                if kind == "archc" and np.isfinite(pk) and pk > 1.15:
                    lvl = 1.0 + 0.5 * (pk - 1.0)
                    ax.contour(GRID_XY, GRID_XY, arr, levels=[lvl], colors=["cyan"], linewidths=0.8, zorder=5)
                _draw_crosshair(ax)
                pk_str = f"{pk:.1f}" if pk >= 100.0 else f"{pk:.2f}"
                ax.set_title(f"{label}\npk={pk_str}", fontsize=8.3, fontweight="bold")
        ax.set_xticks([-20, 0, 20])
        ax.set_yticks([-20, 0, 20] if c_i == 0 else [])
        ax.tick_params(labelsize=7.0)

    ux, uy = obj["user_xy"]
    hr, hc = obj["h5_rc"]
    sat_tag = " [SATURATED]" if obj["is_sat_primary"] else ""
    fig.suptitle(
        f"[{idx_1based:02d}/19] {obj['id']} ({obj['desc']}{sat_tag}) | "
        f"User({ux},{uy}) H5({hr},{hc}) | Architecture C 2D PSF Evolution (319-Band HySpex)",
        fontsize=11.4, fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return vmax_top


# =============================================================================
# 4. COHORT-GROUPED W_guard = 25 cm OVERVIEW SHEETS (3 FIGURES, 8 COLUMNS)
# =============================================================================
def plot_cohort_w25_sheet(
    sheet_title: str,
    indices: list[int],
    targets: list[dict],
    cache: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """
    Render multi-row W_guard = 25 cm comparison sheet across 9 columns:
        RGB | C0 | C1a | C1b | C2 | C3 | R_LRX_lit (319b) | PCA_res_lit (319b) | B1_w13_raw (319b)
    """
    n_rows = len(indices)
    om_cnts = {cfg: int(build_archc_offsets(cfg, BASELINE_W_GUARD)[0].size) for cfg in PRIMARY_CONFIGS}
    col_specs = [
        ("True-Color RGB", "rgb", None),
        (f"C0 ({om_cnts['C0']} px)", "archc", 0),
        (f"C1a Radial ({om_cnts['C1a']})", "archc", 1),
        (f"C1b Tang. ({om_cnts['C1b']})", "archc", 2),
        (f"C2 Sparse ({om_cnts['C2']})", "archc", 3),
        (f"C3 Circle ({om_cnts['C3']})", "archc", 4),
        ("R_LRX_lit (319b)", "ref", "rlrx_chips"),
        ("PCA_res_lit (319b)", "ref", "pca_chips"),
        ("B1_w13_raw (319b)", "ref", "b1_w13_chips"),
    ]
    fig_h = max(9.5, 2.05 * n_rows + 1.0)
    fig, axes = plt.subplots(n_rows, len(col_specs), figsize=(18.6, fig_h), constrained_layout=True)
    if n_rows == 1:
        axes = axes[None, :]

    for r_i, ti in enumerate(indices):
        obj = targets[ti]
        for c_i, (ctitle, ckind, ckey) in enumerate(col_specs):
            ax = axes[r_i, c_i]
            if ckind == "rgb":
                _draw_rgb_panel(ax, cache["rgb_chips"][ti], show_boxes=True)
            elif ckind == "archc":
                arr = cache["archc_chips"][ti, ckey, WG_BASE_IDX]
                pk = float(np.nanmax(arr)) if np.any(np.isfinite(arr)) else float("nan")
                vmax = max(pk, 1.15) if np.isfinite(pk) else 1.6
                _draw_archc_panel(ax, arr, vmin=1.0, vmax=vmax, show_contour=True, stamp_pk=True, badge_fs=6.5)
            else:
                arr = cache[ckey][ti]
                if not np.any(np.isfinite(arr)):
                    ax.set_facecolor("#F7FAFC")
                    ax.text(0.5, 0.5, "Ref HDF5\nnot present", ha="center", va="center", transform=ax.transAxes, fontsize=7.0, color="#718096")
                else:
                    pk = float(np.nanmax(arr))
                    bg = float(np.nanmedian(arr))
                    ax.imshow(arr, cmap="inferno", vmin=bg, vmax=max(pk, bg + 1e-6), extent=EXTENT_51, origin="upper")
                    _draw_crosshair(ax)
                    _stamp_peak(ax, pk, fontsize=6.5)

            if r_i == 0:
                ax.set_title(ctitle, fontsize=9.2, fontweight="bold")
            if c_i == 0:
                sat_mark = "*" if obj["is_sat_primary"] else ""
                ax.set_ylabel(f"{obj['id']}{sat_mark}", fontsize=9.5, fontweight="bold")
            ax.set_xticks([-20, 0, 20] if r_i == n_rows - 1 else [])
            ax.set_yticks([-20, 0, 20] if c_i == 0 else [])
            ax.tick_params(labelsize=7.0)

    fig.suptitle(sheet_title, fontsize=12.0, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# 5. MAIN ENTRY POINT
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce figG3 2D PSF evolution for all 19 verified objects (319-band HySpex)."
    )
    parser.add_argument(
        "--h5",
        type=Path,
        default=RAW_H5_PATH,
        help="Path to raw 487-band or pre-cleaned 319-band HySpex HDF5 cube.",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Force fresh GPU compute even if archC_19chips_psf_5guards_cache.npz already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PER_OBJECT_DIR.mkdir(parents=True, exist_ok=True)

    tee = TeeLogger(OUT_LOG_TXT)
    sys.stdout = tee
    try:
        print("=" * 100)
        print("Architecture C figG3 Reproduction Across All 19 Verified Objects (319-Band HySpex)")
        print("=" * 100)
        print(f"Output Directory : {OUT_DIR}")
        print(f"Cache File       : {CACHE_NPZ} (recompute={args.recompute})")

        targets = build_19object_registry()
        cache = compute_or_load_cache(args.h5, targets, recompute=args.recompute)

        # 1. Render 19 individual per-object figG3 figures
        t_plt = time.perf_counter()
        print("\n--- Rendering 19 Per-Object figG3 Figures ---")
        for i, obj in enumerate(targets):
            idx1 = i + 1
            out_png = PER_OBJECT_DIR / f"{idx1:02d}_{obj['id']}_figG3.png"
            vmax_used = plot_per_object_figG3(
                idx_1based=idx1,
                obj=obj,
                archc_obj=cache["archc_chips"][i],
                rgb_chip=cache["rgb_chips"][i],
                rlrx_chip=cache["rlrx_chips"][i],
                pca_chip=cache["pca_chips"][i],
                b1_w13_chip=cache["b1_w13_chips"][i],
                out_path=out_png,
            )
            print(f"  [{idx1:02d}/19] {out_png.name:22s} | top-block scale [1.00, {vmax_used:.2f}]")

        # 2. Render 3 cohort-grouped W_guard = BASELINE_W_GUARD cm overview sheets
        print(f"\n--- Rendering 3 Cohort-Grouped W_guard = {BASELINE_W_GUARD} cm Overview Sheets ---")
        cohort_sheets = [
            (
                f"Cohort A — Primary Dirt Grid T1–T9 (* = Saturated T2/T3) | W_guard = {BASELINE_W_GUARD} cm (319-Band HySpex)",
                [i for i, o in enumerate(targets) if o["cohort"] == "primary_dirt"],
                OUT_DIR / f"figG3_cohortA_primary_dirt_T1_T9_w{BASELINE_W_GUARD}.png",
            ),
            (
                f"Cohort B — Larger Dirt Objects L1–L5 | W_guard = {BASELINE_W_GUARD} cm (319-Band HySpex)",
                [i for i, o in enumerate(targets) if o["cohort"] == "larger_dirt"],
                OUT_DIR / f"figG3_cohortB_larger_dirt_L1_L5_w{BASELINE_W_GUARD}.png",
            ),
            (
                f"Cohort C — Brush Targets BC1 & BU1–BU4 | W_guard = {BASELINE_W_GUARD} cm (319-Band HySpex)",
                [i for i, o in enumerate(targets) if o["cohort"] == "brush"],
                OUT_DIR / f"figG3_cohortC_brush_BC1_BU1_BU4_w{BASELINE_W_GUARD}.png",
            ),
        ]
        for stitle, idxs, spath in cohort_sheets:
            plot_cohort_w25_sheet(stitle, idxs, targets, cache, spath)
            print(f"  Saved {spath.name} ({len(idxs)} rows x 9 cols)")

        print(f"\nPlotting time           : {time.perf_counter() - t_plt:.2f}s")
        print(f"Total wall-clock time   : {time.perf_counter() - t0:.2f}s")
        print(f"Saved runtime summary   : {OUT_LOG_TXT}")
    finally:
        sys.stdout = tee._terminal
        tee.close()


if __name__ == "__main__":
    main()
