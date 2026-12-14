"""
Read-Only Spectral & Spatial Diagnostic Inspector for Known Targets & Top 24 Unknowns
=====================================================================================
Generates a folder of 43 peak-score-ordered diagnostic inspection figures (200 DPI,
~12 x 8.5 in) covering:
  - 01_known_targets/ : 19 identified targets (T1-T9, L1-L5, BC1, BU1-BU4), ordered
                        high-to-low by peak raw B1_w13_fullbar score within match radius.
  - 02_lead_unknowns/ : 24 lead non-glint unknown candidates (U1-U24 from figB3 /
                        test_lead_candidate_table.csv), ordered high-to-low by peak
                        raw B1_w13_fullbar score.

Each figure anchors spectral extraction at the exact raw B1_w13_fullbar peak pixel
(r_pk, c_pk) and displays:
  - Row 1 Left  : 61 x 61 cm True-Color RGB chip with exact W_in=13 box, t_guard=5
                  outer guard box, and all 92 Regime C 1-px 4-bar annulus pixels.
  - Row 1 Right : 61 x 61 cm raw B1_w13_fullbar heatmap (inferno) with crosshair and
                  metric readout (Raw S_B1, Z_B1_raw, Vol_in, Vol_Omega, Z_RX, Z_PCA).
  - Row 2       : Full-width combined thin-line spectra across all 487 native HySpex
                  wavelengths (all 92 Omega pixels in steel blue + all 169 W_in pixels
                  in crimson), excluded-band shading (still plotting faint unmasked
                  reflectance shoulders), atmospheric/splice markers, and a diagnostic
                  corner readout strip.

Also exports:
  - detailed_target_views/index_summary.csv
  - detailed_target_views/band_spike_audit.csv

Strictly read-only on all HDF5 and CSV inputs; reads only tiny 41 x 41 chips from the
raw 487-band HySpex HDF5 cube (never loads the full hyperspectral cube).
"""

from __future__ import annotations

import csv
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

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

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
from stepA_fullstrip_w13_and_target_audit import (
    EXISTING_FULLSTRIP_H5,
    FULL_STRIP_WIDTH,
    H5_PATH,
    OUT_ROC_DIR,
    OUT_W13_H5,
    T_GUARD,
    W_GUARD_NEW,
    W_IN_NEW,
    W_OUT_NEW,
    build_4bar_stencil,
    build_dense_square_stencil,
    build_object_registry,
    inspect_h5_metadata,
    resolve_regime_nbar,
)
from stepB_fullstrip_roc_and_test_lead_package import (
    CONSENSUS_MATCH_HALF_PX,
    OUT_CSV as CANDIDATE_CSV,
    SAT_REFL_THRESH,
    build_cohorts_and_masks,
)


# =============================================================================
# TOP-OF-FILE CONFIGURATION
# =============================================================================
OUT_DIR = OUT_ROC_DIR / "detailed_target_views"
OUT_KNOWN_DIR = OUT_DIR / "01_known_targets"
OUT_UNKNOWN_DIR = OUT_DIR / "02_lead_unknowns"
OUT_INDEX_CSV = OUT_DIR / "index_summary.csv"
OUT_SPIKE_CSV = OUT_DIR / "band_spike_audit.csv"

# Plotting controls
FIG_SIZE = (12.2, 8.6)
FIG_DPI = 200
SHOW_MEDIANS = False          # Toggle bold dashed median lines (False keeps raw clustering clear)
CHIP_HALF_PX = 30             # 61 x 61 px = 61 x 61 cm display chip
RAW_READ_HALF_PX = 20         # 41 x 41 px raw 487-band HDF5 slab read (covers +/-12 bar + margin)
UNKNOWN_PEAK_SEARCH_HW = 6    # Matches stepB Z_B1_raw local-max half-width (+/-6 px)
HM_VMIN = 0.40

# Residual atmospheric & sensor diagnostic trouble zones (nm)
TROUBLE_LINES_NM: list[tuple[float, str]] = [
    (760.0, "O2-A\n760"),
    (940.0, "H2O\n940"),
    (1130.0, "H2O\n1130"),
]
TROUBLE_SPANS_NM: list[tuple[float, float, str]] = [
    (970.0, 1000.0, "VNIR/SWIR\n970–1000"),
    (2350.0, 2500.0, "SWIR tail\n2350–2500"),
]


# =============================================================================
# WAVELENGTH & STENCIL HELPERS
# =============================================================================
def resolve_native_wavelengths_nm(h5_raw_path: Path, meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Resolve the exact native 487-band wavelength vector (nm) and 416-band boolean mask
    from `meta` or the raw HySpex HDF5 file, verifying exact agreement with
    `meta['wl_kept']` and `meta['keep_band']`. Fails fast if not found.
    """
    keep_band = np.asarray(meta["keep_band"], dtype=bool)
    wl_kept = np.asarray(meta["wl_kept"], dtype=np.float64)
    n_native = int(keep_band.size)

    def _check_candidate(arr_like) -> np.ndarray | None:
        arr = np.asarray(arr_like)
        if arr.ndim != 1 or arr.size != n_native or not np.issubdtype(arr.dtype, np.number):
            return None
        cand = arr.astype(np.float64)
        if np.allclose(cand[keep_band], wl_kept, rtol=1e-4, atol=0.5):
            return cand
        if np.allclose(cand[keep_band] * 1000.0, wl_kept, rtol=1e-4, atol=0.5):
            return cand * 1000.0
        return None

    # 1) Check metadata dictionary returned by inspect_h5_metadata
    for val in meta.values():
        matched = _check_candidate(val)
        if matched is not None:
            return matched, keep_band

    # 2) Inspect datasets and attributes inside the raw HDF5 file (read-only)
    found: list[np.ndarray] = []
    with h5py.File(h5_raw_path, "r") as hf:
        def _visitor(name: str, obj) -> None:
            if found:
                return
            if isinstance(obj, h5py.Dataset) and obj.ndim == 1 and obj.shape[0] == n_native:
                m = _check_candidate(obj[:])
                if m is not None:
                    found.append(m)
                    return
            for aval in obj.attrs.values():
                m = _check_candidate(aval)
                if m is not None:
                    found.append(m)
                    return

        for aval in hf.attrs.values():
            m = _check_candidate(aval)
            if m is not None:
                found.append(m)
                break
        if not found:
            hf.visititems(_visitor)

    if not found:
        raise RuntimeError(
            f"Could not locate native {n_native}-band wavelength vector matching retained "
            f"{wl_kept.size}-band wavelengths in {h5_raw_path}."
        )
    return found[0], keep_band


def build_w13_regime_c_stencils() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return verified W_in=13 dense square (169 px) and Regime C 1-px 4-bar (92 px) stencils."""
    dr_in, dc_in = build_dense_square_stencil(W_IN_NEW)
    nb_c, l_bar, _ = resolve_regime_nbar(W_IN_NEW, "C")
    dr_om, dc_om = build_4bar_stencil(W_IN_NEW, nb_c, bar_thickness=1)
    if (
        dr_in.size != 169
        or nb_c != 23
        or l_bar != W_GUARD_NEW
        or dr_om.size != 92
    ):
        raise AssertionError(
            f"Unexpected W_in=13 Regime C geometry: |W_in|={dr_in.size}, "
            f"n_bar={nb_c}, L={l_bar}, |Omega|={dr_om.size}"
        )
    return dr_in, dc_in, dr_om, dc_om


def find_excluded_wavelength_intervals(
    wl_all: np.ndarray, keep_band: np.ndarray
) -> list[tuple[float, float]]:
    """Return contiguous (wl_lo, wl_hi) intervals for all excluded bands (~keep_band)."""
    excl_idx = np.flatnonzero(~keep_band)
    if excl_idx.size == 0:
        return []
    breaks = np.where(np.diff(excl_idx) > 1)[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, excl_idx.size - 1]
    intervals: list[tuple[float, float]] = []
    for s, e in zip(starts, ends):
        i0 = int(excl_idx[s])
        i1 = int(excl_idx[e])
        lo = float(wl_all[i0])
        hi = float(wl_all[i1])
        # Extend half-band width on edges so single excluded bands remain visible
        if i0 == i1:
            half_w = 2.0
            lo -= half_w
            hi += half_w
        intervals.append((lo, hi))
    return intervals


def classify_wavelength_zone(wl_nm: float) -> str:
    """Tag a retained wavelength with its nearest known atmospheric/sensor trouble zone."""
    if abs(wl_nm - 760.0) <= 12.0:
        return "O2-A (~760 nm)"
    if abs(wl_nm - 940.0) <= 20.0:
        return "H2O (~940 nm)"
    if 965.0 <= wl_nm <= 1005.0:
        return "VNIR/SWIR splice (970-1000 nm)"
    if abs(wl_nm - 1130.0) <= 22.0:
        return "H2O (~1130 nm)"
    if 1310.0 <= wl_nm <= 1490.0:
        return "H2O 1400 nm shoulder"
    if 1760.0 <= wl_nm <= 1990.0:
        return "H2O 1900 nm shoulder"
    if wl_nm >= 2350.0:
        return "SWIR low-SNR tail (>=2350 nm)"
    if wl_nm <= 435.0:
        return "Blue VNIR edge (<=435 nm)"
    return "Clean window"


# =============================================================================
# OBJECT SELECTION & PEAK ANCHORING
# =============================================================================
def load_top24_unknowns_from_csv(csv_path: Path) -> list[dict]:
    """Read exact U1..U24 non-glint unknown candidates from test_lead_candidate_table.csv."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Candidate CSV not found: {csv_path}")
    target_ids = {f"U{i}" for i in range(1, 25)}
    found: dict[str, dict] = {}
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row["ID"].strip()
            if cid in target_ids:
                found[cid] = {
                    "id": cid,
                    "status": row["Status"].strip(),
                    "zone": row["Zone"].strip(),
                    "tier": row["Tier"].strip(),
                    "user_xy": (int(row["User_x"]), int(row["User_y"])),
                    "h5_rc": (int(row["H5_r"]), int(row["H5_c"])),
                    "area_px": int(row["Area_px"]),
                    "in_shadow": row["In_Shadow"].strip().lower() == "true",
                    "consensus_b1_rx": row["Consensus_B1_RX"].strip().lower() == "true",
                }
    ordered = [found[f"U{i}"] for i in range(1, 25) if f"U{i}" in found]
    if len(ordered) != 24:
        missing = [f"U{i}" for i in range(1, 25) if f"U{i}" not in found]
        raise RuntimeError(f"Expected 24 lead unknowns U1-U24 in {csv_path}, missing: {missing}")
    return ordered


def find_raw_b1_peak(
    b1_raw: np.ndarray,
    swath_w13: np.ndarray,
    cat_r: int,
    cat_c: int,
    radius_px: int,
    circular: bool,
    obj_id: str,
) -> tuple[float, int, int]:
    """Locate exact peak pixel (r_pk, c_pk) of raw B1_w13_fullbar within search neighborhood."""
    H, W = b1_raw.shape
    r0, r1 = max(0, cat_r - radius_px), min(H, cat_r + radius_px + 1)
    c0, c1 = max(0, cat_c - radius_px), min(W, cat_c + radius_px + 1)
    patch = b1_raw[r0:r1, c0:c1]
    ok = swath_w13[r0:r1, c0:c1] & np.isfinite(patch)
    if circular:
        yy, xx = np.ogrid[r0 - cat_r : r1 - cat_r, c0 - cat_c : c1 - cat_c]
        ok &= (yy * yy + xx * xx) <= (radius_px * radius_px)
    if not np.any(ok):
        raise RuntimeError(
            f"Object '{obj_id}' at ({cat_r},{cat_c}) has zero finite swath_eroded_w13 pixels "
            f"within radius {radius_px} px."
        )
    masked = np.where(ok, patch, -np.inf)
    flat_i = int(np.argmax(masked))
    dr, dc = divmod(flat_i, patch.shape[1])
    return float(masked[dr, dc]), r0 + dr, c0 + dc


def local_max_in_box(arr: np.ndarray, hr: int, hc: int, hw: int) -> float:
    """Return local maximum of finite values inside [hr-hw:hr+hw+1, hc-hw:hc+hw+1]."""
    H, W = arr.shape
    sub = arr[max(0, hr - hw) : min(H, hr + hw + 1), max(0, hc - hw) : min(W, hc + hw + 1)]
    if not np.any(np.isfinite(sub)):
        return float("nan")
    return float(np.nanmax(sub))


def local_max_in_circle(arr: np.ndarray, hr: int, hc: int, radius_px: int) -> float:
    """Return local maximum of finite values inside circular match radius."""
    H, W = arr.shape
    r0, r1 = max(0, hr - radius_px), min(H, hr + radius_px + 1)
    c0, c1 = max(0, hc - radius_px), min(W, hc + radius_px + 1)
    yy, xx = np.ogrid[r0 - hr : r1 - hr, c0 - hc : c1 - hc]
    circ = (yy * yy + xx * xx) <= (radius_px * radius_px)
    sub = arr[r0:r1, c0:c1]
    ok = circ & np.isfinite(sub)
    if not np.any(ok):
        return float("nan")
    return float(np.max(sub[ok]))


# =============================================================================
# RAW 487-BAND CHIP EXTRACTION & SPECTRAL DIAGNOSTICS
# =============================================================================
def extract_487band_win_omega_spectra(
    ds_refl,
    full_h: int,
    full_w: int,
    fill_val: float,
    keep_band: np.ndarray,
    r_pk: int,
    c_pk: int,
    dr_in: np.ndarray,
    dc_in: np.ndarray,
    dr_om: np.ndarray,
    dc_om: np.ndarray,
) -> dict:
    """
    Read a tiny 41 x 41 chip across all 487 native bands from the open raw HySpex HDF5
    dataset, convert fill values (-1.0) to NaN, and extract all valid W_in (up to 169)
    and Omega (up to 92) spectra plus saturation, negative-reflectance, and retained-band
    divergence diagnostics.
    """
    r0 = max(0, r_pk - RAW_READ_HALF_PX)
    r1 = min(full_h, r_pk + RAW_READ_HALF_PX + 1)
    c0 = max(0, c_pk - RAW_READ_HALF_PX)
    c1 = min(full_w, c_pk + RAW_READ_HALF_PX + 1)

    slab = np.asarray(ds_refl[0, :, r0:r1, c0:c1], dtype=np.float32)  # (487, h, w)
    # Replace fill value (-1.0) and non-finite entries with NaN (never mask negative refl > fill)
    bad = (~np.isfinite(slab)) | (slab == fill_val)
    slab = np.where(bad, np.nan, slab)

    lr = r_pk - r0
    lc = c_pk - c0
    sh, sw = slab.shape[1], slab.shape[2]

    def _gather(dr: np.ndarray, dc: np.ndarray) -> np.ndarray:
        rr = lr + dr
        cc = lc + dc
        inb = (rr >= 0) & (rr < sh) & (cc >= 0) & (cc < sw)
        rr = rr[inb]
        cc = cc[inb]
        pix = slab[:, rr, cc].T  # (M, 487)
        # Keep pixels that are valid (non-NaN) across all 416 retained bands
        valid_px = np.all(np.isfinite(pix[:, keep_band]), axis=1)
        return pix[valid_px]

    win_specs = _gather(dr_in, dc_in)   # (n_win, 487)
    om_specs = _gather(dr_om, dc_om)    # (n_om, 487)
    if win_specs.shape[0] == 0 or om_specs.shape[0] == 0:
        raise RuntimeError(
            f"Zero valid spectra at peak ({r_pk},{c_pk}): n_win={win_specs.shape[0]}, n_om={om_specs.shape[0]}"
        )

    win_ret = win_specs[:, keep_band]
    om_ret = om_specs[:, keep_band]

    sat_win = int(np.sum(np.max(win_ret, axis=1) >= SAT_REFL_THRESH))
    sat_om = int(np.sum(np.max(om_ret, axis=1) >= SAT_REFL_THRESH))
    neg_win = int(np.sum(np.min(win_ret, axis=1) < 0.0))
    neg_om = int(np.sum(np.min(om_ret, axis=1) < 0.0))

    # Retained-band peak divergence: |max(W_in) - max(Omega)|
    max_win = np.max(win_ret, axis=0)
    max_om = np.max(om_ret, axis=0)
    signed_diff = max_win - max_om
    abs_diff = np.abs(signed_diff)

    return {
        "win_specs": win_specs,
        "om_specs": om_specs,
        "n_win": int(win_specs.shape[0]),
        "n_om": int(om_specs.shape[0]),
        "sat_win": sat_win,
        "sat_om": sat_om,
        "neg_win": neg_win,
        "neg_om": neg_om,
        "signed_diff_ret": signed_diff,
        "abs_diff_ret": abs_diff,
        "ret_min": float(min(np.min(win_ret), np.min(om_ret))),
        "ret_max": float(max(np.max(win_ret), np.max(om_ret))),
    }


# =============================================================================
# DIAGNOSTIC FIGURE RENDERER (2-ROW, 200 DPI)
# =============================================================================
def plot_diagnostic_figure(
    rec: dict,
    rank_idx: int,
    group_total: int,
    rgb_full: np.ndarray,
    b1_raw: np.ndarray,
    wl_all: np.ndarray,
    wl_kept: np.ndarray,
    excl_intervals: list[tuple[float, float]],
    dr_om: np.ndarray,
    dc_om: np.ndarray,
    spec_info: dict,
    top3_spikes: list[tuple[float, float]],
    out_path: Path,
) -> None:
    """Render 2-row spatial + full 487-band thin-line spectral diagnostic figure."""
    H, W, _ = rgb_full.shape
    r_pk, c_pk = rec["peak_rc"]
    cat_r, cat_c = rec["cat_rc"]
    offset_dr = cat_r - r_pk
    offset_dc = cat_c - c_pk
    has_offset = (offset_dr != 0) or (offset_dc != 0)

    y0, y1 = max(0, r_pk - CHIP_HALF_PX), min(H, r_pk + CHIP_HALF_PX + 1)
    x0, x1 = max(0, c_pk - CHIP_HALF_PX), min(W, c_pk + CHIP_HALF_PX + 1)
    extent = [x0 - c_pk - 0.5, x1 - c_pk - 0.5, y1 - r_pk - 0.5, y0 - r_pk - 0.5]

    rgb_chip = rgb_full[y0:y1, x0:x1]
    b1_chip = b1_raw[y0:y1, x0:x1]

    fig = plt.figure(figsize=FIG_SIZE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.15], hspace=0.28, wspace=0.20)
    ax_rgb = fig.add_subplot(gs[0, 0])
    ax_hm = fig.add_subplot(gs[0, 1])
    ax_sp = fig.add_subplot(gs[1, :])

    # -------------------------------------------------------------------------
    # Row 1 Left: 61 x 61 cm True-Color RGB Chip + W_in / t_guard / Omega
    # -------------------------------------------------------------------------
    ax_rgb.imshow(rgb_chip, extent=extent, interpolation="nearest")

    # Exact W_in = 13x13 box ([-6.5, +6.5]) and t_guard = 5 outer box ([-11.5, +11.5])
    ax_rgb.add_patch(
        Rectangle(
            (-W_IN_NEW / 2.0, -W_IN_NEW / 2.0), W_IN_NEW, W_IN_NEW,
            fill=False, edgecolor="#DC143C", lw=1.6, zorder=5,
        )
    )
    ax_rgb.add_patch(
        Rectangle(
            (-W_GUARD_NEW / 2.0, -W_GUARD_NEW / 2.0), W_GUARD_NEW, W_GUARD_NEW,
            fill=False, edgecolor="#E0E0E0", lw=1.15, ls="--", zorder=4,
        )
    )
    # All 92 pixels of the 1-px 4-bar annulus Omega
    ax_rgb.scatter(
        dc_om, dr_om, s=9.5, c="#00BFFF", marker="o", edgecolors="none", alpha=0.92, zorder=6
    )
    # Peak crosshair
    ax_rgb.axhline(0.0, color="#FFFFFF", lw=0.65, ls=":", alpha=0.75, zorder=5)
    ax_rgb.axvline(0.0, color="#FFFFFF", lw=0.65, ls=":", alpha=0.75, zorder=5)
    if has_offset:
        ax_rgb.scatter(
            [offset_dc], [offset_dr], s=65, marker="+", c="#FFD600", lw=1.6, zorder=7
        )

    rgb_handles = [
        Line2D([0], [0], color="#DC143C", lw=1.6, label=f"W_in ({W_IN_NEW}×{W_IN_NEW}, 169 px)"),
        Line2D([0], [0], color="#E0E0E0", lw=1.2, ls="--", label=f"t_guard={T_GUARD} ({W_GUARD_NEW}×{W_GUARD_NEW})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#00BFFF", ms=5.0, lw=0, label="Ω 4-bar (92 px)"),
    ]
    if has_offset:
        rgb_handles.append(
            Line2D([0], [0], marker="+", color="w", markeredgecolor="#FFD600", ms=7.0, mew=1.6, lw=0, label="Catalog ctr")
        )
    ax_rgb.legend(
        handles=rgb_handles, loc="lower left", fontsize=7.0, framealpha=0.78,
        facecolor="#1E1E1E", edgecolor="0.4", labelcolor="white", ncol=2,
    )
    ax_rgb.set_xlim(-CHIP_HALF_PX - 0.5, CHIP_HALF_PX + 0.5)
    ax_rgb.set_ylim(CHIP_HALF_PX + 0.5, -CHIP_HALF_PX - 0.5)
    ax_rgb.set_xticks([-30, -15, 0, 15, 30])
    ax_rgb.set_yticks([-30, -15, 0, 15, 30])
    ax_rgb.set_xlabel("Cross-track offset Δc (cm)", fontsize=8.5)
    ax_rgb.set_ylabel("Along-track offset Δr (cm)", fontsize=8.5)
    ax_rgb.set_title("True-Color RGB (61×61 cm) + Stencil Footprint", fontsize=9.8, fontweight="bold")
    ax_rgb.tick_params(labelsize=8.0)

    # -------------------------------------------------------------------------
    # Row 1 Right: 61 x 61 cm Raw B1_w13_fullbar Heatmap (inferno)
    # -------------------------------------------------------------------------
    raw_pk = rec["raw_s_b1"]
    hm_vmax = max(2.0, raw_pk * 1.05)
    cmap_inf = plt.get_cmap("inferno").copy()
    cmap_inf.set_bad(color="#2B2B2B")
    im = ax_hm.imshow(
        b1_chip, extent=extent, cmap=cmap_inf, vmin=HM_VMIN, vmax=hm_vmax, interpolation="nearest"
    )
    ax_hm.axhline(0.0, color="#00E5FF", lw=0.85, ls="--", alpha=0.85, zorder=5)
    ax_hm.axvline(0.0, color="#00E5FF", lw=0.85, ls="--", alpha=0.85, zorder=5)
    if has_offset:
        ax_hm.scatter(
            [offset_dc], [offset_dr], s=65, marker="+", c="#00E676", lw=1.6, zorder=7
        )

    cb = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.03)
    cb.set_label("Raw $S_{B1}$ (B1_w13_fullbar)", fontsize=8.2)
    cb.ax.tick_params(labelsize=7.6)

    ann_text = (
        f"Raw S_B1   = {raw_pk:.3f}\n"
        f"Z_B1_raw   = {rec['z_b1_raw']:.2f}\n"
        f"Vol_in     = {rec['vol_in']:.3e}\n"
        f"Vol_Omega  = {rec['vol_omega']:.3e}\n"
        f"Z_RX (loc) = {rec['z_rx']:.2f}\n"
        f"Z_PCA(loc) = {rec['z_pca']:.2f}"
    )
    ax_hm.text(
        0.025, 0.975, ann_text, transform=ax_hm.transAxes,
        va="top", ha="left", fontsize=7.6, family="monospace", color="white",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="black", alpha=0.72, edgecolor="0.5"),
        zorder=8,
    )
    ax_hm.set_xlim(-CHIP_HALF_PX - 0.5, CHIP_HALF_PX + 0.5)
    ax_hm.set_ylim(CHIP_HALF_PX + 0.5, -CHIP_HALF_PX - 0.5)
    ax_hm.set_xticks([-30, -15, 0, 15, 30])
    ax_hm.set_yticks([-30, -15, 0, 15, 30])
    ax_hm.set_xlabel("Cross-track offset Δc (cm)", fontsize=8.5)
    ax_hm.set_ylabel("Along-track offset Δr (cm)", fontsize=8.5)
    ax_hm.set_title("Raw Metric Heatmap (B1_w13_fullbar)", fontsize=9.8, fontweight="bold")
    ax_hm.tick_params(labelsize=8.0)

    # -------------------------------------------------------------------------
    # Row 2: Full-Width Combined Thin-Line Spectra (All Stored HySpex Bands)
    # -------------------------------------------------------------------------
    n_native = int(wl_all.size)
    n_ret = int(wl_kept.size)
    n_excl = n_native - n_ret
    shade_intervals = excl_intervals if excl_intervals else list(EXCLUDED_WINDOWS_NM)
    excl_lbl = (
        f"Excluded bands ({n_excl}/{n_native})"
        if n_excl > 0
        else "Excluded windows (pre-pruned in H5)"
    )

    # 1) Shade excluded atmospheric/splice windows in light gray
    for idx_ex, (lo_nm, hi_nm) in enumerate(shade_intervals):
        ax_sp.axvspan(
            lo_nm, hi_nm, color="0.72", alpha=0.22, zorder=0,
            label=excl_lbl if idx_ex == 0 else None,
        )

    # 2) Subtle reference lines at y = 0.0 and y = 1.0
    ax_sp.axhline(0.0, color="0.35", ls="--", lw=0.85, alpha=0.65, zorder=1)
    ax_sp.axhline(1.0, color="0.35", ls="--", lw=0.85, alpha=0.65, zorder=1)

    # 3) Plot all Omega pixels first (steel blue), then all W_in pixels on top (crimson),
    #    breaking lines across wavelength gaps (> 15 nm) if bands were pre-pruned in HDF5.
    om_specs = spec_info["om_specs"]
    win_specs = spec_info["win_specs"]
    gap_splits = np.where(np.diff(wl_all) > 15.0)[0] + 1
    wl_segs = np.split(np.arange(n_native), gap_splits)
    for seg_idx in wl_segs:
        if seg_idx.size == 0:
            continue
        ax_sp.plot(wl_all[seg_idx], om_specs[:, seg_idx].T, color="#1f77b4", lw=0.45, alpha=0.22, zorder=2)
        ax_sp.plot(wl_all[seg_idx], win_specs[:, seg_idx].T, color="#d62728", lw=0.45, alpha=0.18, zorder=3)

    if SHOW_MEDIANS:
        om_med = np.nanmedian(om_specs, axis=0)
        win_med = np.nanmedian(win_specs, axis=0)
        for seg_idx in wl_segs:
            if seg_idx.size == 0:
                continue
            ax_sp.plot(wl_all[seg_idx], om_med[seg_idx], color="#0b4f82", lw=1.7, ls="--", zorder=5)
            ax_sp.plot(wl_all[seg_idx], win_med[seg_idx], color="#8b0000", lw=1.7, ls="--", zorder=6)

    # 4) Set y-limits from retained bands so atmospheric spikes do not compress signal
    y_lo = max(-0.25, min(-0.04, spec_info["ret_min"] - 0.03))
    y_hi = min(1.25, max(1.06, spec_info["ret_max"] * 1.08))
    ax_sp.set_xlim(float(wl_all[0]) - 10.0, float(wl_all[-1]) + 10.0)
    ax_sp.set_ylim(y_lo, y_hi)

    # 5) Subtle vertical dotted markers at residual atmospheric / splice trouble zones
    y_lbl = y_hi - 0.02 * (y_hi - y_lo)
    for w_nm, lbl in TROUBLE_LINES_NM:
        ax_sp.axvline(w_nm, color="#555555", ls=":", lw=0.95, alpha=0.75, zorder=4)
        ax_sp.text(
            w_nm + 4.0, y_lbl, lbl, fontsize=6.6, color="#333333", va="top", ha="left",
            alpha=0.88, zorder=7,
        )
    for w0, w1, lbl in TROUBLE_SPANS_NM:
        ax_sp.axvline(w0, color="#6A1B9A", ls=":", lw=0.9, alpha=0.7, zorder=4)
        ax_sp.axvline(w1, color="#6A1B9A", ls=":", lw=0.9, alpha=0.7, zorder=4)
        ax_sp.text(
            0.5 * (w0 + w1), y_lbl, lbl, fontsize=6.5, color="#4A148C", va="top", ha="center",
            alpha=0.88, zorder=7,
        )

    # Highlight top-3 retained-band divergence wavelengths along top edge
    for sp_wl, _ in top3_spikes:
        ax_sp.scatter(
            [sp_wl], [y_hi - 0.008 * (y_hi - y_lo)], marker="v", s=26,
            color="#FF6F00", edgecolor="black", lw=0.5, zorder=8,
        )

    # Legend (clean proxy handles so alpha is readable)
    sp_handles = [
        Line2D([0], [0], color="#d62728", lw=1.4, label=f"W_in pixels (n={spec_info['n_win']}/169)"),
        Line2D([0], [0], color="#1f77b4", lw=1.4, label=f"Ω 4-bar pixels (n={spec_info['n_om']}/92)"),
        Rectangle((0, 0), 1, 1, facecolor="0.72", alpha=0.35, edgecolor="none", label=excl_lbl),
        Line2D([0], [0], marker="v", color="w", markerfacecolor="#FF6F00", markeredgecolor="black", ms=5.5, lw=0, label="Top-3 |Δmax| retained bands"),
    ]
    if SHOW_MEDIANS:
        sp_handles.append(Line2D([0], [0], color="0.2", lw=1.5, ls="--", label="Group medians"))
    ax_sp.legend(handles=sp_handles, loc="upper left", fontsize=7.6, framealpha=0.90, ncol=2)

    # Compact diagnostic readout strip in upper-right corner
    spike_str = ", ".join(f"{w:.0f}nm ({d:+.3f})" for w, d in top3_spikes)
    diag_text = (
        f"Sat (≥0.995): W_in={spec_info['sat_win']}/{spec_info['n_win']} | Ω={spec_info['sat_om']}/{spec_info['n_om']}\n"
        f"Neg (<0.000): W_in={spec_info['neg_win']}/{spec_info['n_win']} | Ω={spec_info['neg_om']}/{spec_info['n_om']}\n"
        f"Top-3 |max(W_in)-max(Ω)| ({n_ret} ret): {spike_str}"
    )
    ax_sp.text(
        0.992, 0.965, diag_text, transform=ax_sp.transAxes,
        va="top", ha="right", fontsize=7.4, family="monospace", color="#111111",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFDE7", alpha=0.90, edgecolor="#BDBDBD"),
        zorder=9,
    )

    ax_sp.grid(True, alpha=0.22)
    ax_sp.set_xlabel(f"Wavelength (nm) — All {n_native} Native HySpex Bands (Gray = Excluded {n_excl} Bands)", fontsize=8.8)
    ax_sp.set_ylabel("Surface Reflectance", fontsize=8.8)
    ax_sp.set_title(
        f"Combined Pixel Spectra at Peak (r={r_pk}, c={c_pk}): All {spec_info['n_win']} W_in + {spec_info['n_om']} Ω Pixels",
        fontsize=9.8, fontweight="bold",
    )
    ax_sp.tick_params(labelsize=8.0)

    # Super-title
    ux_pk = r_pk
    uy_pk = (FULL_STRIP_WIDTH - 1) - c_pk
    off_str = f" | cat offset=({offset_dr:+d},{offset_dc:+d}) px" if has_offset else ""
    fig.suptitle(
        f"[{rank_idx:02d}/{group_total:02d}] {rec['id']} ({rec['label']}) | "
        f"Peak H5({r_pk},{c_pk}) User({ux_pk},{uy_pk}){off_str} | Raw S_B1={raw_pk:.3f}",
        fontsize=11.4, fontweight="bold", y=0.985,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
def main() -> None:
    t0_all = time.perf_counter()
    print("=" * 108)
    print("Read-Only Spectral & Spatial Diagnostic Inspector (19 Known Targets + 24 Lead Unknowns = 43 Figures)")
    print("=" * 108)

    for req_p in (H5_PATH, OUT_W13_H5, EXISTING_FULLSTRIP_H5, CANDIDATE_CSV):
        if not req_p.exists():
            raise FileNotFoundError(f"Required input file not found: {req_p}")

    # 1. Inspect metadata, native 487 wavelengths, and W_in=13 Regime C stencils
    meta = inspect_h5_metadata(H5_PATH)
    wl_all, keep_band = resolve_native_wavelengths_nm(H5_PATH, meta)
    wl_kept = wl_all[keep_band]
    if wl_all.size < EXPECTED_CLEAN_BANDS or wl_kept.size != EXPECTED_CLEAN_BANDS:
        raise RuntimeError(
            f"Unexpected band counts: stored={wl_all.size} (expected >= {EXPECTED_CLEAN_BANDS}), "
            f"retained={wl_kept.size} (expected {EXPECTED_CLEAN_BANDS})."
        )
    excl_intervals = find_excluded_wavelength_intervals(wl_all, keep_band)
    dr_in, dc_in, dr_om, dc_om = build_w13_regime_c_stencils()
    full_h, full_w = int(meta["full_h"]), int(meta["full_w"])
    fill_val = float(meta["fillvalue"])
    print(
        f"Native bands: {wl_all.size} ({wl_all[0]:.1f}–{wl_all[-1]:.1f} nm) | "
        f"Retained: {wl_kept.size} | Excluded intervals: {len(excl_intervals)}"
    )

    # 2. Load precomputed 2D maps & RGB strictly read-only
    t_ld = time.perf_counter()
    with h5py.File(OUT_W13_H5, "r") as hf13:
        b1_raw = hf13["maps/B1_w13_fullbar"][:]
        vol_in_map = hf13["maps/V_raw_3em_w13"][:]
        vol_om_map = hf13["maps/Vol_Omega_w13_fullbar"][:]
        swath_w13 = hf13["masks/swath_eroded_w13"][:] == 1

    with h5py.File(EXISTING_FULLSTRIP_H5, "r") as hf_ref:
        rgb_full = hf_ref["masks/truecolor_rgb"][:]
        rx_lit = hf_ref["maps/R_LRX_lit"][:]
        pca_lit = hf_ref["maps/PCA_res_lit"][:]
        sat_bool = hf_ref["masks/saturation_mask"][:] == 1

    # Verify shape parity
    if b1_raw.shape != (full_h, full_w) or rgb_full.shape[:2] != (full_h, full_w):
        raise ValueError(f"Shape mismatch: b1_raw={b1_raw.shape}, rgb={rgb_full.shape}, raw=({full_h},{full_w})")

    # Build verified 19-object registry and global H0 standardization (matching stepB exactly)
    registry = build_object_registry(full_w)
    cohorts, _, _, h0_mask = build_cohorts_and_masks(registry, swath_w13)

    def _standardize_h0(arr: np.ndarray) -> np.ndarray:
        arr64 = arr.astype(np.float64, copy=False)
        ref = arr64[h0_mask & (~sat_bool) & np.isfinite(arr64)]
        med = float(np.median(ref))
        iqr = max(float(np.percentile(ref, 75.0) - np.percentile(ref, 25.0)), 1e-12)
        return ((arr64 - med) / iqr).astype(np.float32)

    z_b1_raw = _standardize_h0(b1_raw)
    z_rx = _standardize_h0(rx_lit)
    z_pca = _standardize_h0(pca_lit)
    print(f"Loaded HDF5 maps & standardized global Z-scores in {time.perf_counter() - t_ld:.2f}s")

    # 3. Assemble 19 known targets & 24 lead unknowns anchored at exact raw B1_w13_fullbar peaks
    known_records: list[dict] = []
    for rec in cohorts["N19_All_Identified"]:
        cat_r, cat_c = rec["h5_rc"]
        mrad = int(rec["match_radius_px"])
        raw_pk, r_pk, c_pk = find_raw_b1_peak(
            b1_raw, swath_w13, cat_r, cat_c, radius_px=mrad, circular=True, obj_id=rec["id"]
        )
        known_records.append({
            "category": "01_known_targets",
            "id": rec["id"],
            "label": rec["desc"],
            "cat_rc": (cat_r, cat_c),
            "peak_rc": (r_pk, c_pk),
            "raw_s_b1": raw_pk,
            "z_b1_raw": float(z_b1_raw[r_pk, c_pk]),
            "vol_in": float(vol_in_map[r_pk, c_pk]),
            "vol_omega": float(vol_om_map[r_pk, c_pk]),
            "z_rx": local_max_in_circle(z_rx, cat_r, cat_c, mrad),
            "z_pca": local_max_in_circle(z_pca, cat_r, cat_c, mrad),
        })
    known_records.sort(key=lambda d: d["raw_s_b1"], reverse=True)

    unk_csv_list = load_top24_unknowns_from_csv(CANDIDATE_CSV)
    unknown_records: list[dict] = []
    for u in unk_csv_list:
        cat_r, cat_c = u["h5_rc"]
        raw_pk, r_pk, c_pk = find_raw_b1_peak(
            b1_raw, swath_w13, cat_r, cat_c,
            radius_px=UNKNOWN_PEAK_SEARCH_HW, circular=False, obj_id=u["id"],
        )
        flags = [f"T{u['tier']}", u["zone"].replace("_Brush", " Br").replace("Central_Dirt", "Dirt")]
        if u["consensus_b1_rx"]:
            flags.append("B1+RX")
        if u["in_shadow"]:
            flags.append("Shadow")
        unknown_records.append({
            "category": "02_lead_unknowns",
            "id": u["id"],
            "label": " | ".join(flags),
            "cat_rc": (cat_r, cat_c),
            "peak_rc": (r_pk, c_pk),
            "raw_s_b1": raw_pk,
            "z_b1_raw": float(z_b1_raw[r_pk, c_pk]),
            "vol_in": float(vol_in_map[r_pk, c_pk]),
            "vol_omega": float(vol_om_map[r_pk, c_pk]),
            "z_rx": local_max_in_box(z_rx, r_pk, c_pk, CONSENSUS_MATCH_HALF_PX),
            "z_pca": local_max_in_box(z_pca, r_pk, c_pk, CONSENSUS_MATCH_HALF_PX),
        })
    unknown_records.sort(key=lambda d: d["raw_s_b1"], reverse=True)

    if len(known_records) != 19 or len(unknown_records) != 24:
        raise AssertionError(
            f"Expected 19 known + 24 unknown = 43 objects, got {len(known_records)} + {len(unknown_records)}"
        )

    # 4. Extract 487-band 41x41 chips (strictly read-only) & render all 43 figures
    OUT_KNOWN_DIR.mkdir(parents=True, exist_ok=True)
    OUT_UNKNOWN_DIR.mkdir(parents=True, exist_ok=True)

    index_rows: list[dict] = []
    n_ret = wl_kept.size
    band_top1_cnt = np.zeros(n_ret, dtype=np.int64)
    band_top3_cnt = np.zeros(n_ret, dtype=np.int64)
    band_top5_cnt = np.zeros(n_ret, dtype=np.int64)
    band_abs_sum = np.zeros(n_ret, dtype=np.float64)
    band_abs_max = np.zeros(n_ret, dtype=np.float64)
    band_signed_sum = np.zeros(n_ret, dtype=np.float64)
    band_top3_objs: list[list[str]] = [[] for _ in range(n_ret)]

    groups = [
        ("01_known_targets", OUT_KNOWN_DIR, known_records),
        ("02_lead_unknowns", OUT_UNKNOWN_DIR, unknown_records),
    ]

    with h5py.File(H5_PATH, "r") as hf_raw:
        ds_refl = hf_raw["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        if ds_refl.ndim != 4 or ds_refl.shape[1] != wl_all.size:
            raise ValueError(f"Expected 4D [T,{wl_all.size},H,W] reflectance cube, got {ds_refl.shape}")

        done_cnt = 0
        for gname, gdir, grecs in groups:
            gtot = len(grecs)
            print(f"\nGenerating {gtot} figures in {gname}/ ...")
            for rank_i, rec in enumerate(grecs, start=1):
                r_pk, c_pk = rec["peak_rc"]
                spec_info = extract_487band_win_omega_spectra(
                    ds_refl, full_h, full_w, fill_val, keep_band,
                    r_pk, c_pk, dr_in, dc_in, dr_om, dc_om,
                )

                abs_d = spec_info["abs_diff_ret"]
                sgn_d = spec_info["signed_diff_ret"]
                ord_b = np.argsort(-abs_d)

                band_top1_cnt[ord_b[0]] += 1
                for bi in ord_b[:3]:
                    band_top3_cnt[bi] += 1
                    band_top3_objs[bi].append(rec["id"])
                for bi in ord_b[:5]:
                    band_top5_cnt[bi] += 1
                band_abs_sum += abs_d
                band_abs_max = np.maximum(band_abs_max, abs_d)
                band_signed_sum += sgn_d

                top3_spikes = [(float(wl_kept[bi]), float(sgn_d[bi])) for bi in ord_b[:3]]
                fname = f"{rank_i:02d}_{rec['id']}_raw{rec['raw_s_b1']:.2f}.png"
                out_png = gdir / fname

                plot_diagnostic_figure(
                    rec=rec,
                    rank_idx=rank_i,
                    group_total=gtot,
                    rgb_full=rgb_full,
                    b1_raw=b1_raw,
                    wl_all=wl_all,
                    wl_kept=wl_kept,
                    excl_intervals=excl_intervals,
                    dr_om=dr_om,
                    dc_om=dc_om,
                    spec_info=spec_info,
                    top3_spikes=top3_spikes,
                    out_path=out_png,
                )

                cat_r, cat_c = rec["cat_rc"]
                index_rows.append({
                    "Folder": gname,
                    "Rank": rank_i,
                    "Filename": fname,
                    "ID": rec["id"],
                    "Label": rec["label"],
                    "Peak_H5_r": r_pk,
                    "Peak_H5_c": c_pk,
                    "Peak_User_x": r_pk,
                    "Peak_User_y": (full_w - 1) - c_pk,
                    "Cat_H5_r": cat_r,
                    "Cat_H5_c": cat_c,
                    "Cat_Offset_px": f"{np.hypot(r_pk - cat_r, c_pk - cat_c):.2f}",
                    "Raw_S_B1": f"{rec['raw_s_b1']:.4f}",
                    "Z_B1_raw": f"{rec['z_b1_raw']:.4f}",
                    "Vol_in": f"{rec['vol_in']:.6e}",
                    "Vol_Omega": f"{rec['vol_omega']:.6e}",
                    "Z_RX": f"{rec['z_rx']:.4f}" if np.isfinite(rec["z_rx"]) else "NaN",
                    "Z_PCA": f"{rec['z_pca']:.4f}" if np.isfinite(rec["z_pca"]) else "NaN",
                    "N_Win_Valid": spec_info["n_win"],
                    "N_Omega_Valid": spec_info["n_om"],
                    "Sat_Win": spec_info["sat_win"],
                    "Sat_Omega": spec_info["sat_om"],
                    "Neg_Win": spec_info["neg_win"],
                    "Neg_Omega": spec_info["neg_om"],
                    "Spike1_nm": f"{top3_spikes[0][0]:.2f}",
                    "Spike1_diff": f"{top3_spikes[0][1]:+.4f}",
                    "Spike2_nm": f"{top3_spikes[1][0]:.2f}",
                    "Spike2_diff": f"{top3_spikes[1][1]:+.4f}",
                    "Spike3_nm": f"{top3_spikes[2][0]:.2f}",
                    "Spike3_diff": f"{top3_spikes[2][1]:+.4f}",
                })

                done_cnt += 1
                if done_cnt % 10 == 0 or done_cnt == 43:
                    print(f"  Rendered {done_cnt:2d}/43 figures ({time.perf_counter() - t0_all:.1f}s elapsed)")

    # 5. Export index_summary.csv
    with open(OUT_INDEX_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(index_rows[0].keys()))
        w.writeheader()
        w.writerows(index_rows)

    # 6. Export band_spike_audit.csv (ordered by Top-3 frequency, then Top-1, then mean |diff|)
    n_total = len(index_rows)
    native_idx_kept = np.flatnonzero(keep_band)
    band_rows: list[dict] = []
    for bi in range(n_ret):
        wl_nm = float(wl_kept[bi])
        band_rows.append({
            "Retained_Band_Idx": bi,
            "Native_Band_Idx": int(native_idx_kept[bi]),
            "Wavelength_nm": f"{wl_nm:.2f}",
            "Zone_Tag": classify_wavelength_zone(wl_nm),
            "Top1_Count": int(band_top1_cnt[bi]),
            "Top3_Count": int(band_top3_cnt[bi]),
            "Top5_Count": int(band_top5_cnt[bi]),
            "Mean_Abs_Diff": f"{band_abs_sum[bi] / n_total:.5f}",
            "Max_Abs_Diff": f"{band_abs_max[bi]:.5f}",
            "Mean_Signed_Diff": f"{band_signed_sum[bi] / n_total:+.5f}",
            "Top3_Objects": ";".join(band_top3_objs[bi]),
            "_sort_key": (
                int(band_top3_cnt[bi]),
                int(band_top1_cnt[bi]),
                int(band_top5_cnt[bi]),
                float(band_abs_sum[bi] / n_total),
            ),
        })
    band_rows.sort(key=lambda d: d["_sort_key"], reverse=True)
    spike_fields = [k for k in band_rows[0].keys() if k != "_sort_key"]
    with open(OUT_SPIKE_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=spike_fields)
        w.writeheader()
        for r in band_rows:
            w.writerow({k: r[k] for k in spike_fields})

    print(f"\nCompleted 43 diagnostic figures in {time.perf_counter() - t0_all:.2f}s:")
    print(f"  Known targets (19) : {OUT_KNOWN_DIR}")
    print(f"  Lead unknowns (24) : {OUT_UNKNOWN_DIR}")
    print(f"  Index summary CSV  : {OUT_INDEX_CSV}")
    print(f"  Band spike audit   : {OUT_SPIKE_CSV}")


if __name__ == "__main__":
    main()
