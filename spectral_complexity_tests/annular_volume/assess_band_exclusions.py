"""
Step 1: Comprehensive Band-Exclusion Diagnostics & Compact Visual Review Sheets
===============================================================================
Strictly read-only script (< 15 s CPU) that reads ONLY tiny 25 x 25 slabs from the
raw 487-band HySpex HDF5 cube for:
  - All 43 evaluated objects (19 known targets + 24 lead unknowns) from index_summary.csv
  - Two flat calibration panels: P1_20pct at H5 (2712, 566) and P2_80pct at H5 (2733, 389)

Outputs saved to `archB1_roc_outputs/band_exclusion_assessment/`:
  - per_band_artifact_metrics.csv        : All 487 bands with P1/P2 SNR, 2nd-deriv roughness,
                                           smooth-baseline residual, Omega std, sat/neg counts,
                                           and known vs. unknown top-5 divergence counts.
  - sheet1a_known19_spectral_montage.png : 4 x 5 thin-line spectral montage of all 19 known targets.
  - sheet1b_unknown24_spectral_montage.png: 4 x 6 thin-line spectral montage of all 24 lead unknowns.
  - sheet2_zoomed_artifact_shoulders.png : 2 x 4 zoomed shoulder & calibration-panel SNR/roughness sheet.
"""

from __future__ import annotations

import csv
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
from matplotlib.lines import Line2D
import numpy as np
from scipy.ndimage import median_filter

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stepA_fullstrip_w13_and_target_audit import (
    H5_PATH,
    OUT_ROC_DIR,
    inspect_h5_metadata,
)
from plot_target_and_unknown_spectral_diagnostics import (
    OUT_INDEX_CSV,
    build_w13_regime_c_stencils,
    find_excluded_wavelength_intervals,
    resolve_native_wavelengths_nm,
)

# =============================================================================
# CONFIGURATION
# =============================================================================
ASSESS_DIR = OUT_ROC_DIR / "band_exclusion_assessment"
OUT_METRICS_CSV = ASSESS_DIR / "per_band_artifact_metrics.csv"
OUT_SHEET1A = ASSESS_DIR / "sheet1a_known19_spectral_montage.png"
OUT_SHEET1B = ASSESS_DIR / "sheet1b_unknown24_spectral_montage.png"
OUT_SHEET2 = ASSESS_DIR / "sheet2_zoomed_artifact_shoulders.png"

CAL_PANELS = {
    "P1_20pct": (2712, 566),
    "P2_80pct": (2733, 389),
}
SLAB_HALF_PX = 12   # 25 x 25 slab (exact outer extent of W_out = 25)
SAT_THRESH = 0.995


def load_index_summary(csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing index summary CSV: {csv_path}")
    rows: list[dict] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "folder": r["Folder"],
                "rank": int(r["Rank"]),
                "id": r["ID"],
                "label": r["Label"],
                "r_pk": int(r["Peak_H5_r"]),
                "c_pk": int(r["Peak_H5_c"]),
                "raw_s_b1": float(r["Raw_S_B1"]),
                "z_b1_raw": float(r["Z_B1_raw"]),
                "z_rx": float(r["Z_RX"]),
                "is_known": r["Folder"] == "01_known_targets",
            })
    if len(rows) != 43:
        raise RuntimeError(f"Expected 43 rows in {csv_path}, got {len(rows)}")
    return rows


def read_clean_slab(ds_refl, r_ctr: int, c_ctr: int, half_px: int, full_h: int, full_w: int, fill_val: float):
    r0, r1 = max(0, r_ctr - half_px), min(full_h, r_ctr + half_px + 1)
    c0, c1 = max(0, c_ctr - half_px), min(full_w, c_ctr + half_px + 1)
    slab = np.asarray(ds_refl[0, :, r0:r1, c0:c1], dtype=np.float32)
    bad = (~np.isfinite(slab)) | (slab == fill_val)
    slab = np.where(bad, np.nan, slab)
    return slab, r_ctr - r0, c_ctr - c0


def compute_cal_panel_stats(slab: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-band mean, spatial std, spatial SNR, 2nd-deriv roughness, and smooth residual."""
    # slab: (487, H, W)
    pix = slab.reshape(slab.shape[0], -1)  # (487, M)
    with np.errstate(all="ignore"):
        mean_r = np.nanmean(pix, axis=1).astype(np.float64)
        std_r = np.nanstd(pix, axis=1).astype(np.float64)
        snr = np.where(std_r > 1e-9, mean_r / std_r, np.nan)

    # Absolute 2nd finite difference |R[i-1] - 2*R[i] + R[i+1]|
    d2 = np.full_like(mean_r, np.nan)
    d2[1:-1] = np.abs(mean_r[:-2] - 2.0 * mean_r[1:-1] + mean_r[2:])

    # Residual from local 11-band median baseline (interpolated over NaNs for filter stability)
    fin = np.isfinite(mean_r)
    x_idx = np.arange(mean_r.size, dtype=np.float64)
    interp_r = np.interp(x_idx, x_idx[fin], mean_r[fin]) if np.any(fin) else np.zeros_like(mean_r)
    base = median_filter(interp_r, size=11, mode="nearest")
    resid = np.where(fin, mean_r - base, np.nan)

    return {
        "mean": mean_r,
        "std": std_r,
        "snr": snr,
        "d2": d2,
        "resid": resid,
    }


def plot_montage(
    records: list[dict],
    specs_list: list[tuple[np.ndarray, np.ndarray]],
    wl_all: np.ndarray,
    excl_intervals: list[tuple[float, float]],
    nrows: int,
    ncols: int,
    title: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.8, nrows * 2.55), sharex=True)
    axes_flat = axes.ravel()
    for idx, ax in enumerate(axes_flat):
        if idx >= len(records):
            ax.axis("off")
            continue
        rec = records[idx]
        win_sp, om_sp = specs_list[idx]
        for lo_nm, hi_nm in excl_intervals:
            ax.axvspan(lo_nm, hi_nm, color="0.72", alpha=0.25, zorder=0)
        ax.axhline(0.0, color="0.4", ls="--", lw=0.6, alpha=0.6)
        ax.axhline(1.0, color="0.4", ls="--", lw=0.6, alpha=0.6)
        # Subtle markers at 760, 940, 985, 1130, 2350
        for wm in (760.0, 940.0, 985.0, 1130.0, 2350.0):
            ax.axvline(wm, color="#6A1B9A", ls=":", lw=0.55, alpha=0.45)

        ax.plot(wl_all, om_sp.T, color="#1f77b4", lw=0.35, alpha=0.18, zorder=2)
        ax.plot(wl_all, win_sp.T, color="#d62728", lw=0.35, alpha=0.14, zorder=3)
        ax.set_xlim(400.0, 2510.0)
        ax.set_ylim(-0.08, 1.12)
        ax.set_title(
            f"#{rec['rank']:02d} {rec['id']} | S={rec['raw_s_b1']:.2f} Z={rec['z_b1_raw']:.1f} RX={rec['z_rx']:.0f}",
            fontsize=8.2, fontweight="bold", pad=2.0,
        )
        ax.tick_params(labelsize=6.8)
        if idx % ncols == 0:
            ax.set_ylabel("Refl", fontsize=7.2)
        if idx >= (nrows - 1) * ncols:
            ax.set_xlabel("Wavelength (nm)", fontsize=7.2)
        ax.grid(True, alpha=0.18)

    fig.suptitle(title, fontsize=12.0, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_zoomed_shoulders(
    wl_all: np.ndarray,
    keep_band: np.ndarray,
    excl_intervals: list[tuple[float, float]],
    cal_stats: dict[str, dict[str, np.ndarray]],
    win_p50: np.ndarray,
    win_p95: np.ndarray,
    om_p50: np.ndarray,
    om_p95: np.ndarray,
    om_std_p95: np.ndarray,
    out_path: Path,
) -> None:
    zoom_specs = [
        (400.0, 460.0, "1. Blue VNIR Edge (400–460 nm)", 10.0),
        (735.0, 785.0, "2. O2-A Notch (735–785 nm)", 10.0),
        (900.0, 1025.0, "3. H2O 940 nm + VNIR/SWIR Splice (900–1025 nm)", 10.0),
        (1085.0, 1190.0, "4. H2O 1130 nm Horn (1085–1190 nm)", 10.0),
        (1280.0, 1540.0, "5. H2O 1400 nm Shoulders (1280–1540 nm)", 20.0),
        (1730.0, 2050.0, "6. H2O 1900 nm Shoulders (1730–2050 nm)", 20.0),
        (2280.0, 2500.0, "7. SWIR Low-SNR Tail (2280–2500 nm)", 20.0),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(21.5, 10.5))
    axes_flat = axes.ravel()

    p1 = cal_stats["P1_20pct"]
    p2 = cal_stats["P2_80pct"]

    for i, (wlo, whi, title, xstep) in enumerate(zoom_specs):
        ax = axes_flat[i]
        m = (wl_all >= wlo) & (wl_all <= whi)

        # Shade current excluded bands
        for elo, ehi in excl_intervals:
            if ehi >= wlo and elo <= whi:
                ax.axvspan(max(elo, wlo), min(ehi, whi), color="0.72", alpha=0.28, zorder=0)

        # Pooled 43-object W_in & Omega P50–P95 bands
        ax.fill_between(wl_all[m], om_p50[m], om_p95[m], color="#1f77b4", alpha=0.22, label="43-obj Ω P50–P95")
        ax.fill_between(wl_all[m], win_p50[m], win_p95[m], color="#d62728", alpha=0.18, label="43-obj W_in P50–P95")
        ax.plot(wl_all[m], om_p50[m], color="#1f77b4", lw=1.0, ls="--")
        ax.plot(wl_all[m], win_p50[m], color="#d62728", lw=1.0, ls="--")

        # Calibration panels (flat reference targets!)
        ax.plot(wl_all[m], p1["mean"][m], color="#000000", lw=1.8, marker=".", ms=3.5, label="P1_20pct (flat panel)")
        ax.plot(wl_all[m], p2["mean"][m], color="#FF8F00", lw=1.8, marker=".", ms=3.5, label="P2_80pct (flat panel)")

        # Twin axis for P1/P2 spatial std (noise)
        ax2 = ax.twinx()
        ax2.plot(wl_all[m], p2["std"][m], color="#2E7D32", lw=1.0, ls=":", alpha=0.85, label="P2 spatial std")
        ax2.set_ylim(0.0, max(0.05, float(np.nanpercentile(p2["std"][m], 95)) * 1.4))
        ax2.tick_params(labelsize=6.5, colors="#2E7D32")
        if i in (3, 6):
            ax2.set_ylabel("P2 Spatial Std", fontsize=7.5, color="#2E7D32")

        # Set clean y-limits for reflectance
        ref_vals = np.concatenate([p1["mean"][m], p2["mean"][m], win_p95[m], om_p95[m]])
        ref_fin = ref_vals[np.isfinite(ref_vals)]
        if ref_fin.size > 0:
            ylo = max(-0.10, float(np.percentile(ref_fin, 1)) - 0.05)
            yhi = min(1.25, float(np.percentile(ref_fin, 99)) + 0.08)
            ax.set_ylim(ylo, yhi)

        # Vertical gridlines every 10 nm
        ax.set_xlim(wlo, whi)
        minor_ticks = np.arange(math.ceil(wlo / 10.0) * 10.0, whi + 0.1, 10.0)
        major_ticks = np.arange(math.ceil(wlo / xstep) * xstep, whi + 0.1, xstep)
        ax.set_xticks(major_ticks)
        ax.set_xticks(minor_ticks, minor=True)
        ax.grid(True, which="major", alpha=0.35, lw=0.8)
        ax.grid(True, which="minor", axis="x", alpha=0.22, ls=":", lw=0.6)
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.set_xlabel("Wavelength (nm)", fontsize=8.0)
        if i in (0, 4):
            ax.set_ylabel("Surface Reflectance", fontsize=8.2)
        ax.tick_params(labelsize=7.5)
        if i == 0:
            ax.legend(loc="upper left", fontsize=6.6, framealpha=0.88)

    # Panel 8: Full-spectrum Cal-Panel SNR & 2nd-derivative Roughness
    ax8 = axes_flat[7]
    for elo, ehi in excl_intervals:
        ax8.axvspan(elo, ehi, color="0.72", alpha=0.28, zorder=0)
    ax8.plot(wl_all, p1["snr"], color="#1565C0", lw=1.1, label="P1_20pct SNR")
    ax8.plot(wl_all, p2["snr"], color="#FF8F00", lw=1.1, label="P2_80pct SNR")
    ax8.axhline(20.0, color="#1565C0", ls="--", lw=0.8, alpha=0.7)
    ax8.set_xlim(400.0, 2500.0)
    ax8.set_ylim(0.0, min(180.0, float(np.nanpercentile(p2["snr"][keep_band], 98)) * 1.15))
    ax8.set_xlabel("Wavelength (nm)", fontsize=8.0)
    ax8.set_ylabel("Cal Panel Spatial SNR (mean/std)", fontsize=8.0, color="#1565C0")
    ax8.tick_params(labelsize=7.5)
    ax8.grid(True, alpha=0.25)

    ax8_r = ax8.twinx()
    ax8_r.plot(wl_all, p2["d2"], color="#C62828", lw=0.95, alpha=0.82, label="P2 |2nd deriv|")
    ax8_r.set_ylim(0.0, 0.08)
    ax8_r.set_ylabel("P2 |2nd Derivative| Roughness", fontsize=7.8, color="#C62828")
    ax8_r.tick_params(labelsize=7.0, colors="#C62828")
    ax8.set_title("8. Full-Spectrum Cal-Panel SNR & Roughness", fontsize=9.2, fontweight="bold")

    h1, l1 = ax8.get_legend_handles_labels()
    h2, l2 = ax8_r.get_legend_handles_labels()
    ax8.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.8, framealpha=0.88)

    fig.suptitle(
        "Zoomed Atmospheric & Sensor Artifact Shoulders (Flat Cal Panels P1/P2 + 43-Object Envelopes | Gray = Current 71 Excluded Bands)",
        fontsize=12.4, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


import math


def main() -> None:
    t0 = time.perf_counter()
    ASSESS_DIR.mkdir(parents=True, exist_ok=True)

    meta = inspect_h5_metadata(H5_PATH)
    wl_all, keep_band = resolve_native_wavelengths_nm(H5_PATH, meta)
    excl_intervals = find_excluded_wavelength_intervals(wl_all, keep_band)
    dr_in, dc_in, dr_om, dc_om = build_w13_regime_c_stencils()
    full_h, full_w = int(meta["full_h"]), int(meta["full_w"])
    fill_val = float(meta["fillvalue"])
    n_b = wl_all.size

    records = load_index_summary(OUT_INDEX_CSV)

    cal_stats: dict[str, dict[str, np.ndarray]] = {}
    known_recs: list[dict] = []
    known_specs: list[tuple[np.ndarray, np.ndarray]] = []
    unk_recs: list[dict] = []
    unk_specs: list[tuple[np.ndarray, np.ndarray]] = []

    all_win_stack: list[np.ndarray] = []
    all_om_stack: list[np.ndarray] = []
    om_std_per_obj = np.full((len(records), n_b), np.nan, dtype=np.float64)
    sat_cnt_known = np.zeros(n_b, dtype=np.int64)
    sat_cnt_unk = np.zeros(n_b, dtype=np.int64)
    neg_cnt_known = np.zeros(n_b, dtype=np.int64)
    neg_cnt_unk = np.zeros(n_b, dtype=np.int64)
    top5_known = np.zeros(n_b, dtype=np.int64)
    top5_unk = np.zeros(n_b, dtype=np.int64)

    with h5py.File(H5_PATH, "r") as hf:
        ds_refl = hf["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]

        # 1. Flat calibration panels (25x25 interior slabs)
        for pname, (pr, pc) in CAL_PANELS.items():
            slab, _, _ = read_clean_slab(ds_refl, pr, pc, SLAB_HALF_PX, full_h, full_w, fill_val)
            cal_stats[pname] = compute_cal_panel_stats(slab)

        # 2. All 43 evaluated objects (25x25 slabs centered at exact Peak_H5_r, Peak_H5_c)
        for oi, rec in enumerate(records):
            slab, lr, lc = read_clean_slab(ds_refl, rec["r_pk"], rec["c_pk"], SLAB_HALF_PX, full_h, full_w, fill_val)
            sh, sw = slab.shape[1], slab.shape[2]

            def _gather(dr, dc):
                rr, cc = lr + dr, lc + dc
                inb = (rr >= 0) & (rr < sh) & (cc >= 0) & (cc < sw)
                pix = slab[:, rr[inb], cc[inb]].T  # (M, 487)
                ok = np.all(np.isfinite(pix[:, keep_band]), axis=1)
                return pix[ok]

            win_sp = _gather(dr_in, dc_in)
            om_sp = _gather(dr_om, dc_om)

            if rec["is_known"]:
                known_recs.append(rec)
                known_specs.append((win_sp, om_sp))
            else:
                unk_recs.append(rec)
                unk_specs.append((win_sp, om_sp))

            all_win_stack.append(win_sp)
            all_om_stack.append(om_sp)

            with np.errstate(all="ignore"):
                om_std_per_obj[oi] = np.nanstd(om_sp, axis=0)
                max_win = np.nanmax(win_sp, axis=0)
                max_om = np.nanmax(om_sp, axis=0)
                abs_diff = np.abs(max_win - max_om)

            # Top-5 divergence across currently RETAINED bands
            ret_diff = np.where(keep_band & np.isfinite(abs_diff), abs_diff, -1.0)
            top5_idx = np.argsort(-ret_diff)[:5]
            if rec["is_known"]:
                top5_known[top5_idx] += 1
                sat_cnt_known += np.sum(win_sp >= SAT_THRESH, axis=0) + np.sum(om_sp >= SAT_THRESH, axis=0)
                neg_cnt_known += np.sum(win_sp < 0.0, axis=0) + np.sum(om_sp < 0.0, axis=0)
            else:
                top5_unk[top5_idx] += 1
                sat_cnt_unk += np.sum(win_sp >= SAT_THRESH, axis=0) + np.sum(om_sp >= SAT_THRESH, axis=0)
                neg_cnt_unk += np.sum(win_sp < 0.0, axis=0) + np.sum(om_sp < 0.0, axis=0)

    win_all = np.vstack(all_win_stack)
    om_all = np.vstack(all_om_stack)
    with np.errstate(all="ignore"):
        win_p50 = np.nanpercentile(win_all, 50.0, axis=0)
        win_p95 = np.nanpercentile(win_all, 95.0, axis=0)
        om_p50 = np.nanpercentile(om_all, 50.0, axis=0)
        om_p95 = np.nanpercentile(om_all, 95.0, axis=0)
        om_std_p50 = np.nanmedian(om_std_per_obj, axis=0)
        om_std_p95 = np.nanpercentile(om_std_per_obj, 95.0, axis=0)

    # Save per-band metrics CSV (all 487 bands)
    p1 = cal_stats["P1_20pct"]
    p2 = cal_stats["P2_80pct"]
    with open(OUT_METRICS_CSV, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "Native_Idx", "Wavelength_nm", "Cur_Keep416",
            "P1_Mean", "P1_Std", "P1_SNR", "P1_D2", "P1_Resid",
            "P2_Mean", "P2_Std", "P2_SNR", "P2_D2", "P2_Resid",
            "Om_Std_P50", "Om_Std_P95",
            "Sat_Known", "Sat_Unk", "Neg_Known", "Neg_Unk",
            "Top5_Known", "Top5_Unk",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for b in range(n_b):
            def _fmt(v, fmt="{:.5f}"):
                return fmt.format(v) if np.isfinite(v) else "NaN"
            w.writerow({
                "Native_Idx": b,
                "Wavelength_nm": f"{wl_all[b]:.2f}",
                "Cur_Keep416": int(keep_band[b]),
                "P1_Mean": _fmt(p1["mean"][b]),
                "P1_Std": _fmt(p1["std"][b]),
                "P1_SNR": _fmt(p1["snr"][b], "{:.2f}"),
                "P1_D2": _fmt(p1["d2"][b]),
                "P1_Resid": _fmt(p1["resid"][b], "{:+.5f}"),
                "P2_Mean": _fmt(p2["mean"][b]),
                "P2_Std": _fmt(p2["std"][b]),
                "P2_SNR": _fmt(p2["snr"][b], "{:.2f}"),
                "P2_D2": _fmt(p2["d2"][b]),
                "P2_Resid": _fmt(p2["resid"][b], "{:+.5f}"),
                "Om_Std_P50": _fmt(om_std_p50[b]),
                "Om_Std_P95": _fmt(om_std_p95[b]),
                "Sat_Known": int(sat_cnt_known[b]),
                "Sat_Unk": int(sat_cnt_unk[b]),
                "Neg_Known": int(neg_cnt_known[b]),
                "Neg_Unk": int(neg_cnt_unk[b]),
                "Top5_Known": int(top5_known[b]),
                "Top5_Unk": int(top5_unk[b]),
            })

    # Print concise suspect-band report to stdout for immediate quantitative review
    print(f"Loaded 43 objects + 2 cal panels in {time.perf_counter() - t0:.2f}s")
    print("\n--- SUSPECT BANDS SUMMARY (Currently Retained 416 Bands with P2_D2 > 0.008 OR P2_SNR < 35 OR |P2_Resid| > 0.015) ---")
    print(f"{'Idx':>4s} | {'WL(nm)':>7s} | {'P1_SNR':>6s} | {'P2_SNR':>6s} | {'P2_D2':>7s} | {'P2_Res':>8s} | {'P1_Res':>8s} | {'T5_K':>4s} | {'T5_U':>4s}")
    print("-" * 78)
    for b in range(n_b):
        if not keep_band[b]:
            continue
        if (
            (np.isfinite(p2["d2"][b]) and p2["d2"][b] > 0.008)
            or (np.isfinite(p2["snr"][b]) and p2["snr"][b] < 35.0)
            or (np.isfinite(p2["resid"][b]) and abs(p2["resid"][b]) > 0.015)
            or (np.isfinite(p1["snr"][b]) and p1["snr"][b] < 20.0)
        ):
            print(
                f"{b:4d} | {wl_all[b]:7.2f} | {p1['snr'][b]:6.1f} | {p2['snr'][b]:6.1f} | "
                f"{p2['d2'][b]:7.4f} | {p2['resid'][b]:+8.4f} | {p1['resid'][b]:+8.4f} | "
                f"{top5_known[b]:4d} | {top5_unk[b]:4d}"
            )

    # Generate 3 compact visual review sheets
    t_fig = time.perf_counter()
    plot_montage(
        known_recs, known_specs, wl_all, excl_intervals, 4, 5,
        "Sheet 1a: All 19 Known Targets — Combined Thin-Line W_in (Red) vs. Omega (Blue) Spectra (487 Bands)",
        OUT_SHEET1A,
    )
    plot_montage(
        unk_recs, unk_specs, wl_all, excl_intervals, 4, 6,
        "Sheet 1b: All 24 Lead Unknowns (U1–U24) — Combined Thin-Line W_in (Red) vs. Omega (Blue) Spectra (487 Bands)",
        OUT_SHEET1B,
    )
    plot_zoomed_shoulders(
        wl_all, keep_band, excl_intervals, cal_stats,
        win_p50, win_p95, om_p50, om_p95, om_std_p95, OUT_SHEET2,
    )
    print(f"\nGenerated 3 compact visual sheets in {time.perf_counter() - t_fig:.2f}s (total {time.perf_counter() - t0:.2f}s):")
    for p in (OUT_SHEET1A, OUT_SHEET1B, OUT_SHEET2, OUT_METRICS_CSV):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
