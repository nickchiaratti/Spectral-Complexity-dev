"""Diagnose atmospheric, splice, and SNR artifacts in RIT SHARE 2012 SpecTIR NetCDF4 files.

Adapts the band-exclusion diagnostic methodology from HySpex (`assess_band_exclusions.py`)
to the SpecTIR swath NetCDF4 cubes:
  1. Automatically locates spatially homogeneous bright and dark patches across the
     flightlines to measure spatial SNR (mean / std), 2nd-derivative roughness (|d2|),
     and 11-band median-filter smooth-baseline residuals without calibration panels.
  2. Samples diverse high-contrast local windows (13x13 inner vs. outer annulus) across
     the flightlines to count top-5 |max(W_in) - max(Omega)| divergence spikes,
     saturation (>= 0.995), and negative reflectance (< 0.0).
  3. Exports `per_band_artifact_metrics.csv`, `spectir_zoomed_artifact_shoulders.png`,
     and `spectir_representative_spectra.png` under `SpecTIR/band_diagnostics/`.
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
from scipy.ndimage import median_filter

NC_DIR = Path(r"C:\satelliteImagery\share2012\SpecTIR")
OUT_DIR = Path(__file__).resolve().parent / "band_diagnostics"
OUT_CSV = OUT_DIR / "per_band_artifact_metrics.csv"
OUT_SHOULDERS_PNG = OUT_DIR / "spectir_zoomed_artifact_shoulders.png"
OUT_SPECTRA_PNG = OUT_DIR / "spectir_representative_spectra.png"

# Sample a representative subset of flightlines (morning + afternoon) for fast full-dataset stats
SAMPLE_FLIGHTLINES: tuple[str, ...] = (
    "0920-1638",
    "0920-1654",
    "0920-1706",
    "0920-1826",
    "0920-1844",
    "0920-1857",
)

PATCH_HALF = 2  # 5x5 homogeneous patch
WIN_HALF = 6    # 13x13 inner window
GUARD = 5       # 23x23 guard -> 25x25 outer annulus


def find_contiguous_intervals(wl_nm: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """Return (start_nm, end_nm) intervals where ``mask`` is True."""
    intervals: list[tuple[float, float]] = []
    in_seg = False
    start_wl = 0.0
    for i, flag in enumerate(mask):
        if flag and not in_seg:
            in_seg = True
            lo = wl_nm[i] - 0.5 * (wl_nm[min(i + 1, len(wl_nm) - 1)] - wl_nm[i])
            start_wl = float(lo)
        elif not flag and in_seg:
            in_seg = False
            hi = wl_nm[i - 1] + 0.5 * (wl_nm[i] - wl_nm[i - 1])
            intervals.append((start_wl, float(hi)))
    if in_seg:
        hi = wl_nm[-1] + 0.5 * (wl_nm[-1] - wl_nm[-2])
        intervals.append((start_wl, float(hi)))
    return intervals


def compute_patch_stats(pix_mb: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-band mean, spatial std, spatial SNR, |2nd deriv|, and median residual."""
    with np.errstate(all="ignore"):
        mean_r = np.nanmean(pix_mb, axis=0).astype(np.float64)
        std_r = np.nanstd(pix_mb, axis=0).astype(np.float64)
        snr = np.where(std_r > 1e-9, mean_r / std_r, np.nan)

    d2 = np.full_like(mean_r, np.nan)
    d2[1:-1] = np.abs(mean_r[:-2] - 2.0 * mean_r[1:-1] + mean_r[2:])

    base = median_filter(mean_r, size=11, mode="nearest")
    resid = mean_r - base
    return {"mean": mean_r, "std": std_r, "snr": snr, "d2": d2, "resid": resid}


def compute_multi_patch_stats(patches: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Compute per-band stats within each homogeneous patch, then aggregate across patches."""
    per_patch = [compute_patch_stats(p) for p in patches]
    out: dict[str, np.ndarray] = {}
    with np.errstate(all="ignore"):
        for k in ("mean", "std", "snr", "d2", "resid"):
            arr = np.stack([p[k] for p in per_patch], axis=0)
            out[k] = np.nanmedian(arr, axis=0) if k in ("snr", "d2") else np.nanmean(arr, axis=0)
    return out


def find_homogeneous_patches(
    refl_lsw: np.ndarray,
    good_mask: np.ndarray,
    wl_nm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, np.ndarray]]]:
    """Locate homogeneous bright and dark 5x5 patches plus diverse representative pixels."""
    n_lines, n_samples, _ = refl_lsw.shape
    # Continuum band subset for stability (550-700 nm and 1030-1080 nm)
    cont_mask = good_mask & (((wl_nm >= 550.0) & (wl_nm <= 700.0)) | ((wl_nm >= 1030.0) & (wl_nm <= 1080.0)))
    vis_mask = good_mask & (wl_nm >= 500.0) & (wl_nm <= 680.0)

    step_l = max(12, n_lines // 40)
    step_s = max(10, n_samples // 20)

    best_bright = (float("inf"), None)
    best_dark = (float("inf"), None)
    candidates: list[tuple[float, float, np.ndarray]] = []

    for r in range(PATCH_HALF + 2, n_lines - PATCH_HALF - 2, step_l):
        for c in range(PATCH_HALF + 2, n_samples - PATCH_HALF - 2, step_s):
            patch = refl_lsw[r - PATCH_HALF : r + PATCH_HALF + 1, c - PATCH_HALF : c + PATCH_HALF + 1, :]
            pix = patch.reshape(-1, refl_lsw.shape[2])
            rel_std = float(np.median(np.std(pix[:, cont_mask], axis=0) / np.maximum(np.mean(pix[:, cont_mask], axis=0), 1e-4)))
            mean_vis = float(np.mean(pix[:, vis_mask]))
            mean_nir = float(np.mean(pix[:, (wl_nm >= 800.0) & (wl_nm <= 880.0)]))
            candidates.append((rel_std, mean_vis, pix))
            if mean_vis > 0.20 and mean_nir > 0.22 and rel_std < best_bright[0]:
                best_bright = (rel_std, pix)
            if 0.03 < mean_vis < 0.12 and 0.03 < mean_nir < 0.15 and rel_std < best_dark[0]:
                best_dark = (rel_std, pix)

    # Fallback if strict thresholds didn't trigger
    if best_bright[1] is None:
        candidates_sorted = sorted(candidates, key=lambda x: (-x[1], x[0]))
        best_bright = (candidates_sorted[0][0], candidates_sorted[0][2])
    if best_dark[1] is None:
        candidates_sorted = sorted(candidates, key=lambda x: (x[1], x[0]))
        best_dark = (candidates_sorted[0][0], candidates_sorted[0][2])

    # Collect diverse representative spectra (bright, dark, vegetation, soil/urban)
    reps: list[tuple[str, np.ndarray]] = []
    reps.append(("Bright Homogeneous", best_bright[1]))
    reps.append(("Dark Homogeneous", best_dark[1]))

    # High-NDVI vegetation patch
    best_veg = (-1.0, None)
    for r in range(PATCH_HALF + 2, n_lines - PATCH_HALF - 2, step_l):
        for c in range(PATCH_HALF + 2, n_samples - PATCH_HALF - 2, step_s):
            patch = refl_lsw[r - PATCH_HALF : r + PATCH_HALF + 1, c - PATCH_HALF : c + PATCH_HALF + 1, :]
            pix = patch.reshape(-1, refl_lsw.shape[2])
            red = float(np.mean(pix[:, (wl_nm >= 655.0) & (wl_nm <= 675.0)]))
            nir = float(np.mean(pix[:, (wl_nm >= 830.0) & (wl_nm <= 860.0)]))
            ndvi = (nir - red) / max(nir + red, 1e-6)
            if ndvi > best_veg[0]:
                best_veg = (ndvi, pix)
    if best_veg[1] is not None:
        reps.append((f"Vegetation (NDVI={best_veg[0]:.2f})", best_veg[1]))

    return best_bright[1], best_dark[1], reps


def build_annulus_offsets() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 13x13 inner and 25x25 4-bar outer annulus offsets (matching W_in=13, t_guard=5)."""
    dr_in, dc_in = np.meshgrid(
        np.arange(-WIN_HALF, WIN_HALF + 1),
        np.arange(-WIN_HALF, WIN_HALF + 1),
        indexing="ij",
    )
    outer_half = WIN_HALF + GUARD + 1  # 12
    dr_all, dc_all = np.meshgrid(
        np.arange(-outer_half, outer_half + 1),
        np.arange(-outer_half, outer_half + 1),
        indexing="ij",
    )
    cheb = np.maximum(np.abs(dr_all), np.abs(dc_all))
    om_mask = cheb == outer_half  # 1-px 4-bar ring at radius 12
    return dr_in.ravel(), dc_in.ravel(), dr_all[om_mask], dc_all[om_mask]


def plot_zoomed_shoulders(
    wl_nm: np.ndarray,
    atcor_flagged: np.ndarray,
    bright_stats: dict[str, np.ndarray],
    dark_stats: dict[str, np.ndarray],
    win_p50: np.ndarray,
    win_p95: np.ndarray,
    om_p50: np.ndarray,
    om_p95: np.ndarray,
    out_path: Path,
) -> None:
    """Plot 2x4 zoomed shoulder diagnostics + full-spectrum SNR & |2nd deriv|."""
    excl_intervals = find_contiguous_intervals(wl_nm, atcor_flagged == 1)
    zoom_specs = [
        (398.0, 460.0, "1. Blue VNIR Edge (398-460 nm)", 10.0),
        (735.0, 790.0, "2. O2-A Notch (735-790 nm)", 10.0),
        (890.0, 1040.0, "3. H2O 940 nm + VNIR/SWIR Splice (890-1040 nm)", 20.0),
        (1080.0, 1200.0, "4. H2O 1130 nm Horn (1080-1200 nm)", 20.0),
        (1270.0, 1550.0, "5. H2O 1400 nm Shoulders (1270-1550 nm)", 40.0),
        (1710.0, 2100.0, "6. H2O 1900 nm + CO2 Shoulders (1710-2100 nm)", 50.0),
        (2250.0, 2460.0, "7. SWIR Low-SNR Tail (2250-2460 nm)", 30.0),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(21.5, 10.5))
    axes_flat = axes.ravel()

    for i, (wlo, whi, title, xstep) in enumerate(zoom_specs):
        ax = axes_flat[i]
        m = (wl_nm >= wlo) & (wl_nm <= whi)
        for elo, ehi in excl_intervals:
            if ehi >= wlo and elo <= whi:
                ax.axvspan(max(elo, wlo), min(ehi, whi), color="0.72", alpha=0.28, zorder=0)

        ax.fill_between(wl_nm[m], om_p50[m], om_p95[m], color="#1f77b4", alpha=0.20, label="Annulus P50-P95")
        ax.fill_between(wl_nm[m], win_p50[m], win_p95[m], color="#d62728", alpha=0.16, label="Inner W_in P50-P95")
        ax.plot(wl_nm[m], om_p50[m], color="#1f77b4", lw=1.0, ls="--")
        ax.plot(wl_nm[m], win_p50[m], color="#d62728", lw=1.0, ls="--")
        ax.plot(wl_nm[m], dark_stats["mean"][m], color="#000000", lw=1.7, marker=".", ms=3.5, label="Dark Homogeneous")
        ax.plot(wl_nm[m], bright_stats["mean"][m], color="#FF8F00", lw=1.7, marker=".", ms=3.5, label="Bright Homogeneous")

        ax2 = ax.twinx()
        ax2.plot(wl_nm[m], bright_stats["std"][m], color="#2E7D32", lw=1.0, ls=":", alpha=0.85, label="Bright spatial std")
        std_p95 = float(np.nanpercentile(bright_stats["std"][m], 95)) if np.any(m) else 0.02
        ax2.set_ylim(0.0, max(0.02, std_p95 * 1.4))
        ax2.tick_params(labelsize=6.5, colors="#2E7D32")
        if i in (3, 6):
            ax2.set_ylabel("Bright Spatial Std", fontsize=7.5, color="#2E7D32")

        ref_vals = np.concatenate([dark_stats["mean"][m], bright_stats["mean"][m], win_p95[m], om_p95[m]])
        ref_fin = ref_vals[np.isfinite(ref_vals)]
        if ref_fin.size > 0:
            ylo = max(-0.05, float(np.percentile(ref_fin, 1)) - 0.03)
            yhi = min(1.05, float(np.percentile(ref_fin, 99)) + 0.05)
            ax.set_ylim(ylo, yhi)

        ax.set_xlim(wlo, whi)
        major_ticks = np.arange(math.ceil(wlo / xstep) * xstep, whi + 0.1, xstep)
        minor_ticks = np.arange(math.ceil(wlo / 10.0) * 10.0, whi + 0.1, 10.0)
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

    # Panel 8: Full-spectrum SNR & |2nd deriv|
    ax8 = axes_flat[7]
    for elo, ehi in excl_intervals:
        ax8.axvspan(elo, ehi, color="0.72", alpha=0.28, zorder=0)
    ax8.plot(wl_nm, dark_stats["snr"], color="#1565C0", lw=1.1, label="Dark Patch SNR")
    ax8.plot(wl_nm, bright_stats["snr"], color="#FF8F00", lw=1.1, label="Bright Patch SNR")
    ax8.axhline(25.0, color="#1565C0", ls="--", lw=0.8, alpha=0.7)
    ax8.set_xlim(395.0, 2460.0)
    good = atcor_flagged == 0
    snr_top = float(np.nanpercentile(bright_stats["snr"][good], 98)) * 1.15
    ax8.set_ylim(0.0, min(250.0, max(50.0, snr_top)))
    ax8.set_xlabel("Wavelength (nm)", fontsize=8.0)
    ax8.set_ylabel("Spatial SNR (mean/std)", fontsize=8.0, color="#1565C0")
    ax8.tick_params(labelsize=7.5)
    ax8.grid(True, alpha=0.25)

    ax8_r = ax8.twinx()
    ax8_r.plot(wl_nm, bright_stats["d2"], color="#C62828", lw=0.95, alpha=0.82, label="Bright |2nd deriv|")
    ax8_r.set_ylim(0.0, max(0.04, float(np.nanpercentile(bright_stats["d2"][good], 98)) * 1.5))
    ax8_r.set_ylabel("Bright |2nd Derivative|", fontsize=7.8, color="#C62828")
    ax8_r.tick_params(labelsize=7.0, colors="#C62828")
    ax8.set_title("8. Full-Spectrum SNR & Roughness", fontsize=9.2, fontweight="bold")

    h1, l1 = ax8.get_legend_handles_labels()
    h2, l2 = ax8_r.get_legend_handles_labels()
    ax8.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.8, framealpha=0.88)

    fig.suptitle(
        "SpecTIR SHARE 2012 Atmospheric & Sensor Artifact Shoulders (Gray = 117 ATCOR4-Flagged Bands)",
        fontsize=12.4,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_representative_spectra(
    wl_nm: np.ndarray,
    atcor_flagged: np.ndarray,
    rep_patches: list[tuple[str, np.ndarray]],
    out_path: Path,
) -> None:
    """Plot representative spectra across land-cover types with ATCOR4-flagged bands shaded."""
    excl_intervals = find_contiguous_intervals(wl_nm, atcor_flagged == 1)
    n_panels = len(rep_patches)
    ncols = 3
    nrows = math.ceil(n_panels / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.8, nrows * 3.0), sharex=True, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        if idx >= n_panels:
            ax.axis("off")
            continue
        label, pix = rep_patches[idx]
        for elo, ehi in excl_intervals:
            ax.axvspan(elo, ehi, color="0.72", alpha=0.25, zorder=0)
        for wm in (760.0, 940.0, 993.0, 1130.0, 2350.0):
            ax.axvline(wm, color="#6A1B9A", ls=":", lw=0.6, alpha=0.5)
        ax.plot(wl_nm, pix.T, color="#1f77b4", lw=0.5, alpha=0.35)
        ax.plot(wl_nm, np.median(pix, axis=0), color="#d62728", lw=1.3, label="Median")
        ax.set_xlim(395.0, 2460.0)
        ax.set_ylim(-0.02, 0.70)
        ax.set_title(label, fontsize=9.0, fontweight="bold")
        ax.grid(True, alpha=0.2)
        if idx % ncols == 0:
            ax.set_ylabel("Reflectance", fontsize=8.0)
        if idx >= (nrows - 1) * ncols:
            ax.set_xlabel("Wavelength (nm)", fontsize=8.0)

    fig.suptitle(
        "SpecTIR Representative Land-Cover Spectra (Gray = 117 ATCOR4-Flagged Bands; Dotted = O2-A, H2O, Splice, Tail)",
        fontsize=11.0,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dr_in, dc_in, dr_om, dc_om = build_annulus_offsets()
    bright_patches: list[np.ndarray] = []
    dark_patches: list[np.ndarray] = []
    rep_patches: list[tuple[str, np.ndarray]] = []
    win_samples: list[np.ndarray] = []
    om_samples: list[np.ndarray] = []
    global_samples: list[np.ndarray] = []
    top5_spike_counts: np.ndarray | None = None
    sat_counts: np.ndarray | None = None
    neg_counts: np.ndarray | None = None

    wl_nm: np.ndarray | None = None
    fwhm_nm: np.ndarray | None = None
    atcor_flagged: np.ndarray | None = None
    band_number: np.ndarray | None = None

    rng = np.random.default_rng(42)

    for fid in SAMPLE_FLIGHTLINES:
        nc_path = NC_DIR / f"SpecTIR_{fid}.nc"
        if not nc_path.is_file():
            print(f"Skipping missing {nc_path}")
            continue

        with netCDF4.Dataset(nc_path, "r") as ds:
            if wl_nm is None:
                wl_nm = np.asarray(ds.variables["wavelength"][:], dtype=np.float64) * 1000.0
                fwhm_nm = np.asarray(ds.variables["fwhm"][:], dtype=np.float64) * 1000.0
                atcor_flagged = np.asarray(ds.variables["atcor_flagged_band"][:], dtype=np.int8)
                band_number = np.asarray(ds.variables["band_number"][:], dtype=np.int16)
                n_b = wl_nm.size
                top5_spike_counts = np.zeros(n_b, dtype=np.int64)
                sat_counts = np.zeros(n_b, dtype=np.int64)
                neg_counts = np.zeros(n_b, dtype=np.int64)

            # Read strided reflectance cube (every 4th line, every 2nd sample) for fast global stats
            ref_var = ds.variables["reflectance"]
            n_lines, n_samples, _ = ref_var.shape
            sub = np.asarray(ref_var[::4, ::2, :], dtype=np.float32)  # auto-scaled by netCDF4
            global_samples.append(sub.reshape(-1, wl_nm.size))
            sat_counts += np.sum(sub >= 0.995, axis=(0, 1))
            neg_counts += np.sum(sub < 0.0, axis=(0, 1))

            # Find homogeneous bright & dark patches on full-resolution 5x5 blocks in mid-scene
            mid_r0 = max(0, n_lines // 2 - 150)
            mid_r1 = min(n_lines, n_lines // 2 + 150)
            mid_slab = np.asarray(ref_var[mid_r0:mid_r1, :, :], dtype=np.float32)
            b_pix, d_pix, reps = find_homogeneous_patches(mid_slab, atcor_flagged == 0, wl_nm)
            bright_patches.append(b_pix)
            dark_patches.append(d_pix)
            if fid in ("0920-1857", "0920-1654"):
                for lbl, rp in reps:
                    rep_patches.append((f"{fid}: {lbl}", rp))

            # Sample 15 random 25x25 windows inside mid_slab for |max(W_in) - max(Omega)|
            mh, mw, _ = mid_slab.shape
            good_mask = atcor_flagged == 0
            for _ in range(15):
                rr = int(rng.integers(12, mh - 12))
                cc = int(rng.integers(12, mw - 12))
                w_sp = mid_slab[rr + dr_in, cc + dc_in, :]
                o_sp = mid_slab[rr + dr_om, cc + dc_om, :]
                win_samples.append(w_sp)
                om_samples.append(o_sp)
                abs_diff = np.abs(np.max(w_sp, axis=0) - np.max(o_sp, axis=0))
                ret_diff = np.where(good_mask, abs_diff, -1.0)
                top5_idx = np.argsort(-ret_diff)[:5]
                top5_spike_counts[top5_idx] += 1

    assert wl_nm is not None and fwhm_nm is not None and atcor_flagged is not None and band_number is not None
    assert top5_spike_counts is not None and sat_counts is not None and neg_counts is not None

    bright_stats = compute_multi_patch_stats(bright_patches)
    dark_stats = compute_multi_patch_stats(dark_patches)
    global_all = np.vstack(global_samples)
    g_p01, g_p50, g_p95, g_p99 = np.percentile(global_all, [1.0, 50.0, 95.0, 99.0], axis=0)

    win_all = np.vstack(win_samples)
    om_all = np.vstack(om_samples)
    win_p50, win_p95 = np.percentile(win_all, [50.0, 95.0], axis=0)
    om_p50, om_p95 = np.percentile(om_all, [50.0, 95.0], axis=0)

    # Export CSV
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "Band_Idx", "Band_Num", "Wavelength_nm", "FWHM_nm", "ATCOR_Flagged",
            "Bright_Mean", "Bright_Std", "Bright_SNR", "Bright_D2", "Bright_Resid",
            "Dark_Mean", "Dark_Std", "Dark_SNR", "Dark_D2", "Dark_Resid",
            "Global_P01", "Global_P50", "Global_P95", "Global_P99",
            "Sat_Count", "Neg_Count", "Top5_Spike_Count",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for b in range(wl_nm.size):
            writer.writerow({
                "Band_Idx": b,
                "Band_Num": int(band_number[b]),
                "Wavelength_nm": f"{wl_nm[b]:.2f}",
                "FWHM_nm": f"{fwhm_nm[b]:.2f}",
                "ATCOR_Flagged": int(atcor_flagged[b]),
                "Bright_Mean": f"{bright_stats['mean'][b]:.5f}",
                "Bright_Std": f"{bright_stats['std'][b]:.5f}",
                "Bright_SNR": f"{bright_stats['snr'][b]:.2f}",
                "Bright_D2": f"{bright_stats['d2'][b]:.5f}" if np.isfinite(bright_stats["d2"][b]) else "NaN",
                "Bright_Resid": f"{bright_stats['resid'][b]:+.5f}",
                "Dark_Mean": f"{dark_stats['mean'][b]:.5f}",
                "Dark_Std": f"{dark_stats['std'][b]:.5f}",
                "Dark_SNR": f"{dark_stats['snr'][b]:.2f}",
                "Dark_D2": f"{dark_stats['d2'][b]:.5f}" if np.isfinite(dark_stats["d2"][b]) else "NaN",
                "Dark_Resid": f"{dark_stats['resid'][b]:+.5f}",
                "Global_P01": f"{g_p01[b]:.5f}",
                "Global_P50": f"{g_p50[b]:.5f}",
                "Global_P95": f"{g_p95[b]:.5f}",
                "Global_P99": f"{g_p99[b]:.5f}",
                "Sat_Count": int(sat_counts[b]),
                "Neg_Count": int(neg_counts[b]),
                "Top5_Spike_Count": int(top5_spike_counts[b]),
            })

    plot_zoomed_shoulders(
        wl_nm, atcor_flagged, bright_stats, dark_stats,
        win_p50, win_p95, om_p50, om_p95, OUT_SHOULDERS_PNG,
    )
    plot_representative_spectra(wl_nm, atcor_flagged, rep_patches[:6], OUT_SPECTRA_PNG)

    print(f"Completed SpecTIR diagnostics in {time.perf_counter() - t0:.2f}s")
    print(f"ATCOR4-flagged bands: {int(atcor_flagged.sum())}/{wl_nm.size}")
    print("\n--- UNFLAGGED SUSPECT BANDS (Bright_D2 > 0.005 OR |Bright_Resid| > 0.008 OR Bright_SNR < 20 OR Dark_SNR < 12) ---")
    print(f"{'Idx':>4s} | {'B#':>3s} | {'WL(nm)':>7s} | {'FWHM':>5s} | {'B_SNR':>6s} | {'D_SNR':>6s} | {'B_D2':>7s} | {'B_Res':>8s} | {'D_Res':>8s} | {'T5':>3s}")
    print("-" * 82)
    for b in range(wl_nm.size):
        if atcor_flagged[b] == 1:
            continue
        b_d2 = bright_stats["d2"][b]
        b_res = bright_stats["resid"][b]
        b_snr = bright_stats["snr"][b]
        d_snr = dark_stats["snr"][b]
        if (
            (np.isfinite(b_d2) and b_d2 > 0.005)
            or abs(b_res) > 0.008
            or b_snr < 20.0
            or d_snr < 12.0
        ):
            print(
                f"{b:4d} | {int(band_number[b]):3d} | {wl_nm[b]:7.2f} | {fwhm_nm[b]:5.2f} | "
                f"{b_snr:6.1f} | {d_snr:6.1f} | {b_d2:7.4f} | {b_res:+8.4f} | {dark_stats['resid'][b]:+8.4f} | {int(top5_spike_counts[b]):3d}"
            )


if __name__ == "__main__":
    main()
