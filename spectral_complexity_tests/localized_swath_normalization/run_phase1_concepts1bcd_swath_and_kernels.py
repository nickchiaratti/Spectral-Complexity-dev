"""
run_phase1_concepts1bcd_swath_and_kernels.py
============================================
Phase 1 Concepts 1B, 1C, and 1D on SHARE 2012 SpecTIR pushbroom flightlines
(AM: 0920-1706 and PM: 0920-1857) in native sensor geometry (lines x 320).

Evaluates:
  - Concept 1B: Pushbroom cross-track scanline (xt_line, xt_strip_11),
    detector-column detrend (col_detrend), and two-stage separable
    normalization (col_then_xt).
  - Concept 1C: Non-square / line kernels (1x15 cross-track, 15x1 along-track,
    orthogonal min(1x15, 15x1), and geometric mean sqrt((1x15)*(15x1))) vs.
    isotropic square kernels (3x3, 15x15).
  - Concept 1D: Local annular hollow-ring MAD normalization (local_ring).
  - Band Pruning Check: 243 unflagged bands vs. 360 raw ATCOR4 bands on 0920-1706.

Generates CSV summaries and Advisor Gate 1 visual diagnostics.
Designed for direct IDE execution (Run / F5).
"""

import time
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common_phase1 import (
    apply_swath_normalizations,
    compute_radiometric_metrics,
    extract_rect_heights,
    load_spectir_run,
    project_share2012_targets_to_sensor,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"

KERNEL_SPECS = {
    "sq_3x3": (3, 3, 9),
    "sq_15x15": (15, 15, 15),
    "xt_1x15": (1, 15, 15),
    "at_15x1": (15, 1, 15),
}

BASE_METRICS = ["Vol_3EM", "BN_Vol3EM_med", "Sphere_Vol3EM"]


def _build_target_and_bg_masks(H, W, targets, buffer_px=5):
    """
    Creates (1) list of per-target local search masks (circle of radius_px), and
    (2) strict background boolean mask excluding a `buffer_px` exclusion zone
    around every known target coordinate.
    """
    yy, xx = np.mgrid[0:H, 0:W]
    excl_mask = np.zeros((H, W), dtype=bool)
    tgt_masks = []
    for t in targets:
        r0, c0 = t["row"], t["col"]
        d = np.sqrt((yy - r0) ** 2 + (xx - c0) ** 2)
        excl_mask |= d <= buffer_px
        tgt_masks.append((t, d <= max(2.0, t["radius_px"])))
    bg_mask = ~excl_mask
    return tgt_masks, bg_mask


def _evaluate_map_detection(score_map, tgt_masks, bg_mask, border_margin=17):
    """
    Computes target-level detection AUC, Average Precision (AP), P_D at 1% FAR,
    and target-vs-background Z-separation on a 2D score map.
    Excludes outer `border_margin` pixels so all kernel/ring sizes share identical
    spatial support.
    """
    H, W = score_map.shape
    interior = np.zeros((H, W), dtype=bool)
    interior[border_margin : H - border_margin, border_margin : W - border_margin] = True

    bg_valid = bg_mask & interior & np.isfinite(score_map)
    bg_vals = score_map[bg_valid]
    if len(bg_vals) < 100:
        return {"n_targets": 0, "roc_auc": np.nan, "ap": np.nan, "pd_1pct_far": np.nan, "med_z_sep": np.nan}

    tgt_peaks = []
    streak_ratios = []
    for t, tmask in tgt_masks:
        r0, c0 = t["row"], t["col"]
        if not (border_margin <= r0 < H - border_margin and border_margin <= c0 < W - border_margin):
            continue
        vals = score_map[tmask & np.isfinite(score_map)]
        if len(vals) == 0:
            continue
        tgt_peaks.append(float(np.max(vals)))

        # Streak-to-center ratio: peak in 3x3 center vs. mean along 15-px cross-arms (dist 4..7 px)
        arm_vals = []
        for dc in (-7, -6, -5, -4, 4, 5, 6, 7):
            if 0 <= c0 + dc < W and np.isfinite(score_map[r0, c0 + dc]):
                arm_vals.append(score_map[r0, c0 + dc])
        for dr in (-7, -6, -5, -4, 4, 5, 6, 7):
            if 0 <= r0 + dr < H and np.isfinite(score_map[r0 + dr, c0]):
                arm_vals.append(score_map[r0 + dr, c0])
        if len(arm_vals) > 0:
            # Measure center-to-arm excess over background median
            bg_med = float(np.median(bg_vals))
            center_ex = float(np.max(vals)) - bg_med
            arm_ex = float(np.mean(arm_vals)) - bg_med
            streak_ratios.append(center_ex / max(arm_ex, 1e-6) if center_ex > 0 else 0.0)

    if len(tgt_peaks) == 0:
        return {"n_targets": 0, "roc_auc": np.nan, "ap": np.nan, "pd_1pct_far": np.nan, "med_z_sep": np.nan}

    tg = np.array(tgt_peaks, dtype=np.float64)
    thresh_1pct = np.quantile(bg_vals, 0.99)
    pd_1pct = float(np.mean(tg > thresh_1pct))

    # Exact target-peak vs background pixel AUC and AP
    combined = np.concatenate([bg_vals, tg])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(combined) + 1)
    _, inv, counts = np.unique(combined, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        ranks = (np.bincount(inv, weights=ranks) / counts)[inv]
    r_tg = ranks[len(bg_vals) :]
    n_bg, n_tg = float(len(bg_vals)), float(len(tg))
    roc_auc = float((np.sum(r_tg) - n_tg * (n_tg + 1.0) / 2.0) / (n_bg * n_tg))

    # Average Precision treating each target peak as 1 positive against full background pixel pool
    desc_idx = np.argsort(-combined, kind="mergesort")
    y_sorted = np.concatenate([np.zeros(len(bg_vals)), np.ones(len(tg))])[desc_idx]
    tp_cum = np.cumsum(y_sorted)
    prec = tp_cum / np.arange(1, len(y_sorted) + 1)
    ap = float(np.sum(prec[y_sorted == 1]) / len(tg))

    bg_med = float(np.median(bg_vals))
    bg_mad = float(1.4826 * np.median(np.abs(bg_vals - bg_med)))
    z_sep = float((np.median(tg) - bg_med) / bg_mad) if bg_mad > 1e-12 else np.nan
    center_to_arm = float(np.median(streak_ratios)) if streak_ratios else np.nan

    return {
        "n_targets": len(tg),
        "roc_auc": roc_auc,
        "ap": ap,
        "pd_1pct_far": pd_1pct,
        "med_z_sep": z_sep,
        "center_to_arm_ratio": center_to_arm,
    }


def _compute_kernel_maps(cube_hwc):
    """Extracts base complexity maps for all square and line kernels + orthogonal intersections."""
    bands = cube_hwc.shape[2]
    kernel_maps = {m: {} for m in BASE_METRICS}
    timings = {}

    for k_name, (kh, kw, k_em) in KERNEL_SPECS.items():
        t0 = time.perf_counter()
        raw = extract_rect_heights(cube_hwc, kh, kw, num_endmembers=k_em, unit_normalize=False)
        sph = extract_rect_heights(cube_hwc, kh, kw, num_endmembers=k_em, unit_normalize=True)
        m = compute_radiometric_metrics(
            raw["heights"],
            raw["volumes"],
            raw["mean_norm"],
            raw["median_norm"],
            bands=bands,
            sphere_heights=sph["heights"],
            sphere_volumes=sph["volumes"],
        )
        timings[k_name] = time.perf_counter() - t0
        for bm in BASE_METRICS:
            kernel_maps[bm][k_name] = m[bm]

    # Orthogonal cross-kernel combinations of xt_1x15 and at_15x1
    for bm in BASE_METRICS:
        m_xt = kernel_maps[bm]["xt_1x15"]
        m_at = kernel_maps[bm]["at_15x1"]
        valid = np.isfinite(m_xt) & np.isfinite(m_at)
        kernel_maps[bm]["ortho_min_15"] = np.where(valid, np.minimum(m_xt, m_at), np.nan)
        kernel_maps[bm]["ortho_geom_15"] = np.where(
            valid & (m_xt >= 0) & (m_at >= 0), np.sqrt(np.maximum(m_xt * m_at, 0.0)), np.nan
        )
    return kernel_maps, timings


def analyze_swath_profiles(norm_maps_dict, out_csv, out_png):
    """Quantifies and plots cross-track FPA/BRDF bias (c=0..319) for Concept 1B."""
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.2), sharex=True)
    norm_order = ["raw_log", "xt_line", "xt_strip_11", "col_detrend", "col_then_xt", "local_ring"]

    for ax, norm_name in zip(axes.flat, norm_order):
        arr = norm_maps_dict[norm_name]
        col_med = np.nanmedian(arr, axis=0)
        col_q25 = np.nanpercentile(arr, 25, axis=0)
        col_q75 = np.nanpercentile(arr, 75, axis=0)
        cols = np.arange(arr.shape[1])

        ax.fill_between(cols, col_q25, col_q75, alpha=0.25, color="#56B4E9", label="IQR (25th–75th)")
        ax.plot(cols, col_med, color="#0072B2", linewidth=1.3, label="Column Median")
        ax.axhline(np.nanmedian(arr), color="black", linestyle="--", linewidth=0.9)
        ax.set_title(norm_name, fontsize=11, fontweight="bold")
        ax.set_ylabel("Normalized Score")
        ax.grid(alpha=0.3)

        # Quantify cross-track bias across detector elements
        xt_med_iqr = float(np.nanpercentile(col_med, 75) - np.nanpercentile(col_med, 25))
        xt_med_range = float(np.nanmax(col_med) - np.nanmin(col_med))
        rows.append({
            "normalization": norm_name,
            "crosstrack_col_median_iqr": xt_med_iqr,
            "crosstrack_col_median_range": xt_med_range,
            "global_std": float(np.nanstd(arr)),
        })

    for ax in axes[1, :]:
        ax.set_xlabel("Cross-Track Detector Element (col 0..319)")
    axes[0, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle(
        "Phase 1 Concept 1B: Cross-Track Swath Profile (SpecTIR 0920-1706, BN_Vol3EM_med, 15x15)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("Saved Concept 1B swath profiles:", out_png)


def plot_line_kernel_zoom(cube_hwc, wl, kernel_maps_bm, targets, out_png):
    """
    Visualizes AFRL 25-tarp grid and Emmett targets comparing square 3x3, square 15x15,
    1x15 cross-track line, 15x1 along-track line, ortho_min_15 intersection, and
    col_then_xt vs local_ring normalizations.
    """
    # Build pseudo-RGB from 650, 550, 480 nm
    idx_r = int(np.argmin(np.abs(wl - 650.0)))
    idx_g = int(np.argmin(np.abs(wl - 550.0)))
    idx_b = int(np.argmin(np.abs(wl - 480.0)))
    rgb = np.stack([cube_hwc[:, :, idx_r], cube_hwc[:, :, idx_g], cube_hwc[:, :, idx_b]], axis=-1)
    for ch in range(3):
        lo, hi = np.nanpercentile(rgb[..., ch], [2, 98])
        rgb[..., ch] = np.clip((rgb[..., ch] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    # Focus crop covering AFRL tarps + Emmett targets (rows 700..970, cols 140..300)
    r0, r1, c0, c1 = 700, 970, 140, 300
    norm_15 = apply_swath_normalizations(kernel_maps_bm["sq_15x15"])
    norm_ortho = apply_swath_normalizations(kernel_maps_bm["ortho_min_15"])

    panels = [
        ("True Color (Sensor Space)", rgb[r0:r1, c0:c1], True),
        ("sq_3x3 (Raw Log)", np.log(np.maximum(kernel_maps_bm["sq_3x3"][r0:r1, c0:c1], 1e-12)), False),
        ("sq_15x15 (Raw Log)", norm_15["raw_log"][r0:r1, c0:c1], False),
        ("xt_1x15 Line (Horiz. Streaks)", np.log(np.maximum(kernel_maps_bm["xt_1x15"][r0:r1, c0:c1], 1e-12)), False),
        ("at_15x1 Line (Vert. Streaks)", np.log(np.maximum(kernel_maps_bm["at_15x1"][r0:r1, c0:c1], 1e-12)), False),
        ("ortho_min_15 (Raw Log)", norm_ortho["raw_log"][r0:r1, c0:c1], False),
        ("ortho_min_15 + col_then_xt", norm_ortho["col_then_xt"][r0:r1, c0:c1], False),
        ("ortho_min_15 + local_ring", norm_ortho["local_ring"][r0:r1, c0:c1], False),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(17.5, 11.0))
    for ax, (title, img, is_rgb) in zip(axes.flat, panels):
        if is_rgb:
            ax.imshow(img)
        else:
            vals = img[np.isfinite(img)]
            vmin, vmax = np.percentile(vals, [5, 99.5]) if len(vals) > 0 else (None, None)
            ax.imshow(img, cmap="inferno", vmin=vmin, vmax=vmax)
        for t in targets:
            if r0 <= t["row"] < r1 and c0 <= t["col"] < c1:
                col_mk = "#00FFFF" if t["group"] == "Emmett_Illum" else "#00FF00"
                ax.plot(t["col"] - c0, t["row"] - r0, "o", markersize=3.5, markerfacecolor="none", markeredgecolor=col_mk, markeredgewidth=0.9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        "Phase 1 Concept 1C & 1D: Line-Kernel Streaking vs. Orthogonal Intersection & Swath Normalization\n"
        "(SpecTIR 0920-1706, BN_Vol3EM_med; Green=AFRL Tarps, Cyan=Emmett Felt Panels)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print("Saved Concept 1C zoom visual:", out_png)


def plot_detection_comparison(df_all, out_png):
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8))

    # Panel A: Compare normalizations across AM 1706 & PM 1857 (Sphere_Vol3EM & Vol_3EM, ortho_min_15)
    sub_a = df_all[
        (df_all["band_mode"] == "clean_243")
        & (df_all["metric"].isin(["Vol_3EM", "Sphere_Vol3EM"]))
        & (df_all["kernel"] == "ortho_min_15")
    ]
    piv_a = sub_a.pivot_table(index="normalization", columns=["flightline", "metric"], values="roc_auc")
    piv_a = piv_a.reindex(["raw_log", "xt_line", "xt_strip_11", "col_detrend", "col_then_xt", "local_ring"])
    piv_a.plot(kind="bar", ax=axes[0], width=0.82)
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=0.9)
    axes[0].set_title("A. Swath/Local Normalization Effect on ROC-AUC\n(ortho_min_15, AM 1706 vs. PM 1857)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Target-Peak ROC-AUC")
    axes[0].set_ylim(0.5, 1.0)
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.2, loc="lower right")

    # Panel B: Compare Kernels on P_D @ 1% FAR (PM_1857 shadow pass, Sphere_Vol3EM vs Vol_3EM under local_ring)
    sub_b = df_all[
        (df_all["band_mode"] == "clean_243")
        & (df_all["flightline"] == "PM_1857")
        & (df_all["normalization"].isin(["raw_log", "local_ring"]))
        & (df_all["metric"] == "Sphere_Vol3EM")
    ]
    piv_b = sub_b.pivot(index="kernel", columns="normalization", values="pd_1pct_far").reindex(
        ["sq_3x3", "sq_15x15", "xt_1x15", "at_15x1", "ortho_min_15", "ortho_geom_15"]
    )
    piv_b.plot(kind="bar", ax=axes[1], width=0.72, color=["#56B4E9", "#0072B2"])
    axes[1].set_title("B. Kernel Geometry on P_D @ 1% FAR\n(PM 1857 Shadow Pass, Sphere_Vol3EM)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Target Detection Rate (P_D @ 1% FAR)")
    axes[1].set_ylim(0.0, 0.42)
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5, loc="upper left")

    # Panel C: Center-to-Arm Streak Concentration Ratio (raw_log vs local_ring on AM_1706)
    sub_c = df_all[
        (df_all["band_mode"] == "clean_243")
        & (df_all["flightline"] == "AM_1706")
        & (df_all["metric"] == "Sphere_Vol3EM")
        & (df_all["normalization"].isin(["raw_log", "local_ring"]))
    ]
    piv_c = sub_c.pivot(index="kernel", columns="normalization", values="center_to_arm_ratio").reindex(
        ["sq_3x3", "sq_15x15", "xt_1x15", "at_15x1", "ortho_min_15", "ortho_geom_15"]
    )
    piv_c.plot(kind="bar", ax=axes[2], width=0.72, color=["#E69F00", "#009E73"])
    axes[2].set_title("C. Target Centroid Concentration (Center / 15-px Arm)\n(AM 1706, Sphere_Vol3EM; Higher = Sharper Peak)", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Median Center-to-Arm Excess Ratio")
    axes[2].tick_params(axis="x", rotation=25)
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].legend(fontsize=8.5, loc="upper right")

    fig.suptitle("Phase 1 Concepts 1B, 1C, and 1D: Quantitative Detection & Centroid Concentration Summary", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print("Saved Concept 1BCD comparison figure:", out_png)


def run_flightline(tag, run_data, is_pm, band_mode="clean_243"):
    cube = run_data["cube_hwc"]
    H, W, B = cube.shape
    targets = project_share2012_targets_to_sensor(run_data["igm"], max_dist_m=4.0, is_pm=is_pm)
    tgt_masks, bg_mask = _build_target_and_bg_masks(H, W, targets, buffer_px=5)
    print(f"\n[{tag} | {band_mode}] shape={cube.shape}, targets={len(targets)}", flush=True)

    kernel_maps, timings = _compute_kernel_maps(cube)
    print("  Kernel timings (s):", {k: round(v, 2) for k, v in timings.items()}, flush=True)

    rows = []
    swath_cache_for_plot = None
    for bm in BASE_METRICS:
        for k_name, raw_map in kernel_maps[bm].items():
            norm_dict = apply_swath_normalizations(raw_map)
            if bm == "BN_Vol3EM_med" and k_name == "sq_15x15" and tag == "AM_1706" and band_mode == "clean_243":
                swath_cache_for_plot = norm_dict
            for norm_name, nmap in norm_dict.items():
                stats = _evaluate_map_detection(nmap, tgt_masks, bg_mask, border_margin=17)
                rows.append({
                    "flightline": tag,
                    "band_mode": band_mode,
                    "metric": bm,
                    "kernel": k_name,
                    "normalization": norm_name,
                    "runtime_s": timings.get(k_name, timings.get("xt_1x15", 0.0) + timings.get("at_15x1", 0.0)),
                    **stats,
                })
    return pd.DataFrame(rows), kernel_maps, targets, swath_cache_for_plot


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    am_clean = load_spectir_run(
        "0920-1706",
        r"C:\satelliteImagery\share2012\SpecTIR\0920-1706\0920-1706_pol_ref.hdr",
        r"C:\satelliteImagery\share2012\SpecTIR\0920-1706\0920-1706_pol_ref.dat",
        r"C:\satelliteImagery\share2012\SpecTIR\IGM_GLTS_AVON_AM\IGM_GLTS\0920-1706_rad_igm.hdr",
        r"C:\satelliteImagery\share2012\SpecTIR\IGM_GLTS_AVON_AM\IGM_GLTS\0920-1706_rad_igm.dat",
        prune_bad_bands=True,
        h5_fallback_path=r"C:\satelliteImagery\share2012\SpecTIR\SpecTIR_Ortho_Stack_0920-1706.h5",
    )
    pm_clean = load_spectir_run(
        "0920-1857",
        r"C:\satelliteImagery\share2012\SpecTIR_PM\0920-1857\0920-1857_pol_ref.hdr",
        r"C:\satelliteImagery\share2012\SpecTIR_PM\0920-1857\0920-1857_pol_ref.dat",
        r"C:\satelliteImagery\share2012\SpecTIR_PM\IGM_GLTS\0920-1857_rad_igm.hdr",
        r"C:\satelliteImagery\share2012\SpecTIR_PM\IGM_GLTS\0920-1857_rad_igm.dat",
        prune_bad_bands=True,
    )
    am_all360 = load_spectir_run(
        "0920-1706",
        r"C:\satelliteImagery\share2012\SpecTIR\0920-1706\0920-1706_pol_ref.hdr",
        r"C:\satelliteImagery\share2012\SpecTIR\0920-1706\0920-1706_pol_ref.dat",
        r"C:\satelliteImagery\share2012\SpecTIR\IGM_GLTS_AVON_AM\IGM_GLTS\0920-1706_rad_igm.hdr",
        r"C:\satelliteImagery\share2012\SpecTIR\IGM_GLTS_AVON_AM\IGM_GLTS\0920-1706_rad_igm.dat",
        prune_bad_bands=False,
        h5_fallback_path=r"C:\satelliteImagery\share2012\SpecTIR\SpecTIR_Ortho_Stack_0920-1706.h5",
    )

    df_am, kmaps_am, targets_am, swath_cache = run_flightline("AM_1706", am_clean, is_pm=False, band_mode="clean_243")
    df_pm, _, _, _ = run_flightline("PM_1857", pm_clean, is_pm=True, band_mode="clean_243")
    df_360, _, _, _ = run_flightline("AM_1706", am_all360, is_pm=False, band_mode="all_360")

    df_all = pd.concat([df_am, df_pm, df_360], ignore_index=True)
    df_all.to_csv(RESULTS_DIR / "concept1bcd_detection_benchmark.csv", index=False)

    if swath_cache is not None:
        analyze_swath_profiles(
            swath_cache,
            RESULTS_DIR / "concept1b_swath_profiles.csv",
            RESULTS_DIR / "concept1b_swath_profiles.png",
        )
    plot_line_kernel_zoom(
        am_clean["cube_hwc"],
        am_clean["wavelengths"],
        kmaps_am["BN_Vol3EM_med"],
        targets_am,
        RESULTS_DIR / "concept1c_line_kernels_zoom.png",
    )
    plot_detection_comparison(df_all, RESULTS_DIR / "concept1bcd_detection_comparison.png")
    print("Concepts 1B, 1C, 1D complete.")


if __name__ == "__main__":
    main()
