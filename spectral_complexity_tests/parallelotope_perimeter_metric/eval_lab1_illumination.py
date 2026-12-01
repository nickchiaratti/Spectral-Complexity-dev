"""
eval_lab1_illumination.py
=========================
Empirical evaluation of illumination invariance on the RIT IMGS-723 airborne
hyperspectral dataset (sunlit vs. building-shadowed calibration panels, panel-lawn
boundaries, homogeneous surfaces, shadow edges, and full-scene distributions).

Evaluates three radiometric domains:
  1. RADIANCE       : Raw calibrated radiance (372 bands)
  2. ELM_REFL_ALL   : Empirical Line Method surface reflectance (372 bands)
  3. ELM_REFL_GOOD  : ELM surface reflectance filtered to 430-900 nm (288 high-SNR bands)
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import spectral.io.envi as envi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from metrics import extract_tile_heights, compute_metrics_from_heights


LAB1_DIR = Path(r"F:\Resilio\IMGS-723-Spectral Image Analysis\Lab1")
HSI_HDR = LAB1_DIR / "2017-08-01_14-28-56_000011__061158-066258_radiance_fwd_proj_subset.hdr"
HSI_BIN = LAB1_DIR / "2017-08-01_14-28-56_000011__061158-066258_radiance_fwd_proj_subset.bin"
SPECTRA_XLSX = LAB1_DIR / "Spectra_8_01_2017 but with Red-Blue from 2012.xlsx"

RESULTS_DIR = Path(__file__).resolve().parent / "results"


# Paired sunlit vs shadowed ROIs and structural controls
ROI_DEFS = [
    # (group, condition, label, row, col, tile_size)
    ("Red Panel Center (3x3)", "Sunlit", "lawn_red_sun_3x3", 139, 55, 3),
    ("Red Panel Center (3x3)", "Shadow", "lawn_red_shad_3x3", 161, 57, 3),
    ("Blue Panel Center (3x3)", "Sunlit", "lawn_blue_sun_3x3", 138, 64, 3),
    ("Blue Panel Center (3x3)", "Shadow", "lawn_blue_shad_3x3", 160, 65, 3),
    ("Red Panel+Lawn (5x5)", "Sunlit", "lawn_red_sun_5x5", 139, 55, 5),
    ("Red Panel+Lawn (5x5)", "Shadow", "lawn_red_shad_5x5", 161, 57, 5),
    ("Blue Panel+Lawn (5x5)", "Sunlit", "lawn_blue_sun_5x5", 138, 64, 5),
    ("Blue Panel+Lawn (5x5)", "Shadow", "lawn_blue_shad_5x5", 160, 65, 5),
    ("Red Edge+Lawn (3x3)", "Sunlit", "red_edge_sun_3x3", 141, 55, 3),
    ("Red Edge+Lawn (3x3)", "Shadow", "red_edge_shad_3x3", 163, 57, 3),
    ("Blue Edge+Lawn (3x3)", "Sunlit", "blue_edge_sun_3x3", 140, 64, 3),
    ("Blue Edge+Lawn (3x3)", "Shadow", "blue_edge_shad_3x3", 162, 65, 3),
    ("Uniform Lawn (3x3)", "Sunlit", "pure_lawn_sun_3x3", 133, 50, 3),
    ("Uniform Lawn (3x3)", "Shadow", "pure_lawn_shad_3x3", 160, 48, 3),
    ("Roof Red Reference (3x3)", "Roof", "roof_red_ctr_3x3", 83, 275, 3),
    ("Roof Red Edge (3x3)", "Roof", "roof_red_edge_3x3", 85, 275, 3),
    ("Roof Blue Reference (3x3)", "Roof", "roof_blue_ctr_3x3", 83, 267, 3),
    ("Roof Blue Edge (3x3)", "Roof", "roof_blue_edge_3x3", 85, 267, 3),
    ("Calibration Tarp (3x3)", "White", "white_tarp_3x3", 98, 293, 3),
    ("Calibration Tarp (3x3)", "Dark", "dark_tarp_3x3", 98, 302, 3),
    ("Shadow Edge Lawn (3x3)", "Edge", "shadow_edge_3x3", 150, 50, 3),
]


def load_lab1_cubes():
    """Loads radiance cube, wavelengths, and computes ELM reflectance cube."""
    if not HSI_HDR.exists() or not HSI_BIN.exists() or not SPECTRA_XLSX.exists():
        raise FileNotFoundError(f"Missing Lab 1 dataset files in {LAB1_DIR}")

    hsi_file = envi.open(str(HSI_HDR), str(HSI_BIN))
    radiance = np.asarray(hsi_file.load(), dtype=np.float32)
    wavelengths = np.array([float(w) for w in hsi_file.metadata["wavelength"]], dtype=np.float64)

    # Empirical Line Method (ELM) matching Lab1.py
    white_mean = radiance[97:100, 292:295].mean(axis=(0, 1))
    dark_mean = radiance[97:100, 301:304].mean(axis=(0, 1))

    df = pd.read_excel(SPECTRA_XLSX)
    gray_wl = df.iloc[:, 0].dropna().values
    dark_ref = np.interp(wavelengths, gray_wl, df.iloc[:, 1].dropna().values / 100.0)
    white_ref = np.interp(wavelengths, gray_wl, df.iloc[:, 2].dropna().values / 100.0)

    gain = (white_mean - dark_mean) / (white_ref - dark_ref)
    bias = dark_mean - gain * dark_ref
    refl_all = ((radiance - bias) / gain).astype(np.float32)

    good_mask = (wavelengths >= 430.0) & (wavelengths <= 900.0)
    refl_good = refl_all[:, :, good_mask]

    return {
        "wavelengths": wavelengths,
        "good_mask": good_mask,
        "RADIANCE": radiance,
        "ELM_REFL_ALL": refl_all,
        "ELM_REFL_GOOD": refl_good,
    }


def evaluate_rois(cubes):
    """Evaluates all ROI tiles across all three radiometric representations."""
    rows = []
    for mode in ["RADIANCE", "ELM_REFL_ALL", "ELM_REFL_GOOD"]:
        arr = cubes[mode]
        bands = arr.shape[2]

        # Estimate empirical sensor noise floor from dark tarp 3x3 std across bands
        dark_patch = arr[97:100, 301:304]
        tau_est = float(np.sqrt(np.sum(np.var(dark_patch, axis=(0, 1)))))

        for group, cond, label, r, c, ts in ROI_DEFS:
            d = ts // 2
            patch = arr[r - d : r + d + 1, c - d : c + d + 1]
            k_max = min(9, ts * ts)
            raw_res = extract_tile_heights(patch, tile_size=ts, stride=1, num_endmembers=k_max, unit_normalize=False)
            sph_res = extract_tile_heights(patch, tile_size=ts, stride=1, num_endmembers=k_max, unit_normalize=True)

            m = compute_metrics_from_heights(
                raw_res["heights"],
                raw_res["volumes"],
                raw_res["mean_norm"],
                bands=bands,
                sphere_heights=sph_res["heights"],
                sphere_volumes=sph_res["volumes"],
                noise_tau=tau_est,
            )

            h = raw_res["heights"][0, 0]
            rec = {
                "mode": mode,
                "group": group,
                "condition": cond,
                "label": label,
                "tile_size": ts,
                "row": r,
                "col": c,
                "mean_norm": float(raw_res["mean_norm"][0, 0]),
                "h1": float(h[1]),
                "h2": float(h[2]),
                "h3": float(h[3]),
            }
            for k, v in m.items():
                rec[k] = float(v[0, 0])
            rows.append(rec)

    df_roi = pd.DataFrame(rows)
    return df_roi


def compute_paired_ratios(df_roi):
    """Computes Sunlit / Shadow (and White / Dark) ratios for paired ROIs."""
    pair_specs = [
        ("Red Panel Center (3x3)", "Sunlit", "Shadow"),
        ("Blue Panel Center (3x3)", "Sunlit", "Shadow"),
        ("Red Panel+Lawn (5x5)", "Sunlit", "Shadow"),
        ("Blue Panel+Lawn (5x5)", "Sunlit", "Shadow"),
        ("Red Edge+Lawn (3x3)", "Sunlit", "Shadow"),
        ("Blue Edge+Lawn (3x3)", "Sunlit", "Shadow"),
        ("Uniform Lawn (3x3)", "Sunlit", "Shadow"),
        ("Calibration Tarp (3x3)", "White", "Dark"),
    ]
    metric_cols = [
        "h1", "h2", "maxVol", "V_3D", "SCR_memo_j3", "SCR_lat_j2", "SCR_l2_j2",
        "DRR_1_sum", "DRR_1_mean", "DRR_2_sum", "DRR_2_mean", "DRR_3_sum", "DRR_3_mean",
        "h2_over_h1", "lnV_adaptive", "Omega_k4", "Omega_geom_full", "SCR_reg",
        "Orth_Entropy", "Sphericity_Psi", "BN_Total_L2", "BN_Lat_L1",
        "BN_V3_cbrt", "BN_h1", "Sphere_h1", "Sphere_Total_L2", "Sphere_maxVol",
    ]
    out_rows = []
    for mode in df_roi["mode"].unique():
        sub = df_roi[df_roi["mode"] == mode]
        for grp, c_hi, c_lo in pair_specs:
            r_hi = sub[(sub["group"] == grp) & (sub["condition"] == c_hi)].iloc[0]
            r_lo = sub[(sub["group"] == grp) & (sub["condition"] == c_lo)].iloc[0]
            rec = {"mode": mode, "group": grp, "pair": f"{c_hi}/{c_lo}"}
            for col in metric_cols:
                v_hi = r_hi[col]
                v_lo = r_lo[col]
                rec[f"{col}_hi"] = v_hi
                rec[f"{col}_lo"] = v_lo
                rec[f"{col}_ratio"] = (v_hi / v_lo) if (np.isfinite(v_lo) and abs(v_lo) > 1e-30) else np.nan
            out_rows.append(rec)
    return pd.DataFrame(out_rows)


def evaluate_full_scene(cubes, tile_size=3):
    """Runs full-scene 3x3 sliding window evaluation on ELM_REFL_GOOD and RADIANCE."""
    scene_results = {}
    for mode in ["ELM_REFL_GOOD", "RADIANCE"]:
        arr = cubes[mode]
        bands = arr.shape[2]
        dark_patch = arr[97:100, 301:304]
        tau_est = float(np.sqrt(np.sum(np.var(dark_patch, axis=(0, 1)))))

        raw_res = extract_tile_heights(arr, tile_size=tile_size, stride=1, num_endmembers=9, unit_normalize=False)
        sph_res = extract_tile_heights(arr, tile_size=tile_size, stride=1, num_endmembers=9, unit_normalize=True)
        m = compute_metrics_from_heights(
            raw_res["heights"],
            raw_res["volumes"],
            raw_res["mean_norm"],
            bands=bands,
            sphere_heights=sph_res["heights"],
            sphere_volumes=sph_res["volumes"],
            noise_tau=tau_est,
        )
        m["mean_norm"] = raw_res["mean_norm"]
        m["h1"] = raw_res["heights"][..., 1]
        m["h2"] = raw_res["heights"][..., 2]
        scene_results[mode] = m
    return scene_results


def make_diagnostic_plots(cubes, df_roi, df_pairs, scene_results):
    """Generates summary figures for the Lab 1 illumination evaluation."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: Spatial maps on ELM_REFL_GOOD ---
    m_map = scene_results["ELM_REFL_GOOD"]
    refl = cubes["ELM_REFL_GOOD"]
    wl_good = cubes["wavelengths"][cubes["good_mask"]]
    b_r = np.argmin(np.abs(wl_good - 650))
    b_g = np.argmin(np.abs(wl_good - 550))
    b_b = np.argmin(np.abs(wl_good - 470))
    rgb = np.clip(refl[:, :, [b_r, b_g, b_b]] / 0.35, 0.0, 1.0) ** 0.7

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    ax0 = axes[0, 0]
    ax0.imshow(rgb)
    ax0.set_title("HSI False-True RGB (ELM 430-900 nm)")
    for _, cond, lbl, r, c, ts in ROI_DEFS:
        d = ts // 2
        color = "yellow" if cond == "Shadow" else ("cyan" if cond == "Sunlit" else "white")
        ax0.add_patch(patches.Rectangle((c - d - 0.5, r - d - 0.5), ts, ts, lw=1.2, edgecolor=color, facecolor="none"))

    panels = [
        ("maxVol", "Baseline maxVol (log10)", True),
        ("SCR_lat_j2", "Memo SCR = sum(h2:)/h1", False),
        ("DRR_2_mean", "Reciprocal DRR_2 (log10)", True),
        ("BN_Total_L2", "Brightness-Norm Total / ||mu||", False),
        ("Sphere_Total_L2", "Unit-Sphere MaxD Total", False),
    ]
    for ax, (key, title, use_log) in zip(axes.flat[1:], panels):
        arr = m_map[key].copy()
        if use_log:
            arr = np.log10(np.maximum(arr, 1e-12))
            vmin, vmax = np.nanpercentile(arr, [2, 98])
        else:
            vmin, vmax = np.nanpercentile(arr, [2, 98])
        im = ax.imshow(arr, cmap="inferno", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Lab 1 Airborne HSI (3x3 Sliding Window, ELM Reflectance 430-900 nm)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "lab1_spatial_maps.png", dpi=200)
    plt.close(fig)

    # --- Figure 2: Sunlit / Shadow Invariance Ratio across Paired ROIs ---
    sub_p = df_pairs[df_pairs["mode"] == "ELM_REFL_GOOD"].copy()
    metrics_to_plot = [
        ("maxVol_ratio", "maxVol (Baseline)"),
        ("V_3D_ratio", "V_3D (Baseline)"),
        ("SCR_lat_j2_ratio", "SCR sum(h2:)/h1"),
        ("DRR_1_mean_ratio", "DRR_1 h1/mean(h2:)"),
        ("DRR_2_mean_ratio", "DRR_2 ||h1:2||/mean(h3:)"),
        ("Omega_k4_ratio", "Omega_k4 (h2*h3/h1)"),
        ("BN_Total_L2_ratio", "BN_Total / ||mu||"),
        ("Sphere_Total_L2_ratio", "Unit-Sphere Total"),
    ]
    fig, ax = plt.subplots(figsize=(14, 6.5))
    x = np.arange(len(sub_p))
    w = 0.10
    for idx, (col, lbl) in enumerate(metrics_to_plot):
        vals = np.log10(np.maximum(sub_p[col].values, 1e-6))
        ax.bar(x + (idx - len(metrics_to_plot) / 2) * w, vals, width=w, label=lbl)

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2, label="Exact Invariance (Ratio = 1.0)")
    ax.axhspan(np.log10(0.8), np.log10(1.25), color="green", alpha=0.10, label="+/-25% Band")
    ax.set_xticks(x)
    ax.set_xticklabels(sub_p["group"], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("log10(Sunlit / Shadow Ratio)  [0 = invariant]")
    ax.set_title("Illumination Invariance Test (ELM Reflectance 430-900 nm): Sunlit vs. Shadowed Pairs")
    ax.legend(ncol=3, fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "lab1_sun_shadow_ratios.png", dpi=200)
    plt.close(fig)

    # --- Figure 3: Discrimination Failure on Uniform Lawn vs Panel Edge ---
    sub_roi = df_roi[df_roi["mode"] == "ELM_REFL_GOOD"]
    focus_labels = [
        "pure_lawn_sun_3x3", "pure_lawn_shad_3x3", "shadow_edge_3x3",
        "white_tarp_3x3", "dark_tarp_3x3",
        "red_edge_sun_3x3", "red_edge_shad_3x3",
        "blue_edge_sun_3x3", "blue_edge_shad_3x3",
        "roof_red_edge_3x3", "roof_blue_edge_3x3",
    ]
    sub_f = sub_roi.set_index("label").loc[focus_labels].reset_index()
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.2))
    for ax, (mcol, title) in zip(
        axes,
        [
            ("SCR_lat_j2", "Memo SCR = sum(h2:)/h1"),
            ("DRR_2_mean", "Reciprocal DRR_2"),
            ("BN_Total_L2", "BN_Total / ||mu||"),
            ("Sphere_Total_L2", "Unit-Sphere Total"),
        ],
    ):
        colors = [
            "#4c72b0", "#2b4b7c", "#dd8452", "#8c8c8c", "#333333",
            "#c44e52", "#812629", "#55a868", "#2d6a3e", "#9467bd", "#17becf",
        ]
        ax.barh(np.arange(len(sub_f)), sub_f[mcol], color=colors)
        ax.set_yticks(np.arange(len(sub_f)))
        ax.set_yticklabels(sub_f["label"] if ax is axes[0] else [""] * len(sub_f), fontsize=8.5)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Uniform Surfaces & Shadow Edges vs. Material Transitions (ELM 430-900 nm)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "lab1_uniform_vs_edge_contrast.png", dpi=200)
    plt.close(fig)

    # --- Figure 4: Zoomed Lawn (Sun/Shadow) & Cluttered Rooftop Comparison ---
    fig, axes = plt.subplots(2, 6, figsize=(20, 7.2))
    crops = [
        ("Lawn Sun vs. Shadow Panels", slice(128, 172), slice(42, 78)),
        ("Cluttered Rooftop Reference Panels", slice(72, 108), slice(255, 315)),
    ]
    zoom_cols = [
        ("RGB", "RGB Context", False),
        ("maxVol", "maxVol (log10)", True),
        ("SCR_lat_j2", "SCR = sum(h2:)/h1", False),
        ("DRR_1_sum", "DRR_1_sum = h1/sum(h2:) (log10)", True),
        ("DRR_2_sum", "DRR_2_sum (log10)", True),
        ("DRR_2_mean", "DRR_2_mean (log10)", True),
    ]
    for row_idx, (crop_title, rs, cs) in enumerate(crops):
        rs_m = slice(rs.start - 1, rs.stop - 1)
        cs_m = slice(cs.start - 1, cs.stop - 1)
        for col_idx, (mkey, mtitle, use_log) in enumerate(zoom_cols):
            ax = axes[row_idx, col_idx]
            if mkey == "RGB":
                ax.imshow(rgb[rs, cs])
            else:
                sub_arr = m_map[mkey][rs_m, cs_m].copy()
                if use_log:
                    sub_arr = np.log10(np.maximum(sub_arr, 1e-12))
                vmin, vmax = np.nanpercentile(sub_arr, [2, 98])
                im = ax.imshow(sub_arr, cmap="inferno", vmin=vmin, vmax=vmax)
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            if row_idx == 0:
                ax.set_title(mtitle, fontsize=10, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(crop_title, fontsize=9.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Zoomed Material-Transition Contrast: Sunlit & Shadowed Lawn vs. Cluttered Rooftop", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "lab1_drr_zoom_comparison.png", dpi=200)
    plt.close(fig)


def run():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cubes = load_lab1_cubes()
    df_roi = evaluate_rois(cubes)
    df_pairs = compute_paired_ratios(df_roi)
    scene_results = evaluate_full_scene(cubes, tile_size=3)
    make_diagnostic_plots(cubes, df_roi, df_pairs, scene_results)

    df_roi.to_csv(RESULTS_DIR / "lab1_roi_metrics.csv", index=False)
    df_pairs.to_csv(RESULTS_DIR / "lab1_paired_ratios.csv", index=False)

    # Full-scene sunlit vs shadow lawn distribution summary (using NIR brightness threshold on ELM_REFL_GOOD)
    m_good = scene_results["ELM_REFL_GOOD"]
    mean_norm = m_good["mean_norm"]
    # Classify scene tiles into shadow (bottom 20% norm) vs sunlit (top 60% norm, excluding saturated panels)
    q20, q40, q95 = np.nanpercentile(mean_norm, [20, 40, 95])
    shad_mask = np.isfinite(mean_norm) & (mean_norm <= q20)
    sun_mask = np.isfinite(mean_norm) & (mean_norm >= q40) & (mean_norm <= q95)

    dist_rows = []
    for k, arr in m_good.items():
        if k in ("mean_norm",):
            continue
        sun_med = float(np.nanmedian(arr[sun_mask]))
        shad_med = float(np.nanmedian(arr[shad_mask]))
        sun_iqr = float(np.nanpercentile(arr[sun_mask], 75) - np.nanpercentile(arr[sun_mask], 25))
        shad_iqr = float(np.nanpercentile(arr[shad_mask], 75) - np.nanpercentile(arr[shad_mask], 25))
        dist_rows.append({
            "metric": k,
            "sun_median": sun_med,
            "shad_median": shad_med,
            "sun_to_shad_median_ratio": sun_med / shad_med if abs(shad_med) > 1e-30 else np.nan,
            "sun_iqr": sun_iqr,
            "shad_iqr": shad_iqr,
        })
    df_dist = pd.DataFrame(dist_rows)
    df_dist.to_csv(RESULTS_DIR / "lab1_scene_sun_vs_shadow_dist.csv", index=False)
    print("Lab 1 illumination evaluation complete. Results saved to:", RESULTS_DIR)
    return df_roi, df_pairs, df_dist


if __name__ == "__main__":
    run()
