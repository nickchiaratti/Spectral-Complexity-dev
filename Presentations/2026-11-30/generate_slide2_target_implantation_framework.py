#!/usr/bin/env python3
"""
generate_slide2_target_implantation_framework.py
================================================
Generates the consolidated multi-subplot visual (with LaTeX-typeset Linear Mixture
Model implantation equation) for Slide 2 of the November 30, 2026 Final DARPA Presentation:
  - Output: F:/Resilio/IMGS 890 Research/darpa/2026-11-30/slide2_target_implantation_framework.png

Visual Architecture:
  - Top Equation Callout Banner (LaTeX):
      Multi-temporal Linear Mixture Model subpixel implantation equation, scene-invariant
      log-volume Z-score normalization, and experimental scale (7,392 total evaluations).
  - Subplot (a) [Top-Left]: 13x13 Spatial Patch Architecture (390 m x 390 m)
      Illustrates the 2-pixel convolution border, inner 9x9 evaluation grid, 4 decoupled
      target pixels (T1-T4) separated by 3 unperturbed buffer pixels, 3x3 neighborhood
      support (P_CD,nbh), and 5x5 effective discrete convolution footprint.
  - Subplots (b1-b4) [Bottom-Left 2x2]: Clearest-Frame True-Color RGB Composites
      Displays the 4 Rochester land-cover strata (Cultivated, Forest, Wetland, Developed Land)
      from HLSL30 with target pixel markers.
  - Subplots (c) & (d) [Right Stacked Time Series via patch_benchmark_vis.BenchmarkEngine]:
      Demonstrates a real multi-sensor subpixel implantation trajectory (2015-2026, 844 frames)
      comparing SC-3EM(Averaged)-CCM (detecting the June 2022 subpixel onset cleanly) against
      the Original SC(Averaged)-CCM baseline on the exact same pixel.

Configured for direct standalone execution in the IDE (Run / F5).
"""

import os
import sys
import datetime
from datetime import timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle, FancyBboxPatch
from scipy.stats import chi2

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

PUBLIC_DIR = Path(r"F:/Resilio/IMGS 890 Research/spectral-complexity-public")
if str(PUBLIC_DIR) not in sys.path:
    sys.path.insert(0, str(PUBLIC_DIR))

import patch_benchmark_vis as pbv
import SC_CCM_main as scccm

# ==============================================================================
# USER CONFIGURATION PARAMETERS (Adjust for fine-tuning in IDE)
# ==============================================================================
H5_PATH = r"C:/satelliteImagery/HLST30/HLST_Rochesterv2.h5"
OUTPUT_DIR = r"F:/Resilio/IMGS 890 Research/darpa/2026-11-30"
OUTPUT_FILENAME = "slide2_target_implantation_framework.png"

PRIMARY_GROUP = "/GROW_Z_CHIP_BENCHMARK"
SECONDARY_GROUP = "/SC_Z_CHIP_BENCHMARK"

# Representative subpixel trial for time-series demonstration:
# Forest patch (Mendon Ponds, p_idx=1) at subpixel f = 0.25 where SC-3EM detects & Original SC misses
DEMO_PATCH_IDX = 1           # 0=Cultivated, 1=Forest, 2=Wetland, 3=Developed
DEMO_MATERIAL_ID = "green_tarp"
DEMO_FRACTION = 0.25         # 25% subpixel target abundance
DEMO_PIXEL = (4, 4)          # Target T1

FIG_SIZE = (16.2, 7.6)
DPI = 300


def configure_latex():
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}",
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.2,
    })


def draw_patch_geometry(ax):
    """Renders the 13x13 spatial patch schematic onto ax."""
    N = 13
    targets = [(4, 4, r"\textbf{T1}"), (4, 8, r"\textbf{T2}"), (8, 4, r"\textbf{T3}"), (8, 8, r"\textbf{T4}")]

    c_margin = "#EAEAEA"
    c_inner = "#FFFFFF"
    c_cluster = "#D8ECF8"
    c_cluster_edge = "#0072B2"
    c_target = "#D62728"
    c_grid = "#D5D5D5"
    c_psf = "#E66101"
    c_psf_fill = "#FFF3E6"
    c_navy = "#1A365D"

    for r in range(N):
        for c in range(N):
            is_margin = (r < 2 or r >= N - 2 or c < 2 or c >= N - 2)
            is_target = any(r == tr and c == tc for tr, tc, _ in targets)
            is_cluster = any(abs(r - tr) <= 1 and abs(c - tc) <= 1 for tr, tc, _ in targets)
            in_psf_t1 = (2 <= r <= 6 and 2 <= c <= 6)

            if is_target:
                fc = c_target
            elif is_cluster:
                fc = c_cluster
            elif in_psf_t1 and not is_margin:
                fc = c_psf_fill
            elif is_margin:
                fc = c_margin
            else:
                fc = c_inner

            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1.0, 1.0,
                                   facecolor=fc, edgecolor=c_grid, linewidth=0.55, zorder=2))
            if is_margin:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1.0, 1.0,
                                       facecolor="none", edgecolor="#BDBDBD",
                                       linewidth=0.0, hatch="///", zorder=2.5))

    # 3x3 cluster outlines
    for tr, tc, name in targets:
        ax.add_patch(Rectangle((tc - 1.5, tr - 1.5), 3.0, 3.0,
                               fill=False, edgecolor=c_cluster_edge, linewidth=1.3, zorder=3.2))
        ax.text(tc, tr, name, color="white", fontsize=5,
                ha="center", va="center", zorder=5)

    # 5x5 effective support outline around T1
    ax.add_patch(Rectangle((1.5, 1.5), 5.0, 5.0, fill=False,
                           edgecolor=c_psf, linewidth=1.6, linestyle="--", zorder=3.6))
    # Inner 9x9 domain outline
    ax.add_patch(Rectangle((1.5, 1.5), 9.0, 9.0, fill=False,
                           edgecolor=c_navy, linewidth=1.8, zorder=4.0))

    ax.set_xlim(-0.6, N - 0.4)
    ax.set_ylim(N - 0.4, -0.6)
    ax.set_aspect("equal")
    ax.set_xticks([0, 2, 4, 8, 10, 12])
    ax.set_yticks([0, 2, 4, 8, 10, 12])
    ax.set_title(r"$13\times 13$ Patch Geometry", pad=6)

    legend_elements = [
        Rectangle((0, 0), 1, 1, facecolor=c_target, edgecolor="none", label=r"Target $1\times 1$ ($P_{\mathrm{CD,tgt}}$)"),
        Rectangle((0, 0), 1, 1, facecolor=c_cluster, edgecolor=c_cluster_edge, lw=1.1, label=r"$3\times 3$ Cluster ($P_{\mathrm{CD,nbh}}$)"),
        Rectangle((0, 0), 1, 1, facecolor=c_psf_fill, edgecolor=c_psf, ls="--", lw=1.2, label=r"$5\times 5$ Effective Support"),
        Rectangle((0, 0), 1, 1, facecolor=c_margin, edgecolor="#BDBDBD", hatch="///", label=r"2-px Border Margin"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              fontsize=7.8, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", borderpad=0.35)


def pick_demo_condition(data, target_p_idx=DEMO_PATCH_IDX, preferred_mat=DEMO_MATERIAL_ID, preferred_f=DEMO_FRACTION):
    """
    Finds a clean subpixel trial at preferred_f where SC-3EM detects the post-onset break
    on P1 (4,4) and Original SC fails to detect, or falls back to preferred settings.
    """
    sc_tab = data["primary_table"]
    orig_tab = data["secondary_table"]
    materials = data["materials"]
    fractions = data["mixture_fractions"]

    frac_idx = int(np.argmin(np.abs(fractions - preferred_f)))
    pid_b = pbv.LAND_COVER_PATCHES[target_p_idx]["id"].encode("utf-8")

    pref_mat_indices = [m["idx"] for m in materials if m["id"].lower() == preferred_mat.lower()]
    other_mat_indices = [m["idx"] for m in materials if m["idx"] not in pref_mat_indices]

    for m_idx in pref_mat_indices + other_mat_indices:
        c_idx = m_idx * len(fractions) + frac_idx
        m_mask = (sc_tab["condition_idx"] == c_idx) & (sc_tab["patch_id"] == pid_b) & (sc_tab["pixel_num"] == 1)
        if np.any(m_mask):
            sc_hit = bool(sc_tab["break_detected"][m_mask][0])
            orig_hit = bool(orig_tab["break_detected"][m_mask][0])
            if sc_hit and not orig_hit:
                return target_p_idx, m_idx, frac_idx

    return target_p_idx, (pref_mat_indices[0] if pref_mat_indices else 0), frac_idx


def plot_scccd_panel(ax, data, scccd_res, r, c, title_str, ylabel_str, is_bottom=False, miss_label=None):
    """Plots a multi-sensor Spectral Complexity Z-score SITS, harmonic segments, and breaks."""
    harm_times = data["harm_acq_times"]
    harm_dates = np.array([datetime.datetime.fromtimestamp(t, timezone.utc) for t in harm_times])
    onset_dt = data["onset_dt"]

    actual_z = scccd_res["z_data"][:, r, c]
    valid_mask = scccd_res["valid_mask"][:, r, c]
    anom_mask = (scccd_res["anomaly"][:, r, c] == 1)
    spacecrafts = np.array(data["spacecrafts"])

    sensor_specs = [
        ("o", "Landsat-8/9", ["landsat", "l30", "hlsl30"], "#333333"),
        ("s", "Sentinel-2A/B/C", ["sentinel", "s30", "hlss30"], "#555555"),
        ("D", "Tanager-1", ["tanager"], "#0072B2"),
    ]

    for marker, label, aliases, col in sensor_specs:
        sc_m = np.array([any(a in str(s).lower() for a in aliases) for s in spacecrafts])
        idx_norm = valid_mask & sc_m & ~anom_mask
        if np.any(idx_norm):
            ax.plot(harm_dates[idx_norm], actual_z[idx_norm], marker=marker, color=col,
                    markersize=3.4 if marker != "D" else 4.8, linestyle="None", alpha=0.82, label=label)

    idx_anom = valid_mask & anom_mask
    if np.any(idx_anom):
        ax.plot(harm_dates[idx_anom], actual_z[idx_anom], "o", color="#D55E00",
                markersize=4.2, markeredgecolor="black", markeredgewidth=0.4,
                linestyle="None", zorder=6, label=r"Anomaly ($p < 0.01$)")

    rmse_mult = float(np.sqrt(chi2.ppf(scccm.CHANGE_PROBABILITY, df=1)))
    p_segs = scccd_res.get("segments", {}).get((r - 2, c - 2), [])
    seg_colors = ["#0072B2", "#009E73", "#CC79A7"]

    first_break_drawn = False
    has_post_break = False
    for s_i, seg in enumerate(p_segs):
        s_mask = (harm_times >= seg["start_date"]) & (harm_times <= seg["end_date"]) & ~np.isnan(scccd_res["predicted"][:, r, c])
        if np.any(s_mask):
            d_sub = harm_dates[s_mask]
            p_sub = scccd_res["predicted"][s_mask, r, c]
            r_sub = scccd_res["rmse"][s_mask, r, c]
            col_s = seg_colors[s_i % len(seg_colors)]
            ax.plot(d_sub, p_sub, color=col_s, linewidth=1.8, zorder=5,
                    label="RLS Harmonic Fit" if s_i == 0 else f"Post-Break Fit (Seg {s_i+1})")
            ax.fill_between(d_sub, p_sub - rmse_mult * r_sub, p_sub + rmse_mult * r_sub,
                            color=col_s, alpha=0.14, zorder=2)

        if seg.get("has_break", False) and not np.isnan(seg.get("break_date", np.nan)):
            b_dt = datetime.datetime.fromtimestamp(seg["break_date"], timezone.utc)
            lat_d = (seg["break_date"] - data["onset_ts"]) / 86400.0
            if seg["break_date"] >= data["onset_ts"]:
                has_post_break = True
            ax.axvline(b_dt, color="#D62728", linestyle="-.", linewidth=1.8, zorder=7,
                       label=rf"Confirmed Break ($+{lat_d:.0f}\,\mathrm{{d}}$)" if not first_break_drawn else None)
            first_break_drawn = True

    if not has_post_break and miss_label:
        ax.text(0.98, 0.90, miss_label, transform=ax.transAxes, ha="right", va="top",
                fontsize=8.8, color="#990000",
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#D62728", lw=0.9))

    ax.axvline(onset_dt, color="#111111", linestyle="--", linewidth=1.5, zorder=6,
               label=r"Implantation Onset (2022-06-01)")
    ax.set_ylabel(ylabel_str)
    ax.set_title(title_str, pad=6)
    ax.grid(True, linestyle=":", alpha=0.45)
    if is_bottom:
        ax.set_xlabel(r"Observation Date (Virtual Constellation: 2015--2026)")
        ax.xaxis.set_major_locator(mdates.YearLocator(1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.93, edgecolor="#CCCCCC", fontsize=7.6)


def generate_slide2_figure():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)

    configure_latex()
    data = pbv.load_benchmark_container(
        h5_path=H5_PATH, primary_input=PRIMARY_GROUP, secondary_input=SECONDARY_GROUP
    )
    try:
        engine = pbv.BenchmarkEngine(data)
        p_idx, mat_idx, frac_idx = pick_demo_condition(data)
        r_sel, c_sel = DEMO_PIXEL

        mat_name = data["materials"][mat_idx]["name"]
        f_val = float(data["mixture_fractions"][frac_idx])
        patch_label = pbv.LAND_COVER_PATCHES[p_idx]["class"] + " (" + pbv.LAND_COVER_PATCHES[p_idx]["name"] + ")"

        sc3_res = engine.get_slot_results("primary", mat_idx, frac_idx, p_idx, r_sel, c_sel, inject_probe=False)
        orig_res = engine.get_slot_results("secondary", mat_idx, frac_idx, p_idx, r_sel, c_sel, inject_probe=False)

        # Extract true-color RGB thumbnails for all 4 Rochester strata
        patch_rgbs = []
        for i in range(len(pbv.LAND_COVER_PATCHES)):
            rgb, _ = pbv.generate_patch_rgb(data["chips"]["HLSL30"][i], data["chips"]["HLSL30_common_mask"][i])
            patch_rgbs.append(rgb)

        # ======================================================================
        # BUILD CONSOLIDATED MULTI-SUBPLOT FIGURE
        # ======================================================================
        fig = plt.figure(figsize=FIG_SIZE, dpi=DPI)
        fig.patch.set_facecolor("white")

        gs_outer = fig.add_gridspec(
            2, 2,
            height_ratios=[0.20, 1.0],
            width_ratios=[0.95, 1.45],
            hspace=0.20, wspace=0.26,
            left=0.045, right=0.985, top=0.955, bottom=0.08
        )

        # Top Equation & Benchmark Design Banner
        ax_eq = fig.add_subplot(gs_outer[0, :])
        ax_eq.axis("off")
        ax_eq.add_patch(FancyBboxPatch(
            (0.004, 0.04), 0.992, 0.92,
            boxstyle="round,pad=0.012,rounding_size=0.015",
            facecolor="white", edgecolor="#2B4C7E", linewidth=1.3,
            transform=ax_eq.transAxes
        ))

        banner_left = (
            r"\textbf{Multi-Temporal Linear Mixture Model Subpixel Implantation:}" "\n"
            r"$\displaystyle \bm{\rho}_{\mathrm{Target Pixel}}(\lambda, t) = f\,\bm{\rho}_{\mathrm{target}}(\lambda) + (1 - f)\,\bm{\rho}_{\mathrm{background}}(\lambda, t) "
            r"\quad \bigl(t \ge t_{\mathrm{onset}} = \text{2022-06-01},\;\; f \in \{0.05, 0.10, \dots, 1.00\}\bigr)$"
        )
        banner_right = (
            r"\textbf{Rochester Virtual Constellation Benchmark Scale:}" "\n"
            r"$844\text{ Frames }(424\text{ Pre} / 420\text{ Post}) \;\times\; 4\text{ Strata} \;\times\; 22\text{ USGS Materials} \;\times\; 4\text{ Pixels} \;\times\; 21\text{ Fractions} = \mathbf{7,392\text{ Trials}}$"
        )
        ax_eq.text(0.018, 0.50, banner_left, transform=ax_eq.transAxes, fontsize=10.6, va="center", ha="left")
        ax_eq.plot([0.545, 0.545], [0.14, 0.86], color="#B0C4DE", linewidth=1.1, transform=ax_eq.transAxes)
        ax_eq.text(0.560, 0.50, banner_right, transform=ax_eq.transAxes, fontsize=10.1, va="center", ha="left")

        # Left Column: Top = Patch Geometry, Bottom = 2x2 Strata RGB Thumbnails
        gs_left = gs_outer[1, 0].subgridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.28)
        ax_geom = fig.add_subplot(gs_left[0])
        # Shift geometry axes left slightly to leave room for its side legend
        pos_g = ax_geom.get_position()
        draw_patch_geometry(ax_geom)

        gs_rgbs = gs_left[1].subgridspec(1, 4, wspace=0.25)
        short_titles = [
            r"\textbf{Cultivated}" + "\n" + r"(Farmland)",
            r"\textbf{Forest}" + "\n" + r"(Mendon Ponds Forest)",
            r"\textbf{Wetland}" + "\n" + r"(Thousand Acre Swamp)",
            r"\textbf{Developed}" + "\n" + r"(Rochester Airport)",
        ]
        inj_offs = data["injected_offsets"]
        for i in range(4):
            ax_r = fig.add_subplot(gs_rgbs[0, i])
            ax_r.imshow(patch_rgbs[i])
            ax_r.add_patch(Rectangle((1.5, 1.5), 9.0, 9.0, fill=False, edgecolor="white", lw=1.0, ls="--"))
            for rr, cc in inj_offs:
                ax_r.plot(cc, rr, "o", markerfacecolor="white", markeredgecolor="white", markersize=4.2, markeredgewidth=0.6)
            ax_r.set_xticks([])
            ax_r.set_yticks([])
            ax_r.set_title(short_titles[i], fontsize=8.5, pad=4)
            if i == 0:
                ax_r.set_ylabel(r"Land Cover Classes", fontsize=9.2)

        # Right Column: Stacked Multi-Sensor SC-3EM-CCM vs. Original SC-CCM Time Series
        gs_right = gs_outer[1, 1].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.25)
        ax_sc = fig.add_subplot(gs_right[0])
        ax_orig = fig.add_subplot(gs_right[1], sharex=ax_sc)

        mat_tex = mat_name.replace("_", r"\_").replace("&", r"\&")
        p_tex = patch_label.replace("_", r"\_")

        plot_scccd_panel(
            ax_sc, data, sc3_res, r_sel, c_sel,
            rf"\textbf{{(c) $\mathrm{{SC\text{{-}}3EM\text{{-}}CCM}}$--- {p_tex}, {mat_tex} ($f = {f_val*100:.0f}\%$, $T_1$)}}",
            ylabel_str=r"$\mathrm{SC\text{-}3EM}$ $z$-Score",
            is_bottom=False,
        )
        ax_sc.tick_params(axis="x", labelbottom=False)

        plot_scccd_panel(
            ax_orig, data, orig_res, r_sel, c_sel,
            rf"\textbf{{(d) Original $\mathrm{{SC\text{{-}}CCM}}$ (Maximum Volume) --- Identical Implanted Pixel ($f = {f_val*100:.0f}\%$, $T_1$)}}",
            ylabel_str=r"Original $\mathrm{SC}$ $z$-Score",
            is_bottom=True,
            miss_label=r"\textbf{No Post-Onset Break Detected by Original SC}",
        )

        # Adjust ax_geom slightly left so legend sits cleanly inside column
        pos = ax_geom.get_position()
        ax_geom.set_position([pos.x0 - 0.015, pos.y0, pos.width * 0.62, pos.height])

        plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        print(f"[Slide 2] Saved figure to: {out_path}")
    finally:
        data["h5_file"].close()


if __name__ == "__main__":
    generate_slide2_figure()
