#!/usr/bin/env python3
"""
generate_slide4_sc3em_vs_pyccd_benchmark.py
===========================================
Generates the consolidated multi-subplot detailed comparison figure for Slide 4
of the November 30, 2026 Final DARPA Presentation, focusing strictly on the
updates between the new 3-Endmember Normalized Cumulative Volume with Geometric-Mean
spatial averaging (SC-3EM) and the Original Max-Volume Gramian method (Original SC),
with NO PyCCD comparison:
  - Output: F:/Resilio/IMGS 890 Research/darpa/2026-11-30/slide4_sc3em_detailed_comparison.png

Subplots:
  - Top Banner: Quantitative summary of SC-3EM vs. Original SC across 1x1 center-pixel
      sensitivity (74.35% vs. 66.94%), 3x3 neighborhood sensitivity (80.09% vs. 72.21%),
      and mean detection latency (40.7 d vs. 45.7 d).
  - Subplot (a) [Left]: Stratified Detection Latency Distributions (10-90%, IQR, Median, Mean)
      Paired comparison between SC-3EM(Geom.) and Original SC(MaxVol) on 1x1 center pixels.
  - Subplot (b1-b2) [Center]: Minimum Detectable Mixture Fraction Matrix (f_min at P_CD >= 75%)
      Side-by-side 22-material x 5-column contrast heatmap comparing SC-3EM vs. Original SC.
  - Subplot (c) [Right]: 3x3 Spatial Neighborhood Support Comparison (SC-3EM vs. Original SC)
      Compares 1x1 center-pixel and 3x3 cluster sensitivity curves across mixture fractions
      for SC-3EM(nbhd), SC-3EM(Geom.), and Original SC(MaxVol).

Configured for direct standalone execution in the IDE (Run / F5).
"""

import os
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.colors as mcolors
from matplotlib.patches import FancyBboxPatch

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

PUBLIC_DIR = Path(r"F:/Resilio/IMGS 890 Research/spectral-complexity-public")
if str(PUBLIC_DIR) not in sys.path:
    sys.path.insert(0, str(PUBLIC_DIR))

import plot_stratified_benchmark_results as pbench

# ==============================================================================
# USER CONFIGURATION PARAMETERS (Adjust for fine-tuning in IDE)
# ==============================================================================
H5_PATH = r"C:/satelliteImagery/HLST30/HLST_Rochesterv2.h5"
OUTPUT_DIR = r"F:/Resilio/IMGS 890 Research/darpa/2026-11-30"
OUTPUT_FILENAME = "slide4_sc3em_detailed_comparison.png"

SC3EM_AVG_GROUP = "/GROW_Z_CHIP_BENCHMARK"
SC3EM_NBHD_GROUP = "/GROW_NBHD_Z_CHIP_BENCHMARK"
ORIG_AVG_GROUP = "/SC_Z_CHIP_BENCHMARK"

FIG_SIZE = (16.6, 7.3)
DPI = 300


def configure_latex():
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}",
        "axes.labelsize": 10.2,
        "axes.titlesize": 11.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 7.8,
    })


def compute_fmin_matrices(sc3_tab, orig_tab, fractions, patch_ids, material_groups):
    """Computes (n_mats, 5) f_min matrices at P_CD >= 75% for SC-3EM and Original SC."""
    flat_materials = []
    for grp in material_groups:
        for m_id, m_name in grp["materials"]:
            flat_materials.append((m_id, m_name, grp["group"]))

    n_mats = len(flat_materials)
    n_cols = len(patch_ids) + 1
    undetected = 1.05

    mat_sc3 = np.full((n_mats, n_cols), undetected, dtype=np.float32)
    mat_orig = np.full((n_mats, n_cols), undetected, dtype=np.float32)

    pos_fracs = fractions[fractions > 0.0]

    for r_i, (m_id, m_name, _) in enumerate(flat_materials):
        m_mask = (sc3_tab["material_id"] == m_id.encode()) & (sc3_tab["material_name"] == m_name.encode())
        for c_i in range(n_cols):
            if c_i < len(patch_ids):
                p_mask = m_mask & (sc3_tab["patch_id"] == patch_ids[c_i].encode())
            else:
                p_mask = m_mask

            for f in pos_fracs:
                fm = p_mask & np.isclose(sc3_tab["mixture_fraction"], f)
                if np.any(fm):
                    if mat_sc3[r_i, c_i] > 1.0 and np.mean(sc3_tab["break_detected"][fm]) >= 0.75:
                        mat_sc3[r_i, c_i] = float(f)
                    if mat_orig[r_i, c_i] > 1.0 and np.mean(orig_tab["break_detected"][fm]) >= 0.75:
                        mat_orig[r_i, c_i] = float(f)

    return flat_materials, mat_sc3, mat_orig


def shorten_mat_label(name):
    clean = name.split("(")[0].strip()
    clean = (
        clean.replace("Montmorillonite", "Mont.")
        .replace("Galvanized Sheet Metal", "Galvanized Steel")
        .replace("Yellow-Green Aspen Leaf", "Aspen Leaf")
        .replace("Healthy Maple Leaves", "Maple Leaves")
        .replace("Burn Area Traverse", "Burn Traverse")
        .replace("Burn Area Surface", "Burn Surface")
    )
    return clean.replace("_", r"\_").replace("&", r"\&")


def generate_slide4_figure():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)

    configure_latex()
    data_avg = pbench.load_benchmark_data(H5_PATH, primary_input=SC3EM_AVG_GROUP, secondary_input=ORIG_AVG_GROUP)
    data_nbhd = pbench.load_benchmark_data(H5_PATH, primary_input=SC3EM_NBHD_GROUP, secondary_input=ORIG_AVG_GROUP)

    sc3_tab = data_avg["sc_table"]
    sc3_clust = data_avg["sc_table_cluster"]
    nbhd_clust = data_nbhd["sc_table_cluster"]
    orig_tab = data_avg["py_table"]  # Secondary slot holds Original SC(MaxVol)

    # Compute 3x3 cluster detections for Original SC as well
    # Using load_benchmark_data with ORIG_AVG_GROUP as primary
    data_orig_prim = pbench.load_benchmark_data(H5_PATH, primary_input=ORIG_AVG_GROUP, secondary_input=SC3EM_AVG_GROUP)
    orig_clust = data_orig_prim["sc_table_cluster"]

    fractions = data_avg["fractions"]
    f_pcts = fractions * 100.0
    patch_ids = data_avg["patch_ids"]
    material_groups = data_avg["material_groups"]

    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI)
    fig.patch.set_facecolor("white")

    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[0.16, 1.0],
        width_ratios=[1.02, 1.25, 0.98],
        hspace=0.19, wspace=0.31,
        left=0.045, right=0.985, top=0.955, bottom=0.085
    )

    # --------------------------------------------------------------------------
    # Top Summary Banner (Strictly SC-3EM vs. Original SC)
    # --------------------------------------------------------------------------
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.axis("off")
    ax_top.add_patch(FancyBboxPatch(
        (0.004, 0.05), 0.992, 0.90,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor="#F4F7FB", edgecolor="#2B4C7E", linewidth=1.3,
        transform=ax_top.transAxes
    ))

    ov_sc3 = float(sc3_tab["break_detected"].mean() * 100.0)
    ov_orig = float(orig_tab["break_detected"].mean() * 100.0)
    ov_nb3 = float(nbhd_clust["break_detected"].mean() * 100.0)
    ov_orig_cl = float(orig_clust["break_detected"].mean() * 100.0)

    lat_sc3_all = sc3_tab["latency_days"][sc3_tab["break_detected"] & ~np.isnan(sc3_tab["latency_days"])]
    lat_orig_all = orig_tab["latency_days"][orig_tab["break_detected"] & ~np.isnan(orig_tab["latency_days"])]

    banner_txt = (
        rf"\textbf{{Spectral Complexity Evolution ($\mathrm{{SC\text{{-}}3EM}}$ vs.\ $\mathrm{{SC\text{{-}}Original}}$, $N = {len(sc3_tab):,d}$):}} \quad "
        rf"$1\times 1$ $P_{{\mathrm{{CD,tgt}}}}$: \textbf{{{ov_sc3:.2f}\%}} vs.\ {ov_orig:.2f}\% (\textbf{{+{ov_sc3 - ov_orig:.2f}\,pp}}) "
        rf"\;\big|\; $3\times 3$ $P_{{\mathrm{{CD,nbh}}}}$: \textbf{{{ov_nb3:.2f}\%}} vs.\ {ov_orig_cl:.2f}\% "
        rf"\;\big|\; Mean Latency: \textbf{{{np.mean(lat_sc3_all):.1f}\,d}} vs.\ {np.mean(lat_orig_all):.1f}\,d"
    )
    ax_top.text(0.50, 0.50, banner_txt, transform=ax_top.transAxes,
                fontsize=9.6, ha="center", va="center", color="#111111")

    # --------------------------------------------------------------------------
    # Column 0: Stratified Detection Latency Distributions (SC-3EM vs. Original SC)
    # --------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[1, 0])
    cats = list(patch_ids) + ["OVERALL"]
    cat_labels = [pbench.STRATA_DISPLAY.get(p, p) for p in patch_ids] + [r"\textbf{Overall}"]
    y_positions = np.arange(len(cats) - 1, -1, -1, dtype=float)

    ax_a.axhline(0.5, color="#888888", linestyle="--", linewidth=0.8, zorder=1)
    ax_a.grid(True, axis="x", linestyle=":", alpha=0.45)

    offset = 0.16
    max_q90 = 0.0
    for y_pos, cat in zip(y_positions, cats):
        if cat == "OVERALL":
            m3 = sc3_tab["break_detected"] & ~np.isnan(sc3_tab["latency_days"])
            mo = orig_tab["break_detected"] & ~np.isnan(orig_tab["latency_days"])
        else:
            pb = cat.encode()
            m3 = (sc3_tab["patch_id"] == pb) & sc3_tab["break_detected"] & ~np.isnan(sc3_tab["latency_days"])
            mo = (orig_tab["patch_id"] == pb) & orig_tab["break_detected"] & ~np.isnan(orig_tab["latency_days"])

        for arr, y_off, col, mk in [
            (sc3_tab["latency_days"][m3], +offset, "#0072B2", "o"),
            (orig_tab["latency_days"][mo], -offset, "#777777", "s"),
        ]:
            if len(arr) == 0:
                continue
            q10, q25, med, q75, q90 = np.percentile(arr, [10, 25, 50, 75, 90])
            mn = float(np.mean(arr))
            max_q90 = max(max_q90, q90, mn)
            y = y_pos + y_off

            ax_a.plot([q10, q90], [y, y], color=col, lw=1.3, alpha=0.8, zorder=2)
            ax_a.plot([q10, q10], [y - 0.05, y + 0.05], color=col, lw=1.0, alpha=0.8, zorder=2)
            ax_a.plot([q90, q90], [y - 0.05, y + 0.05], color=col, lw=1.0, alpha=0.8, zorder=2)
            ax_a.plot([q25, q75], [y, y], color=col, lw=4.5, solid_capstyle="butt", alpha=0.88, zorder=3)
            ax_a.scatter(med, y, color=col, marker=mk, s=30, edgecolors="black", linewidths=0.7, zorder=5)
            ax_a.scatter(mn, y, color="white", marker="D", s=22, edgecolors=col, linewidths=1.1, zorder=6)

        # Annotate mean latency delta
        mn3 = float(np.mean(sc3_tab["latency_days"][m3]))
        mno = float(np.mean(orig_tab["latency_days"][mo]))
        ax_a.text(max(q90, mn3, mno) + 4.0, y_pos, rf"$\Delta\bar{{t}}={mn3 - mno:+.1f}\,\mathrm{{d}}$",
                  va="center", ha="left", fontsize=7.8, color="#003366")

    ax_a.set_xlim(-4.0, max(165.0, max_q90 * 1.24))
    ax_a.set_ylim(-0.6, len(cats) - 0.4)
    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels(cat_labels)
    ax_a.set_xlabel(r"Detection Latency $\Delta t$ (Days Post-Onset)")
    ax_a.set_title(r"\textbf{(a) $1\times 1$ Detection Latency Distribution}", pad=6)

    handles_a = [
        mlines.Line2D([], [], color="#0072B2", marker="o", markersize=4.8, markeredgecolor="black",
                      lw=2.5, label=r"$\mathrm{SC\text{-}3EM}$ (Geom. Mean)"),
        mlines.Line2D([], [], color="#777777", marker="s", markersize=4.5, markeredgecolor="black",
                      lw=2.5, label=r"Original $\mathrm{SC}$ (MaxVol)"),
        mlines.Line2D([], [], color="#333333", lw=4.2, label="IQR (25th--75th)"),
        mlines.Line2D([], [], color="#333333", lw=1.2, label="10th--90th Pct."),
        mlines.Line2D([], [], color="white", marker="D", markersize=4.5, markeredgecolor="#333333",
                      lw=0, label="Mean"),
    ]
    ax_a.legend(handles=handles_a, loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.6)

    # --------------------------------------------------------------------------
    # Column 1: Dual f_min Heatmap (P_CD >= 75%) Across All 22 Target Materials
    # --------------------------------------------------------------------------
    gs_col1 = gs[1, 1].subgridspec(1, 2, wspace=0.06)
    ax_h1 = fig.add_subplot(gs_col1[0])
    ax_h2 = fig.add_subplot(gs_col1[1], sharey=ax_h1)

    flat_mats, mat_sc3, mat_orig = compute_fmin_matrices(sc3_tab, orig_tab, fractions, patch_ids, material_groups)
    cmap = plt.get_cmap("RdYlGn_r").copy()
    cmap.set_over("#D9D9D9")
    norm = mcolors.Normalize(vmin=0.05, vmax=1.00)

    ax_h1.imshow(mat_sc3, aspect="auto", cmap=cmap, norm=norm)
    im2 = ax_h2.imshow(mat_orig, aspect="auto", cmap=cmap, norm=norm)

    col_short = ["Cultivated", "Forest", "Wetlands", "Developed", "All"]
    mat_labels = [shorten_mat_label(m[1]) for m in flat_mats]

    for ax_h, mat_vals, subt in [
        (ax_h1, mat_sc3, r"\textbf{(b1) $\mathrm{SC\text{-}3EM}$ $f_{\min}$}"),
        (ax_h2, mat_orig, r"\textbf{(b2) $\mathrm{{SC\text{{-}}Original}}$ $f_{\min}$}")
    ]:
        ax_h.set_xticks(np.arange(5))
        ax_h.set_xticklabels(col_short, fontsize=8.0, rotation=25)
        ax_h.set_title(subt, fontsize=10.2, pad=6)
        for r_i in range(mat_vals.shape[0]):
            for c_i in range(mat_vals.shape[1]):
                v = mat_vals[r_i, c_i]
                txt = "--" if v > 1.0 else f"{v:.2f}"
                t_col = "white" if (0.72 <= v <= 1.0 or v <= 0.15) else "black"
                if v > 1.0:
                    t_col = "#555555"
                ax_h.text(c_i, r_i, txt, ha="center", va="center", fontsize=6.6, color=t_col)

    ax_h1.set_yticks(np.arange(len(mat_labels)))
    ax_h1.set_yticklabels(mat_labels, fontsize=7.4)
    ax_h2.tick_params(axis="y", labelleft=False)

    # Role category boundaries and right-side category labels (matching plot_stratified_benchmark_results.py)
    group_boundaries = []
    group_labels = []
    cur_idx = 0
    for grp in material_groups:
        n_g = len(grp["materials"])
        if n_g > 0:
            group_labels.append((cur_idx + (n_g - 1) / 2.0, grp["group"]))
            cur_idx += n_g
            group_boundaries.append(cur_idx - 0.5)

    for ax_h in (ax_h1, ax_h2):
        for b in group_boundaries[:-1]:
            ax_h.axhline(b, color="black", linewidth=1.5, linestyle="-", zorder=10)

    ax_h2_cat = ax_h2.twinx()
    ax_h2_cat.set_ylim(ax_h2.get_ylim())
    ax_h2_cat.set_yticks([pos for pos, _ in group_labels])
    ax_h2_cat.set_yticklabels(
        [rf"\textbf{{\shortstack[l]{{{name.replace(' ', r'\\')}}}}}" for _, name in group_labels],
        fontsize=7.2,
    )
    ax_h2_cat.tick_params(length=0, pad=4)
    for tick, (_, name) in zip(ax_h2_cat.get_yticklabels(), group_labels):
        tick.set_color(pbench.CATEGORY_PALETTE.get(name, "#222222"))
    for spine in ax_h2_cat.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im2, ax=[ax_h1, ax_h2], orientation="horizontal", fraction=0.035, pad=0.09, extend="max")
    cbar.set_label(r"Minimum Mixture Fraction $f_{\min}$ Achieving $P_{\mathrm{CD,tgt}} \ge 75\%$ (Lower = More Sensitive; Gray = $<75\%$)", fontsize=8.2)
    cbar.ax.tick_params(labelsize=7.8)

    # --------------------------------------------------------------------------
    # Column 2: 3x3 Spatial Neighborhood Support (SC-3EM vs. Original SC)
    # --------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 2])

    c_sc3_1x1, c_sc3_3x3, c_nbhd_3x3, c_orig_1x1, c_orig_3x3 = [], [], [], [], []
    for f in fractions:
        m_a = np.isclose(sc3_tab["mixture_fraction"], f)
        m_n = np.isclose(nbhd_clust["mixture_fraction"], f)
        m_o = np.isclose(orig_tab["mixture_fraction"], f)
        c_sc3_1x1.append(float(sc3_tab["break_detected"][m_a].mean() * 100.0))
        c_sc3_3x3.append(float(sc3_clust["break_detected"][m_a].mean() * 100.0))
        c_nbhd_3x3.append(float(nbhd_clust["break_detected"][m_n].mean() * 100.0))
        c_orig_1x1.append(float(orig_tab["break_detected"][m_o].mean() * 100.0))
        c_orig_3x3.append(float(orig_clust["break_detected"][m_o].mean() * 100.0))

    c_sc3_1x1 = np.array(c_sc3_1x1)
    c_sc3_3x3 = np.array(c_sc3_3x3)
    c_nbhd_3x3 = np.array(c_nbhd_3x3)
    c_orig_1x1 = np.array(c_orig_1x1)
    c_orig_3x3 = np.array(c_orig_3x3)

    ax_c.fill_between(f_pcts, c_sc3_3x3, c_orig_3x3, color="#009E73", alpha=0.15,
                      label=r"$\mathrm{SC\text{-}3EM}$ Spatial Gain ($\Delta P_{\mathrm{CD,nbh}}$)")
    ax_c.plot(f_pcts, c_sc3_3x3, "o-", color="#56B4E9", lw=1.9, markersize=4.6,
              label=rf"$\mathrm{{SC\text{{-}}3EM}}$ $3\times 3$ ({float(sc3_clust['break_detected'].mean()*100):.1f}\%)")
    ax_c.plot(f_pcts, c_sc3_1x1, "o-", color="#0072B2", lw=2.2, markersize=5.0,
              label=rf"$\mathrm{{SC\text{{-}}3EM}}$ $1\times 1$ ({ov_sc3:.1f}\%)")
    ax_c.plot(f_pcts, c_orig_3x3, "s--", color="#555555", lw=1.6, markersize=4.2,
              label=rf"$\mathrm{{SC\text{{-}}Original}}$ $3\times 3$ ({ov_orig_cl:.1f}\%)")
    ax_c.plot(f_pcts, c_orig_1x1, "s:", color="#888888", lw=1.8, markersize=4.4,
              label=rf"$\mathrm{{SC\text{{-}}Original}}$ $1\times 1$ ({ov_orig:.1f}\%)")

    idx_25 = int(np.argmin(np.abs(fractions - 0.25)))
    ax_c.annotate(
        rf"At $f = 25\%$:" "\n"
        rf"$\mathrm{{SC\text{{-}}3EM}}\;3\times 3 = {c_nbhd_3x3[idx_25]:.1f}\%$" "\n"
        rf"$\mathrm{{SC\text{{-}}3EM}}\;1\times 1 = {c_sc3_1x1[idx_25]:.1f}\%$" "\n"
        rf"Original $\mathrm{{SC}}\;1\times 1 = {c_orig_1x1[idx_25]:.1f}\%$",
        xy=(25.0, c_nbhd_3x3[idx_25]), xytext=(43.0, 34.0),
        arrowprops=dict(arrowstyle="->", color="#006644", lw=1.2),
        fontsize=8.2, color="#111111",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#009E73", lw=0.9)
    )

    ax_c.set_xlim(-2, 103)
    ax_c.set_ylim(-3, 105)
    ax_c.set_xlabel(r"Target Mixture Fraction $f$ (\%)")
    ax_c.set_ylabel(r"Overall Detection Sensitivity $P_{\mathrm{CD}}$ (\%)")
    ax_c.set_title(r"\textbf{(c) Spatial Neighborhood Support Comparison}", pad=6)
    ax_c.grid(True, linestyle=":", alpha=0.45)
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.4)

    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[Slide 4] Saved figure to: {out_path}")


if __name__ == "__main__":
    generate_slide4_figure()
