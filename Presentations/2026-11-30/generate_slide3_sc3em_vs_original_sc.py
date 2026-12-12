#!/usr/bin/env python3
"""
generate_slide3_sc3em_vs_original_sc.py
=======================================
Generates the consolidated multi-subplot benchmark comparison figure for Slide 3
of the November 30, 2026 Final DARPA Presentation:
  - Output: F:/Resilio/IMGS 890 Research/darpa/2026-11-30/slide3_sc3em_vs_original_sc.png

Compares the new 3-Endmember Normalized Cumulative Volume with 0.5% reflectance
threshold and Geometric-Mean 3x3 spatial filter (SC-3EM(Averaged)-CCM, /GROW_Z_CHIP_BENCHMARK)
against the original Max-Volume Gramian Spectral Complexity method (SC(Averaged)-CCM,
/SC_Z_CHIP_BENCHMARK) across all N = 7,392 paired trials in HLST_Rochesterv2.h5:
  - Subplot (a) [Left Stacked]: Land-Cover Strata P_CD,tgt(f) & Paired Delta P_CD,tgt(f)
      Includes Edwards continuity-corrected paired McNemar significance markers (alpha = 0.01).
  - Subplot (b) [Center]: Material Category Sensitivity Curves Across 5 Thematic Roles
      Artificial, Dry Vegetation, Healthy Vegetation, Charred Soil, and Cloudy Water.
  - Subplot (c) [Right]: Pooled Stratum Sensitivity, Discordant Wins (b/c), & Break Stability
      Quantifies pooled McNemar p-values, +7.41 pp overall gain (+10.55 pp in Forest & Developed),
      and reduced post-onset multi-break fragmentation (1.35% -> 0.84%).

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
from matplotlib.patches import FancyBboxPatch

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

SCRIPT_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = SCRIPT_DIR.parents[2]

PUBLIC_DIR = RESEARCH_DIR / "spectral-complexity-public"
if str(PUBLIC_DIR) not in sys.path:
    sys.path.insert(0, str(PUBLIC_DIR))

import plot_stratified_benchmark_results as pbench

# ==============================================================================
# USER CONFIGURATION PARAMETERS (Adjust for fine-tuning in IDE)
# ==============================================================================
H5_PATH = r"C:/satelliteImagery/HLST30/HLST_Rochesterv2.h5"
OUTPUT_DIR = str(RESEARCH_DIR / "darpa" / "2026-11-30")
OUTPUT_FILENAME = "slide3_sc3em_vs_original_sc.png"

PRIMARY_INPUT = "/GROW_Z_CHIP_BENCHMARK"     # SC-3EM(Averaged)-CCM (tau=0.005, Geom. Mean)
SECONDARY_INPUT = "/SC_Z_CHIP_BENCHMARK"     # Original SC(Averaged)-CCM (Max-Vol, Arith. Mean)

MCNEMAR_ALPHA = 0.01
FIG_SIZE = (16.4, 7.0)
DPI = 300


def configure_latex():
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}",
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.2,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.0,
    })


def format_pval_tex(pval):
    if pval < 1e-99:
        exp = int(np.floor(np.log10(max(pval, 1e-300))))
        mant = pval / (10.0 ** exp)
        return rf"p = {mant:.1f}\times 10^{{{exp}}}"
    if pval < 1e-3:
        exp = int(np.floor(np.log10(pval)))
        mant = pval / (10.0 ** exp)
        return rf"p = {mant:.1f}\times 10^{{{exp}}}"
    return rf"p = {pval:.4f}"


def generate_slide3_figure():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)

    configure_latex()
    data = pbench.load_benchmark_data(H5_PATH, primary_input=PRIMARY_INPUT, secondary_input=SECONDARY_INPUT)

    sc3_tab = data["sc_table"]
    orig_tab = data["py_table"]  # Secondary slot holds Original SC(Averaged)-CCM
    fractions = data["fractions"]
    f_pcts = fractions * 100.0
    patch_ids = data["patch_ids"]
    material_groups = data["material_groups"]

    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI)
    fig.patch.set_facecolor("white")

    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[0.17, 1.0],
        width_ratios=[1.12, 1.08, 1.05],
        hspace=0.20, wspace=0.26,
        left=0.05, right=0.985, top=0.955, bottom=0.09
    )

    # --------------------------------------------------------------------------
    # Top Quantitative Summary & Statistical Test Banner
    # --------------------------------------------------------------------------
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.axis("off")
    ax_top.add_patch(FancyBboxPatch(
        (0.004, 0.05), 0.992, 0.90,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor="white", edgecolor="#2B4C7E", linewidth=1.3,
        transform=ax_top.transAxes
    ))

    x_all = sc3_tab["break_detected"].astype(int)
    y_all = orig_tab["break_detected"].astype(int)
    b_tot, c_tot, _, p_tot = pbench.compute_mcnemar_test(x_all, y_all)
    ov_sc3 = float(x_all.mean() * 100.0)
    ov_orig = float(y_all.mean() * 100.0)

    banner_txt = (
        rf"\textbf{{Paired Algorithmic Comparison ($N = {len(x_all):,d}$ Trials):}} \quad "
        rf"$\mathrm{{SC\text{{-}}3EM(Geom.\;Mean)}}$ ($\tau=0.005$) = \textbf{{{ov_sc3:.2f}\%}} "
        rf"vs.\ Original $\mathrm{{SC(MaxVol)}}$ = \textbf{{{ov_orig:.2f}\%}} "
        rf"$\;\Longrightarrow\;$ \textbf{{$\Delta P_{{\mathrm{{CD,tgt}}}} = +{ov_sc3 - ov_orig:.2f}\;\mathrm{{pp}}$}} "
        rf"\quad $\Bigl[\text{{Discordant Wins }} b/c = {b_tot}/{c_tot},\; \chi^2_{{\mathrm{{McNemar}}}} = \frac{{(|b-c|-1)^2}}{{b+c}},\; {format_pval_tex(p_tot)}\Bigr]$"
    )
    ax_top.text(0.50, 0.50, banner_txt, transform=ax_top.transAxes,
                fontsize=9.7, ha="center", va="center", color="#111111")

    # --------------------------------------------------------------------------
    # Column 0: Stacked Land-Cover Strata Sensitivity & Paired Delta
    # --------------------------------------------------------------------------
    gs_col0 = gs[1, 0].subgridspec(2, 1, height_ratios=[1.85, 1.0], hspace=0.14)
    ax_a1 = fig.add_subplot(gs_col0[0])
    ax_a2 = fig.add_subplot(gs_col0[1], sharex=ax_a1)

    strata_handles = []
    for pid in patch_ids:
        col = pbench.STRATA_PALETTE.get(pid, "#333333")
        disp = pbench.STRATA_DISPLAY.get(pid, pid.title())

        p_sc3, p_orig, deltas = [], [], []
        sig_f, sig_y_sc3, sig_d = [], [], []

        for f in fractions:
            m = (sc3_tab["patch_id"] == pid.encode()) & np.isclose(sc3_tab["mixture_fraction"], f)
            x = sc3_tab["break_detected"][m].astype(int)
            y = orig_tab["break_detected"][m].astype(int)
            v1 = float(x.mean() * 100.0)
            v2 = float(y.mean() * 100.0)
            d_val = v1 - v2
            p_sc3.append(v1)
            p_orig.append(v2)
            deltas.append(d_val)

            _, _, _, pv = pbench.compute_mcnemar_test(x, y)
            if pv < MCNEMAR_ALPHA:
                sig_f.append(float(f * 100.0))
                sig_y_sc3.append(v1)
                sig_d.append(d_val)

        ax_a1.plot(f_pcts, p_sc3, color=col, linestyle="-", linewidth=1.9)
        ax_a1.plot(f_pcts, p_orig, color=col, linestyle="--", linewidth=1.35, alpha=0.82)
        if sig_f:
            ax_a1.scatter(sig_f, sig_y_sc3, color=col, marker="o", s=28,
                          edgecolors="black", linewidths=0.65, zorder=5)

        ax_a2.plot(f_pcts, deltas, color=col, linestyle="-", linewidth=1.7)
        if sig_f:
            ax_a2.scatter(sig_f, sig_d, color=col, marker="o", s=26,
                          edgecolors="black", linewidths=0.65, zorder=5)

        strata_handles.append(mlines.Line2D([], [], color=col, lw=2.2, label=disp))

    style_handles = [
        mlines.Line2D([], [], color="#222222", ls="-", lw=1.9, label=r"$\mathrm{SC\text{-}3EM}$"),
        mlines.Line2D([], [], color="#222222", ls="--", lw=1.35, label=r"$\mathrm{SC\text{-}Original}$"),
        mlines.Line2D([], [], color="w", marker="o", markerfacecolor="white",
                      markeredgecolor="black", markersize=5.0, label=r"$p < 0.01$ (McNemar)"),
    ]
    ax_a1.set_ylabel(r"$P_{\mathrm{CD,tgt}}$ (\%)")
    #ax_a1.set_ylim(-3, 105)
    ax_a1.set_yscale('log')
    ax_a1.set_title(r"\textbf{Land-Cover Class Sensitivity}", pad=7)
    ax_a1.grid(True, linestyle=":", alpha=0.45)
    ax_a1.tick_params(axis="x", labelbottom=False)
    ax_a1.legend(handles=strata_handles + style_handles, loc="lower right", ncol=1,
                 frameon=True, framealpha=0.93, edgecolor="#CCCCCC", fontsize=7.6)

    def _style_delta_panel(ax):
        ax.axhline(0.0, color="black", linestyle="-", linewidth=0.9, zorder=2)
        ax.axhspan(0.0, 32.0, color="#e6f2ff", alpha=0.50, zorder=0)
        ax.axhspan(-14.0, 0.0, color="#fff0e6", alpha=0.50, zorder=0)
        ax.text(100.0, 26.5, r"\textbf{SC-3EM Advantage}", fontsize=7.6, color="#004080",
                ha="right", va="center", zorder=3)
        ax.text(100.0, -9.5, r"\textbf{SC-Original Advantage}", fontsize=7.6, color="#993300",
                ha="right", va="center", zorder=3)
        ax.set_ylabel(r"$\Delta P_{\mathrm{CD,tgt}}$ (\%)")
        ax.set_xlabel(r"Target Mixture Fraction $f$ (\%)")
        ax.set_xlim(-2, 103)
        
        ax.set_ylim(-14, 32)
        ax.set_yticks([-10, 0, 10, 20, 30])
        ax.set_yticklabels([f"{y:+d}" if y != 0 else "0" for y in [-10, 0, 10, 20, 30]])
        ax.grid(True, linestyle=":", alpha=0.45)

    _style_delta_panel(ax_a2)

    # --------------------------------------------------------------------------
    # Column 1: Material Category Sensitivity Curves (5 Thematic Roles)
    # --------------------------------------------------------------------------
    gs_col1 = gs[1, 1].subgridspec(2, 1, height_ratios=[1.85, 1.0], hspace=0.14)
    ax_b1 = fig.add_subplot(gs_col1[0])
    ax_b2 = fig.add_subplot(gs_col1[1], sharex=ax_b1)

    cat_handles = []
    for grp in material_groups:
        gname = grp["group"]
        col = pbench.CATEGORY_PALETTE.get(gname, "#333333")
        mat_pairs = [(m[0].encode(), m[1].encode()) for m in grp["materials"]]

        m_cat = np.zeros(len(sc3_tab), dtype=bool)
        for mid_b, mname_b in mat_pairs:
            m_cat |= ((sc3_tab["material_id"] == mid_b) & (sc3_tab["material_name"] == mname_b))

        p_sc3, p_orig, deltas = [], [], []
        sig_f, sig_y, sig_d = [], [], []
        for f in fractions:
            mf = m_cat & np.isclose(sc3_tab["mixture_fraction"], f)
            x = sc3_tab["break_detected"][mf].astype(int)
            y = orig_tab["break_detected"][mf].astype(int)
            v1 = float(x.mean() * 100.0)
            v2 = float(y.mean() * 100.0)
            p_sc3.append(v1)
            p_orig.append(v2)
            deltas.append(v1 - v2)
            _, _, _, pv = pbench.compute_mcnemar_test(x, y)
            if pv < MCNEMAR_ALPHA:
                sig_f.append(float(f * 100.0))
                sig_y.append(v1)
                sig_d.append(v1 - v2)

        ax_b1.plot(f_pcts, p_sc3, color=col, ls="-", lw=1.9)
        ax_b1.plot(f_pcts, p_orig, color=col, ls="--", lw=1.35, alpha=0.82)
        if sig_f:
            ax_b1.scatter(sig_f, sig_y, color=col, marker="o", s=28,
                          edgecolors="black", linewidths=0.65, zorder=5)

        ax_b2.plot(f_pcts, deltas, color=col, ls="-", lw=1.7)
        if sig_f:
            ax_b2.scatter(sig_f, sig_d, color=col, marker="o", s=26,
                          edgecolors="black", linewidths=0.65, zorder=5)

        cat_handles.append(mlines.Line2D([], [], color=col, lw=2.2, label=gname))

    ax_b1.set_ylabel(r"$P_{\mathrm{CD,tgt}}$ (\%)")
    #ax_b1.set_ylim(-3, 105)
    ax_b1.set_yscale('log')
    ax_b1.set_title(r"\textbf{Target Material Category Sensitivity}", pad=7)
    ax_b1.grid(True, linestyle=":", alpha=0.45)
    ax_b1.tick_params(axis="x", labelbottom=False)
    style_handles = [
        mlines.Line2D([], [], color="#222222", ls="-", lw=1.9, label=r"$\mathrm{SC\text{-}3EM}$"),
        mlines.Line2D([], [], color="#222222", ls="--", lw=1.35, label=r"$\mathrm{SC\text{-}Original}$"),
        mlines.Line2D([], [], color="w", marker="o", markerfacecolor="white",
                      markeredgecolor="black", markersize=5.0, label=r"$p < 0.01$ (McNemar)"),
    ]
    ax_b1.legend(handles=cat_handles + style_handles, loc="lower right", ncol=1,
                 frameon=True, framealpha=0.93, edgecolor="#CCCCCC", fontsize=7.8)

    _style_delta_panel(ax_b2)

    # --------------------------------------------------------------------------
    # Column 2: Pooled Stratum Comparison & Temporal Break Stability
    # --------------------------------------------------------------------------
    gs_col2 = gs[1, 2].subgridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.34)
    ax_c1 = fig.add_subplot(gs_col2[0])
    ax_c2 = fig.add_subplot(gs_col2[1])

    labels_c = [pbench.STRATA_DISPLAY.get(pid, pid) for pid in patch_ids] + ["Overall"]
    sc3_means, orig_means, pvals_c, bc_pairs = [], [], [], []
    multi_sc3, multi_orig = [], []

    for pid in patch_ids:
        m = (sc3_tab["patch_id"] == pid.encode())
        x = sc3_tab["break_detected"][m].astype(int)
        y = orig_tab["break_detected"][m].astype(int)
        b, c, _, pv = pbench.compute_mcnemar_test(x, y)
        sc3_means.append(float(x.mean() * 100.0))
        orig_means.append(float(y.mean() * 100.0))
        pvals_c.append(pv)
        bc_pairs.append((b, c))
        multi_sc3.append(float(sc3_tab["has_multiple_post_breaks"][m].mean() * 100.0))
        multi_orig.append(float(orig_tab["has_multiple_post_breaks"][m].mean() * 100.0))

    sc3_means.append(ov_sc3)
    orig_means.append(ov_orig)
    pvals_c.append(p_tot)
    bc_pairs.append((b_tot, c_tot))
    multi_sc3.append(float(sc3_tab["has_multiple_post_breaks"].mean() * 100.0))
    multi_orig.append(float(orig_tab["has_multiple_post_breaks"].mean() * 100.0))

    y_pos = np.arange(len(labels_c))[::-1]
    bar_h = 0.34

    ax_c1.barh(y_pos + bar_h / 2, sc3_means, height=bar_h, color="#0072B2", edgecolor="black",
               linewidth=0.6, label=r"$\mathrm{SC\text{-}3EM}$ ($\tau=0.005$, Geom.)")
    ax_c1.barh(y_pos - bar_h / 2, orig_means, height=bar_h, color="#999999", edgecolor="black",
               linewidth=0.6, label=r"Original $\mathrm{SC}$ (MaxVol)")

    for yp, v1, v2, (b, c), pv in zip(y_pos, sc3_means, orig_means, bc_pairs, pvals_c):
        diff = v1 - v2
        ax_c1.text(max(v1, v2) + 1.2, yp,
                   rf"\textbf{{{diff:+.1f} pp}} ($b/c={b}/{c}$)",
                   va="center", ha="left", fontsize=8.0, color="#003366")

    ax_c1.set_yticks(y_pos)
    ax_c1.set_yticklabels([rf"\textbf{{{l}}}" if l == "Overall" else l for l in labels_c])
    ax_c1.set_xlim(0, 128)
    ax_c1.set_ylim(-1.45, len(labels_c) - 0.25)
    ax_c1.set_xlabel(r"Pooled Sensitivity $P_{\mathrm{CD,tgt}}$ (\%)")
    ax_c1.set_title(r"\textbf{(c) Pooled Sensitivity \& Discordant Wins}", pad=7)
    ax_c1.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax_c1.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.2)

    # Bottom-Right: Multi-Break Fragmentation Reduction
    x_idx = np.arange(len(labels_c))
    bw = 0.34
    ax_c2.bar(x_idx - bw / 2, multi_orig, width=bw, color="#999999", edgecolor="black",
              linewidth=0.6, label=r"Original $\mathrm{SC}$ ($\ge 2$ Post-Breaks)")
    ax_c2.bar(x_idx + bw / 2, multi_sc3, width=bw, color="#009E73", edgecolor="black",
              linewidth=0.6, label=r"$\mathrm{SC\text{-}3EM}$ ($\ge 2$ Post-Breaks)")

    for xi, m_o, m_n in zip(x_idx, multi_orig, multi_sc3):
        ax_c2.text(xi + bw / 2, m_n + 0.12, f"{m_n:.1f}\\%", ha="center", va="bottom", fontsize=7.6, color="#006644")

    lat_sc3 = sc3_tab["latency_days"][sc3_tab["break_detected"]]
    lat_orig = orig_tab["latency_days"][orig_tab["break_detected"]]
    fp_sc3 = data["baseline_fps"]["PRIMARY"]
    tot_ctrl = data["baseline_fps"]["TOTAL_PIXELS"]

    ax_c2.text(
        0.98, 0.92,
        rf"Mean Latency: \textbf{{{np.mean(lat_sc3):.1f}\,d}} vs.\ {np.mean(lat_orig):.1f}\,d" "\n"
        rf"Control FPR: \textbf{{{fp_sc3}/{tot_ctrl} ({fp_sc3/tot_ctrl*100:.2f}\%)}}",
        transform=ax_c2.transAxes, ha="right", va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CCCCCC", lw=0.8)
    )

    short_x = ["Cultiv.", "Forest", "Wetland", "Devel.", r"\textbf{Overall}"]
    ax_c2.set_xticks(x_idx)
    ax_c2.set_xticklabels(short_x, fontsize=8.5)
    ax_c2.set_ylim(0, max(max(multi_orig), 3.2) * 1.28)
    ax_c2.set_ylabel(r"Multi-Break Rate (\%)")
    ax_c2.set_title(r"\textbf{(d) Post-Onset Break Stability ($\ge 2$ Breaks)}", pad=6)
    ax_c2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_c2.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.4)

    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[Slide 3] Saved figure to: {out_path}")


if __name__ == "__main__":
    generate_slide3_figure()
