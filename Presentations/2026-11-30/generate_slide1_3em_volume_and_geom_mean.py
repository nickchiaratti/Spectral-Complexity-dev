#!/usr/bin/env python3
"""
generate_slide1_3em_volume_and_geom_mean.py
===========================================
Generates the consolidated multi-subplot visual (with LaTeX-typeset mathematical
equations) for Slide 1 of the November 30, 2026 Final DARPA Presentation:
  - Output: F:/Resilio/IMGS 890 Research/darpa/2026-11-30/slide1_3em_volume_and_geom_mean.png

Visual Architecture (Uses Unperturbed Baseline Values Only):
  - Top Banner (LaTeX Equations):
      1. 3-Endmember Normalized Cumulative Volume & Physical Stopping Rule (tau = 0.005)
      2. Log-Domain Geometric-Mean 3x3 Spatial Filter & Multi-Sensor Z-Score Harmonization
  - Subplot (a): Orthogonal Subspace Distance (h_k) & 0.5% Stopping Threshold
      Evaluated on baseline Sentinel-2 (B=10) 3x3 tiles from Wetland (n*=3) vs.
      Airport Tarmac (n*=5).
  - Subplot (b): Legacy Unnormalized Product vs. 3-Endmember Normalized Cumulative Volume
      Demonstrates why legacy max-volume collapses to k=3 endmembers when 0 < h_k < 1,
      whereas Vol^{3EM}_{n*} accumulates squared geometric-mean height contributions up to n*.
  - Subplot (c): Baseline Log-Volume Distributions Across Spatial Filters
      Compares unaveraged 1x1 window, arithmetic 3x3 mean, and geometric 3x3 mean on
      unperturbed Wetland and Airport Tarmac baseline scenes, illustrating Jensen's inequality
      and log-domain variance reduction without introducing target implantation.

Configured for direct standalone execution in the IDE (Run / F5).
"""

import os
import sys
import math
from pathlib import Path
import h5py
import numpy as np
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import glasbey

# Prevent HDF5 file locking issues on Windows
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Add spectral-complexity-public to path for authoritative algorithm imports
SCRIPT_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = Path(r"F:/Resilio/IMGS 890 Research/spectral-complexity-public")
if str(PUBLIC_DIR) not in sys.path:
    sys.path.insert(0, str(PUBLIC_DIR))

import SpecComplexTorch as sc

# ==============================================================================
# USER CONFIGURATION PARAMETERS (Adjust for fine-tuning in IDE)
# ==============================================================================
H5_PATH = r"C:/satelliteImagery/HLST30/HLST_Rochesterv2.h5"
OUTPUT_DIR = r"F:/Resilio/IMGS 890 Research/darpa/2026-11-30"
OUTPUT_FILENAME = "slide1_3em_volume_and_geom_mean.png"

FIG_SIZE = (16.0, 7.2)
DPI = 300

SEPARABILITY_THRESHOLD = 0.005   # 0.5% physical reflectance separation
NUM_ENDMEMBERS = 7               # MaxD endmembers extracted per 3x3 window

# palette
palette = glasbey.create_palette(palette_size=5)
COLOR_WETLAND = "#009E73"        # Bluish Green (Wetland baseline)
COLOR_TARMAC = "#D55E00"         # Vermillion (Airport tarmac baseline)
COLOR_LEGACY = "#56B4E9"         # Sky Blue (Legacy unnormalized product)
COLOR_ARITH = "#CC79A7"          # Reddish Purple (Arithmetic spatial mean)
COLOR_GEOM = "#0072B2"           # Deep Blue (Geometric spatial mean)
COLOR_CRIT = "black"           # Threshold reference line


def configure_latex():
    """Configure Matplotlib with full LaTeX math typesetting."""
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}",
        "axes.labelsize": 11,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
    })


def load_real_sentinel2_patches(h5_path):
    """
    Loads real Sentinel-2 (HLSS30, 10 bands) surface reflectance 13x13 chips
    and resampled target spectra from HLST_Rochesterv2.h5 without synthetic fills.
    """
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"Master HDF5 container not found: {h5_path}")

    with h5py.File(h5_path, "r", locking=False) as h5:
        if "/GROW_Z_CHIP_BENCHMARK/BASELINE_CHIPS/HLSS30" not in h5:
            raise KeyError("Expected '/GROW_Z_CHIP_BENCHMARK/BASELINE_CHIPS/HLSS30' in HDF5 file.")

        s2_ds = h5["/GROW_Z_CHIP_BENCHMARK/BASELINE_CHIPS/HLSS30"]
        meta_grp = h5["/GROW_Z_CHIP_BENCHMARK/METADATA"]
        sr_main = h5["/HDFEOS/GRIDS/HLSS30/Data Fields/surface_reflectance"]

        scale_factor = float(sr_main.attrs.get("scale_factor", 10000.0))
        if 0.0 < scale_factor < 1.0:
            scale_factor = 1.0 / scale_factor
        fill_value = int(sr_main.attrs.get("_FillValue", -9999))

        raw_chips = s2_ds[:]  # (4, T_s2, 10, 13, 13)
        patch_ids = [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in meta_grp.attrs["patch_ids"]]
        target_s2 = meta_grp["target_spectra_s2"][:]  # (22, 10)
        tm_ds = meta_grp["target_materials"][:]
        mat_names = [
            row["name"].decode("utf-8") if isinstance(row["name"], bytes) else str(row["name"])
            for row in tm_ds
        ]

    chips_float = raw_chips.astype(np.float32)
    chips_float[raw_chips == fill_value] = np.nan
    chips_float /= scale_factor

    return chips_float, patch_ids, target_s2, mat_names


def compute_baseline_spatial_filter_distributions(chips_s2, patch_ids, max_frames=30):
    """
    Computes unperturbed baseline log10(Vol^{3EM}_{n*}) distributions across clear
    Sentinel-2 frames for Wetland and Airport Tarmac, comparing:
      - Unaveraged 1x1 window (neighborhood_map)
      - Legacy 3x3 Arithmetic Mean
      - Log-domain 3x3 Geometric Mean
    """
    results = {}
    for label, pid in [("Wetland", "WETLAND"), ("Airport Tarmac", "DEVELOPED")]:
        seq = chips_s2[patch_ids.index(pid)]
        valid_ts = [
            t for t in range(seq.shape[0])
            if not np.isnan(seq[t]).any() and np.all((seq[t] > 0.0) & (seq[t] < 1.0))
        ]
        if not valid_ts:
            raise RuntimeError(f"No valid frames found for baseline {label}")

        nb_list, ar_list, gm_list = [], [], []
        step = max(1, len(valid_ts) // max_frames)
        for t in valid_ts[::step][:max_frames]:
            gm, nb = sc.process_growing_volume_sliding_tile(
                seq[t], tile_size=3, stride=1, num_endmembers=NUM_ENDMEMBERS,
                separability_threshold=SEPARABILITY_THRESHOLD, return_neighborhood=True
            )
            cnt = uniform_filter((~np.isnan(nb)).astype(np.float64), size=3, mode="constant", cval=0.0)
            ar = np.where(
                cnt > 0,
                uniform_filter(np.nan_to_num(nb, nan=0.0).astype(np.float64), size=3, mode="constant", cval=0.0) / cnt,
                np.nan
            )
            nb_sub = nb[2:11, 2:11]
            ar_sub = ar[2:11, 2:11]
            gm_sub = gm[2:11, 2:11]
            m_pos = (nb_sub > 0) & (ar_sub > 0) & (gm_sub > 0)
            nb_list.append(np.log10(nb_sub[m_pos]))
            ar_list.append(np.log10(ar_sub[m_pos]))
            gm_list.append(np.log10(gm_sub[m_pos]))

        results[label] = {
            "nbhd": np.concatenate(nb_list),
            "arith": np.concatenate(ar_list),
            "geom": np.concatenate(gm_list),
        }
    return results


def select_clear_frame(chip_seq):
    """Selects a 100% cloud-free, valid 13x13 frame with typical scene variance."""
    valid_frames = [
        t for t in range(chip_seq.shape[0])
        if not np.isnan(chip_seq[t]).any() and np.all((chip_seq[t] > 0.0) & (chip_seq[t] < 1.0))
    ]
    if not valid_frames:
        raise RuntimeError("No completely valid 13x13 Sentinel-2 frame found in baseline chip sequence.")
    return chip_seq[valid_frames[len(valid_frames) // 2]].copy()


def compute_cumulative_curves(heights_1d, bands, tau):
    """
    Computes:
      - raw_prod[j-2] = prod_{k=2}^{j} h_k   for j = 2..num_endmembers
      - vol_3em_unstopped[j-3] = sum_{m=3}^{j} (prod_{k=2}^{m} h_k)^(2/(m-1)) for j = 3..num_endmembers
      - vol_3em_stopped[j-3]   = plateaued at n* where first h_k < tau * sqrt(bands)
      - n_star: stopping endmember index
    """
    h_nz = heights_1d[1:].astype(np.float64)  # [h_2, h_3, ..., h_7]
    raw_prod = np.cumprod(h_nz)               # j = 2..7

    m_steps = np.arange(2, len(h_nz) + 1, dtype=np.float64)  # j - 1 for j = 3..7
    norm_terms = np.power(raw_prod[1:], 2.0 / m_steps)       # j = 3..7

    h_crit = tau * math.sqrt(float(bands))
    valid_prefix = np.cumprod(h_nz >= h_crit, dtype=bool)
    include_term = valid_prefix[1:].copy()
    include_term[0] = True  # k=3 floor (h_2 * h_3) always retained

    vol_unstopped = np.cumsum(norm_terms)
    vol_stopped = np.cumsum(np.where(include_term, norm_terms, 0.0))

    # Determine n*
    active_j = np.where(include_term)[0] + 3
    n_star = int(np.max(active_j))
    return raw_prod, vol_unstopped, vol_stopped, n_star, h_crit


def generate_slide1_figure():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)

    configure_latex()
    chips_s2, patch_ids, _, _ = load_real_sentinel2_patches(H5_PATH)

    wet_frame = select_clear_frame(chips_s2[patch_ids.index("WETLAND")])     # (10, 13, 13)
    tarmac_frame = select_clear_frame(chips_s2[patch_ids.index("DEVELOPED")]) # (10, 13, 13)
    bands = wet_frame.shape[0]

    # 1. Extract unperturbed baseline 3x3 tiles: Wetland (n*=3) vs. Airport Tarmac (n*=5)
    tile_wet = wet_frame[:, 8:11, 2:5].reshape(bands, 9)
    tile_tarmac = tarmac_frame[:, 4:7, 7:10].reshape(bands, 9)

    _, _, h_wet = sc.maximumDistance_volumes(tile_wet, NUM_ENDMEMBERS, return_heights=True)
    _, _, h_tarmac = sc.maximumDistance_volumes(tile_tarmac, NUM_ENDMEMBERS, return_heights=True)

    prod_wet, _, v3_wet, nstar_wet, h_crit = compute_cumulative_curves(h_wet, bands, SEPARABILITY_THRESHOLD)
    prod_tarmac, _, v3_tarmac, nstar_tarmac, _ = compute_cumulative_curves(h_tarmac, bands, SEPARABILITY_THRESHOLD)

    # 2. Compute unperturbed baseline log-volume distributions for spatial filter comparison
    base_dists = compute_baseline_spatial_filter_distributions(chips_s2, patch_ids, max_frames=30)

    # ==========================================================================
    # BUILD FIGURE LAYOUT
    # ==========================================================================
    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI)
    fig.patch.set_facecolor("white")

    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[0.30, 1.0],
        width_ratios=[1.0, 1.05, 1.05],
        hspace=0.28, wspace=0.38,
        left=0.055, right=0.98, top=0.95, bottom=0.10
    )

    # --------------------------------------------------------------------------
    # Top Equation Banner (Spans All 3 Columns)
    # --------------------------------------------------------------------------
    ax_eq = fig.add_subplot(gs[0, :])
    ax_eq.axis("off")

    eq_box = FancyBboxPatch(
        (0.005, 0.04), 0.99, 0.92,
        boxstyle="round,pad=0.015,rounding_size=0.015",
        facecolor="white", edgecolor="#2B4C7E", linewidth=1.4,
        transform=ax_eq.transAxes
    )
    ax_eq.add_patch(eq_box)

    eq_left = (
        r"\textbf{1.\ 3-Endmember Normalized Cumulative Volume \& Physical Stopping Criterion:}" "\n"
        r"$\displaystyle \mathrm{Vol}^{3\mathrm{EM}}_{n^*} = \sum_{j=3}^{n^*} \left( \prod_{k=2}^{j} h_k \right)^{\!\frac{2}{j-1}} "
        r"\qquad h_{\mathrm{cutoff}}(Bands) = \tau\sqrt{Bands}\;\;(\tau = 0.005,\; h_k \ge h_{\mathrm{cutoff}})$"
    )
    eq_right = (
        r"\textbf{2.\ Log-Space Geometric-Mean $3\times 3$ Spatial Filter \& Harmonization:}" "\n"
        r"$\displaystyle \hat{V}_{\mathrm{geom}}(r,c) = \left( \prod_{i \in W_+} \mathrm{Vol}^{3\mathrm{EM}}_{n^*,i} \right)^{\!\frac{1}{|W_+|}} "
        r"= \exp\!\left( \frac{1}{|W_+|} \sum_{i \in W_+} \log \mathrm{Vol}^{3\mathrm{EM}}_{n^*,i} \right), "
        r"\qquad z(r,c) = \frac{\log \hat{V}_{\mathrm{geom}}(r,c) - \mu_{\log}}{\sigma_{\log}}$"
    )

    ax_eq.text(0.022, 0.50, eq_left, transform=ax_eq.transAxes, fontsize=11.0,
               va="center", ha="left", color="#111111")
    ax_eq.plot([0.515, 0.515], [0.12, 0.88], color="#B0C4DE", linewidth=1.2, transform=ax_eq.transAxes)
    ax_eq.text(0.532, 0.50, eq_right, transform=ax_eq.transAxes, fontsize=11.0,
               va="center", ha="left", color="#111111")

    # --------------------------------------------------------------------------
    # Subplot (a): Orthogonal Subspace Distance h_k vs. Endmember Index k
    # --------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[1, 0])
    k_idx = np.arange(2, NUM_ENDMEMBERS + 1)

    ax_a.plot(k_idx, h_wet[1:], "o-", color=COLOR_WETLAND, linewidth=2.2, markersize=6.5,
              label=rf"Wetland Baseline ($n^* = {nstar_wet}$)")
    ax_a.plot(k_idx, h_tarmac[1:], "s-", color=COLOR_TARMAC, linewidth=2.2, markersize=6.5,
              label=rf"Airport Tarmac Baseline ($n^* = {nstar_tarmac}$)")
    ax_a.axhline(h_crit, color=COLOR_CRIT, linestyle="--", linewidth=1.6,
                 label=rf"$0.5\%$ Threshold $h_{{\mathrm{{cutoff}}}} = 0.005\sqrt{{{bands}}} = {h_crit:.4f}$")

    ax_a.axhspan(1e-4, h_crit, color="#EAEAEA", alpha=0.55, zorder=0)
    ax_a.text(2.12, 1.45e-3, r"\textit{Excluded Scree} ($h_k < h_{\mathrm{cutoff}}$)",
              fontsize=8.8, ha="left", va="bottom", color="#444444")

    ax_a.set_yscale("log")
    ax_a.set_ylim(9e-4, max(float(np.max(h_tarmac[1:])), 0.5) * 2.1)
    ax_a.set_xticks(k_idx)
    ax_a.set_xlabel(r"Extracted Endmember Index $k$")
    ax_a.set_ylabel(r"Orthogonal Subspace Distance $h_k$ [Log Scale]")
    ax_a.set_title(r"\textbf{(a) Orthogonal Distance Decay \& Stopping Rule}", pad=8)
    ax_a.grid(True, which="both", linestyle=":", alpha=0.45)
    ax_a.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

    # --------------------------------------------------------------------------
    # Subplot (b): Split Y-Axis (Left: Original Product [Log], Right: Vol^3EM [Linear])
    # --------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1, 1])
    ax_b2 = ax_b.twinx()
    j_prod = np.arange(3, NUM_ENDMEMBERS + 1)
    j_3em = np.arange(3, NUM_ENDMEMBERS + 1)

    ax_b.plot(j_prod, prod_tarmac[1:], "^--", color=COLOR_LEGACY, linewidth=2.0, markersize=6.0,
              label=r"Airport Tarmac Original Product (Left)")
    ax_b.plot(j_prod, prod_wet[1:], "^:", color="#66AA88", linewidth=1.8, markersize=5.5,
              label=r"Wetland Original Product (Left)")

    ax_b2.plot(j_3em, v3_tarmac, "s-", color=COLOR_TARMAC, linewidth=2.4, markersize=6.5,
               label=r"Airport Tarmac $\mathrm{Vol}^{\mathrm{3EM}}$ (Right)")
    ax_b2.plot(j_3em, v3_wet, "o-", color=COLOR_WETLAND, linewidth=2.2, markersize=6.0,
               label=r"Wetland $\mathrm{Vol}^{\mathrm{3EM}}$ (Right)")

    v3_top = max(float(np.max(v3_tarmac)), 0.05) * 1.35
    ax_b2.annotate(
        r"Accumulates then plateaus",
        xy=(nstar_tarmac, v3_tarmac[nstar_tarmac - 3]),
        xytext=(3.55, v3_tarmac[-1] * 1.18),
        arrowprops=dict(arrowstyle="->", color=COLOR_TARMAC, lw=1.2),
        fontsize=8.4, color="#8B2500",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#FBD38D", lw=0.8)
    )

    ax_b.set_yscale("log")
    ax_b.set_ylim(1e-10, max(float(np.max(prod_tarmac[1:])), 0.1) * 3.0)
    ax_b.set_xticks(j_prod)
    ax_b.set_xlabel(r"Endmember Count $j$")
    ax_b.set_ylabel(r"Original Product $\prod_{k=2}^{j} h_k$ [Log Scale]", color="#1F4E79")
    ax_b.tick_params(axis="y", labelcolor="#1F4E79")

    ax_b2.set_yscale("linear")
    ax_b2.set_ylim(-0.0025, v3_top)
    ax_b2.set_ylabel(r"$\mathrm{Vol}^{\mathrm{3EM}}_{n^*}$ [Linear Scale]", color="#8B2500")
    ax_b2.tick_params(axis="y", labelcolor="#8B2500")

    ax_b.set_title(r"\textbf{(b) 3EM Normalized Volume vs.\ Original Product}", pad=8)
    ax_b.grid(True, which="both", linestyle=":", alpha=0.45)

    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b2.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0.01, 0.045),
                 frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.6)

    # --------------------------------------------------------------------------
    # Subplot (c): Baseline Log-Volume Comparison Across Spatial Filters
    # --------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 2])
    scene_names = ["Wetland", "Airport Tarmac"]
    x_centers = np.array([1.0, 2.4])
    offsets = [-0.30, 0.0, 0.30]
    filter_specs = [
        ("nbhd", r"Unaveraged $1\times 1$ Window", "#88CCEE"),
        ("arith", r"Arithmetic Mean ($\bar{V}_{\mathrm{arith}}$)", COLOR_ARITH),
        ("geom", r"Geometric Mean ($\hat{V}_{\mathrm{geom}}$)", COLOR_GEOM),
    ]

    legend_handles = []
    for f_idx, (key, lbl, col) in enumerate(filter_specs):
        positions = x_centers + offsets[f_idx]
        arrs = [base_dists[sc_nm][key] for sc_nm in scene_names]
        bp = ax_c.boxplot(
            arrs, positions=positions, widths=0.24, patch_artist=True,
            showfliers=False, whis=(5, 95),
            medianprops=dict(color="black", linewidth=1.4),
            whiskerprops=dict(color="#444444", linewidth=1.0),
            capprops=dict(color="#444444", linewidth=1.0),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(col)
            patch.set_edgecolor("black")
            patch.set_linewidth(0.8)
            patch.set_alpha(0.88)
        legend_handles.append(bp["boxes"][0])

        # Annotate mean log10 value for arithmetic vs geometric mean
        for sc_i, sc_nm in enumerate(scene_names):
            m_val = float(np.mean(base_dists[sc_nm][key]))
            s_val = float(np.std(base_dists[sc_nm][key]))
            ax_c.plot(positions[sc_i], m_val, "D", color="white", markeredgecolor="black",
                      markersize=4.5, markeredgewidth=0.9, zorder=5)

    # Annotate Jensen shift between Arithmetic and Geometric Mean on baseline values
    for sc_i, sc_nm in enumerate(scene_names):
        m_ar = float(np.mean(base_dists[sc_nm]["arith"]))
        m_gm = float(np.mean(base_dists[sc_nm]["geom"]))
        s_nb = float(np.std(base_dists[sc_nm]["nbhd"]))
        s_gm = float(np.std(base_dists[sc_nm]["geom"]))
        q95 = float(np.percentile(base_dists[sc_nm]["nbhd"], 95))
        ax_c.text(
            x_centers[sc_i], q95 + 0.08,
            rf"$\Delta\bar{{V}}_{{\mathrm{{arith}}-\mathrm{{geom}}}} = {m_ar - m_gm:+.3f}\;\mathrm{{dex}}$" "\n"
            rf"$\sigma$: ${s_nb:.3f} \to {s_gm:.3f}$",
            ha="center", va="bottom", fontsize=7.9, color="#111111",
            bbox=dict(boxstyle="round,pad=0.20", fc="#F8FAFC", ec="#CCCCCC", lw=0.7)
        )

    ax_c.text(
        0.97, 0.04,
        r"\textbf{Jensen's Inequality:} $\log \bar{V}_{\mathrm{arith}} \ge \log \hat{V}_{\mathrm{geom}}$" "\n"
        r"$\hat{V}_{\mathrm{geom}}$ preserves log-mean while cutting variance.",
        transform=ax_c.transAxes, fontsize=7.8, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF9F5", ec="#CCCCCC", lw=0.8)
    )

    ax_c.set_xticks(x_centers)
    ax_c.set_xticklabels([r"\textbf{Wetland Baseline}", r"\textbf{Airport Tarmac Baseline}"])
    ax_c.set_xlim(0.42, 2.98)
    ax_c.set_ylim(-4.4, 0.05)
    ax_c.set_ylabel(r"Baseline Complexity $\log_{10}(\mathrm{Vol}^{3\mathrm{EM}}_{n^*})$")
    ax_c.set_title(r"\textbf{(c) Baseline Values: Spatial Filter Comparison}", pad=8)
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_c.legend(legend_handles, [s[1] for s in filter_specs], loc="upper left",
                frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.6)

    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[Slide 1] Saved figure to: {out_path}")


if __name__ == "__main__":
    generate_slide1_figure()
