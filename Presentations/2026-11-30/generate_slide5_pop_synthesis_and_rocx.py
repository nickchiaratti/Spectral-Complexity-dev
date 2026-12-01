#!/usr/bin/env python3
"""
generate_slide5_pop_synthesis_and_rocx.py
=========================================
Generates the consolidated Period-of-Performance (PoP) capstone figure for Slide 5
of the November 30, 2026 Final DARPA Presentation:
  - Output: F:/Resilio/IMGS 890 Research/darpa/2026-11-30/slide5_pop_synthesis_and_rocx.png

Demonstrates end-to-end PoP progression from single-sensor Landsat Gramian baseline
capabilities to the harmonized 6-satellite virtual constellation with SC-3EM(Geom. Mean):
  - Subplot (a) [Top-Left]: Virtual Constellation Revisit Compression (2015-2026)
      Shows valid observation intervals dropping from 12.4 days (single-sensor baseline)
      to 3.2 days across Landsat-8/9, Sentinel-2A/B/C, and Tanager-1 (844 frames).
  - Subplot (b) [Bottom-Left]: End-of-PoP Benchmark Progression Across Algorithms
      Contrasts Single-Sensor PyCCD (66.84%), Original Max-Volume SC (66.94%),
      SC-3EM Geometric-Mean 1x1 (74.35%), and SC-3EM 3x3 Neighborhood (80.09%) across strata.
  - Subplot (c) [Top-Right]: ROCX 2025 Melange Transient Tarp Detection (SC-3EM-CCM)
      Evaluates SC-3EM(Averaged)-CCM directly on growing_volume_z_score at the RIT Tait
      Preserve (row=752, col=724), capturing the 12-day Sept 2025 deployment via 4 consecutive
      multi-sensor detections (impossible with a 16-day single-sensor schedule).
  - Subplot (d) [Bottom-Right]: Multi-Sensor Subpixel Parabolic Geolocation on ROCX Melange
      Computes 5-point parabolic subpixel peaks on growing_volume_z_score across Landsat-8,
      Landsat-9, and Sentinel-2B relative to GPS ground-truth tarp coordinates.

Configured for direct standalone execution in the IDE (Run / F5).
"""

import os
import sys
import zipfile
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import rasterio.transform
from pyproj import Transformer, CRS
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

PUBLIC_DIR = Path(r"F:/Resilio/IMGS 890 Research/spectral-complexity-public")
if str(PUBLIC_DIR) not in sys.path:
    sys.path.insert(0, str(PUBLIC_DIR))

import SC_CCM_main as scccm
import plot_stratified_benchmark_results as pbench

# ==============================================================================
# USER CONFIGURATION PARAMETERS (Adjust for fine-tuning in IDE)
# ==============================================================================
H5_PATH = r"C:/satelliteImagery/HLST30/HLST_Rochesterv2.h5"
KMZ_PATH = r"F:/Resilio/IMGS 890 Research/JSTARS-Spectral-Complexity/media/GPS_ROCX_ALL_METADATA_NOTFINAL.kmz"
OUTPUT_DIR = r"F:/Resilio/IMGS 890 Research/darpa/2026-11-30"
OUTPUT_FILENAME = "slide5_pop_synthesis_and_rocx.png"

MELANGE_ROW, MELANGE_COL = 752, 724
MELANGE_LATLON = (43.139273, -77.503608)

FIG_SIZE = (16.5, 7.6)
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


def read_scaled_frame(dataset, idx):
    data = dataset[idx, ...]
    sf = dataset.attrs.get("scale_factor")
    fv = dataset.attrs.get("_FillValue", dataset.attrs.get("fill_value"))
    if sf is not None and np.issubdtype(data.dtype, np.integer):
        out = data.astype(np.float32)
        if fv is not None:
            out[data == fv] = np.nan
        scale = float(sf)
        return out / scale if scale > 1.0 else out * scale
    if np.issubdtype(data.dtype, np.floating) and fv is not None and not np.isnan(fv):
        out = data.copy()
        out[np.isclose(data, fv)] = np.nan
        return out
    return data.astype(np.float32)


def parse_kmz_tarps(kmz_path):
    """Extracts White Tarp and Green/Black Tarp corner coordinates from GPS KMZ if available."""
    if not os.path.exists(kmz_path):
        return [], []
    white_pts, green_pts = [], []
    with zipfile.ZipFile(kmz_path, "r") as z:
        for name in z.namelist():
            if not name.endswith(".kml"):
                continue
            raw = z.read(name).decode("utf-8", errors="ignore")
            raw = re.sub(r' xmlns="[^"]+"', "", raw)
            root = ET.fromstring(raw)
            for pm in root.findall(".//Placemark"):
                nm_el = pm.find("name")
                lbl = (nm_el.text or "").lower() if nm_el is not None else ""
                for cn in pm.findall(".//coordinates"):
                    for tok in (cn.text or "").strip().split():
                        parts = tok.split(",")
                        if len(parts) >= 2:
                            lon, lat = float(parts[0]), float(parts[1])
                            if "white tarp" in lbl:
                                white_pts.append((lon, lat))
                            elif "green tarp" in lbl:
                                green_pts.append((lon, lat))
    return white_pts, green_pts


def generate_slide5_figure():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)

    configure_latex()
    if not os.path.exists(H5_PATH):
        raise FileNotFoundError(f"Master HDF5 container not found: {H5_PATH}")

    # 1. Load benchmark progression statistics across PoP stages
    d_grow = pbench.load_benchmark_data(H5_PATH, "/GROW_Z_CHIP_BENCHMARK", "/PYCCD_CHIP_BENCHMARK")
    d_nbhd = pbench.load_benchmark_data(H5_PATH, "/GROW_NBHD_Z_CHIP_BENCHMARK", "/PYCCD_CHIP_BENCHMARK")
    d_orig = pbench.load_benchmark_data(H5_PATH, "/SC_Z_CHIP_BENCHMARK", "/PYCCD_CHIP_BENCHMARK")

    pids = d_grow["patch_ids"]
    cat_names = [pbench.STRATA_DISPLAY.get(p, p) for p in pids] + ["Overall"]

    def _strata_means(table):
        vals = [
            float(table["break_detected"][table["patch_id"] == p.encode()].mean() * 100.0)
            for p in pids
        ]
        vals.append(float(table["break_detected"].mean() * 100.0))
        return vals

    vals_pyccd = _strata_means(d_grow["py_table"])
    vals_orig_sc = _strata_means(d_orig["sc_table"])
    vals_grow_1x1 = _strata_means(d_grow["sc_table"])
    vals_grow_nbhd = _strata_means(d_nbhd["sc_table_cluster"])

    # 2. Load Constellation Revisit Data, ROCX Melange Time Series, & Spatial Profiles from HDF5
    with h5py.File(H5_PATH, "r", locking=False) as h5:
        harm_grp = h5["/HDFEOS/GRIDS/HARMONIZED/Data Fields"]
        cm_ds = harm_grp["common_mask"]
        gv_ds = harm_grp["growing_volume_z_score"]

        acq_times = gv_ds.attrs["acquisition_time"][:]
        sc_raw = gv_ds.attrs["source_spacecraft"][:]
        grid_raw = gv_ds.attrs["source_grid"][:]
        spacecrafts = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in sc_raw]
        prov_grids = [g.decode("utf-8") if isinstance(g, bytes) else str(g) for g in grid_raw]

        # Melange pixel time series on growing_volume_z_score
        mel_z = gv_ds[:, MELANGE_ROW, MELANGE_COL].astype(np.float32)
        fv_gv = gv_ds.attrs.get("_FillValue", np.nan)
        if fv_gv is not None and not np.isnan(fv_gv):
            mel_z[np.isclose(mel_z, fv_gv)] = np.nan
        mel_valid = (cm_ds[:, MELANGE_ROW, MELANGE_COL] == 0) & ~np.isnan(mel_z)

        # Geotransform for ROCX Melange subpixel parabolic geolocation
        g0_grp = h5[f"/HDFEOS/GRIDS/{prov_grids[0]}/Data Fields"]
        if "GeoTransform" in g0_grp.attrs:
            geo_transform = g0_grp.attrs["GeoTransform"]
            spatial_ref = g0_grp.attrs["spatial_ref"]
        else:
            sr_attrs = g0_grp["surface_reflectance"].attrs
            geo_transform = sr_attrs["GeoTransform"]
            spatial_ref = sr_attrs["spatial_ref"]
        if isinstance(spatial_ref, bytes):
            spatial_ref = spatial_ref.decode("utf-8")

        crs = CRS.from_wkt(spatial_ref)
        tf_fwd = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        affine = rasterio.transform.Affine.from_gdal(*geo_transform)
        inv_affine = ~affine

        px_t, py_t = inv_affine * tf_fwd.transform(MELANGE_LATLON[1], MELANGE_LATLON[0])
        tx, ty = int(round(px_t)), int(round(py_t))

        # Active ROCX campaign collects (2025-09-03 to 2025-09-12)
        rocx_frames = []
        ref_frame = None
        for idx_f, (ts, sp_name) in enumerate(zip(acq_times, spacecrafts)):
            d_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
            if "2025-09-03" <= d_str <= "2025-09-12" and sp_name in ("LANDSAT-9", "LANDSAT-8", "Sentinel-2B"):
                rocx_frames.append(idx_f)
                if d_str == "2025-09-03" and sp_name == "LANDSAT-9":
                    ref_frame = idx_f
        if ref_frame is None and rocx_frames:
            ref_frame = rocx_frames[0]

        half_span = 5
        xs, xe = tx - half_span, tx + half_span + 1
        ys, ye = ty - half_span, ty + half_span + 1
        ref_chip = read_scaled_frame(gv_ds, ref_frame)[ys:ye, xs:xe]

        rocx_chips = {idx_f: read_scaled_frame(gv_ds, idx_f) for idx_f in rocx_frames}

    # Evaluate SC-CCM harmonic model directly on the ROCX Melange growing_volume_z_score trajectory
    frac_years = scccm.extract_fractional_years(acq_times)
    X_harm = scccm.build_harmonic_matrix(frac_years)
    chunk_res = scccm._process_row_chunk((
        0, 1, 1,
        mel_z[:, None, None], mel_valid[:, None, None],
        frac_years, X_harm, acq_times,
        scccm.MIN_SAMPLES, scccm.CHANGE_PROBABILITY, scccm.CONSECUTIVE_ANOMALIES
    ))
    mel_pred = chunk_res[2][:, 0, 0]
    mel_rmse = chunk_res[3][:, 0, 0]
    mel_anom = (chunk_res[5][:, 0, 0] == 1)
    mel_segs = chunk_res[8].get((0, 0), []) if len(chunk_res) > 8 else []

    # ==========================================================================
    # BUILD 4-PANEL POOP SYNTHESIS FIGURE
    # ==========================================================================
    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI)
    fig.patch.set_facecolor("white")

    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.0, 1.12],
        height_ratios=[1.0, 1.05],
        hspace=0.32, wspace=0.22,
        left=0.055, right=0.98, top=0.94, bottom=0.085
    )

    # --------------------------------------------------------------------------
    # Subplot (a) [Top-Left]: Constellation Revisit Compression (2015-2026)
    # --------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    df_sc = pd.DataFrame({
        "datetime": pd.to_datetime(acq_times, unit="s"),
        "spacecraft": spacecrafts
    }).sort_values("datetime").reset_index(drop=True)
    df_sc["delta_days"] = df_sc["datetime"].diff().dt.total_seconds() / 86400.0

    sc_palette = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#999999"]
    for i, sp_n in enumerate(sorted(df_sc["spacecraft"].unique())):
        sub = df_sc[df_sc["spacecraft"] == sp_n]
        ax_a.scatter(sub["datetime"], sub["delta_days"], s=14, alpha=0.88,
                     color=sc_palette[i % len(sc_palette)], edgecolors="black", linewidths=0.25, label=sp_n)

    df_roll = df_sc.set_index("datetime").rolling("365D")["delta_days"].mean().reset_index()
    ax_a.plot(df_roll["datetime"], df_roll["delta_days"], color="black", lw=2.0, label="1-Year Rolling Avg")

    mean_2015 = float(df_sc[df_sc["datetime"].dt.year == 2015]["delta_days"].mean())
    mean_2025 = float(df_sc[df_sc["datetime"].dt.year == 2025]["delta_days"].mean())
    ax_a.annotate(
        rf"PoP Baseline (1 Sensor): \textbf{{{mean_2015:.1f}\,d}}" "\n"
        rf"6-Sat Constellation (2025): \textbf{{{mean_2025:.1f}\,d}}",
        xy=(pd.Timestamp("2025-06-01"), mean_2025),
        xytext=(pd.Timestamp("2018-06-01"), 52.0),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2B4C7E", lw=0.9)
    )

    ax_a.set_ylim(-2, 82)
    ax_a.set_ylabel("Days Between Valid Collects")
    ax_a.set_xlabel("Collection Date")
    ax_a.set_title(r"\textbf{(a) Virtual Constellation Revisit Compression (2015--2026)}", pad=6)
    ax_a.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_a.grid(True, linestyle=":", alpha=0.45)
    ax_a.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.0)

    # --------------------------------------------------------------------------
    # Subplot (b) [Bottom-Left]: PoP Algorithmic Progression Across Strata
    # --------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1, 0])
    x_pos = np.arange(len(cat_names))
    bw = 0.19

    ax_b.bar(x_pos - 1.5 * bw, vals_pyccd, width=bw, color="#D55E00", edgecolor="black", lw=0.55,
             label=f"Landsat PyCCD $1\\times 1$ ({vals_pyccd[-1]:.1f}\\%)")
    ax_b.bar(x_pos - 0.5 * bw, vals_orig_sc, width=bw, color="#999999", edgecolor="black", lw=0.55,
             label=f"Original SC MaxVol $1\\times 1$ ({vals_orig_sc[-1]:.1f}\\%)")
    ax_b.bar(x_pos + 0.5 * bw, vals_grow_1x1, width=bw, color="#0072B2", edgecolor="black", lw=0.55,
             label=f"$\\mathrm{{SC\\text{{-}}3EM}}$ Geom. $1\\times 1$ ({vals_grow_1x1[-1]:.1f}\\%)")
    ax_b.bar(x_pos + 1.5 * bw, vals_grow_nbhd, width=bw, color="#009E73", edgecolor="black", lw=0.55,
             label=f"$\\mathrm{{SC\\text{{-}}3EM}}$ Nbhd $3\\times 3$ ({vals_grow_nbhd[-1]:.1f}\\%)")

    for xi, v_g, v_n in zip(x_pos, vals_grow_1x1, vals_grow_nbhd):
        ax_b.text(xi + 0.5 * bw, v_g + 1.0, f"{v_g:.0f}", ha="center", va="bottom", fontsize=7.1, color="#003366")
        ax_b.text(xi + 1.5 * bw, v_n + 1.0, f"{v_n:.0f}", ha="center", va="bottom", fontsize=7.1, color="#005533")

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(["Cultivated", "Forest", "Wetland", "Developed", r"\textbf{Overall}"])
    ax_b.set_ylim(0, 105)
    ax_b.set_ylabel(r"Subpixel Sensitivity $P_{\mathrm{CD}}$ (\%)")
    ax_b.set_title(r"\textbf{(b) Period-of-Performance Benchmark Progression}", pad=6)
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_b.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.2)

    # --------------------------------------------------------------------------
    # Subplot (c) [Top-Right]: ROCX 2025 Melange Transient Detection Time Series
    # --------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 1])
    dates_all = np.array([datetime.fromtimestamp(t, timezone.utc) for t in acq_times])
    t_min = datetime(2021, 1, 1, tzinfo=timezone.utc)
    win_m = dates_all >= t_min

    for mk, lbl, kw, col in [
        ("o", "Landsat-8/9", "landsat", "#333333"),
        ("s", "Sentinel-2", "sentinel", "#555555"),
        ("D", "Tanager-1", "tanager", "#0072B2"),
    ]:
        sp_m = np.array([kw in s.lower() for s in spacecrafts])
        norm_idx = win_m & mel_valid & sp_m & ~mel_anom
        anom_idx = win_m & mel_valid & sp_m & mel_anom
        if np.any(norm_idx):
            ax_c.plot(dates_all[norm_idx], mel_z[norm_idx], mk, color=col,
                      markersize=3.6 if mk != "D" else 5.2, linestyle="None", alpha=0.82, label=lbl)
        if np.any(anom_idx):
            ax_c.plot(dates_all[anom_idx], mel_z[anom_idx], mk, color="#D62728",
                      markersize=4.8 if mk != "D" else 5.8, markeredgecolor="black", markeredgewidth=0.45,
                      linestyle="None", zorder=6, label=f"Anomaly ({lbl})")

    rmse_mult = float(np.sqrt(chi2.ppf(scccm.CHANGE_PROBABILITY, df=1)))
    for s_i, seg in enumerate(mel_segs):
        sm = win_m & (acq_times >= seg["start_date"]) & (acq_times <= seg["end_date"]) & ~np.isnan(mel_pred)
        if np.any(sm):
            ax_c.plot(dates_all[sm], mel_pred[sm], color="#0072B2", lw=1.8,
                      label="RLS Harmonic Fit" if s_i == 0 else None)
            ax_c.fill_between(dates_all[sm], mel_pred[sm] - rmse_mult * mel_rmse[sm],
                              mel_pred[sm] + rmse_mult * mel_rmse[sm], color="#0072B2", alpha=0.14)
        if seg.get("has_break", False) and not np.isnan(seg.get("break_date", np.nan)):
            b_dt = datetime.fromtimestamp(seg["break_date"], timezone.utc)
            ax_c.axvline(b_dt, color="#D62728", ls="-.", lw=1.8, label="Confirmed Transient Break")

    ax_c.axvspan(datetime(2025, 9, 3, tzinfo=timezone.utc), datetime(2025, 9, 15, tzinfo=timezone.utc),
                 color="#FDB863", alpha=0.35, label="ROCX Tarp Deployment (12 d)")
    ax_c.set_xlim(t_min, datetime(2026, 2, 1, tzinfo=timezone.utc))
    ax_c.set_ylabel(r"$\mathrm{SC\text{-}3EM}$ $z$-Score")
    ax_c.set_xlabel("Collection Date (2021--2026)")
    ax_c.set_title(r"\textbf{(c) ROCX 2025 M\'{e}lange 12-Day Transient Tarp Detection}", pad=6)
    ax_c.xaxis.set_major_locator(mdates.YearLocator(1))
    ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_c.grid(True, linestyle=":", alpha=0.45)
    ax_c.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.93, edgecolor="#CCCCCC", fontsize=7.0)

    # --------------------------------------------------------------------------
    # Subplot (d) [Bottom-Right]: Multi-Sensor Subpixel Parabolic Geolocation
    # --------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])

    # Render reference complexity chip in projected meters relative to target pixel center
    c_xc, c_yc = affine * (tx + 0.5, ty + 0.5)
    x0_m, y0_m = affine * (xs, ys)
    x1_m, y1_m = affine * (xe, ye)

    im_d = ax_d.imshow(
        ref_chip, cmap="cividis",
        extent=[x0_m - c_xc, x1_m - c_xc, y1_m - c_yc, y0_m - c_yc],
        origin="upper", alpha=0.88
    )
    cbar_d = fig.colorbar(im_d, ax=ax_d, fraction=0.042, pad=0.03)
    cbar_d.set_label(r"$\mathrm{SC\text{-}3EM}$ $z$-Score (2025-09-03)", fontsize=8.4)

    # Overlay GPS tarp polygons if KMZ exists
    white_pts, green_pts = parse_kmz_tarps(KMZ_PATH)
    midpoint_m = np.array([0.0, 0.0])
    if white_pts and green_pts:
        w_xy = np.array([tf_fwd.transform(lon, lat) for lon, lat in white_pts]) - np.array([c_xc, c_yc])
        g_xy = np.array([tf_fwd.transform(lon, lat) for lon, lat in green_pts]) - np.array([c_xc, c_yc])
        midpoint_m = 0.5 * (w_xy.mean(axis=0) + g_xy.mean(axis=0))
        w_closed = np.vstack([w_xy, w_xy[0]])
        g_closed = np.vstack([g_xy, g_xy[0]])
        ax_d.plot(w_closed[:, 0], w_closed[:, 1], "-", color="white", lw=1.8, label=r"White $20\times 20\,$m Tarp (GPS)")
        ax_d.plot(g_closed[:, 0], g_closed[:, 1], "-", color="#74C476", lw=1.8, label=r"Green $20\times 20\,$m Tarp (GPS)")

    # Compute 5-point parabolic subpixel peaks across active ROCX collects
    fit_pts = 5
    f_half = fit_pts // 2
    x_rel = np.arange(-f_half, f_half + 1)
    pred_colors = ["#FF6B6B", "#4ECDC4", "#FFD93D", "#FF9F1C"]
    pred_markers = ["v", "D", "^", "o"]
    radial_errs = []

    for idx_f in rocx_frames:
        comp = rocx_chips[idx_f]
        sp_n = spacecrafts[idx_f]
        d_s = datetime.fromtimestamp(acq_times[idx_f], timezone.utc).strftime("%m-%d")

        h_search = comp[ty, tx - 2:tx + 3]
        v_search = comp[ty - 2:ty + 3, tx]
        if np.all(np.isnan(h_search)) or np.all(np.isnan(v_search)):
            continue

        loc_x = tx - 2 + int(np.nanargmax(h_search))
        loc_y = ty - 2 + int(np.nanargmax(v_search))

        hp = comp[ty, loc_x - f_half:loc_x + f_half + 1]
        vp = comp[loc_y - f_half:loc_y + f_half + 1, tx]
        if np.sum(np.isfinite(hp)) < 3 or np.sum(np.isfinite(vp)) < 3:
            continue

        p_i = len(radial_errs)
        ph = np.polyfit(x_rel[np.isfinite(hp)], hp[np.isfinite(hp)], 2)
        pv = np.polyfit(x_rel[np.isfinite(vp)], vp[np.isfinite(vp)], 2)

        dx_sub = np.clip(-ph[1] / (2.0 * ph[0]), -f_half, f_half) if ph[0] < 0 else 0.0
        dy_sub = np.clip(-pv[1] / (2.0 * pv[0]), -f_half, f_half) if pv[0] < 0 else 0.0

        px_m, py_m = affine * (loc_x + 0.5 + dx_sub, loc_y + 0.5 + dy_sub)
        rx, ry = px_m - c_xc, py_m - c_yc
        radial_errs.append(float(np.hypot(rx - midpoint_m[0], ry - midpoint_m[1])))

        ax_d.scatter(
            rx, ry, s=75, color=pred_colors[p_i % len(pred_colors)],
            marker=pred_markers[p_i % len(pred_markers)], edgecolors="black", linewidths=0.9,
            zorder=6, label=f"{sp_n} ({d_s})"
        )

    rmse_m = float(np.sqrt(np.mean(np.square(radial_errs)))) if radial_errs else np.nan
    ax_d.text(
        0.03, 0.05,
        rf"\textbf{{5-Pt Parabolic Subpixel Fit:}}" "\n"
        rf"$\mathrm{{RMSE}} = {rmse_m:.1f}\,\mathrm{{m}}$ (${rmse_m/30.0:.2f}\;\mathrm{{px}}$ at $30\,\mathrm{{m}}$ GSD)",
        transform=ax_d.transAxes, fontsize=8.1, color="white",
        bbox=dict(boxstyle="round,pad=0.26", fc="#111111", ec="white", alpha=0.82, lw=0.8)
    )

    ax_d.set_xlim(-95, 95)
    ax_d.set_ylim(-95, 95)
    ax_d.set_xlabel("East--West Offset from Target Pixel Center (m)")
    ax_d.set_ylabel("North--South Offset (m)")
    ax_d.set_title(r"\textbf{(d) Multi-Sensor Subpixel Parabolic Geolocation}", pad=6)
    ax_d.grid(True, color="white", linestyle=":", alpha=0.35)
    ax_d.legend(loc="upper right", frameon=True, framealpha=0.88, facecolor="#1A202C",
                edgecolor="white", labelcolor="white", fontsize=7.0)

    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[Slide 5] Saved figure to: {out_path}")


if __name__ == "__main__":
    generate_slide5_figure()
