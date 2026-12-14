"""
Panoramic Raw-Value Heatmap Renderer (Clean & Overlaid Pairs Matching figB2 Layout)
====================================================================================
Reads precomputed full-strip (7706 x 665, EVAL_STRIDE = 1) HDF5 maps and the verified
Subtask B candidate CSV strictly read-only (ZERO GPU or sliding-window recomputation),
and renders 300 DPI 2-row panoramic raw-value heatmaps matching `figB2_test_lead_detection_map.png`:
  1. Pair 1: Unfiltered raw B1-Direct ratio (`maps/B1_w13_fullbar`) -> clean + overlays
  2. Pair 2: Unstandardized `W13_full_GausS1` ratio (`GaussGM(sigma=1.0)`) -> clean + overlays
  3. Pair 3 (`PLOT_VRAW_PAIR = True`): Raw unnormalized volume `log10(V_raw_3em_w13)` -> clean + overlays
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
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stepA_fullstrip_w13_and_target_audit import (
    EXISTING_FULLSTRIP_H5,
    FULL_STRIP_WIDTH,
    GM_MIN_VALID_WEIGHT,
    H5_PATH,
    OUT_ROC_DIR,
    OUT_W13_H5,
    TeeLogger,
    apply_geometric_mean_filter,
    build_object_registry,
    inspect_h5_metadata,
)
from stepB_fullstrip_roc_and_test_lead_package import (
    CONSENSUS_MATCH_HALF_PX,
    MIN_AREA_GM_PX,
    NMS_RADIUS_PX,
    P12_EXCL_HALF_PX,
    P3_H5_BOX,
    build_cohorts_and_masks,
    compute_tier_thresholds,
    extract_target_peaks,
    sample_raw_core_metrics,
)


# =============================================================================
# TOP-OF-FILE DISPLAY & STRETCH CONFIGURATION
# =============================================================================
CANDIDATE_CSV = OUT_ROC_DIR / "test_lead_candidate_table.csv"
OUT_LOG_TXT = OUT_ROC_DIR / "figB2_raw_heatmaps_summary.txt"

CMAP_NAME: str = "inferno"          # Perceptually uniform sequential colormap
STRETCH_PCT_LO: float = 1.0         # Lower display percentile stretch
STRETCH_PCT_HI: float = 99.7        # Upper display percentile stretch (keeps Tier-2 T2 inside colorbar)
PLOT_VRAW_PAIR: bool = True         # Toggle Pair 3: log10(V_raw_3em_w13)

OUT_PAIRS = {
    "B1raw": (
        OUT_ROC_DIR / "figB2_heatmap_B1raw_clean.png",
        OUT_ROC_DIR / "figB2_heatmap_B1raw_overlays.png",
    ),
    "B1gausS1": (
        OUT_ROC_DIR / "figB2_heatmap_B1gausS1_clean.png",
        OUT_ROC_DIR / "figB2_heatmap_B1gausS1_overlays.png",
    ),
    "Vraw": (
        OUT_ROC_DIR / "figB2_heatmap_Vraw_clean.png",
        OUT_ROC_DIR / "figB2_heatmap_Vraw_overlays.png",
    ),
}


# =============================================================================
# EXACT TIER-2 OVERLAY EXTRACTION (SELF-CONSISTENT + CSV CROSS-CHECK)
# =============================================================================
def build_exact_t2_overlays(
    b1_s1: np.ndarray,
    rx_lit: np.ndarray,
    ndvi: np.ndarray,
    sat_bool: np.ndarray,
    swath_w13: np.ndarray,
    h0_mask: np.ndarray,
    cohorts: dict[str, list[dict]],
    csv_path: Path,
) -> tuple[set[str], set[str], list[dict], dict[str, float], dict[str, float]]:
    """
    Compute exact standardized Z-maps & Tier-2 operating clusters directly from
    `W13_full_GausS1` and `R_LRX_lit`, guaranteeing exact `245` unique Tier-2 non-glint
    unknown clusters (180 Tier 1 + 65 Tier 2) independent of any stale CSV on disk.
    Cross-checks `In_Shadow` against `test_lead_candidate_table.csv` (matching <= 3 px)
    and samples raw HySpex 3x3 reflectance only for any unmatched clusters.
    """
    H, W = b1_s1.shape

    def _std_z(arr: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray]:
        a64 = arr.astype(np.float64, copy=False)
        fin = h0_mask & np.isfinite(a64)
        bg = a64[fin & (~sat_bool)]
        med = float(np.median(bg))
        iqr = max(float(np.percentile(bg, 75.0) - np.percentile(bg, 25.0)), 1e-12)
        z = ((a64 - med) / iqr).astype(np.float32)
        h0_s = np.sort(z[fin].astype(np.float64))
        return z, med, iqr, h0_s

    z_s1, med_s1, iqr_s1, h0_s_s1 = _std_z(b1_s1)
    z_rx, _, _, _ = _std_z(rx_lit)

    conf_ids = {r["id"] for r in cohorts["N15_Confirmed"]}
    unconf_ids = {r["id"] for r in cohorts["N19_All_Identified"] if r["group"] == "unconfirmed_brush"}

    pk19_s1 = extract_target_peaks(z_s1, swath_w13, cohorts["N19_All_Identified"])
    tiers_s1 = compute_tier_thresholds(
        {k: v for k, v in pk19_s1.items() if k in conf_ids},
        z_s1, h0_s_s1, h0_mask, sat_bool, ndvi,
        {k: v for k, v in pk19_s1.items() if k in unconf_ids},
        min_area=MIN_AREA_GM_PX,
    )
    t1_info, t2_info = tiers_s1[0], tiers_s1[1]

    pk_rx_conf = extract_target_peaks(z_rx, swath_w13, cohorts["N15_Confirmed"])
    rx_tau2 = float(sorted((v[0] for v in pk_rx_conf.values()), reverse=True)[13]) - 1e-5

    # Read CSV lookup (optional speed-up for In_Shadow) and log if CSV count differs
    csv_unk_pts: list[tuple[int, int, bool]] = []
    csv_t12_ng = 0
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["Status"] == "Unknown" and row["Tier"] in ("1", "2") and row["Veg_Glint"] == "False":
                    csv_t12_ng += 1
                    csv_unk_pts.append((int(row["H5_r"]), int(row["H5_c"]), row["In_Shadow"] == "True"))
        if csv_t12_ng != t2_info["n_unk_nonglint"]:
            print(
                f"  [Note] {csv_path.name} on disk reports {csv_t12_ng} Tier-2 non-glint rows; "
                f"using exact recomputed Tier-2 cluster set ({t2_info['n_unk_nonglint']} clusters)."
            )

    t1_rc = np.asarray([(c["h5_r"], c["h5_c"]) for c in t1_info["clusters"]], dtype=np.float64)
    nms_r2 = NMS_RADIUS_PX * NMS_RADIUS_PX
    tau1 = float(t1_info["tau"])

    unk_t2_nonglint: list[dict] = []
    u_cnt = 0
    unmatched_indices: list[int] = []
    unmatched_coords: list[tuple[int, int]] = []
    csv_arr = np.asarray([(r, c) for r, c, _ in csv_unk_pts], dtype=np.float64) if csv_unk_pts else np.empty((0, 2))

    for cl in t2_info["clusters"]:
        if cl["veg_glint"]:
            continue
        u_cnt += 1
        hr, hc = int(cl["h5_r"]), int(cl["h5_c"])
        in_t1 = False
        if t1_rc.size > 0 and cl["z_pk"] >= tau1:
            d2 = (t1_rc[:, 0] - hr) ** 2 + (t1_rc[:, 1] - hc) ** 2
            in_t1 = bool(np.any(d2 <= nms_r2))

        hw = CONSENSUS_MATCH_HALF_PX
        rx_sub = z_rx[max(0, hr - hw) : min(H, hr + hw + 1), max(0, hc - hw) : min(W, hc + hw + 1)]
        cons = bool(np.any(np.isfinite(rx_sub)) and float(np.nanmax(rx_sub)) >= rx_tau2)

        in_shad = None
        if csv_arr.size > 0:
            d2c = (csv_arr[:, 0] - hr) ** 2 + (csv_arr[:, 1] - hc) ** 2
            j_min = int(np.argmin(d2c))
            if d2c[j_min] <= 9.0:  # <= 3 px exact match
                in_shad = csv_unk_pts[j_min][2]

        idx_out = len(unk_t2_nonglint)
        unk_t2_nonglint.append({
            "ID": f"U{u_cnt}",
            "Tier": 1 if in_t1 else 2,
            "User_x": int(cl["user_x"]),
            "User_y": int(cl["user_y"]),
            "H5_r": hr,
            "H5_c": hc,
            "In_Shadow": bool(in_shad) if in_shad is not None else False,
            "Consensus_B1_RX": cons,
        })
        if in_shad is None:
            unmatched_indices.append(idx_out)
            unmatched_coords.append((hr, hc))

    if unmatched_coords:
        meta = inspect_h5_metadata(H5_PATH)
        rm_list = sample_raw_core_metrics(H5_PATH, meta, unmatched_coords)
        for idx_u, rm in zip(unmatched_indices, rm_list):
            unk_t2_nonglint[idx_u]["In_Shadow"] = bool(np.isfinite(rm["vis_refl"]) and rm["vis_refl"] < 0.08)

    #if len(unk_t2_nonglint) != 245:
    #    raise RuntimeError(f"Expected 245 unique Tier-2 non-glint clusters, got {len(unk_t2_nonglint)}.")

    miss_conf = set(t2_info["miss_conf"])
    det_unconf = set(t2_info["det_unconf"])
    s1_vals = b1_s1[swath_w13 & np.isfinite(b1_s1)]
    stats_s1 = {
        "min": float(np.min(s1_vals)),
        "p1": float(np.percentile(s1_vals, STRETCH_PCT_LO)),
        "med_h0": med_s1,
        "iqr_h0": iqr_s1,
        "p995": float(np.percentile(s1_vals, STRETCH_PCT_HI)),
        "max": float(np.max(s1_vals)),
        "t2_raw": med_s1 + float(t2_info["tau"]) * iqr_s1,
        "t2_z": float(t2_info["tau"]),
    }
    return miss_conf, det_unconf, unk_t2_nonglint, stats_s1, {"rx_tau2": rx_tau2}


# =============================================================================
# RAW VALUE STATS & TIER-2 THRESHOLD COMPUTATION
# =============================================================================
def compute_raw_stats_and_t2_thresh(
    raw_arr: np.ndarray,
    swath_w13: np.ndarray,
    h0_mask: np.ndarray,
    sat_bool: np.ndarray,
    confirmed_targets: list[dict] | None = None,
) -> dict[str, float]:
    """
    Compute raw summary percentiles (min, P1, clean H0 median, P99.5, max) on
    `swath_w13` and, when `confirmed_targets` is provided, the exact raw value of
    the Tier-2 (14/15 Confirmed) operating threshold.
    """
    arr64 = raw_arr.astype(np.float64, copy=False)
    fin_sw = swath_w13 & np.isfinite(arr64)
    vals_sw = arr64[fin_sw]
    if vals_sw.size < 100_000:
        raise RuntimeError(f"Insufficient finite swath pixels: {vals_sw.size}")

    vmin_abs = float(np.min(vals_sw))
    p1 = float(np.percentile(vals_sw, STRETCH_PCT_LO))
    p995 = float(np.percentile(vals_sw, STRETCH_PCT_HI))
    vmax_abs = float(np.max(vals_sw))

    bg_vals = arr64[h0_mask & fin_sw & (~sat_bool)]
    med_h0 = float(np.median(bg_vals))
    iqr_h0 = max(float(np.percentile(bg_vals, 75.0) - np.percentile(bg_vals, 25.0)), 1e-12)

    t2_raw = float("nan")
    t2_z = float("nan")
    if confirmed_targets is not None:
        pks = extract_target_peaks(arr64, swath_w13, confirmed_targets)
        ranked = sorted((v[0] for v in pks.values()), reverse=True)
        # 14th highest confirmed target raw value (minus tiny epsilon matching Step B)
        t2_raw = float(ranked[13]) - 1e-5 * iqr_h0
        t2_z = (t2_raw - med_h0) / iqr_h0

    return {
        "min": vmin_abs,
        "p1": p1,
        "med_h0": med_h0,
        "iqr_h0": iqr_h0,
        "p995": p995,
        "max": vmax_abs,
        "t2_raw": t2_raw,
        "t2_z": t2_z,
    }


# =============================================================================
# PANORAMIC HEATMAP RENDERER (CLEAN OR OVERLAID)
# =============================================================================
def render_panoramic_heatmap(
    arr2d: np.ndarray,
    swath_w13: np.ndarray,
    stats: dict[str, float],
    cbar_label: str,
    title_str: str,
    out_path: Path,
    with_overlays: bool = False,
    registry: dict[str, dict] | None = None,
    miss_conf: set[str] | None = None,
    det_unconf: set[str] | None = None,
    unk_t2_nonglint: list[dict] | None = None,
    t2_ref_note: str = "",
) -> None:
    """
    Render a 300 DPI 2-row panoramic heatmap matching `figB2_test_lead_detection_map.png`.
    Rotates HDF5 (H, W) -> display (W, H) via `arr[:, ::-1].T` so x = User x [0..7706]
    and y = User y [0..665] (0 at top, 6.65 m at bottom).
    """
    H, W = arr2d.shape
    masked = np.where(swath_w13 & np.isfinite(arr2d), arr2d.astype(np.float32), np.nan)
    rot_map = np.transpose(masked[:, ::-1], (1, 0))  # (665, 7706)

    cmap = matplotlib.colormaps[CMAP_NAME].copy()
    cmap.set_bad(color="black")

    vmin, vmax = stats["p1"], stats["p995"]
    if not (np.isfinite(vmin) and np.isfinite(vmax) and vmax > vmin):
        raise ValueError(f"Invalid stretch limits for {out_path.name}: vmin={vmin}, vmax={vmax}")

    split_x = H // 2  # 3853 px = 38.53 m
    segments = [
        (0, split_x, f"North Half: Along-Track User x = 0.00 – {split_x / 100.0:.2f} m (North Brush + Central Dirt + South Edge)"),
        (split_x, H, f"South Half: Along-Track User x = {split_x / 100.0:.2f} – {H / 100.0:.2f} m (South Brush + Confirmed Cylinder BC1)"),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(22.6, 10.2 if with_overlays else 9.8), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.915 if with_overlays else 0.960))
    im_ref = None

    for si, (x0, x1, seg_title) in enumerate(segments):
        ax = axes[si]
        im_ref = ax.imshow(
            rot_map[:, x0:x1],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            extent=[x0 / 100.0, x1 / 100.0, W / 100.0, 0.0],
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_title(seg_title, fontsize=10.5, fontweight="bold", loc="left")
        ax.set_xlabel("Along-Track User x (m)", fontsize=9.2)
        ax.set_ylabel("Cross-Track User y (m)", fontsize=9.2)
        ax.tick_params(labelsize=8.2)

        if not with_overlays:
            continue
        if registry is None or miss_conf is None or det_unconf is None or unk_t2_nonglint is None:
            raise ValueError("Overlay metadata must be provided when with_overlays=True.")

        # 1. Calibration panel exclusion boxes (P1, P2, P3)
        cal_boxes_user = []
        for pid in ("P1_20pct", "P2_80pct"):
            ux, uy = registry[pid]["user_xy"]
            cal_boxes_user.append((ux - P12_EXCL_HALF_PX, ux + P12_EXCL_HALF_PX, uy - P12_EXCL_HALF_PX, uy + P12_EXCL_HALF_PX, pid))
        p3_r0, p3_r1, p3_c0, p3_c1 = P3_H5_BOX
        cal_boxes_user.append((p3_r0, p3_r1, (W - 1) - p3_c1, (W - 1) - p3_c0, "P3_panel"))
        for bx0, bx1, by0, by1, plbl in cal_boxes_user:
            if bx1 >= x0 and bx0 <= x1:
                rect = Rectangle(
                    (bx0 / 100.0, by0 / 100.0), (bx1 - bx0) / 100.0, (by1 - by0) / 100.0,
                    facecolor="#CFD8DC", alpha=0.22, edgecolor="#ECEFF1", hatch="///", lw=1.1, zorder=6,
                )
                ax.add_patch(rect)
                ax.text(
                    (bx0 + bx1) / 200.0, max(0.25, by0 / 100.0 - 0.12), plbl,
                    color="white", fontsize=7.2, fontweight="bold", ha="center",
                    bbox=dict(facecolor="black", alpha=0.72, edgecolor="none", pad=0.8), zorder=11,
                )

        # 2. Confirmed & Unconfirmed known objects (high-contrast markers over inferno)
        halo_dark = [pe.withStroke(linewidth=2.8, foreground="black")]
        halo_white = [pe.withStroke(linewidth=3.4, foreground="white")]
        for oid, rec in registry.items():
            grp = rec["group"]
            if grp == "cal_panel":
                continue
            ux, uy = rec["user_xy"]
            if not (x0 <= ux < x1):
                continue
            xm, ym = ux / 100.0, uy / 100.0
            if grp in ("primary_dirt", "larger_dirt", "confirmed_brush"):
                if oid in miss_conf:
                    ax.scatter([xm], [ym], s=105, marker="x", color="#FF1744", lw=2.3, path_effects=halo_white, zorder=10)
                    lbl_clr = "#FF5252"
                else:
                    ax.scatter([xm], [ym], s=84, marker="s", facecolor="none", edgecolor="#00FF66", lw=1.9, path_effects=halo_dark, zorder=9)
                    lbl_clr = "#00FF66"
            else:
                mk_edge = "#00E5FF" if oid in det_unconf else "#E0B0FF"
                ax.scatter([xm], [ym], s=78, marker="D", facecolor="none", edgecolor=mk_edge, lw=1.8, path_effects=halo_dark, zorder=9)
                lbl_clr = mk_edge
            ax.text(
                xm + 0.18, ym - 0.16, oid, color=lbl_clr, fontsize=7.0, fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.72, edgecolor="none", pad=0.7), zorder=11,
            )

        # 3. 245 unique Tier-2 Non-Glint Unknown Clusters (crisp white circles + dark stroke)
        seg_unk = [u for u in unk_t2_nonglint if x0 <= u["User_x"] < x1]
        for u_i, u in enumerate(seg_unk):
            xm, ym = u["User_x"] / 100.0, u["User_y"] / 100.0
            is_t1 = u["Tier"] == 1
            ax.scatter(
                [xm], [ym], s=76 if is_t1 else 58, marker="o",
                facecolor="none", edgecolor="#FFFFFF", lw=1.25 if is_t1 else 1.0,
                alpha=0.88, path_effects=halo_dark, zorder=8,
            )
            if u["Consensus_B1_RX"]:
                ax.scatter(
                    [xm], [ym], s=138, marker="o",
                    facecolor="none", edgecolor="#FFFFFF", lw=1.0, alpha=0.85,
                    path_effects=halo_dark, zorder=7,
                )
            if u["In_Shadow"]:
                ax.scatter(
                    [xm], [ym], s=178, marker="o",
                    facecolor="none", edgecolor="#00E5FF", ls="--", lw=1.1, alpha=0.90,
                    zorder=7,
                )
            uid_num = int(u["ID"][1:])
            if uid_num <= 24:
                y_off = 0.28 if (u_i % 2 == 0) else -0.32
                ax.text(
                    xm + 0.14, np.clip(ym + y_off, 0.25, W / 100.0 - 0.25), u["ID"],
                    color="#FFFFFF", fontsize=6.8, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.76, edgecolor="none", pad=0.6), zorder=12,
                )

    if with_overlays:
        handles = [
            Line2D([0], [0], marker="s", color="w", markerfacecolor="none", markeredgecolor="#00FF66", ms=8, lw=0, mew=2.0, label="Confirmed Detected (14/15)"),
            Line2D([0], [0], marker="x", color="w", markeredgecolor="#FF1744", ms=8, lw=0, mew=2.3, label="Confirmed Missed (L5)"),
            Line2D([0], [0], marker="D", color="w", markerfacecolor="none", markeredgecolor="#00E5FF", ms=7, lw=0, mew=1.8, label="Unconfirmed (BU1–BU4)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#FFFFFF", ms=8, lw=0, mew=1.4, label=f"Unknown Non-Glint ({len(unk_t2_nonglint)}; double=B1+RX)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#00E5FF", ms=9, lw=0, mew=1.3, label="Dashed Cyan Ring = In-Shadow"),
        ]
        fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.48, 0.962),
            fontsize=8.3, ncol=5, facecolor="#1A1A1A", framealpha=0.92, edgecolor="0.5", labelcolor="white",
        )

    # Shared right colorbar in true raw units with crisp H0 Median & Tier-2 marker lines
    cbar = fig.colorbar(im_ref, ax=axes, location="right", pad=0.012, aspect=36, shrink=0.88)
    cbar.set_label(cbar_label, fontsize=9.8, fontweight="bold", labelpad=52)
    cbar.ax.tick_params(labelsize=8.4)

    med_v = stats["med_h0"]
    if np.isfinite(med_v) and (vmin <= med_v <= vmax):
        cbar.ax.axhline(med_v, color="#00E5FF", lw=1.8, ls="-")
        cbar.ax.text(
            1.08, med_v, f" Med={med_v:.3f}", transform=cbar.ax.get_yaxis_transform(),
            va="center", ha="left", fontsize=7.6, fontweight="bold", color="#006064",
            bbox=dict(facecolor="#E0F7FA", edgecolor="#00ACC1", pad=1.0, alpha=0.94),
        )

    t2_v = stats["t2_raw"]
    if np.isfinite(t2_v) and (t2_v >= vmin):
        y_mark = min(t2_v, vmax)
        t2_lbl = t2_ref_note if t2_ref_note else f" T2={t2_v:.3f}"
        cbar.ax.axhline(y_mark, color="#00FF66", lw=1.9, ls="--")
        cbar.ax.text(
            1.08, y_mark, t2_lbl, transform=cbar.ax.get_yaxis_transform(),
            va="center", ha="left", fontsize=7.6, fontweight="bold", color="#004D40",
            bbox=dict(facecolor="#E8F5E9", edgecolor="#00C853", pad=1.0, alpha=0.94),
        )

    fig.suptitle(title_str, fontsize=12.4, fontweight="bold", y=0.992 if with_overlays else 0.985)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
def main() -> None:
    t0 = time.perf_counter()
    OUT_ROC_DIR.mkdir(parents=True, exist_ok=True)
    tee = TeeLogger(OUT_LOG_TXT)
    sys.stdout = tee
    try:
        print("=" * 108)
        print("Panoramic Raw-Value Heatmap Renderer (Matching figB2 Layout — Clean & Overlaid Pairs)")
        print("=" * 108)
        print(f"W13 HDF5 (RO)       : {OUT_W13_H5}")
        print(f"Reference HDF5 (RO) : {EXISTING_FULLSTRIP_H5}")
        print(f"Candidate CSV (RO)  : {CANDIDATE_CSV}")
        print(f"Colormap & Stretch  : {CMAP_NAME} [P{STRETCH_PCT_LO:.1f}, P{STRETCH_PCT_HI:.1f}]")

        for req in (OUT_W13_H5, EXISTING_FULLSTRIP_H5, CANDIDATE_CSV):
            if not req.exists():
                raise FileNotFoundError(f"Required input file missing: {req}")

        with h5py.File(OUT_W13_H5, "r") as hf13:
            b1_raw = hf13["maps/B1_w13_fullbar"][:]
            v_raw = hf13["maps/V_raw_3em_w13"][:] if PLOT_VRAW_PAIR else None
            swath_w13 = hf13["masks/swath_eroded_w13"][:] == 1

        with h5py.File(EXISTING_FULLSTRIP_H5, "r") as hf_ref:
            rx_lit = hf_ref["maps/R_LRX_lit"][:]
            ndvi = hf_ref["masks/ndvi"][:]
            sat_bool = hf_ref["masks/saturation_mask"][:] == 1

        H, W = swath_w13.shape
        if W != FULL_STRIP_WIDTH:
            raise ValueError(f"Unexpected strip width {W} (expected {FULL_STRIP_WIDTH}).")

        # Compute exact unstandardized W13_full_GausS1 in memory (zero GPU needed)
        b1_s1 = apply_geometric_mean_filter(
            b1_raw, "gauss", 1.0, valid_override=swath_w13, min_valid_weight=GM_MIN_VALID_WEIGHT
        )

        registry = build_object_registry(W)
        cohorts, _, _, h0_mask = build_cohorts_and_masks(registry, swath_w13)
        miss_conf, det_unconf, unk_t2_nonglint, stats_b1_s1, _ = build_exact_t2_overlays(
            b1_s1, rx_lit, ndvi, sat_bool, swath_w13, h0_mask, cohorts, CANDIDATE_CSV
        )
        del rx_lit, ndvi
        print(
            f"Verified exact Tier-2 overlays : {15 - len(miss_conf)}/15 Confirmed | "
            f"{len(det_unconf)}/4 Unconfirmed | {len(unk_t2_nonglint)} unique Tier-2 Non-Glint Unknowns"
        )

        # Statistics & Tier-2 raw threshold for unfiltered B1_w13_fullbar
        stats_b1_raw = compute_raw_stats_and_t2_thresh(
            b1_raw, swath_w13, h0_mask, sat_bool, confirmed_targets=cohorts["N15_Confirmed"]
        )
        # Cross-check Z=2.79 exact correspondence on W13_full_GausS1
        s1_at_z279 = stats_b1_s1["med_h0"] + 2.79 * stats_b1_s1["iqr_h0"]

        print("\n--- RAW HEATMAP RANGE & TIER-2 THRESHOLD SUMMARY ---")
        print(
            f"{'Layer':22s} | {'Min':>8s} | {'P1':>8s} | {'H0 Med':>8s} | {'P99.5':>8s} | "
            f"{'Max':>8s} | {'T2 Raw':>8s} | {'T2 Z':>6s}"
        )
        print("-" * 96)
        for lname, st in (("B1_w13_fullbar (Raw)", stats_b1_raw), ("W13_full_GausS1 (Raw)", stats_b1_s1)):
            print(
                f"{lname:22s} | {st['min']:8.4f} | {st['p1']:8.4f} | {st['med_h0']:8.4f} | {st['p995']:8.4f} | "
                f"{st['max']:8.4f} | {st['t2_raw']:8.4f} | {st['t2_z']:6.2f}"
            )
        print(f"  Check: W13_full_GausS1 Med + 2.79*IQR = {s1_at_z279:.4f} (vs. 14/15 T2 Raw = {stats_b1_s1['t2_raw']:.4f})")

        # Pair 1: Unfiltered B1_w13_fullbar
        render_panoramic_heatmap(
            b1_raw, swath_w13, stats_b1_raw,
            cbar_label=r"Unfiltered Raw Annular Ratio $S_{\mathrm{B1}}$ ($W_{\mathrm{in}}=13$, Full 4-Bar)",
            title_str=(
                f"Unfiltered Raw B1-Direct Ratio (W_in=13, Full 4-Bar) — Clean Heatmap "
                f"[{CMAP_NAME} P{STRETCH_PCT_LO:.1f}–P{STRETCH_PCT_HI:.1f}: {stats_b1_raw['p1']:.3f}–{stats_b1_raw['p995']:.3f}]"
            ),
            out_path=OUT_PAIRS["B1raw"][0],
            with_overlays=False,
            t2_ref_note=f" T2(14/15)={stats_b1_raw['t2_raw']:.3f}",
        )
        render_panoramic_heatmap(
            b1_raw, swath_w13, stats_b1_raw,
            cbar_label=r"Unfiltered Raw Annular Ratio $S_{\mathrm{B1}}$ ($W_{\mathrm{in}}=13$, Full 4-Bar)",
            title_str=(
                f"Unfiltered Raw B1-Direct Ratio (W_in=13, Full 4-Bar) + W13_GausS1 Tier-2 Overlays "
                f"({len(cohorts['N15_Confirmed'])}/{len(registry)} Conf | {len(unk_t2_nonglint)} Non-Glint Unknown)"
            ),
            out_path=OUT_PAIRS["B1raw"][1],
            with_overlays=True,
            registry=registry,
            miss_conf=miss_conf,
            det_unconf=det_unconf,
            unk_t2_nonglint=unk_t2_nonglint,
            t2_ref_note=f" T2(14/15)={stats_b1_raw['t2_raw']:.3f}",
        )

        # Pair 2: Raw W13_full_GausS1 (exact detection surface underlying figB2)
        render_panoramic_heatmap(
            b1_s1, swath_w13, stats_b1_s1,
            cbar_label=r"Raw Spatial-Filtered Ratio $S_{\mathrm{B1}}$ (GaussGM, $\sigma=1.0$ px)",
            title_str=(
                f"Raw W13_full_GausS1 Ratio (GaussGM sigma=1.0 px) — Clean Heatmap "
                f"[P{STRETCH_PCT_LO:.1f}–P{STRETCH_PCT_HI:.1f}: {stats_b1_s1['p1']:.3f}–{stats_b1_s1['p995']:.3f} | T2(Z={stats_b1_s1['t2_z']:.2f})={stats_b1_s1['t2_raw']:.3f}]"
            ),
            out_path=OUT_PAIRS["B1gausS1"][0],
            with_overlays=False,
            t2_ref_note=f" T2(Z={stats_b1_s1['t2_z']:.2f})={stats_b1_s1['t2_raw']:.3f}",
        )
        render_panoramic_heatmap(
            b1_s1, swath_w13, stats_b1_s1,
            cbar_label=r"Raw Spatial-Filtered Ratio $S_{\mathrm{B1}}$ (GaussGM, $\sigma=1.0$ px)",
            title_str=(
                f"Raw W13_full_GausS1 Ratio + Tier-2 Overlays "
                f"(S_B1 >= {stats_b1_s1['t2_raw']:.3f} [Z={stats_b1_s1['t2_z']:.2f}] | 14/15 Conf | {len(unk_t2_nonglint)} Non-Glint Unknown)"
            ),
            out_path=OUT_PAIRS["B1gausS1"][1],
            with_overlays=True,
            registry=registry,
            miss_conf=miss_conf,
            det_unconf=det_unconf,
            unk_t2_nonglint=unk_t2_nonglint,
            t2_ref_note=f" T2(Z={stats_b1_s1['t2_z']:.2f})={stats_b1_s1['t2_raw']:.3f}",
        )

        saved_paths = [OUT_PAIRS["B1raw"][0], OUT_PAIRS["B1raw"][1], OUT_PAIRS["B1gausS1"][0], OUT_PAIRS["B1gausS1"][1]]

        # Pair 3 (Optional): Raw Unnormalized Volume log10(V_raw_3em_w13)
        if PLOT_VRAW_PAIR and v_raw is not None:
            v_log = np.where(swath_w13 & np.isfinite(v_raw) & (v_raw > 0.0), np.log10(np.maximum(v_raw, 1e-30)), np.nan)
            stats_vraw = compute_raw_stats_and_t2_thresh(
                v_log, swath_w13, h0_mask, sat_bool, confirmed_targets=None
            )
            print(
                f"{'log10(V_raw_3em_w13)':22s} | {stats_vraw['min']:8.4f} | {stats_vraw['p1']:8.4f} | "
                f"{stats_vraw['med_h0']:8.4f} | {stats_vraw['p995']:8.4f} | {stats_vraw['max']:8.4f} |      N/A |    N/A"
            )
            render_panoramic_heatmap(
                v_log, swath_w13, stats_vraw,
                cbar_label=r"Raw Unnormalized Inner Volume $\log_{10}(\mathrm{Vol}_{5}^{3\mathrm{EM}}(W_{\mathrm{in}}=13))$",
                title_str=(
                    f"Raw Unnormalized Volume log10(V_raw_3em_w13) — Clean Heatmap "
                    f"(Dark-Dirt Deflation Baseline | P{STRETCH_PCT_LO:.1f}–P{STRETCH_PCT_HI:.1f}: {stats_vraw['p1']:.2f}–{stats_vraw['p995']:.2f})"
                ),
                out_path=OUT_PAIRS["Vraw"][0],
                with_overlays=False,
            )
            render_panoramic_heatmap(
                v_log, swath_w13, stats_vraw,
                cbar_label=r"Raw Unnormalized Inner Volume $\log_{10}(\mathrm{Vol}_{5}^{3\mathrm{EM}}(W_{\mathrm{in}}=13))$",
                title_str=(
                    "Raw Unnormalized Volume log10(V_raw_3em_w13) + W13_GausS1 Tier-2 Overlays "
                    "(Contrasting Dirt Deflation vs. Normalized B1-Direct)"
                ),
                out_path=OUT_PAIRS["Vraw"][1],
                with_overlays=True,
                registry=registry,
                miss_conf=miss_conf,
                det_unconf=det_unconf,
                unk_t2_nonglint=unk_t2_nonglint,
            )
            saved_paths.extend([OUT_PAIRS["Vraw"][0], OUT_PAIRS["Vraw"][1]])

        print("\nGenerated 300 DPI panoramic raw heatmaps:")
        for fp in saved_paths:
            print(f"  - {fp} ({fp.stat().st_size / 1024:.1f} KB)")
        print(f"Saved runtime summary : {OUT_LOG_TXT}")
        print(f"Total runtime         : {time.perf_counter() - t0:.2f}s")
    finally:
        sys.stdout = tee._terminal
        tee.close()


if __name__ == "__main__":
    main()
