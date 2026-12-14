"""
Panoramic Raw-Value Heatmap Renderer — 13x13 Arithmetic Mean Filter (BoxAM_13)
==============================================================================
Lightweight read-only plotting script applying a strictly mask-aware 13x13 uniform
arithmetic mean filter (`BoxAM_13`, >= 85% valid kernel pixels required, else NaN)
to raw `B1_w13_fullbar` inside `swath_eroded_w13`, comparing its statistical &
9-target PSF metrics directly against `W13_full_Raw` and `W13_full_GausS1`, and
rendering 300 DPI `figB2`-style 2-row panoramic heatmaps:
  1. `figB2_heatmap_B1arithMean13_clean.png` (clean raw `BoxAM_13` heatmap)
  2. `figB2_heatmap_B1arithMean13_overlays.png` (deduplicated `figB2` Tier-2 overlays)
  3. `figB2_heatmap_B1arithMean13_ownT2_overlays.png` (`PLOT_OWN_T2_OVERLAYS = True`,
     showing `BoxAM_13`'s own Tier-2 14/15 confirmed detections & unknown clusters)
"""

from __future__ import annotations

import csv
import math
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
from scipy import ndimage
from scipy.stats import wasserstein_distance

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stepA_fullstrip_w13_and_target_audit import (
    DIRT_R_NORTH,
    DIRT_R_SOUTH,
    EXISTING_FULLSTRIP_H5,
    FULL_STRIP_WIDTH,
    GM_MIN_VALID_WEIGHT,
    H5_PATH,
    OUT_ROC_DIR,
    OUT_W13_H5,
    TRANSITION_HALF_PX,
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
from plot_figB2_raw_heatmaps import (
    CANDIDATE_CSV,
    CMAP_NAME,
    STRETCH_PCT_HI,
    STRETCH_PCT_LO,
    build_exact_t2_overlays,
    compute_raw_stats_and_t2_thresh,
    render_panoramic_heatmap,
)


# =============================================================================
# TOP-OF-FILE CONFIGURATION
# =============================================================================
BOX_AM_KSIZE: int = 13                # Uniform 13x13 arithmetic mean window
BOX_AM_MIN_VALID_FRAC: float = 0.85   # >= 85% valid pixels required (>= 144/169 px)
PLOT_OWN_T2_OVERLAYS: bool = True     # Also render BoxAM_13's own Tier-2 (14/15) overlay map

OUT_CLEAN = OUT_ROC_DIR / "figB2_heatmap_B1arithMean13_clean.png"
OUT_FIGB2_OV = OUT_ROC_DIR / "figB2_heatmap_B1arithMean13_overlays.png"
OUT_OWN_T2_OV = OUT_ROC_DIR / "figB2_heatmap_B1arithMean13_ownT2_overlays.png"
OUT_LOG_TXT = OUT_ROC_DIR / "figB2_arith_mean13_summary.txt"


# =============================================================================
# 1. MASK-AWARE 13x13 ARITHMETIC MEAN FILTER (EXACT SEPARABLE)
# =============================================================================
def apply_arithmetic_mean_filter(
    arr: np.ndarray,
    ksize: int = BOX_AM_KSIZE,
    valid_override: np.ndarray | None = None,
    min_valid_frac: float = BOX_AM_MIN_VALID_FRAC,
) -> np.ndarray:
    """
    Strictly mask-aware uniform ksize x ksize arithmetic mean:
        S_am(r, c) = sum(m * S) / sum(m)
    requiring sum(m) / (ksize^2) >= min_valid_frac (default 0.85), else NaN.
    Never fills NaNs into the average or interpolates across nodata voids.
    """
    if ksize % 2 != 1 or ksize < 3:
        raise ValueError(f"BoxAM ksize must be odd >= 3, got {ksize}")
    arr64 = np.asarray(arr, dtype=np.float64)
    m = np.isfinite(arr64)
    if valid_override is not None:
        m = m & valid_override

    val_masked = np.where(m, arr64, 0.0)
    mask_f64 = m.astype(np.float64)
    w1d = np.full(ksize, 1.0 / float(ksize), dtype=np.float64)

    num = ndimage.convolve1d(
        ndimage.convolve1d(val_masked, w1d, axis=0, mode="constant", cval=0.0),
        w1d, axis=1, mode="constant", cval=0.0,
    )
    den = ndimage.convolve1d(
        ndimage.convolve1d(mask_f64, w1d, axis=0, mode="constant", cval=0.0),
        w1d, axis=1, mode="constant", cval=0.0,
    )

    ok = den >= min_valid_frac
    out = np.full(arr64.shape, np.nan, dtype=np.float64)
    out[ok] = num[ok] / den[ok]
    return out.astype(np.float32)


# =============================================================================
# 2. COMPARISON METRICS (PARITY, BRUSH VOLATILITY, 9-TARGET Pk/C & LOC ERROR)
# =============================================================================
def compute_comparison_metrics(
    arr: np.ndarray,
    swath_w13: np.ndarray,
    reg_u8: np.ndarray,
    sat_bool: np.ndarray,
    primary_targets: list[dict],
) -> dict[str, float]:
    """
    Compute:
      - Dirt-Sunlit standardized Wasserstein distance,
      - Non-saturated Brush tail volatility (P99.5 / Med),
      - 9-Target (T1..T9) Peak/Centroid ratio (Pk/C) and 2D localization error (cm)
        within +/-12 px circular match radius.
    """
    H, W = arr.shape
    a64 = arr.astype(np.float64, copy=False)
    fin = swath_w13 & np.isfinite(a64)

    vd = a64[(reg_u8 == 1) & fin]
    vs = a64[(reg_u8 == 2) & fin]
    both = np.concatenate([vd, vs])
    med_ds = float(np.median(both))
    iqr_ds = max(float(np.percentile(both, 75.0) - np.percentile(both, 25.0)), 1e-12)
    vd_s = vd[:: max(1, vd.size // 50000)]
    vs_s = vs[:: max(1, vs.size // 50000)]
    d_sun_wass = float(wasserstein_distance((vd_s - med_ds) / iqr_ds, (vs_s - med_ds) / iqr_ds))

    rows_vec = np.arange(H)[:, None]
    in_brush = (rows_vec < DIRT_R_NORTH - TRANSITION_HALF_PX) | (rows_vec > DIRT_R_SOUTH + TRANSITION_HALF_PX)
    br_vals = a64[in_brush & fin & (~sat_bool)]
    br_vol = float(np.percentile(br_vals, 99.5) / max(float(np.median(br_vals)), 1e-12))

    # 9-target T1..T9 Pk/C (raw ratio) and 2D localization error (cm)
    pkc_list: list[float] = []
    err_list: list[float] = []
    for rec in primary_targets:
        hr, hc = rec["h5_rc"]
        mrad = int(rec["match_radius_px"])  # 12 px
        c_patch = a64[max(0, hr - 1) : min(H, hr + 2), max(0, hc - 1) : min(W, hc + 2)]
        c_val = float(np.nanmean(c_patch))

        r0, r1 = max(0, hr - mrad), min(H, hr + mrad + 1)
        c0, c1 = max(0, hc - mrad), min(W, hc + mrad + 1)
        yy, xx = np.ogrid[r0 - hr : r1 - hr, c0 - hc : c1 - hc]
        circ = (yy * yy + xx * xx) <= (mrad * mrad)
        sub = a64[r0:r1, c0:c1]
        ok = circ & fin[r0:r1, c0:c1]
        masked = np.where(ok, sub, -np.inf)
        fi = int(np.argmax(masked))
        dr, dc = divmod(fi, sub.shape[1])
        pk_val = float(masked[dr, dc])
        pr, pc = r0 + dr, c0 + dc
        pkc_list.append(pk_val / max(c_val, 1e-12))
        err_list.append(math.hypot(float(pr - hr), float(pc - hc)))

    return {
        "d_sun_wass": d_sun_wass,
        "brush_vol": br_vol,
        "pkc_mean": float(np.mean(pkc_list)),
        "pkc_sd": float(np.std(pkc_list, ddof=1)),
        "err_mean": float(np.mean(err_list)),
        "err_sd": float(np.std(err_list, ddof=1)),
    }


# =============================================================================
# 3. OWN TIER-2 OVERLAY RENDERER FOR BoxAM_13 (DYNAMIC LEGEND COUNTS)
# =============================================================================
def extract_own_t2_overlays(
    arr: np.ndarray,
    rx_lit: np.ndarray,
    ndvi: np.ndarray,
    sat_bool: np.ndarray,
    swath_w13: np.ndarray,
    h0_mask: np.ndarray,
    cohorts: dict[str, list[dict]],
    csv_path: Path,
) -> tuple[set[str], set[str], list[dict], dict]:
    """
    Extract `BoxAM_13`'s own Tier-2 (14/15 confirmed) cluster set using the exact
    same 8-connected (`min_area = 9`), 15 px greedy NMS, and Veg_Glint rules.
    """
    H, W = arr.shape

    def _std_z(a: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray]:
        a64 = a.astype(np.float64, copy=False)
        fin = h0_mask & np.isfinite(a64)
        bg = a64[fin & (~sat_bool)]
        med = float(np.median(bg))
        iqr = max(float(np.percentile(bg, 75.0) - np.percentile(bg, 25.0)), 1e-12)
        z = ((a64 - med) / iqr).astype(np.float32)
        return z, med, iqr, np.sort(z[fin].astype(np.float64))

    z_am, med_am, iqr_am, h0_s_am = _std_z(arr)
    z_rx, _, _, _ = _std_z(rx_lit)

    conf_ids = {r["id"] for r in cohorts["N15_Confirmed"]}
    unconf_ids = {r["id"] for r in cohorts["N19_All_Identified"] if r["group"] == "unconfirmed_brush"}

    pk19 = extract_target_peaks(z_am, swath_w13, cohorts["N19_All_Identified"])
    tiers = compute_tier_thresholds(
        {k: v for k, v in pk19.items() if k in conf_ids},
        z_am, h0_s_am, h0_mask, sat_bool, ndvi,
        {k: v for k, v in pk19.items() if k in unconf_ids},
        min_area=MIN_AREA_GM_PX,
    )
    t1_info, t2_info = tiers[0], tiers[1]

    pk_rx_conf = extract_target_peaks(z_rx, swath_w13, cohorts["N15_Confirmed"])
    rx_tau2 = float(sorted((v[0] for v in pk_rx_conf.values()), reverse=True)[13]) - 1e-5

    # Fast CSV lookup for In_Shadow (match <= 5 px) + raw HySpex fallback only for unmatched peaks
    csv_pts: list[tuple[int, int, bool]] = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["Status"] == "Unknown":
                    csv_pts.append((int(row["H5_r"]), int(row["H5_c"]), row["In_Shadow"] == "True"))
    csv_arr = np.asarray([(r, c) for r, c, _ in csv_pts], dtype=np.float64) if csv_pts else np.empty((0, 2))

    t1_rc = np.asarray([(c["h5_r"], c["h5_c"]) for c in t1_info["clusters"]], dtype=np.float64)
    nms_r2 = NMS_RADIUS_PX * NMS_RADIUS_PX
    tau1 = float(t1_info["tau"])

    unk_ng: list[dict] = []
    unmatched_idx: list[int] = []
    unmatched_rc: list[tuple[int, int]] = []
    u_cnt = 0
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
            if d2c[j_min] <= 25.0:  # <= 5 px
                in_shad = csv_pts[j_min][2]

        idx_out = len(unk_ng)
        unk_ng.append({
            "ID": f"U{u_cnt}",
            "Tier": 1 if in_t1 else 2,
            "User_x": int(cl["user_x"]),
            "User_y": int(cl["user_y"]),
            "In_Shadow": bool(in_shad) if in_shad is not None else False,
            "Consensus_B1_RX": cons,
        })
        if in_shad is None:
            unmatched_idx.append(idx_out)
            unmatched_rc.append((hr, hc))

    if unmatched_rc and H5_PATH.exists():
        meta = inspect_h5_metadata(H5_PATH)
        rm_list = sample_raw_core_metrics(H5_PATH, meta, unmatched_rc)
        for iu, rm in zip(unmatched_idx, rm_list):
            unk_ng[iu]["In_Shadow"] = bool(np.isfinite(rm["vis_refl"]) and rm["vis_refl"] < 0.08)

    t2_summary = {
        "tau_z": float(t2_info["tau"]),
        "tau_raw": med_am + float(t2_info["tau"]) * iqr_am,
        "pfa_upper": float(t2_info["pfa_upper"]),
        "n_unk_all": int(t2_info["n_unk_all"]),
        "n_unk_nonglint": int(t2_info["n_unk_nonglint"]),
        "n_unk_glint": int(t2_info["n_unk_glint"]),
        "miss_conf": list(t2_info["miss_conf"]),
        "det_unconf": list(t2_info["det_unconf"]),
    }
    return set(t2_info["miss_conf"]), set(t2_info["det_unconf"]), unk_ng, t2_summary


def render_own_t2_heatmap(
    arr2d: np.ndarray,
    swath_w13: np.ndarray,
    stats: dict[str, float],
    registry: dict[str, dict],
    miss_conf: set[str],
    det_unconf: set[str],
    unk_t2_nonglint: list[dict],
    out_path: Path,
) -> None:
    """Render `BoxAM_13` with its own Tier-2 overlays and dynamic legend counts."""
    H, W = arr2d.shape
    masked = np.where(swath_w13 & np.isfinite(arr2d), arr2d.astype(np.float32), np.nan)
    rot_map = np.transpose(masked[:, ::-1], (1, 0))

    cmap = matplotlib.colormaps[CMAP_NAME].copy()
    cmap.set_bad(color="black")
    vmin, vmax = stats["p1"], stats["p995"]

    split_x = H // 2
    segments = [
        (0, split_x, f"North Half: Along-Track User x = 0.00 – {split_x / 100.0:.2f} m (North Brush + Central Dirt + South Edge)"),
        (split_x, H, f"South Half: Along-Track User x = {split_x / 100.0:.2f} – {H / 100.0:.2f} m (South Brush + Confirmed Cylinder BC1)"),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(22.6, 10.2), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.915))
    im_ref = None
    halo_dark = [pe.withStroke(linewidth=2.8, foreground="black")]
    halo_white = [pe.withStroke(linewidth=3.4, foreground="white")]

    for si, (x0, x1, seg_title) in enumerate(segments):
        ax = axes[si]
        im_ref = ax.imshow(
            rot_map[:, x0:x1], cmap=cmap, vmin=vmin, vmax=vmax,
            extent=[x0 / 100.0, x1 / 100.0, W / 100.0, 0.0], aspect="auto", interpolation="nearest",
        )
        ax.set_title(seg_title, fontsize=10.5, fontweight="bold", loc="left")
        ax.set_xlabel("Along-Track User x (m)", fontsize=9.2)
        ax.set_ylabel("Cross-Track User y (m)", fontsize=9.2)
        ax.tick_params(labelsize=8.2)

        cal_boxes_user = []
        for pid in ("P1_20pct", "P2_80pct"):
            ux, uy = registry[pid]["user_xy"]
            cal_boxes_user.append((ux - P12_EXCL_HALF_PX, ux + P12_EXCL_HALF_PX, uy - P12_EXCL_HALF_PX, uy + P12_EXCL_HALF_PX, pid))
        p3_r0, p3_r1, p3_c0, p3_c1 = P3_H5_BOX
        cal_boxes_user.append((p3_r0, p3_r1, (W - 1) - p3_c1, (W - 1) - p3_c0, "P3_panel"))
        for bx0, bx1, by0, by1, plbl in cal_boxes_user:
            if bx1 >= x0 and bx0 <= x1:
                ax.add_patch(
                    Rectangle(
                        (bx0 / 100.0, by0 / 100.0), (bx1 - bx0) / 100.0, (by1 - by0) / 100.0,
                        facecolor="#CFD8DC", alpha=0.22, edgecolor="#ECEFF1", hatch="///", lw=1.1, zorder=6,
                    )
                )
                ax.text(
                    (bx0 + bx1) / 200.0, max(0.25, by0 / 100.0 - 0.12), plbl,
                    color="white", fontsize=7.2, fontweight="bold", ha="center",
                    bbox=dict(facecolor="black", alpha=0.72, edgecolor="none", pad=0.8), zorder=11,
                )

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
                ax.scatter([xm], [ym], s=138, marker="o", facecolor="none", edgecolor="#FFFFFF", lw=1.0, alpha=0.85, path_effects=halo_dark, zorder=7)
            if u["In_Shadow"]:
                ax.scatter([xm], [ym], s=178, marker="o", facecolor="none", edgecolor="#00E5FF", ls="--", lw=1.1, alpha=0.90, zorder=7)
            if int(u["ID"][1:]) <= 24:
                y_off = 0.28 if (u_i % 2 == 0) else -0.32
                ax.text(
                    xm + 0.14, np.clip(ym + y_off, 0.25, W / 100.0 - 0.25), u["ID"],
                    color="#FFFFFF", fontsize=6.8, fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.76, edgecolor="none", pad=0.6), zorder=12,
                )

    miss_str = ",".join(sorted(miss_conf)) if miss_conf else "None"
    n_unk = len(unk_t2_nonglint)
    handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="none", markeredgecolor="#00FF66", ms=8, lw=0, mew=2.0, label=f"Confirmed Detected ({15 - len(miss_conf)}/15)"),
        Line2D([0], [0], marker="x", color="w", markeredgecolor="#FF1744", ms=8, lw=0, mew=2.3, label=f"Confirmed Missed ({miss_str})"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="none", markeredgecolor="#00E5FF", ms=7, lw=0, mew=1.8, label=f"Unconfirmed ({len(det_unconf)}/4)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#FFFFFF", ms=8, lw=0, mew=1.4, label=f"BoxAM_13 Own Unknown ({n_unk}; double=B1+RX)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#00E5FF", ms=9, lw=0, mew=1.3, label="Dashed Cyan Ring = In-Shadow"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.48, 0.962),
        fontsize=8.3, ncol=5, facecolor="#1A1A1A", framealpha=0.92, edgecolor="0.5", labelcolor="white",
    )

    cbar = fig.colorbar(im_ref, ax=axes, location="right", pad=0.012, aspect=36, shrink=0.88)
    cbar.set_label(r"13×13 Arithmetic Mean Ratio $\bar{S}_{\mathrm{B1}}$ (`BoxAM_13`)", fontsize=9.8, fontweight="bold", labelpad=52)
    cbar.ax.tick_params(labelsize=8.4)
    med_v, t2_v = stats["med_h0"], stats["t2_raw"]
    if np.isfinite(med_v) and (vmin <= med_v <= vmax):
        cbar.ax.axhline(med_v, color="#00E5FF", lw=1.8, ls="-")
        cbar.ax.text(
            1.08, med_v, f" Med={med_v:.3f}", transform=cbar.ax.get_yaxis_transform(),
            va="center", ha="left", fontsize=7.6, fontweight="bold", color="#006064",
            bbox=dict(facecolor="#E0F7FA", edgecolor="#00ACC1", pad=1.0, alpha=0.94),
        )
    if np.isfinite(t2_v) and (t2_v >= vmin):
        y_mark = min(t2_v, vmax)
        cbar.ax.axhline(y_mark, color="#00FF66", lw=1.9, ls="--")
        cbar.ax.text(
            1.08, y_mark, f" T2(Z={stats['t2_z']:.2f})={t2_v:.3f}", transform=cbar.ax.get_yaxis_transform(),
            va="center", ha="left", fontsize=7.6, fontweight="bold", color="#004D40",
            bbox=dict(facecolor="#E8F5E9", edgecolor="#00C853", pad=1.0, alpha=0.94),
        )

    fig.suptitle(
        f"BoxAM_13 (13×13 Arithmetic Mean) + Own Tier-2 Overlays "
        f"(Raw >= {t2_v:.3f} [Z={stats['t2_z']:.2f}] | {15 - len(miss_conf)}/15 Conf | {n_unk} Non-Glint Unknown)",
        fontsize=12.4, fontweight="bold", y=0.992,
    )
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
        print("=" * 112)
        print("Panoramic Raw-Value Heatmap Renderer — 13x13 Uniform Arithmetic Mean Filter (BoxAM_13)")
        print("=" * 112)
        print(f"W13 HDF5 (RO)       : {OUT_W13_H5}")
        print(f"Reference HDF5 (RO) : {EXISTING_FULLSTRIP_H5}")
        print(f"Candidate CSV (RO)  : {CANDIDATE_CSV}")
        print(f"BoxAM Kernel        : {BOX_AM_KSIZE}x{BOX_AM_KSIZE} (min valid fraction >= {BOX_AM_MIN_VALID_FRAC:.2f})")
        print(f"Colormap & Stretch  : {CMAP_NAME} [P{STRETCH_PCT_LO:.1f}, P{STRETCH_PCT_HI:.1f}]")

        for req in (OUT_W13_H5, EXISTING_FULLSTRIP_H5):
            if not req.exists():
                raise FileNotFoundError(f"Required input file missing: {req}")

        with h5py.File(OUT_W13_H5, "r") as hf13:
            b1_raw = hf13["maps/B1_w13_fullbar"][:]
            swath_w13 = hf13["masks/swath_eroded_w13"][:] == 1

        with h5py.File(EXISTING_FULLSTRIP_H5, "r") as hf_ref:
            rx_lit = hf_ref["maps/R_LRX_lit"][:]
            ndvi = hf_ref["masks/ndvi"][:]
            sat_bool = hf_ref["masks/saturation_mask"][:] == 1
            reg_u8 = hf_ref["masks/regime_mask"][:]

        H, W = swath_w13.shape
        if W != FULL_STRIP_WIDTH:
            raise ValueError(f"Unexpected strip width {W} (expected {FULL_STRIP_WIDTH}).")

        # 1. Compute BoxAM_13 and reference W13_full_GausS1 in memory
        t_f0 = time.perf_counter()
        b1_am13 = apply_arithmetic_mean_filter(
            b1_raw, ksize=BOX_AM_KSIZE, valid_override=swath_w13, min_valid_frac=BOX_AM_MIN_VALID_FRAC
        )
        b1_s1 = apply_geometric_mean_filter(
            b1_raw, "gauss", 1.0, valid_override=swath_w13, min_valid_weight=GM_MIN_VALID_WEIGHT
        )
        print(f"Computed BoxAM_13 & W13_full_GausS1 in {time.perf_counter() - t_f0:.2f}s")

        registry = build_object_registry(W)
        cohorts, _, _, h0_mask = build_cohorts_and_masks(registry, swath_w13)

        # 2. Raw range & Tier-2 thresholds
        stats_raw = compute_raw_stats_and_t2_thresh(b1_raw, swath_w13, h0_mask, sat_bool, cohorts["N15_Confirmed"])
        stats_s1 = compute_raw_stats_and_t2_thresh(b1_s1, swath_w13, h0_mask, sat_bool, cohorts["N15_Confirmed"])
        stats_am13 = compute_raw_stats_and_t2_thresh(b1_am13, swath_w13, h0_mask, sat_bool, cohorts["N15_Confirmed"])

        print(f"\n--- RAW RANGE & TIER-2 THRESHOLD SUMMARY ([P{STRETCH_PCT_LO:.1f}, P{STRETCH_PCT_HI:.1f}]) ---")
        print(
            f"{'Layer':20s} | {'Min':>8s} | {'P1.0':>8s} | {'H0 Med':>8s} | {'H0 IQR':>8s} | "
            f"{f'P{STRETCH_PCT_HI:.1f}':>8s} | {'Max':>8s} | {'T2 Raw':>8s} | {'T2 Z':>6s}"
        )
        print("-" * 105)
        for lname, st in (
            ("W13_full_Raw", stats_raw),
            ("W13_full_GausS1", stats_s1),
            ("BoxAM_13", stats_am13),
        ):
            print(
                f"{lname:20s} | {st['min']:8.4f} | {st['p1']:8.4f} | {st['med_h0']:8.4f} | {st['iqr_h0']:8.4f} | "
                f"{st['p995']:8.4f} | {st['max']:8.4f} | {st['t2_raw']:8.4f} | {st['t2_z']:6.2f}"
            )

        # 3. Quick Comparison Stats: BoxAM_13 vs. W13_full_Raw & W13_full_GausS1
        m_raw = compute_comparison_metrics(b1_raw, swath_w13, reg_u8, sat_bool, cohorts["N9_Primary"])
        m_s1 = compute_comparison_metrics(b1_s1, swath_w13, reg_u8, sat_bool, cohorts["N9_Primary"])
        m_am13 = compute_comparison_metrics(b1_am13, swath_w13, reg_u8, sat_bool, cohorts["N9_Primary"])

        print("\n--- COMPARISON STATS: BoxAM_13 vs. W13_full_Raw & W13_full_GausS1 ---")
        print(
            f"{'Detector':18s} | {'D-Sun Wass':>10s} | {'Brush P99.5/M':>13s} | "
            f"{'T1-T9 Pk/C (Mean±SD)':>22s} | {'T1-T9 LocErr cm (Mean±SD)':>25s}"
        )
        print("-" * 98)
        for lname, mc in (("W13_full_Raw", m_raw), ("W13_full_GausS1", m_s1), ("BoxAM_13", m_am13)):
            print(
                f"{lname:18s} | {mc['d_sun_wass']:10.4f} | {mc['brush_vol']:13.4f} | "
                f"{mc['pkc_mean']:9.3f} ± {mc['pkc_sd']:<10.3f} | "
                f"{mc['err_mean']:10.2f} ± {mc['err_sd']:<12.2f}"
            )

        # 4. Exact deduplicated figB2 Tier-2 overlays (245 non-glint unknowns from W13_full_GausS1)
        miss_b2, det_unconf_b2, unk_b2, _, _ = build_exact_t2_overlays(
            b1_s1, rx_lit, ndvi, sat_bool, swath_w13, h0_mask, cohorts, CANDIDATE_CSV
        )

        # Render Clean & figB2-Overlaid BoxAM_13 heatmaps
        render_panoramic_heatmap(
            b1_am13, swath_w13, stats_am13,
            cbar_label=r"13×13 Arithmetic Mean Ratio $\bar{S}_{\mathrm{B1}}$ (`BoxAM_13`)",
            title_str=(
                f"BoxAM_13 (13×13 Arithmetic Mean on B1_w13_fullbar) — Clean Heatmap "
                f"[{CMAP_NAME} P{STRETCH_PCT_LO:.1f}–P{STRETCH_PCT_HI:.1f}: {stats_am13['p1']:.3f}–{stats_am13['p995']:.3f} | "
                f"T2(Z={stats_am13['t2_z']:.2f})={stats_am13['t2_raw']:.3f}]"
            ),
            out_path=OUT_CLEAN,
            with_overlays=False,
            t2_ref_note=f" T2(Z={stats_am13['t2_z']:.2f})={stats_am13['t2_raw']:.3f}",
        )
        render_panoramic_heatmap(
            b1_am13, swath_w13, stats_am13,
            cbar_label=r"13×13 Arithmetic Mean Ratio $\bar{S}_{\mathrm{B1}}$ (`BoxAM_13`)",
            title_str=(
                f"BoxAM_13 (13×13 Arithmetic Mean) + Deduplicated figB2 Tier-2 Overlays "
                f"(W13_GausS1: 14/15 Conf | 245 Non-Glint Unknown)"
            ),
            out_path=OUT_FIGB2_OV,
            with_overlays=True,
            registry=registry,
            miss_conf=miss_b2,
            det_unconf=det_unconf_b2,
            unk_t2_nonglint=unk_b2,
            t2_ref_note=f" T2(Z={stats_am13['t2_z']:.2f})={stats_am13['t2_raw']:.3f}",
        )
        saved = [OUT_CLEAN, OUT_FIGB2_OV]

        # 5. Optional: BoxAM_13's own Tier-2 (14/15) overlays
        if PLOT_OWN_T2_OVERLAYS:
            miss_own, det_unconf_own, unk_own, t2_own = extract_own_t2_overlays(
                b1_am13, rx_lit, ndvi, sat_bool, swath_w13, h0_mask, cohorts, CANDIDATE_CSV
            )
            print(
                f"\nBoxAM_13 Own Tier-2 (14/15 Confirmed): Tau Z = {t2_own['tau_z']:.2f} "
                f"(Raw = {t2_own['tau_raw']:.4f}) | P_FA,up = {t2_own['pfa_upper']:.5f} | "
                f"Missed = {','.join(t2_own['miss_conf']) or 'None'} | "
                f"Unconf = {len(t2_own['det_unconf'])}/4 | "
                f"Unknown All = {t2_own['n_unk_all']} (Non-Glint = {t2_own['n_unk_nonglint']}, "
                f"Veg-Glint = {t2_own['n_unk_glint']})"
            )
            render_own_t2_heatmap(
                b1_am13, swath_w13, stats_am13, registry, miss_own, det_unconf_own, unk_own, OUT_OWN_T2_OV
            )
            saved.append(OUT_OWN_T2_OV)

        print("\nGenerated 300 DPI BoxAM_13 panoramic heatmaps:")
        for fp in saved:
            print(f"  - {fp} ({fp.stat().st_size / 1024:.1f} KB)")
        print(f"Saved runtime summary : {OUT_LOG_TXT}")
        print(f"Total runtime         : {time.perf_counter() - t0:.2f}s")
    finally:
        sys.stdout = tee._terminal
        tee.close()


if __name__ == "__main__":
    main()
