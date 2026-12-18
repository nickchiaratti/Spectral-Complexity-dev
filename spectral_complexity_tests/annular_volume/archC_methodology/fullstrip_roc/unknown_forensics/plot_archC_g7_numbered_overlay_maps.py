"""
Side-by-Side True-Color RGB & ArchC_g7 Numbered Overlay Maps (Read-Only)
========================================================================
Generates publication-grade (300 DPI) side-by-side True-Color RGB and
`ArchC_g7_dD24_n8` raw heatmap maps with oversized, strictly unfilled markers
(`facecolor='none'`) and anti-occlusion numbered callouts for:
  - All 19 verified Known Targets (`K01..K19`: T1-T9, L1-L5, BC1, BU1-BU4)
  - Top-N highest-ranked `ArchC_g7` Unknown Anomalies (`U01..U30`, configurable)
  - Subtle dashed bounding boxes for calibration panels (`P1-P3`)

ZERO GPU RECOMPUTE:
  Reads ONLY precomputed HDF5 caches and existing CSV catalogs on disk.

Outputs saved under:
    spectral_complexity_tests/annular_volume/archC_methodology/fullstrip_roc/unknown_forensics/numbered_maps/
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
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent                 # .../unknown_forensics
FULLSTRIP_ROC_DIR = SCRIPT_DIR.parent                        # .../fullstrip_roc
ARCHC_DIR = FULLSTRIP_ROC_DIR.parent                         # .../archC_methodology
ANNULAR_DIR = ARCHC_DIR.parent                               # .../annular_volume
for _p in (ARCHC_DIR, ANNULAR_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_archB1_3em_fullstrip import DIRT_R_NORTH, DIRT_R_SOUTH
from stepA_fullstrip_w13_and_target_audit import (
    EXISTING_FULLSTRIP_H5,
    OUT_W13_H5,
    build_object_registry,
)
from stepB_fullstrip_roc_and_test_lead_package import (
    OUT_CSV as FALLBACK_STEPB_CSV,
    P12_EXCL_HALF_PX,
    P3_H5_BOX,
    build_cohorts_and_masks,
)
from run_archC_fullstrip_roc_benchmark import CACHE_H5 as ARCHC_CACHE_H5


# =============================================================================
# TOP-OF-FILE CONFIGURATION (EDITABLE)
# =============================================================================
MASTER_UNKNOWN_CSV: Path = SCRIPT_DIR / "unknown_3way_master_catalog.csv"
OUT_DIR: Path = SCRIPT_DIR / "numbered_maps"

TOP_N_UNKNOWNS: int = 30                  # Cap plotted unknown anomalies for readability
PRIORITIZE_CONSENSUS_AND_GPS: bool = False  # If True, place ALL_3 / 1_GPS_Ref_Match first

# Zoomed dirt zone default along-track bounds (meters); auto-expands if any dirt target lies outside
DIRT_ZOOM_DEFAULT_X_M: tuple[float, float] = (20.5, 28.5)
BRUSH_ZOOM_SPAN_M: float = 12.0           # Along-track span (m) for each brush zoom sub-map

# Oversized unfilled marker styling (strictly facecolor='none')
FULL_KNOWN_MS: float = 15.0
FULL_UNKNOWN_MS: float = 14.0
ZOOM_KNOWN_MS: float = 24.0
ZOOM_UNKNOWN_MS: float = 22.0
MARKER_EDGE_W: float = 1.8

CLR_KNOWN_CONFIRMED: str = "#00FF66"      # Bright lime (T1-T9, L1-L5, BC1)
CLR_KNOWN_UNCONF: str = "#00E5FF"         # Bright cyan (BU1-BU4)
CLR_UNKNOWN_STD: str = "#FFD400"          # Bright gold (ArchC_g7 non-glint unknowns)
CLR_UNKNOWN_HIGHLIGHT: str = "#FF55FF"    # Bright magenta (ALL_3 or 1_GPS_Ref_Match)
CLR_PANEL_EDGE: str = "#E2E8F0"           # Light dashed outline for P1-P3

HEATMAP_VMIN: float = 1.0
HEATMAP_VMAX_PCT: float = 99.8


# =============================================================================
# 1. DATA LOADING (READ-ONLY)
# =============================================================================
def load_fullstrip_layers() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ArchC_g7 raw map, true-color RGB, and valid swath mask strictly read-only."""
    for req in (ARCHC_CACHE_H5, EXISTING_FULLSTRIP_H5, OUT_W13_H5):
        if not req.exists():
            raise FileNotFoundError(f"Required read-only HDF5 input not found: {req}")

    with h5py.File(ARCHC_CACHE_H5, "r") as hf:
        archc_g7 = hf["maps/ArchC_g7_dD24_n8_raw"][:].astype(np.float32, copy=False)
    with h5py.File(EXISTING_FULLSTRIP_H5, "r") as hf:
        rgb_full = hf["masks/truecolor_rgb"][:]
    with h5py.File(OUT_W13_H5, "r") as hf:
        swath_w13 = hf["masks/swath_eroded_w13"][:] == 1

    # Mask invalid/outside-swath pixels to NaN so colormap renders them pure black
    archc_masked = np.where(swath_w13 & np.isfinite(archc_g7), archc_g7, np.float32(np.nan))
    return archc_masked, rgb_full, swath_w13


def build_known_target_entries(
    known_19: list[dict],
    archc_g7: np.ndarray,
    strip_w: int,
) -> list[dict]:
    """Assign sequential K01..K19 plot numbers to the 19 verified targets."""
    entries: list[dict] = []
    for idx, rec in enumerate(known_19, start=1):
        hr, hc = int(rec["h5_rc"][0]), int(rec["h5_rc"][1])
        ux = float(hr)
        uy = float((strip_w - 1) - hc)
        # Local 3x3 max raw ArchC_g7 score around target center
        r0, r1 = max(0, hr - 2), min(archc_g7.shape[0], hr + 3)
        c0, c1 = max(0, hc - 2), min(archc_g7.shape[1], hc + 3)
        patch = archc_g7[r0:r1, c0:c1]
        sc = float(np.nanmax(patch)) if np.any(np.isfinite(patch)) else float("nan")
        is_unconf = rec["group"] == "unconfirmed_brush"
        entries.append({
            "Plot_Num": f"K{idx:02d}",
            "Kind": "Known_Target",
            "Obj_ID": rec["id"],
            "User_x": ux,
            "User_y": uy,
            "H5_r": hr,
            "H5_c": hc,
            "ArchC_g7_raw": sc,
            "Venn_Group": "Known_Verified",
            "Forensic_Class": rec["group"],
            "Group_Or_Source": rec["group"],
            "color": CLR_KNOWN_UNCONF if is_unconf else CLR_KNOWN_CONFIRMED,
            "marker": "o",
            "is_known": True,
        })
    return entries


def load_unknown_entries(
    archc_g7: np.ndarray,
    strip_w: int,
    top_n: int = TOP_N_UNKNOWNS,
) -> tuple[list[dict], Path]:
    """
    Load Top-N ArchC_g7 unknown anomalies from `unknown_3way_master_catalog.csv`,
    or fall back to `test_lead_candidate_table.csv` if the master catalog is absent.
    """
    rows_raw: list[dict] = []
    if MASTER_UNKNOWN_CSV.exists():
        src_path = MASTER_UNKNOWN_CSV
        with open(src_path, "r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                in_archc = int(r.get("In_ArchC_Top100", 0))
                rk_archc = int(r.get("Rank_ArchC_Top100", -1))
                sc_archc = float(r.get("Score_ArchC", "nan"))
                hr = int(float(r["H5_r"]))
                hc = int(float(r["H5_c"]))
                venn = r.get("Venn_Group", "")
                fclass = r.get("Forensic_Class", "")
                is_hi = (venn == "ALL_3") or (fclass == "1_GPS_Ref_Match")
                rows_raw.append({
                    "Obj_ID": r["Obj_ID"],
                    "H5_r": hr,
                    "H5_c": hc,
                    "User_x": float(r.get("User_x", hr)),
                    "User_y": float(r.get("User_y", (strip_w - 1) - hc)),
                    "ArchC_g7_raw": sc_archc,
                    "Venn_Group": venn,
                    "Forensic_Class": fclass,
                    "in_archc": in_archc,
                    "rank_archc": rk_archc if rk_archc > 0 else 999999,
                    "is_highlight": is_hi,
                    "Group_Or_Source": "master_3way_catalog",
                })
        # Prefer ArchC Top-100 members; sort by rank (or consensus/GPS priority if enabled)
        if PRIORITIZE_CONSENSUS_AND_GPS:
            rows_raw.sort(key=lambda d: (0 if d["is_highlight"] else 1, 0 if d["in_archc"] else 1, d["rank_archc"], -d["ArchC_g7_raw"]))
        else:
            rows_raw.sort(key=lambda d: (0 if d["in_archc"] else 1, d["rank_archc"], -d["ArchC_g7_raw"]))
    elif FALLBACK_STEPB_CSV.exists():
        src_path = FALLBACK_STEPB_CSV
        with open(src_path, "r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                cid = r["ID"].strip()
                if r.get("Status", "").strip() != "Unknown" or not cid.startswith("U"):
                    continue
                hr = int(float(r["H5_r"]))
                hc = int(float(r["H5_c"]))
                r0, r1 = max(0, hr - 2), min(archc_g7.shape[0], hr + 3)
                c0, c1 = max(0, hc - 2), min(archc_g7.shape[1], hc + 3)
                patch = archc_g7[r0:r1, c0:c1]
                sc = float(np.nanmax(patch)) if np.any(np.isfinite(patch)) else float("nan")
                rows_raw.append({
                    "Obj_ID": cid,
                    "H5_r": hr,
                    "H5_c": hc,
                    "User_x": float(hr),
                    "User_y": float((strip_w - 1) - hc),
                    "ArchC_g7_raw": sc,
                    "Venn_Group": "Fallback_StepB",
                    "Forensic_Class": f"Tier_{r.get('Tier', 'NA')}",
                    "in_archc": 1,
                    "rank_archc": 999999,
                    "is_highlight": False,
                    "Group_Or_Source": "fallback_test_lead_csv",
                })
        rows_raw.sort(key=lambda d: (-(d["ArchC_g7_raw"] if np.isfinite(d["ArchC_g7_raw"]) else -1e9), d["H5_r"]))
    else:
        raise FileNotFoundError(
            f"Neither unknown master catalog ({MASTER_UNKNOWN_CSV}) nor fallback CSV ({FALLBACK_STEPB_CSV}) exists."
        )

    entries: list[dict] = []
    for idx, d in enumerate(rows_raw[:top_n], start=1):
        entries.append({
            "Plot_Num": f"U{idx:02d}",
            "Kind": "Unknown_Anomaly",
            "Obj_ID": d["Obj_ID"],
            "User_x": d["User_x"],
            "User_y": d["User_y"],
            "H5_r": d["H5_r"],
            "H5_c": d["H5_c"],
            "ArchC_g7_raw": d["ArchC_g7_raw"],
            "Venn_Group": d["Venn_Group"],
            "Forensic_Class": d["Forensic_Class"],
            "Group_Or_Source": d["Group_Or_Source"],
            "color": CLR_UNKNOWN_HIGHLIGHT if d["is_highlight"] else CLR_UNKNOWN_STD,
            "marker": "D",
            "is_known": False,
        })
    return entries, src_path


# =============================================================================
# 2. OVERLAY RENDERING & ANTI-OCCLUSION NUMBER CALLOUT ENGINE
# =============================================================================
def draw_calibration_panels(
    ax: plt.Axes,
    registry: dict[str, dict],
    strip_w: int,
    x_min_m: float,
    x_max_m: float,
) -> None:
    """Draw subtle dashed unfilled outlines for P1, P2, and P3 calibration panels."""
    for pid in ("P1_20pct", "P2_80pct"):
        if pid not in registry:
            continue
        hr, hc = registry[pid]["h5_rc"]
        ux_m = hr / 100.0
        uy_m = ((strip_w - 1) - hc) / 100.0
        half_m = P12_EXCL_HALF_PX / 100.0
        if x_min_m <= ux_m <= x_max_m:
            ax.add_patch(Rectangle(
                (ux_m - half_m, uy_m - half_m), 2.0 * half_m, 2.0 * half_m,
                fill=False, edgecolor=CLR_PANEL_EDGE, ls="--", lw=1.1, alpha=0.65, zorder=5,
            ))

    p3_r0, p3_r1, p3_c0, p3_c1 = P3_H5_BOX
    ux0 = p3_r0 / 100.0
    ux1 = p3_r1 / 100.0
    uy0 = ((strip_w - 1) - p3_c1) / 100.0
    uy1 = ((strip_w - 1) - p3_c0) / 100.0
    if ux1 >= x_min_m and ux0 <= x_max_m:
        ax.add_patch(Rectangle(
            (ux0, uy0), ux1 - ux0, uy1 - uy0,
            fill=False, edgecolor=CLR_PANEL_EDGE, ls="--", lw=1.1, alpha=0.65, zorder=5,
        ))


def place_oversized_unfilled_overlays(
    ax: plt.Axes,
    items: list[dict],
    x_min_m: float,
    x_max_m: float,
    y_max_m: float,
    is_zoom: bool = False,
) -> list[dict]:
    """
    Plot strictly unfilled oversized markers (`markerfacecolor='none'`) and place
    numbered callouts outside the marker rim using a deterministic 8-direction
    anti-occlusion search. Returns list of items visible in [x_min_m, x_max_m].
    """
    vis = [it for it in items if x_min_m <= (it["User_x"] / 100.0) <= x_max_m]
    if not vis:
        return []

    ms_k = ZOOM_KNOWN_MS if is_zoom else FULL_KNOWN_MS
    ms_u = ZOOM_UNKNOWN_MS if is_zoom else FULL_UNKNOWN_MS
    font_sz = 7.6 if is_zoom else 6.6

    # 1. Draw all oversized unfilled markers first
    all_pts = np.asarray([(it["User_x"] / 100.0, it["User_y"] / 100.0) for it in vis], dtype=np.float64)
    for it in vis:
        xm = it["User_x"] / 100.0
        ym = it["User_y"] / 100.0
        ms = ms_k if it["is_known"] else ms_u
        ax.plot(
            [xm], [ym],
            marker=it["marker"],
            markersize=ms,
            markerfacecolor="none",
            markeredgecolor=it["color"],
            markeredgewidth=MARKER_EDGE_W,
            linestyle="none",
            zorder=7,
        )

    # 2. Deterministic 8-direction outward callout placement
    x_span = max(x_max_m - x_min_m, 1.0)
    y_span = max(y_max_m, 1.0)
    base_dx = (0.022 if is_zoom else 0.012) * x_span
    base_dy = (0.042 if is_zoom else 0.068) * y_span
    dirs = [
        (1.0, -0.7), (1.0, 0.7), (0.0, -1.0), (0.0, 1.0),
        (-1.0, -0.7), (-1.0, 0.7), (1.3, 0.0), (-1.3, 0.0),
    ]
    placed_lbls: list[tuple[float, float]] = []
    margin_x = 0.015 * x_span
    margin_y = 0.045 * y_span

    # Known targets get placement priority over unknowns
    vis_ordered = sorted(vis, key=lambda d: (0 if d["is_known"] else 1, d["User_x"]))
    for it in vis_ordered:
        xm = it["User_x"] / 100.0
        ym = it["User_y"] / 100.0
        best_pos = (xm + base_dx, ym - base_dy)
        best_cost = float("inf")
        best_ring = 1

        for ring, mult in ((1, 1.0), (2, 1.75)):
            for ux_d, uy_d in dirs:
                cx = xm + ux_d * base_dx * mult
                cy = ym + uy_d * base_dy * mult
                if cx < x_min_m + margin_x or cx > x_max_m - margin_x:
                    continue
                if cy < margin_y or cy > y_max_m - margin_y:
                    continue

                # Normalized distance to all marker centers (avoid covering any feature)
                d_pts = np.hypot((all_pts[:, 0] - cx) / base_dx, (all_pts[:, 1] - cy) / base_dy)
                min_d_pt = float(np.min(d_pts))
                cost = 0.0 if min_d_pt >= 1.1 else 40.0 * (1.1 - min_d_pt) ** 2

                # Penalize overlap with already-placed label pills
                for lx, ly in placed_lbls:
                    d_lb = math.hypot((lx - cx) / (1.35 * base_dx), (ly - cy) / (1.05 * base_dy))
                    if d_lb < 1.25:
                        cost += 80.0 * (1.25 - d_lb) ** 2

                # Slight preference for ring 1
                cost += 0.25 * (ring - 1)
                if cost < best_cost:
                    best_cost = cost
                    best_pos = (cx, cy)
                    best_ring = ring

        placed_lbls.append(best_pos)
        dist_m = math.hypot(best_pos[0] - xm, best_pos[1] - ym)
        use_arrow = (is_zoom and dist_m >= 0.10) or (best_ring > 1)
        arrow_kw = (
            dict(arrowstyle="-", color=it["color"], lw=0.75, alpha=0.82, shrinkA=2, shrinkB=5)
            if use_arrow else None
        )
        ax.annotate(
            it["Plot_Num"],
            xy=(xm, ym),
            xytext=best_pos,
            textcoords="data",
            ha="center",
            va="center",
            fontsize=font_sz,
            fontweight="bold",
            color=it["color"],
            bbox=dict(facecolor="#111111", alpha=0.75, edgecolor="none", pad=1.1),
            arrowprops=arrow_kw,
            zorder=9,
        )
    return vis


def _make_legend_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor=CLR_KNOWN_CONFIRMED,
               markersize=10, markeredgewidth=1.8, lw=0, label="K01–K15: Confirmed Targets (T1–T9, L1–L5, BC1)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor=CLR_KNOWN_UNCONF,
               markersize=10, markeredgewidth=1.8, lw=0, label="K16–K19: Unconfirmed Brush (BU1–BU4)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="none", markeredgecolor=CLR_UNKNOWN_STD,
               markersize=9, markeredgewidth=1.8, lw=0, label="U#: Top ArchC_g7 Unknown Anomalies"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="none", markeredgecolor=CLR_UNKNOWN_HIGHLIGHT,
               markersize=9, markeredgewidth=1.8, lw=0, label="U#: Consensus (ALL_3) / GPS-Matched Unknowns"),
    ]


def _format_index_footer(items: list[dict], max_per_line: int = 6) -> str:
    """Compact multi-line key mapping Plot_Num -> ID & User(x, y)."""
    chunks = [
        f"{it['Plot_Num']}={it['Obj_ID']}({int(round(it['User_x']))},{int(round(it['User_y']))})"
        for it in items
    ]
    lines = ["  |  ".join(chunks[i : i + max_per_line]) for i in range(0, len(chunks), max_per_line)]
    return "\n".join(lines)


# =============================================================================
# 3. THREE PUBLICATION-GRADE 300 DPI FIGURES (N1, N2, N3)
# =============================================================================
def plot_figN1_fullstrip(
    rgb_rot: np.ndarray,
    map_rot: np.ndarray,
    all_items: list[dict],
    registry: dict[str, dict],
    vmax: float,
    out_path: Path,
) -> None:
    """Stacked 2x2 North/South halves: Left = True-Color RGB, Right = ArchC_g7 Raw Heatmap."""
    W, H = map_rot.shape
    mid_x = H // 2
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad(color="#000000")

    fig, axes = plt.subplots(2, 2, figsize=(24.0, 11.2), constrained_layout=True)
    halves = [
        (0, mid_x, f"North Half (0.00 – {mid_x / 100.0:.2f} m)"),
        (mid_x, H, f"South Half ({mid_x / 100.0:.2f} – {H / 100.0:.2f} m)"),
    ]
    im_ref = None
    for ri, (x0, x1, hlbl) in enumerate(halves):
        ext = [x0 / 100.0, x1 / 100.0, W / 100.0, 0.0]
        ax_rgb = axes[ri, 0]
        ax_det = axes[ri, 1]

        ax_rgb.imshow(rgb_rot[:, x0:x1, :], extent=ext, aspect="auto", origin="upper")
        im_ref = ax_det.imshow(
            map_rot[:, x0:x1], cmap=cmap, vmin=HEATMAP_VMIN, vmax=vmax,
            extent=ext, aspect="auto", origin="upper",
        )

        for ax, ptitle in (
            (ax_rgb, f"True-Color RGB — {hlbl}"),
            (ax_det, f"ArchC_g7 Raw Heatmap [1.0, P{HEATMAP_VMAX_PCT:.1f}={vmax:.2f}] — {hlbl}"),
        ):
            draw_calibration_panels(ax, registry, W, x0 / 100.0, x1 / 100.0)
            place_oversized_unfilled_overlays(ax, all_items, x0 / 100.0, x1 / 100.0, W / 100.0, is_zoom=False)
            ax.set_title(ptitle, fontsize=10.2, fontweight="bold", loc="left")
            ax.set_ylabel("Cross-Track y (m)", fontsize=8.8)
            if ri == 1:
                ax.set_xlabel("Along-Track x (m)", fontsize=9.0)

    cbar = fig.colorbar(im_ref, ax=axes[:, 1], fraction=0.018, pad=0.015)
    cbar.set_label("ArchC_g7 Raw Score $S$ (Black = Invalid/NoData)", fontsize=9.2)
    axes[0, 0].legend(handles=_make_legend_handles(), loc="upper right", ncol=2, fontsize=7.6, framealpha=0.88)

    known_only = [it for it in all_items if it["is_known"]]
    fig.suptitle(
        f"Full-Strip Side-by-Side RGB vs. ArchC_g7 Raw Heatmap — 19 Known Targets & Top-{TOP_N_UNKNOWNS} Unknowns (Unfilled Markers)",
        fontsize=12.8, fontweight="bold",
    )
    fig.text(
        0.5, -0.025,
        "Known Target Key: " + _format_index_footer(known_only, max_per_line=7),
        ha="center", va="top", fontsize=7.6, family="monospace",
        bbox=dict(facecolor="#F7FAFC", edgecolor="#CBD5E0", pad=4.0),
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figN2_zoom_dirt(
    rgb_rot: np.ndarray,
    map_rot: np.ndarray,
    all_items: list[dict],
    registry: dict[str, dict],
    vmax: float,
    out_path: Path,
) -> None:
    """High-detail 1x2 zoomed view of the dirt target grid & calibration panel zone."""
    W, H = map_rot.shape
    dirt_known = [it for it in all_items if it["is_known"] and it["Group_Or_Source"] in ("primary_dirt", "larger_dirt")]
    min_x = min([DIRT_ZOOM_DEFAULT_X_M[0]] + [it["User_x"] / 100.0 - 0.8 for it in dirt_known])
    max_x = max([DIRT_ZOOM_DEFAULT_X_M[1]] + [it["User_x"] / 100.0 + 0.8 for it in dirt_known])
    x0 = max(0, int(round(min_x * 100.0)))
    x1 = min(H, int(round(max_x * 100.0)))

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad(color="#000000")
    ext = [x0 / 100.0, x1 / 100.0, W / 100.0, 0.0]

    fig, axes = plt.subplots(1, 2, figsize=(21.5, 9.2), constrained_layout=True)
    axes[0].imshow(rgb_rot[:, x0:x1, :], extent=ext, aspect="equal", origin="upper")
    im = axes[1].imshow(map_rot[:, x0:x1], cmap=cmap, vmin=HEATMAP_VMIN, vmax=vmax, extent=ext, aspect="equal", origin="upper")

    vis_items: list[dict] = []
    for ax, ptitle in (
        (axes[0], f"True-Color RGB — Dirt Grid & Panels ({x0 / 100.0:.2f}–{x1 / 100.0:.2f} m)"),
        (axes[1], f"ArchC_g7 Raw Heatmap — Dirt Grid & Panels [1.0, {vmax:.2f}]"),
    ):
        draw_calibration_panels(ax, registry, W, x0 / 100.0, x1 / 100.0)
        vis_items = place_oversized_unfilled_overlays(ax, all_items, x0 / 100.0, x1 / 100.0, W / 100.0, is_zoom=True)
        ax.set_title(ptitle, fontsize=10.6, fontweight="bold")
        ax.set_xlabel("Along-Track x (m)", fontsize=9.2)
        ax.set_ylabel("Cross-Track y (m)", fontsize=9.2)

    cbar = fig.colorbar(im, ax=axes[1], fraction=0.032, pad=0.02)
    cbar.set_label("ArchC_g7 Raw Score $S$", fontsize=9.2)
    axes[0].legend(handles=_make_legend_handles(), loc="upper right", fontsize=7.8, framealpha=0.90)

    fig.suptitle("Zoomed Dirt Target Grid & Calibration Panels: RGB vs. ArchC_g7 (Oversized Unfilled Markers)",
                 fontsize=12.6, fontweight="bold")
    fig.text(
        0.5, -0.02,
        "Plotted Index: " + _format_index_footer(vis_items, max_per_line=6),
        ha="center", va="top", fontsize=7.8, family="monospace",
        bbox=dict(facecolor="#F7FAFC", edgecolor="#CBD5E0", pad=4.5),
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figN3_zoom_brush(
    rgb_rot: np.ndarray,
    map_rot: np.ndarray,
    all_items: list[dict],
    registry: dict[str, dict],
    vmax: float,
    out_path: Path,
) -> None:
    """High-detail 2x2 zoomed view of North & South Brush zones (BC1, BU1-BU4 & brush unknowns)."""
    W, H = map_rot.shape
    brush_known = [it for it in all_items if it["is_known"] and "brush" in it["Group_Or_Source"]]
    north_pts = [it["User_x"] / 100.0 for it in brush_known if it["H5_r"] < DIRT_R_NORTH]
    south_pts = [it["User_x"] / 100.0 for it in brush_known if it["H5_r"] > DIRT_R_SOUTH]

    def _window_from_pts(pts: list[float], default_center: float) -> tuple[int, int]:
        if pts:
            lo = min(pts) - 2.0
            hi = max(pts) + 2.0
            if hi - lo < BRUSH_ZOOM_SPAN_M:
                mid = 0.5 * (lo + hi)
                lo, hi = mid - 0.5 * BRUSH_ZOOM_SPAN_M, mid + 0.5 * BRUSH_ZOOM_SPAN_M
        else:
            lo, hi = default_center - 0.5 * BRUSH_ZOOM_SPAN_M, default_center + 0.5 * BRUSH_ZOOM_SPAN_M
        return max(0, int(round(lo * 100.0))), min(H, int(round(hi * 100.0)))

    n_x0, n_x1 = _window_from_pts(north_pts, (DIRT_R_NORTH * 0.5) / 100.0)
    s_x0, s_x1 = _window_from_pts(south_pts, ((DIRT_R_SOUTH + H) * 0.5) / 100.0)

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad(color="#000000")

    fig, axes = plt.subplots(2, 2, figsize=(22.5, 11.4), constrained_layout=True)
    im_ref = None
    all_vis: list[dict] = []
    for ri, (x0, x1, zlbl) in enumerate((
        (n_x0, n_x1, f"North Brush Zone ({n_x0 / 100.0:.2f}–{n_x1 / 100.0:.2f} m)"),
        (s_x0, s_x1, f"South Brush Zone ({s_x0 / 100.0:.2f}–{s_x1 / 100.0:.2f} m)"),
    )):
        ext = [x0 / 100.0, x1 / 100.0, W / 100.0, 0.0]
        axes[ri, 0].imshow(rgb_rot[:, x0:x1, :], extent=ext, aspect="auto", origin="upper")
        im_ref = axes[ri, 1].imshow(
            map_rot[:, x0:x1], cmap=cmap, vmin=HEATMAP_VMIN, vmax=vmax, extent=ext, aspect="auto", origin="upper",
        )
        vis_r: list[dict] = []
        for ax, ptitle in (
            (axes[ri, 0], f"True-Color RGB — {zlbl}"),
            (axes[ri, 1], f"ArchC_g7 Raw Heatmap — {zlbl}"),
        ):
            draw_calibration_panels(ax, registry, W, x0 / 100.0, x1 / 100.0)
            vis_r = place_oversized_unfilled_overlays(ax, all_items, x0 / 100.0, x1 / 100.0, W / 100.0, is_zoom=True)
            ax.set_title(ptitle, fontsize=10.4, fontweight="bold", loc="left")
            ax.set_ylabel("Cross-Track y (m)", fontsize=8.8)
            if ri == 1:
                ax.set_xlabel("Along-Track x (m)", fontsize=9.0)
        all_vis.extend(vis_r)

    cbar = fig.colorbar(im_ref, ax=axes[:, 1], fraction=0.018, pad=0.015)
    cbar.set_label("ArchC_g7 Raw Score $S$", fontsize=9.2)
    axes[0, 0].legend(handles=_make_legend_handles(), loc="upper right", ncol=2, fontsize=7.6, framealpha=0.88)

    fig.suptitle("Zoomed Brush Zones (BC1, BU1–BU4 & Brush Unknowns): RGB vs. ArchC_g7 (Oversized Unfilled Markers)",
                 fontsize=12.6, fontweight="bold")
    fig.text(
        0.5, -0.025,
        "Plotted Brush Index: " + _format_index_footer(all_vis, max_per_line=6),
        ha="center", va="top", fontsize=7.6, family="monospace",
        bbox=dict(facecolor="#F7FAFC", edgecolor="#CBD5E0", pad=4.0),
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# 4. MAIN ENTRY POINT
# =============================================================================
def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    archc_g7, rgb_full, swath_w13 = load_fullstrip_layers()
    H, W = archc_g7.shape

    registry = build_object_registry(W)
    cohorts, _, _, _ = build_cohorts_and_masks(registry, swath_w13)
    known_entries = build_known_target_entries(cohorts["N19_All_Identified"], archc_g7, W)
    unknown_entries, unk_src = load_unknown_entries(archc_g7, W, top_n=TOP_N_UNKNOWNS)
    all_items = known_entries + unknown_entries

    # Rotate to horizontal panoramic orientation: shape (W=665, H=7706) matching User (x, y)
    rgb_rot = np.transpose(rgb_full[:, ::-1, :], (1, 0, 2))
    map_rot = archc_g7[:, ::-1].T

    fin = map_rot[np.isfinite(map_rot)]
    vmax = float(np.percentile(fin, HEATMAP_VMAX_PCT)) if fin.size else 2.5

    # Export lookup CSV
    index_csv = OUT_DIR / "numbered_overlay_index.csv"
    fields = [
        "Plot_Num", "Kind", "Obj_ID", "User_x", "User_y", "H5_r", "H5_c",
        "ArchC_g7_raw", "Venn_Group", "Forensic_Class", "Group_Or_Source",
    ]
    with open(index_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for it in all_items:
            w.writerow({k: it[k] for k in fields})

    # Render all 3 figures (300 DPI)
    f1 = OUT_DIR / "figN1_fullstrip_rgb_and_archC_g7_numbered.png"
    f2 = OUT_DIR / "figN2_zoom_dirt_grid_and_panels_rgb_vs_archC_g7.png"
    f3 = OUT_DIR / "figN3_zoom_brush_zones_rgb_vs_archC_g7.png"

    plot_figN1_fullstrip(rgb_rot, map_rot, all_items, registry, vmax, f1)
    plot_figN2_zoom_dirt(rgb_rot, map_rot, all_items, registry, vmax, f2)
    plot_figN3_zoom_brush(rgb_rot, map_rot, all_items, registry, vmax, f3)

    print(f"Unknown source CSV : {unk_src}")
    print(f"Plotted items      : {len(known_entries)} known (K01..K19) + {len(unknown_entries)} unknown (U01..U{len(unknown_entries):02d})")
    print(f"Heatmap scale      : [{HEATMAP_VMIN:.2f}, P{HEATMAP_VMAX_PCT:.1f}={vmax:.3f}]")
    print(f"Saved index CSV    : {index_csv}")
    for fp in (f1, f2, f3):
        print(f"Saved figure       : {fp}")
    print(f"Total CPU wall time: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
