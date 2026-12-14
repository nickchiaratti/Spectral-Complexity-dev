"""
Step 2: Fast A/B Simplex Volume Verification of Candidate Band-Exclusion Masks
==============================================================================
Reads ONLY tiny 25 x 25 slabs from the raw 487-band HySpex HDF5 cube for:
  - All 43 evaluated objects (19 known targets + 24 lead unknowns) from index_summary.csv
  - 200 deterministic random clean background windows (100 Central Dirt + 100 Brush)
    strictly inside `swath_eroded_w13`, outside all 19 targets & 3 cal panels, non-saturated.

Computes exact Vol_5^{3EM}(W_in), Vol_5^{3EM}(Omega), raw S_B1, and clean-background
standardized Z-scores across 4 candidate band masks:
  1. Current_416       : 425-2450 nm, excl (1340-1460), (1790-1960)
  2. Recommended_Clean : 425-2350 nm, excl (922-988), (1105-1170), (1305-1520), (1755-2035)
  3. Rec_Plus_O2A      : Recommended_Clean + excl (755-770) O2-A notch
  4. Strict_Clean      : 435-2300 nm, excl (755-770), (920-992), (1100-1175), (1300-1525), (1750-2045)

Saves results to `archB1_roc_outputs/band_exclusion_assessment/`.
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
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stepA_fullstrip_w13_and_target_audit import (
    B1_EPS,
    DIRT_R_NORTH,
    DIRT_R_SOUTH,
    EXISTING_FULLSTRIP_H5,
    H5_PATH,
    N_STAR,
    OUT_ROC_DIR,
    OUT_W13_H5,
    build_object_registry,
    inspect_h5_metadata,
)
from stepB_fullstrip_roc_and_test_lead_package import build_cohorts_and_masks
from plot_target_and_unknown_spectral_diagnostics import (
    OUT_INDEX_CSV,
    build_w13_regime_c_stencils,
    resolve_native_wavelengths_nm,
)
from assess_band_exclusions import (
    ASSESS_DIR,
    SLAB_HALF_PX,
    load_index_summary,
    read_clean_slab,
)

OUT_AB_CSV = ASSESS_DIR / "ab_mask_comparison.csv"
OUT_AB_FIG = ASSESS_DIR / "ab_mask_impact_summary.png"


def vol5_3em_single(X_mb: np.ndarray) -> float:
    """
    Exact Vol_5^{3EM} (n*=5, no h_cutoff) matching run_archB1_3em_fullstrip.py
    cpu_vol3em_stencil_numba on a (M_pixels, B_bands) matrix scaled by 1/sqrt(B).
    """
    M, B = X_mb.shape
    if M < N_STAR:
        return float("nan")
    X = (X_mb.T.astype(np.float32) / np.float32(math.sqrt(float(B))))  # (B, M)
    eps = math.sqrt(float(B)) * 1.1920929e-7

    mag_sq = np.sum(X.astype(np.float64) ** 2, axis=0)
    idx_max = int(np.argmax(mag_sq))
    idx_min = int(np.argmin(mag_sq))
    if idx_max == idx_min:
        return 0.0

    R_loc = X - X[:, [idx_min]]
    res_sq = np.sum(R_loc * R_loc, axis=0).astype(np.float32)
    res_sq[idx_min] = np.float32(-1e38)
    res_sq[idx_max] = np.float32(-1e38)

    U = np.zeros((B, N_STAR - 1), dtype=np.float32)
    heights = np.zeros(N_STAR - 1, dtype=np.float64)

    h1 = float(np.linalg.norm(R_loc[:, idx_max].astype(np.float64)))
    if h1 > eps:
        heights[0] = h1
        U[:, 0] = R_loc[:, idx_max] * np.float32(1.0 / h1)
        dot0 = U[:, 0] @ R_loc
        res_sq = np.where(res_sq < np.float32(-1e30), res_sq, res_sq - dot0 * dot0)

        for i in range(2, N_STAR):
            best_j = int(np.argmax(res_sq))
            res_sq[best_j] = np.float32(-1e38)
            k = i - 1
            v_new = R_loc[:, best_j].copy()
            for pk in range(k):
                dot_p = np.float32(np.dot(U[:, pk], R_loc[:, best_j]))
                v_new -= dot_p * U[:, pk]
            hj = float(np.linalg.norm(v_new.astype(np.float64)))
            if hj > eps:
                heights[k] = hj
                U[:, k] = v_new * np.float32(1.0 / hj)
                if i < N_STAR - 1:
                    dot_k = U[:, k] @ R_loc
                    res_sq = np.where(res_sq < np.float32(-1e30), res_sq, res_sq - dot_k * dot_k)
            else:
                break

    p23 = heights[0] * heights[1]
    p234 = p23 * heights[2]
    p2345 = p234 * heights[3]
    return float(p23 + (p234 ** (2.0 / 3.0)) + math.sqrt(p2345))


def build_candidate_masks(wl: np.ndarray) -> dict[str, tuple[np.ndarray, list[tuple[float, float]]]]:
    def _mk(wmin: float, wmax: float, excl_wins: list[tuple[float, float]]) -> np.ndarray:
        m = (wl >= wmin) & (wl <= wmax)
        for lo, hi in excl_wins:
            m &= ~((wl >= lo) & (wl <= hi))
        return m

    rec_excl = [
        (922.0, 988.0),
        (1105.0, 1170.0),
        (1305.0, 1520.0),
        (1755.0, 2035.0),
    ]
    strict_excl = [
        (755.0, 770.0),
        (920.0, 992.0),
        (1100.0, 1175.0),
        (1300.0, 1525.0),
        (1750.0, 2045.0),
    ]
    return {
        "Current_416": (_mk(425.0, 2450.0, [(1340.0, 1460.0), (1790.0, 1960.0)]), [(1340.0, 1460.0), (1790.0, 1960.0)]),
        "Recommended_Clean": (_mk(425.0, 2350.0, rec_excl), rec_excl),
        "Rec_Plus_O2A": (_mk(425.0, 2350.0, [(755.0, 770.0)] + rec_excl), [(755.0, 770.0)] + rec_excl),
        "Strict_Clean": (_mk(435.0, 2300.0, strict_excl), strict_excl),
    }


def main() -> None:
    t0 = time.perf_counter()
    meta = inspect_h5_metadata(H5_PATH)
    wl_all, cur_keep = resolve_native_wavelengths_nm(H5_PATH, meta)
    dr_in, dc_in, dr_om, dc_om = build_w13_regime_c_stencils()
    full_h, full_w = int(meta["full_h"]), int(meta["full_w"])
    fill_val = float(meta["fillvalue"])

    masks = build_candidate_masks(wl_all)
    if not np.array_equal(masks["Current_416"][0], cur_keep):
        raise AssertionError("Current_416 mask mismatch vs inspect_h5_metadata!")

    print("=== CANDIDATE BAND MASKS & EXACT NATIVE EXCLUSION INTERVALS ===")
    for mname, (mbool, _) in masks.items():
        excl_idx = np.flatnonzero(~mbool)
        breaks = np.where(np.diff(excl_idx) > 1)[0]
        starts = np.r_[0, breaks + 1]
        ends = np.r_[breaks, excl_idx.size - 1]
        iv_strs = []
        for s, e in zip(starts, ends):
            i0, i1 = int(excl_idx[s]), int(excl_idx[e])
            iv_strs.append(f"[{i0}..{i1}: {wl_all[i0]:.2f}-{wl_all[i1]:.2f}nm ({i1-i0+1})]")
        print(f"  {mname:18s}: retained={int(mbool.sum()):3d}/487 (excl={int((~mbool).sum()):3d}) | " + ", ".join(iv_strs))

    # Load 43 object records
    records = load_index_summary(OUT_INDEX_CSV)

    # Sample 200 deterministic clean background windows (100 Dirt + 100 Brush)
    with h5py.File(OUT_W13_H5, "r") as hf13:
        swath_w13 = hf13["masks/swath_eroded_w13"][:] == 1
    with h5py.File(EXISTING_FULLSTRIP_H5, "r") as hf_ref:
        sat_bool = hf_ref["masks/saturation_mask"][:] == 1

    registry = build_object_registry(full_w)
    cohorts, _, _, h0_mask = build_cohorts_and_masks(registry, swath_w13)
    conf15_ids = {r["id"] for r in cohorts["N15_Confirmed"]}

    clean_bg = h0_mask & (~sat_bool)
    rows_grid = np.arange(full_h)[:, None]
    dirt_bg_mask = clean_bg & (rows_grid >= DIRT_R_NORTH + 30) & (rows_grid <= DIRT_R_SOUTH - 30)
    brush_bg_mask = clean_bg & ((rows_grid <= DIRT_R_NORTH - 30) | (rows_grid >= DIRT_R_SOUTH + 30))

    rng = np.random.default_rng(20250910)
    dirt_rr, dirt_cc = np.nonzero(dirt_bg_mask)
    brush_rr, brush_cc = np.nonzero(brush_bg_mask)
    d_sel = rng.choice(dirt_rr.size, size=100, replace=False)
    b_sel = rng.choice(brush_rr.size, size=100, replace=False)
    bg_coords = (
        [("dirt", int(dirt_rr[i]), int(dirt_cc[i])) for i in d_sel]
        + [("brush", int(brush_rr[i]), int(brush_cc[i])) for i in b_sel]
    )

    # Extract 25x25 slabs for 43 objects + 200 background windows in one HDF5 pass
    t_io = time.perf_counter()
    obj_clouds: list[tuple[np.ndarray, np.ndarray]] = []
    bg_clouds: list[tuple[str, np.ndarray, np.ndarray]] = []

    with h5py.File(H5_PATH, "r") as hf:
        ds_refl = hf["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]

        def _extract_pair(rc_r: int, rc_c: int) -> tuple[np.ndarray, np.ndarray]:
            slab, lr, lc = read_clean_slab(ds_refl, rc_r, rc_c, SLAB_HALF_PX, full_h, full_w, fill_val)
            sh, sw = slab.shape[1], slab.shape[2]
            def _g(dr, dc):
                rr, cc = lr + dr, lc + dc
                inb = (rr >= 0) & (rr < sh) & (cc >= 0) & (cc < sw)
                pix = slab[:, rr[inb], cc[inb]].T  # (M, 487)
                ok = np.all(np.isfinite(pix[:, cur_keep]) & (pix[:, cur_keep] >= 0.0), axis=1)
                return pix[ok]
            return _g(dr_in, dc_in), _g(dr_om, dc_om)

        for rec in records:
            obj_clouds.append(_extract_pair(rec["r_pk"], rec["c_pk"]))
        for btype, br, bc in bg_coords:
            w_sp, o_sp = _extract_pair(br, bc)
            bg_clouds.append((btype, w_sp, o_sp))

    print(f"\nLoaded 43 target + 200 background 25x25x487 slabs in {time.perf_counter() - t_io:.2f}s")

    # Compute exact Vol_5^{3EM} and raw S_B1 across all 4 masks
    t_ab = time.perf_counter()
    mask_names = list(masks.keys())
    bg_stats: dict[str, dict] = {}
    obj_scores: dict[str, list[dict]] = {}

    for mname in mask_names:
        mbool = masks[mname][0]
        bg_s_all, bg_s_dirt, bg_s_brush = [], [], []
        for btype, w_sp, o_sp in bg_clouds:
            vin = vol5_3em_single(w_sp[:, mbool])
            vom = vol5_3em_single(o_sp[:, mbool])
            s_val = math.sqrt(vin / (vom + B1_EPS)) if (np.isfinite(vin) and np.isfinite(vom)) else float("nan")
            if np.isfinite(s_val):
                bg_s_all.append(s_val)
                if btype == "dirt":
                    bg_s_dirt.append(s_val)
                else:
                    bg_s_brush.append(s_val)

        bg_all = np.asarray(bg_s_all, dtype=np.float64)
        bg_d = np.asarray(bg_s_dirt, dtype=np.float64)
        bg_b = np.asarray(bg_s_brush, dtype=np.float64)
        med_all = float(np.median(bg_all))
        iqr_all = max(float(np.percentile(bg_all, 75.0) - np.percentile(bg_all, 25.0)), 1e-12)
        bg_stats[mname] = {
            "n_bands": int(mbool.sum()),
            "med_all": med_all,
            "iqr_all": iqr_all,
            "med_dirt": float(np.median(bg_d)),
            "iqr_dirt": float(np.percentile(bg_d, 75.0) - np.percentile(bg_d, 25.0)),
            "med_brush": float(np.median(bg_b)),
            "iqr_brush": float(np.percentile(bg_b, 75.0) - np.percentile(bg_b, 25.0)),
            "p95_over_med_brush": float(np.percentile(bg_b, 95.0) / np.median(bg_b)),
            "p95_over_med_all": float(np.percentile(bg_all, 95.0) / med_all),
        }

        res_list: list[dict] = []
        for rec, (w_sp, o_sp) in zip(records, obj_clouds):
            vin = vol5_3em_single(w_sp[:, mbool])
            vom = vol5_3em_single(o_sp[:, mbool])
            s_val = math.sqrt(vin / (vom + B1_EPS))
            z_val = (s_val - med_all) / iqr_all
            res_list.append({"id": rec["id"], "is_known": rec["is_known"], "s": s_val, "z": z_val, "vin": vin, "vom": vom})
        obj_scores[mname] = res_list

    # Fail-fast parity check on Current_416 vs index_summary.csv
    max_rel_err = max(
        abs(o["s"] - r["raw_s_b1"]) / max(r["raw_s_b1"], 1e-9)
        for o, r in zip(obj_scores["Current_416"], records)
    )
    print(f"Computed A/B Vol_5^3EM across 4 masks x 243 windows in {time.perf_counter() - t_ab:.2f}s | Current_416 parity max_rel_err = {max_rel_err:.2e}")
    if max_rel_err > 1e-3:
        raise RuntimeError(f"Current_416 parity check failed: max_rel_err={max_rel_err:.4e}")

    # Print summary comparison table
    print("\n=== A/B MASK IMPACT SUMMARY (200 Clean BG Windows + 43 Evaluated Objects) ===")
    print(
        f"{'Mask':18s} | {'N_b':>3s} | {'BG Med':>6s} | {'BG IQR':>6s} | {'DirtIQR':>7s} | {'BrIQR':>6s} | "
        f"{'BrP95/M':>7s} | {'C15 MedZ':>8s} | {'C15 MinZ':>8s} | {'U24 MedZ':>8s} | {'U24 Drop>=20%':>13s}"
    )
    print("-" * 116)
    cur_u_map = {o["id"]: o["z"] for o in obj_scores["Current_416"] if not o["is_known"]}
    for mname in mask_names:
        bs = bg_stats[mname]
        c15_z = [o["z"] for o in obj_scores[mname] if o["id"] in conf15_ids]
        u24_z = [o["z"] for o in obj_scores[mname] if not o["is_known"]]
        n_drop20 = sum(
            1 for o in obj_scores[mname]
            if (not o["is_known"]) and (o["z"] <= 0.80 * cur_u_map[o["id"]])
        )
        print(
            f"{mname:18s} | {bs['n_bands']:3d} | {bs['med_all']:6.3f} | {bs['iqr_all']:6.3f} | "
            f"{bs['iqr_dirt']:7.3f} | {bs['iqr_brush']:6.3f} | {bs['p95_over_med_brush']:7.3f} | "
            f"{np.median(c15_z):8.2f} | {np.min(c15_z):8.2f} | {np.median(u24_z):8.2f} | {n_drop20:10d}/24"
        )

    # Print per-object Z-score table for all 43 objects
    print("\n=== PER-OBJECT Z-SCORE & RAW S_B1 SHIFT (Current_416 vs Recommended_Clean vs Rec_Plus_O2A vs Strict_Clean) ===")
    print(f"{'ID':5s} | {'Type':5s} | {'Cur_S':>5s} {'Rec_S':>5s} | {'Cur_Z':>6s} {'Rec_Z':>6s} {'O2A_Z':>6s} {'Str_Z':>6s} | {'Rec/Cur Z':>9s} | Label")
    print("-" * 98)
    csv_rows: list[dict] = []
    for i, rec in enumerate(records):
        oid = rec["id"]
        o_cur = obj_scores["Current_416"][i]
        o_rec = obj_scores["Recommended_Clean"][i]
        o_o2a = obj_scores["Rec_Plus_O2A"][i]
        o_str = obj_scores["Strict_Clean"][i]
        ratio_z = o_rec["z"] / max(o_cur["z"], 1e-6)
        typ = "Known" if rec["is_known"] else "Unk"
        print(
            f"{oid:5s} | {typ:5s} | {o_cur['s']:5.2f} {o_rec['s']:5.2f} | "
            f"{o_cur['z']:6.2f} {o_rec['z']:6.2f} {o_o2a['z']:6.2f} {o_str['z']:6.2f} | "
            f"{ratio_z:8.2f}x | {rec['label']}"
        )
        csv_rows.append({
            "ID": oid,
            "Type": typ,
            "Label": rec["label"],
            "Cur416_S": f"{o_cur['s']:.4f}",
            "Rec_S": f"{o_rec['s']:.4f}",
            "O2A_S": f"{o_o2a['s']:.4f}",
            "Strict_S": f"{o_str['s']:.4f}",
            "Cur416_Z": f"{o_cur['z']:.3f}",
            "Rec_Z": f"{o_rec['z']:.3f}",
            "O2A_Z": f"{o_o2a['z']:.3f}",
            "Strict_Z": f"{o_str['z']:.3f}",
            "Rec_vs_Cur_Z_Ratio": f"{ratio_z:.3f}",
        })

    with open(OUT_AB_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # Compact A/B comparison figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.8), constrained_layout=True)
    kn_idx = [i for i, r in enumerate(records) if r["is_known"]]
    uk_idx = [i for i, r in enumerate(records) if not r["is_known"]]

    colors = {
        "Current_416": "#757575",
        "Recommended_Clean": "#1565C0",
        "Rec_Plus_O2A": "#2E7D32",
        "Strict_Clean": "#C62828",
    }

    for ax, idxs, title in [
        (ax1, kn_idx, "19 Known Targets: Clean-BG Z-Score Across Band Masks"),
        (ax2, uk_idx, "24 Lead Unknowns (U1–U24): Clean-BG Z-Score Across Band Masks"),
    ]:
        x = np.arange(len(idxs))
        bw = 0.20
        for mi, mname in enumerate(mask_names):
            zs = [obj_scores[mname][i]["z"] for i in idxs]
            ax.bar(x + (mi - 1.5) * bw, zs, width=bw, color=colors[mname], label=f"{mname} ({bg_stats[mname]['n_bands']}b)", alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([records[i]["id"] for i in idxs], rotation=45, ha="right", fontsize=8.0)
        ax.set_ylabel("Clean-Background Standardized Z-Score", fontsize=9.0)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=7.8, loc="upper right")

    fig.suptitle("A/B Verification: Impact of Atmospheric/Splice/SWIR-Tail Band Exclusion on Vol_5^{3EM} B1-Direct", fontsize=12.0, fontweight="bold")
    fig.savefig(OUT_AB_FIG, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved A/B CSV & figure in {time.perf_counter() - t0:.2f}s:\n  - {OUT_AB_CSV}\n  - {OUT_AB_FIG}")


if __name__ == "__main__":
    main()
