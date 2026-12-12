"""
run_phase1_concept1a_radiometric.py
===================================
Phase 1 Concept 1A: Evaluates within-window localized radiometric normalizations
across three controlled experiments for Advisor Gate 1:
  1. IMGS-723 Lab 1 (ELM_REFL_GOOD): Sunlit vs. Shadowed Red/Blue panel invariance.
  2. HLSS30 Stratified Implanted Chips (HLST_Rochesterv2.h5): Tests whether
     brightness-normalized growing volumes (BN_Vol3EM_mean / BN_Vol3EM_med) and
     unit-hypersphere projective metrics eliminate the target-polarity inversion
     observed in SCR_lat_j2 as target abundance grows from 5% to 45%.
  3. SHARE 2012 SpecTIR AM (0920-1706) vs. PM (0920-1857): Sunlit vs. Afternoon
     Shadowed response across the 6 IentilucciEmmettIllumination target sites.

Designed for direct IDE execution (Run / F5).
"""

import os
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common_phase1 import (
    compute_radiometric_metrics,
    extract_rect_heights,
    get_device,
    load_spectir_run,
    project_share2012_targets_to_sensor,
    sc_dev,
)

# Reuse Lab 1 loader from parallelotope_perimeter_metric
PP_DIR = Path(__file__).resolve().parents[1] / "parallelotope_perimeter_metric"
import sys

if str(PP_DIR) not in sys.path:
    sys.path.insert(0, str(PP_DIR))
from eval_lab1_illumination import ROI_DEFS, load_lab1_cubes

RESULTS_DIR = Path(__file__).resolve().parent / "results"

METRICS_TO_PLOT = [
    "maxVol",
    "V_3D",
    "Vol_3EM",
    "BN_Vol3EM_mean",
    "BN_Vol3EM_med",
    "BN_V3_cbrt",
    "BN_Total_L2",
    "Sphere_Vol3EM",
    "Sphere_Total_L2",
    "SCR_lat_j2",
    "DRR_2_mean",
]


def _roc_auc_and_pd(bg_vals, tgt_vals, far=0.05):
    bg = bg_vals[np.isfinite(bg_vals)]
    tg = tgt_vals[np.isfinite(tgt_vals)]
    if len(bg) < 10 or len(tg) < 10:
        return np.nan, np.nan
    thresh = np.quantile(bg, 1.0 - far)
    pd_at_far = float(np.mean(tg > thresh))

    combined = np.concatenate([bg, tg])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(combined) + 1)
    _, inv, counts = np.unique(combined, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        ranks = (np.bincount(inv, weights=ranks) / counts)[inv]
    r_tg = ranks[len(bg) :]
    n_bg, n_tg = float(len(bg)), float(len(tg))
    auc = float((np.sum(r_tg) - n_tg * (n_tg + 1.0) / 2.0) / (n_bg * n_tg))
    return auc, pd_at_far


def eval_lab1_paired():
    cubes = load_lab1_cubes()
    arr = cubes["ELM_REFL_GOOD"]
    bands = arr.shape[2]
    dark_patch = arr[97:100, 301:304]
    tau_est = float(np.sqrt(np.sum(np.var(dark_patch, axis=(0, 1)))))

    roi_map = {}
    for group, cond, label, r, c, ts in ROI_DEFS:
        d = ts // 2
        patch = arr[r - d : r + d + 1, c - d : c + d + 1]
        k_max = min(9, ts * ts)
        raw = extract_rect_heights(patch, ts, ts, num_endmembers=k_max, unit_normalize=False)
        sph = extract_rect_heights(patch, ts, ts, num_endmembers=k_max, unit_normalize=True)
        m = compute_radiometric_metrics(
            raw["heights"],
            raw["volumes"],
            raw["mean_norm"],
            raw["median_norm"],
            bands=bands,
            sphere_heights=sph["heights"],
            sphere_volumes=sph["volumes"],
            noise_tau=tau_est,
        )
        cy, cx = ts // 2, ts // 2
        roi_map[(group, cond)] = {k: float(v[cy, cx]) for k, v in m.items()}

    pair_groups = [
        ("Red Panel Center (3x3)", "Sunlit", "Shadow"),
        ("Blue Panel Center (3x3)", "Sunlit", "Shadow"),
        ("Red Panel+Lawn (5x5)", "Sunlit", "Shadow"),
        ("Blue Panel+Lawn (5x5)", "Sunlit", "Shadow"),
        ("Uniform Lawn (3x3)", "Sunlit", "Shadow"),
    ]
    rows = []
    for grp, hi_c, lo_c in pair_groups:
        hi = roi_map[(grp, hi_c)]
        lo = roi_map[(grp, lo_c)]
        for metric in METRICS_TO_PLOT:
            vh, vl = hi.get(metric, np.nan), lo.get(metric, np.nan)
            ratio = vh / vl if (np.isfinite(vh) and np.isfinite(vl) and abs(vl) > 1e-15) else np.nan
            rows.append({
                "group": grp,
                "metric": metric,
                "sunlit": vh,
                "shadow": vl,
                "sun_over_shadow_ratio": ratio,
            })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "concept1a_lab1_sun_shadow.csv", index=False)
    return df


def _batch_heights(windows_bcn, num_endmembers=9, unit_normalize=False, chunk_size=30000):
    device = get_device()
    t = torch.from_numpy(np.ascontiguousarray(windows_bcn)).to(device=device, dtype=torch.float32)
    B, C, N = t.shape
    pix_norms = torch.linalg.vector_norm(t, dim=1)
    mean_norm = torch.linalg.vector_norm(t.mean(dim=2), dim=1).cpu().numpy()
    med_norm = torch.median(pix_norms, dim=1)[0].cpu().numpy()
    if unit_normalize:
        t = t / torch.clamp(pix_norms.unsqueeze(1), min=1e-12)

    h_all = torch.empty((B, num_endmembers), dtype=torch.float32, device=device)
    v_all = torch.empty((B, num_endmembers), dtype=torch.float32, device=device)
    with torch.no_grad():
        for s in range(0, B, chunk_size):
            e = min(s + chunk_size, B)
            _, v_c, h_c = sc_dev.maximumDistance_cholesky_torch(t[s:e], num_endmembers, return_heights=True)
            h_all[s:e] = h_c
            v_all[s:e] = v_c
    return h_all.cpu().numpy(), v_all.cpu().numpy(), mean_norm, med_norm


def eval_hlss30_polarity():
    h5_path = Path(r"C:\satelliteImagery\HLST30\HLST_Rochesterv2.h5")
    if not h5_path.exists():
        raise FileNotFoundError(f"HLSS30 master HDF5 not found: {h5_path}")

    with h5py.File(h5_path, "r") as f:
        grp = f["STRATIFIED_CHIP_BENCHMARK"]
        s30_ds = grp["BASELINE_CHIPS/HLSS30"]
        s30_cm_ds = grp["BASELINE_CHIPS/HLSS30_common_mask"]
        scale = float(s30_ds.attrs.get("scale_factor", 10000.0))
        fill_val = int(s30_ds.attrs.get("_FillValue", -9999))
        s30_raw = s30_ds[:]
        s30_cm = s30_cm_ds[:]
        target_s2 = grp["METADATA/target_spectra_s2"][:].astype(np.float32)
        patch_ids = [p.decode() if isinstance(p, bytes) else str(p) for p in grp["METADATA"].attrs["patch_ids"]]
        offsets = grp["METADATA"].attrs["injected_offsets"]

    n_strata, _, n_bands, _, _ = s30_raw.shape
    tau_hl = 0.005 * np.sqrt(n_bands)
    rows = []

    for s_idx in range(n_strata):
        stratum = patch_ids[s_idx]
        clear_mask = np.all(s30_cm[s_idx] == 1, axis=(1, 2)) & np.all(s30_raw[s_idx] != fill_val, axis=(1, 2, 3))
        sr = s30_raw[s_idx, clear_mask].astype(np.float32) / scale

        bg_tiles = []
        for r0, c0 in offsets:
            tile = sr[:, :, r0 - 1 : r0 + 2, c0 - 1 : c0 + 2]
            bg_tiles.append(tile.reshape(tile.shape[0], n_bands, 9))
        bg_win = np.concatenate(bg_tiles, axis=0)
        valid_bg = np.all(np.isfinite(bg_win) & (bg_win >= -0.05) & (bg_win <= 1.5), axis=(1, 2))
        bg_win = bg_win[valid_bg]

        h_bg, v_bg, mu_bg, med_bg = _batch_heights(bg_win, 9, False)
        sh_bg, sv_bg, _, _ = _batch_heights(bg_win, 9, True)
        m_bg = compute_radiometric_metrics(
            h_bg, v_bg, mu_bg, med_bg, bands=n_bands, sphere_heights=sh_bg, sphere_volumes=sv_bg, noise_tau=tau_hl
        )

        for frac in [0.05, 0.15, 0.25, 0.35, 0.45]:
            inj_list = []
            for t_idx in range(target_s2.shape[0]):
                w_inj = bg_win.copy()
                w_inj[:, :, 4] = (1.0 - frac) * w_inj[:, :, 4] + frac * target_s2[t_idx][None, :]
                inj_list.append(w_inj)
            inj_win = np.concatenate(inj_list, axis=0)

            h_in, v_in, mu_in, med_in = _batch_heights(inj_win, 9, False)
            sh_in, sv_in, _, _ = _batch_heights(inj_win, 9, True)
            m_in = compute_radiometric_metrics(
                h_in, v_in, mu_in, med_in, bands=n_bands, sphere_heights=sh_in, sphere_volumes=sv_in, noise_tau=tau_hl
            )

            for m_name in METRICS_TO_PLOT:
                auc, pd_5 = _roc_auc_and_pd(m_bg[m_name], m_in[m_name], far=0.05)
                rows.append({
                    "stratum": stratum,
                    "fraction": frac,
                    "metric": m_name,
                    "auc_pos": auc,
                    "pd_at_5pct_far": pd_5,
                })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "concept1a_hlss30_polarity.csv", index=False)
    return df


def eval_spectir_am_vs_pm():
    am_run = load_spectir_run(
        "0920-1706",
        r"C:\satelliteImagery\share2012\SpecTIR\0920-1706\0920-1706_pol_ref.hdr",
        r"C:\satelliteImagery\share2012\SpecTIR\0920-1706\0920-1706_pol_ref.dat",
        r"C:\satelliteImagery\share2012\SpecTIR\IGM_GLTS_AVON_AM\IGM_GLTS\0920-1706_rad_igm.hdr",
        r"C:\satelliteImagery\share2012\SpecTIR\IGM_GLTS_AVON_AM\IGM_GLTS\0920-1706_rad_igm.dat",
        prune_bad_bands=True,
        h5_fallback_path=r"C:\satelliteImagery\share2012\SpecTIR\SpecTIR_Ortho_Stack_0920-1706.h5",
    )
    pm_run = load_spectir_run(
        "0920-1857",
        r"C:\satelliteImagery\share2012\SpecTIR_PM\0920-1857\0920-1857_pol_ref.hdr",
        r"C:\satelliteImagery\share2012\SpecTIR_PM\0920-1857\0920-1857_pol_ref.dat",
        r"C:\satelliteImagery\share2012\SpecTIR_PM\IGM_GLTS\0920-1857_rad_igm.hdr",
        r"C:\satelliteImagery\share2012\SpecTIR_PM\IGM_GLTS\0920-1857_rad_igm.dat",
        prune_bad_bands=True,
    )

    rows = []
    for tag, run_data, is_pm in [("AM_1706", am_run, False), ("PM_1857", pm_run, True)]:
        targets = project_share2012_targets_to_sensor(run_data["igm"], max_dist_m=4.0, is_pm=is_pm)
        emmett = [t for t in targets if t["group"] == "Emmett_Illum"]
        cube = run_data["cube_hwc"]
        bands = cube.shape[2]
        # Compute 9x9 tile metrics locally around each Emmett site (75x75 crop) to keep fast
        for t in emmett:
            r0, c0 = t["row"], t["col"]
            pad = 20
            ys, ye = max(0, r0 - pad), min(cube.shape[0], r0 + pad + 1)
            xs, xe = max(0, c0 - pad), min(cube.shape[1], c0 + pad + 1)
            sub = cube[ys:ye, xs:xe, :]
            raw = extract_rect_heights(sub, 9, 9, num_endmembers=15, unit_normalize=False)
            sph = extract_rect_heights(sub, 9, 9, num_endmembers=15, unit_normalize=True)
            m = compute_radiometric_metrics(
                raw["heights"],
                raw["volumes"],
                raw["mean_norm"],
                raw["median_norm"],
                bands=bands,
                sphere_heights=sph["heights"],
                sphere_volumes=sph["volumes"],
            )
            lr, lc = r0 - ys, c0 - xs
            # Peak within 3 px of GPS target center (accounts for 2-3m felt panel footprint & GPS precision)
            r_lo, r_hi = max(0, lr - 3), min(sub.shape[0], lr + 4)
            c_lo, c_hi = max(0, lc - 3), min(sub.shape[1], lc + 4)
            mean_norm_val = float(np.nanmean(raw["mean_norm"][r_lo:r_hi, c_lo:c_hi]))
            for metric in METRICS_TO_PLOT:
                val = float(np.nanmax(m[metric][r_lo:r_hi, c_lo:c_hi]))
                rows.append({
                    "pass": tag,
                    "site": t["name"],
                    "row": r0,
                    "col": c0,
                    "mean_norm": mean_norm_val,
                    "metric": metric,
                    "peak_val": val,
                })

    df = pd.DataFrame(rows)
    piv = df.pivot_table(index=["site", "metric"], columns="pass", values="peak_val").reset_index()
    piv["AM_over_PM_ratio"] = piv["AM_1706"] / np.where(np.abs(piv["PM_1857"]) > 1e-15, piv["PM_1857"], np.nan)
    piv.to_csv(RESULTS_DIR / "concept1a_spectir_am_pm_emmett.csv", index=False)
    return df, piv


def plot_summary(df_lab1, df_hls, df_spectir_piv):
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8))

    # Panel A: Lab 1 Sunlit / Shadow Ratio (ideal = 1.0)
    lab_med = df_lab1.groupby("metric")["sun_over_shadow_ratio"].median().reindex(METRICS_TO_PLOT)
    colors_a = ["#009E73" if 0.5 <= v <= 2.0 else "#D55E00" for v in lab_med.values]
    axes[0].barh(METRICS_TO_PLOT, lab_med.values, color=colors_a)
    axes[0].axvline(1.0, color="black", linestyle="--", linewidth=1.2, label="Ideal Invariance (1.0)")
    axes[0].set_xscale("log")
    axes[0].set_title("A. IMGS-723 Lab 1: Sunlit / Shadow Ratio\n(Closer to 1.0 = Better Illumination Invariance)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Median Sunlit / Shadow Ratio (log scale)")
    axes[0].grid(axis="x", which="both", alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8)

    # Panel B: HLSS30 Polarity Check (AUC across 5%..45%, showing Cropland vs Overall)
    hls_crop = df_hls[df_hls["stratum"] == "CROPLAND"].groupby("metric")["auc_pos"].mean().reindex(METRICS_TO_PLOT)
    hls_all = df_hls.groupby("metric")["auc_pos"].mean().reindex(METRICS_TO_PLOT)
    y = np.arange(len(METRICS_TO_PLOT))
    axes[1].barh(y - 0.18, hls_crop.values, height=0.35, color="#56B4E9", label="Cropland Mean AUC")
    axes[1].barh(y + 0.18, hls_all.values, height=0.35, color="#0072B2", label="4-Strata Mean AUC")
    axes[1].axvline(0.5, color="red", linestyle="--", linewidth=1.2, label="Polarity Inversion Boundary (0.5)")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([])
    axes[1].set_xlim(0.3, 0.9)
    axes[1].set_title("B. HLSS30 Subpixel Target Polarity Check\n(Must Stay > 0.5 on Bright Targets in Cropland)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Mean Directional ROC-AUC (5%–45% Fraction)")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8)

    # Panel C: SHARE 2012 AM (1706) vs PM Shadow (1857) Stability across Emmett sites
    sp_med = df_spectir_piv.groupby("metric")["AM_over_PM_ratio"].median().reindex(METRICS_TO_PLOT)
    sp_iqr_lo = df_spectir_piv.groupby("metric")["AM_over_PM_ratio"].quantile(0.25).reindex(METRICS_TO_PLOT)
    sp_iqr_hi = df_spectir_piv.groupby("metric")["AM_over_PM_ratio"].quantile(0.75).reindex(METRICS_TO_PLOT)
    colors_c = ["#009E73" if 0.65 <= v <= 1.5 else "#E69F00" for v in sp_med.values]
    xerr = np.vstack([np.maximum(0.0, sp_med.values - sp_iqr_lo.values), np.maximum(0.0, sp_iqr_hi.values - sp_med.values)])
    axes[2].barh(y, sp_med.values, xerr=xerr, color=colors_c, capsize=3)
    axes[2].axvline(1.0, color="black", linestyle="--", linewidth=1.2, label="AM = PM (1.0)")
    axes[2].set_yticks(y)
    axes[2].set_yticklabels([])
    axes[2].set_xscale("log")
    axes[2].set_title("C. SHARE 2012 SpecTIR AM vs. PM Shadow Ratio\n(6 Emmett Target Sites, 9x9 Window)", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("Median AM / PM Target Peak Ratio (log scale)")
    axes[2].grid(axis="x", which="both", alpha=0.3)
    axes[2].legend(loc="lower right", fontsize=8)

    fig.suptitle("Phase 1 Concept 1A: Illumination Invariance vs. Target-Polarity Stability", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_png = RESULTS_DIR / "concept1a_invariance_vs_polarity.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print("Saved Concept 1A figure:", out_png)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Running Concept 1A-1: IMGS-723 Lab 1 sun/shadow paired evaluation...")
    df_lab1 = eval_lab1_paired()
    print("Running Concept 1A-2: HLSS30 target-polarity check...")
    df_hls = eval_hlss30_polarity()
    print("Running Concept 1A-3: SHARE 2012 AM (1706) vs PM (1857) Emmett target stability...")
    _, df_spectir_piv = eval_spectir_am_vs_pm()
    plot_summary(df_lab1, df_hls, df_spectir_piv)
    print("Concept 1A complete.")


if __name__ == "__main__":
    main()
