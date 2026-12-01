"""
eval_stratified_pcd.py
======================
Evaluates center-pixel subpixel target detection sensitivity (P_D at 5% FAR,
ROC-AUC, and normalized signal-to-background shift) across the 4 land-cover
strata (Cropland, Forest, Wetland, Developed) in HLST_Rochesterv2.h5
(/STRATIFIED_CHIP_BENCHMARK).
"""

from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics import compute_metrics_from_heights, get_device
import SpecComplexTorch as sc


MASTER_H5_PATH = Path(r"C:\satelliteImagery\HLST30\HLST_Rochesterv2.h5")
RESULTS_DIR = Path(__file__).resolve().parent / "results"
MIXTURE_FRACTIONS = [0.05, 0.15, 0.25, 0.35, 0.45]


def _roc_auc_and_pd_at_far(bg_vals, tgt_vals, far=0.05):
    """
    Computes directional (higher = target) and magnitude (|z|) ROC-AUC and P_D
    at a fixed false alarm rate against the empirical baseline distribution.
    """
    bg = bg_vals[np.isfinite(bg_vals)]
    tg = tgt_vals[np.isfinite(tgt_vals)]
    if len(bg) < 10 or len(tg) < 10:
        return np.nan, np.nan, np.nan

    # Positive-tail detection (standard spectral complexity assumption: target > baseline)
    thresh_hi = np.quantile(bg, 1.0 - far)
    pd_hi = float(np.mean(tg > thresh_hi))

    # Mann-Whitney U for exact directional AUC: P(tgt > bg) + 0.5 P(tgt == bg)
    # Vectorized via sorting for speed
    combined = np.concatenate([bg, tg])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(combined) + 1)
    # Handle ties via average rank
    _, inv, counts = np.unique(combined, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sum_ranks = np.bincount(inv, weights=ranks)
        ranks = (sum_ranks / counts)[inv]
    r_tg = ranks[len(bg):]
    n_bg, n_tg = float(len(bg)), float(len(tg))
    auc_pos = float((np.sum(r_tg) - n_tg * (n_tg + 1.0) / 2.0) / (n_bg * n_tg))

    # Median shift in units of baseline std (positive => target increases metric)
    bg_std = float(np.std(bg))
    z_shift = float((np.median(tg) - np.median(bg)) / bg_std) if bg_std > 1e-12 else np.nan
    return auc_pos, pd_hi, z_shift


def _extract_batch_heights(windows_bcn, num_endmembers=9, unit_normalize=False, chunk_size=30000):
    """Runs GPU-batched MaxD-OSP Cholesky directly on (B, C, N) windows."""
    device = get_device()
    t = torch.from_numpy(np.ascontiguousarray(windows_bcn)).to(device=device, dtype=torch.float32)
    B, C, N = t.shape

    mean_norm = torch.linalg.vector_norm(t.mean(dim=2), dim=1).cpu().numpy()
    if unit_normalize:
        pnorm = torch.linalg.vector_norm(t, dim=1, keepdim=True)
        t = t / torch.clamp(pnorm, min=1e-12)

    h_all = torch.empty((B, num_endmembers), dtype=torch.float32, device=device)
    v_all = torch.empty((B, num_endmembers), dtype=torch.float32, device=device)
    for s in range(0, B, chunk_size):
        e = min(s + chunk_size, B)
        _, v_c, h_c = sc.maximumDistance_cholesky_torch(t[s:e], num_endmembers, return_heights=True)
        h_all[s:e] = h_c
        v_all[s:e] = v_c
    return h_all.cpu().numpy(), v_all.cpu().numpy(), mean_norm


def run():
    if not MASTER_H5_PATH.exists():
        raise FileNotFoundError(f"Master H5 not found: {MASTER_H5_PATH}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with h5py.File(MASTER_H5_PATH, "r") as f:
        grp = f["STRATIFIED_CHIP_BENCHMARK"]
        s30_ds = grp["BASELINE_CHIPS/HLSS30"]
        s30_cm_ds = grp["BASELINE_CHIPS/HLSS30_common_mask"]
        scale = float(s30_ds.attrs.get("scale_factor", 10000.0))
        fill_val = int(s30_ds.attrs.get("_FillValue", -9999))

        s30_raw = s30_ds[:]  # (4, T, C, 13, 13)
        s30_cm = s30_cm_ds[:]  # (4, T, 13, 13)
        target_s2 = grp["METADATA/target_spectra_s2"][:].astype(np.float32)  # (22, 10)
        patch_ids = [p.decode() if isinstance(p, bytes) else str(p) for p in grp["METADATA"].attrs["patch_ids"]]
        offsets = grp["METADATA"].attrs["injected_offsets"]  # [(4,4), (4,8), (8,4), (8,8)]

    n_strata, n_frames, n_bands, H, W = s30_raw.shape
    n_targets = target_s2.shape[0]
    summary_rows = []

    for s_idx in range(n_strata):
        stratum = patch_ids[s_idx]
        clear_mask = np.all(s30_cm[s_idx] == 1, axis=(1, 2)) & np.all(s30_raw[s_idx] != fill_val, axis=(1, 2, 3))
        sr = (s30_raw[s_idx, clear_mask].astype(np.float32) / scale)  # (T_clear, C, 13, 13)

        # Extract the 4 decoupled 3x3 tiles centered at injected_offsets -> (T_clear * 4, C, 9)
        bg_tiles = []
        for r0, c0 in offsets:
            tile = sr[:, :, r0 - 1 : r0 + 2, c0 - 1 : c0 + 2]  # (T_clear, C, 3, 3)
            bg_tiles.append(tile.reshape(tile.shape[0], n_bands, 9))
        bg_windows = np.concatenate(bg_tiles, axis=0)  # (N_bg, C, 9)

        # Filter out any non-physical negative/NaN pixels
        valid_bg = np.all(np.isfinite(bg_windows) & (bg_windows >= -0.05) & (bg_windows <= 1.5), axis=(1, 2))
        bg_windows = bg_windows[valid_bg]
        n_bg = bg_windows.shape[0]

        h_bg, v_bg, mu_bg = _extract_batch_heights(bg_windows, num_endmembers=9, unit_normalize=False)
        sh_bg, sv_bg, _ = _extract_batch_heights(bg_windows, num_endmembers=9, unit_normalize=True)
        tau_hl = 0.005 * np.sqrt(n_bands)
        m_bg = compute_metrics_from_heights(
            h_bg, v_bg, mu_bg, bands=n_bands, sphere_heights=sh_bg, sphere_volumes=sv_bg, noise_tau=tau_hl
        )
        m_bg["h1"] = h_bg[:, 1]

        # Build injected windows for all (target x fraction): center pixel is index 4 in flattened 3x3
        for frac in MIXTURE_FRACTIONS:
            # Broadcast over all 22 targets and all valid bg windows
            inj_list = []
            for t_idx in range(n_targets):
                w_inj = bg_windows.copy()
                w_inj[:, :, 4] = (1.0 - frac) * w_inj[:, :, 4] + frac * target_s2[t_idx][None, :]
                inj_list.append(w_inj)
            inj_windows = np.concatenate(inj_list, axis=0)  # (22 * N_bg, C, 9)

            h_inj, v_inj, mu_inj = _extract_batch_heights(inj_windows, num_endmembers=9, unit_normalize=False)
            sh_inj, sv_inj, _ = _extract_batch_heights(inj_windows, num_endmembers=9, unit_normalize=True)
            m_inj = compute_metrics_from_heights(
                h_inj, v_inj, mu_inj, bands=n_bands, sphere_heights=sh_inj, sphere_volumes=sv_inj, noise_tau=tau_hl
            )
            m_inj["h1"] = h_inj[:, 1]

            for m_name in m_bg.keys():
                auc, pd_5, z_shift = _roc_auc_and_pd_at_far(m_bg[m_name], m_inj[m_name], far=0.05)
                summary_rows.append({
                    "stratum": stratum,
                    "fraction": frac,
                    "metric": m_name,
                    "n_bg": n_bg,
                    "n_inj": len(inj_windows),
                    "auc_pos": auc,
                    "pd_at_5pct_far": pd_5,
                    "median_z_shift": z_shift,
                    "bg_median": float(np.nanmedian(m_bg[m_name])),
                    "inj_median": float(np.nanmedian(m_inj[m_name])),
                })

    df_res = pd.DataFrame(summary_rows)
    df_res.to_csv(RESULTS_DIR / "stratified_pcd_results.csv", index=False)

    # Generate comparison figure across the 4 strata (mean AUC and P_D across fractions)
    focus_metrics = [
        "maxVol", "V_3D", "SCR_lat_j2", "DRR_1_sum", "DRR_1_mean",
        "DRR_2_sum", "DRR_2_mean", "BN_Total_L2", "Sphere_maxVol", "Sphere_Total_L2"
    ]
    sub = df_res[df_res["metric"].isin(focus_metrics)]
    piv_auc = sub.groupby(["stratum", "metric"])["auc_pos"].mean().unstack("metric")[focus_metrics]
    piv_pd = sub.groupby(["stratum", "metric"])["pd_at_5pct_far"].mean().unstack("metric")[focus_metrics]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    strata_order = ["CROPLAND", "DEVELOPED", "TREE COVER", "WETLAND"]
    piv_auc = piv_auc.loc[strata_order]
    piv_pd = piv_pd.loc[strata_order]

    piv_auc.plot(kind="bar", ax=axes[0], width=0.82)
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1.0, label="Random Chance (0.5)")
    axes[0].set_title("Mean Directional ROC-AUC Across Mixture Fractions (5% - 45%)")
    axes[0].set_ylabel("ROC-AUC (Higher = Better)")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.5, ncol=2)

    piv_pd.plot(kind="bar", ax=axes[1], width=0.82, legend=False)
    axes[1].axhline(0.05, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_title("Mean Center-Pixel Detection P_D at 5% FAR (5% - 45%)")
    axes[1].set_ylabel("P_D at 5% FAR")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("HLSS30 Stratified Chip Benchmark: Subpixel Target Detection Sensitivity", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "stratified_pcd_comparison.png", dpi=200)
    plt.close(fig)

    print("Stratified P_CD evaluation complete. Results saved to:", RESULTS_DIR)
    return df_res


if __name__ == "__main__":
    run()
