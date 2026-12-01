"""
eval_synthetic_invariance.py
============================
Controlled radiative-transfer and noise-floor stress test isolating the exact
mathematical properties of each spectral complexity metric under:
  1. Pure multiplicative irradiance scaling (gamma in [0.05, 1.0]), noise-free
  2. Multiplicative irradiance scaling + realistic Gaussian detector noise
  3. Multiplicative scaling + additive path radiance + Rayleigh skylight tilt
across 4 canonical 3x3 scene geometries:
  - S1_Uniform: single homogeneous material
  - S2_IllumGrad: single material with local illumination gradient (furrows/slope)
  - S3_TwoMat_Target: uniform background + 25% center-pixel target mixture
  - S4_ThreeMat_Canopy: 3 distinct endmembers (vegetation + soil + target)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics import compute_metrics_from_heights, get_device
import SpecComplexTorch as sc


RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _build_canonical_reflectances(n_bands=100, seed=42):
    """Creates smooth, physically realistic VNIR reflectance endmembers."""
    wl = np.linspace(400.0, 1000.0, n_bands)
    # Healthy vegetation (red-edge + NIR plateau)
    veg = 0.05 + 0.03 * np.exp(-((wl - 550.0) / 40.0) ** 2) + 0.42 / (1.0 + np.exp(-(wl - 705.0) / 12.0))
    # Bare soil (monotonic positive slope)
    soil = 0.08 + 0.22 * (wl - 400.0) / 600.0
    # Synthetic blue/red-absorbing target (e.g. painted roof / tarp)
    tgt = 0.10 + 0.35 * np.exp(-((wl - 620.0) / 55.0) ** 2) + 0.08 * (wl - 400.0) / 600.0
    return wl, veg.astype(np.float32), soil.astype(np.float32), tgt.astype(np.float32)


def _generate_scenarios(wl, veg, soil, tgt):
    """Generates noiseless 3x3 reflectance tiles (C, 9) for the 4 canonical geometries."""
    C = len(wl)
    # S1: Uniform soil
    s1 = np.repeat(soil[:, None], 9, axis=1)

    # S2: Single material (soil) with strong illumination/slope gradient [0.4 .. 1.0]
    gammas_grad = np.linspace(0.45, 1.0, 9, dtype=np.float32)[None, :]
    s2 = soil[:, None] * gammas_grad

    # S3: Uniform soil + 25% target at center pixel (idx 4)
    s3 = np.repeat(soil[:, None], 9, axis=1)
    s3[:, 4] = 0.75 * soil + 0.25 * tgt

    # S4: 3-material canopy (mixtures of veg, soil, and 25% target at center)
    rng = np.random.default_rng(123)
    w_veg = rng.uniform(0.5, 0.9, size=9).astype(np.float32)
    s4 = veg[:, None] * w_veg[None, :] + soil[:, None] * (1.0 - w_veg[None, :])
    s4[:, 4] = 0.50 * veg + 0.25 * soil + 0.25 * tgt

    return {
        "S1_Uniform": s1,
        "S2_IllumGrad": s2,
        "S3_TwoMat_Target": s3,
        "S4_ThreeMat_Canopy": s4,
    }


def _eval_windows_batch(windows_bcn, noise_tau):
    device = get_device()
    t = torch.from_numpy(np.ascontiguousarray(windows_bcn)).to(device=device, dtype=torch.float32)
    B, C, N = t.shape
    mean_norm = torch.linalg.vector_norm(t.mean(dim=2), dim=1).cpu().numpy()

    _, v_raw, h_raw = sc.maximumDistance_cholesky_torch(t, 9, return_heights=True)
    pnorm = torch.linalg.vector_norm(t, dim=1, keepdim=True)
    t_sph = t / torch.clamp(pnorm, min=1e-12)
    _, v_sph, h_sph = sc.maximumDistance_cholesky_torch(t_sph, 9, return_heights=True)

    return compute_metrics_from_heights(
        h_raw.cpu().numpy(),
        v_raw.cpu().numpy(),
        mean_norm,
        bands=C,
        sphere_heights=h_sph.cpu().numpy(),
        sphere_volumes=v_sph.cpu().numpy(),
        noise_tau=noise_tau,
    )


def run(n_mc=200):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    wl, veg, soil, tgt = _build_canonical_reflectances(n_bands=100)
    C = len(wl)
    scenarios = _generate_scenarios(wl, veg, soil, tgt)
    gammas = [1.0, 0.5, 0.25, 0.10, 0.05]
    sigma_n = 0.003
    tau = sigma_n * np.sqrt(C)

    # Rayleigh-like skylight tilt (bluer in shadow) and smooth additive path radiance
    sky_tilt = (400.0 / wl) ** 1.5
    sky_tilt = (sky_tilt / np.mean(sky_tilt)).astype(np.float32)[:, None]
    path_rad = (0.04 * (400.0 / wl) ** 2.0).astype(np.float32)[:, None]

    rng = np.random.default_rng(2026)
    rows = []

    for regime in ["Noiseless_Scale", "Noisy_Scale", "Shadow_Tilt_Plus_PathRad"]:
        for sc_name, base_tile in scenarios.items():
            for g in gammas:
                if regime == "Noiseless_Scale":
                    batch = (base_tile * g)[None, :, :]  # (1, C, 9)
                elif regime == "Noisy_Scale":
                    noise = rng.normal(0.0, sigma_n, size=(n_mc, C, 9)).astype(np.float32)
                    batch = (base_tile * g)[None, :, :] + noise
                else:
                    # Mix direct solar (g) with diffuse blue-rich sky (0.05) + path radiance + noise
                    illum = g * 1.0 + 0.05 * sky_tilt
                    noise = rng.normal(0.0, sigma_n, size=(n_mc, C, 9)).astype(np.float32)
                    batch = base_tile[None, :, :] * illum[None, :, :] + path_rad[None, :, :] + noise

                metrics = _eval_windows_batch(batch, noise_tau=tau)
                for m_name, vals in metrics.items():
                    rows.append({
                        "regime": regime,
                        "scenario": sc_name,
                        "gamma": g,
                        "metric": m_name,
                        "median": float(np.nanmedian(vals)),
                        "iqr": float(np.nanpercentile(vals, 75) - np.nanpercentile(vals, 25)) if len(vals) > 1 else 0.0,
                    })

    df_syn = pd.DataFrame(rows)
    df_syn.to_csv(RESULTS_DIR / "synthetic_invariance_results.csv", index=False)

    # Diagnostic Figure: Metric trajectories vs illumination scale gamma (Noisy_Scale regime)
    plot_metrics = ["maxVol", "SCR_lat_j2", "DRR_1_mean", "DRR_2_mean", "BN_Total_L2", "Sphere_Total_L2"]
    sub = df_syn[(df_syn["regime"] == "Noisy_Scale") & (df_syn["metric"].isin(plot_metrics))]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
    sc_styles = {
        "S1_Uniform": ("#7f7f7f", "--", "S1: Uniform Soil (Noise Only)"),
        "S2_IllumGrad": ("#ff7f0e", "-.", "S2: Pure Illum Gradient (1 Mat)"),
        "S3_TwoMat_Target": ("#d62728", "-", "S3: 25% Target in Soil (2 Mat)"),
        "S4_ThreeMat_Canopy": ("#2ca02c", "-", "S4: 3-Mat Canopy + Target"),
    }
    for ax, m_name in zip(axes.flat, plot_metrics):
        msub = sub[sub["metric"] == m_name]
        for sc_name, (col, ls, lbl) in sc_styles.items():
            ss = msub[msub["scenario"] == sc_name].sort_values("gamma")
            ax.plot(ss["gamma"], ss["median"], color=col, linestyle=ls, marker="o", linewidth=2, label=lbl)
        ax.set_xscale("log")
        if m_name in ("maxVol", "DRR_1_mean", "DRR_2_mean"):
            ax.set_yscale("log")
        ax.invert_xaxis()
        ax.set_title(m_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Illumination Scale gamma (1.0 -> 0.05)")
        ax.grid(True, which="both", alpha=0.3)

    axes.flat[0].legend(fontsize=8, loc="best")
    fig.suptitle("Controlled Illumination & Noise Stress Test (sigma_n = 0.003, 100 bands)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "synthetic_invariance_curves.png", dpi=200)
    plt.close(fig)

    print("Synthetic invariance evaluation complete. Results saved to:", RESULTS_DIR)
    return df_syn


if __name__ == "__main__":
    run()
