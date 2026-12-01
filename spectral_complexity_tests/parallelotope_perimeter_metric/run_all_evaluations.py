"""
run_all_evaluations.py
======================
Single IDE-friendly entry point executing all three empirical and theoretical
evaluation suites for the illumination-invariant parallelotope perimeter metric:
  1. RIT IMGS-723 Lab 1 Airborne HSI Sun vs. Shadow Evaluation
  2. HLSS30 Stratified Land-Cover Chip Subpixel Target Benchmark (P_CD, tgt)
  3. Controlled Synthetic Radiative-Transfer & Noise-Floor Stress Test
"""

import eval_lab1_illumination
import eval_stratified_pcd
import eval_synthetic_invariance


def main():
    print("=" * 72)
    print("1/3 Running Lab 1 Airborne HSI Illumination Invariance Evaluation...")
    print("=" * 72)
    df_roi, df_pairs, df_dist = eval_lab1_illumination.run()

    print("\n--- Lab 1 ELM_REFL_GOOD (430-900 nm) Paired Sunlit/Shadow Ratios ---")
    sub_p = df_pairs[df_pairs["mode"] == "ELM_REFL_GOOD"]
    cols = [
        "group", "pair", "maxVol_ratio", "V_3D_ratio", "SCR_lat_j2_ratio",
        "DRR_1_sum_ratio", "DRR_1_mean_ratio", "DRR_2_sum_ratio", "DRR_2_mean_ratio", "BN_Total_L2_ratio", "Sphere_Total_L2_ratio"
    ]
    print(sub_p[cols].to_string(index=False))

    print("\n" + "=" * 72)
    print("2/3 Running HLSS30 Stratified Land-Cover P_CD Benchmark...")
    print("=" * 72)
    df_pcd = eval_stratified_pcd.run()
    focus = ["maxVol", "V_3D", "SCR_lat_j2", "DRR_1_sum", "DRR_1_mean", "DRR_2_sum", "DRR_2_mean", "BN_Total_L2", "Sphere_Total_L2"]
    piv = df_pcd[df_pcd["metric"].isin(focus)].groupby(["stratum", "metric"])[["auc_pos", "pd_at_5pct_far", "median_z_shift"]].mean()
    print(piv.round(4).to_string())

    print("\n" + "=" * 72)
    print("3/3 Running Synthetic Radiative-Transfer & Noise Stress Test...")
    print("=" * 72)
    df_syn = eval_synthetic_invariance.run()
    sub_syn = df_syn[(df_syn["regime"] == "Noisy_Scale") & (df_syn["gamma"].isin([1.0, 0.1])) & (df_syn["metric"].isin(focus))]
    print(sub_syn.pivot(index=["metric", "scenario"], columns="gamma", values="median").round(4).to_string())


if __name__ == "__main__":
    main()
