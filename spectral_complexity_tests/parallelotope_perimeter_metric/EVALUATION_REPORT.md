# Evaluation of the Illumination-Invariant Parallelotope Perimeter Metric

**Target Directory:** `spectral_complexity_tests/parallelotope_perimeter_metric/`  
**Reference Concept:** `advisor_memo_illumination_invariant_spectral_complexity.md` (Conversation: *Parallelotope Perimeter Metric*)  
**Core Codebase:** `SpecComplexTorch.py` (`maximumDistance_cholesky_torch`, `calculate_3d_equivalent_volume`)

---

## Executive Verdict

Evaluating both the memo's lateral-over-$h_1$ formulations (`SCR`, `Omega_chromatic`, `ln V_adaptive`) and the **reciprocal Dominant-to-Residual Ratio (`DRR`)** motivated by the shadow-persistent edge structure observed in Lab 1 reveals a decisive geometric separation:

1. **Memo Ratio `SCR = sum(h2:) / h1` (and `SCR_memo_j3`, `Omega_chromatic`, `ln V_adaptive`)**:
   - **Inverts material-transition and target contrast**: Because $\mathbf{v}_1 = \mathbf{e}_{\max} - \mathbf{e}_{\min}$ captures the primary 2-material contrast across an object edge (or subpixel target), `SCR` drops to its lowest values (`0.22–1.76`) at material boundaries and spikes to its highest values (`3.27–5.47`) on uniform, noise-dominated backgrounds. On `HLSS30` (`STRATIFIED_CHIP_BENCHMARK`), this yields sub-chance directional `ROC-AUC` (`0.22–0.39` for `SCR_memo_j3` at $45\%$ mixture).
   - **Indexing & dimensional bugs**: Literal $\sum_{j=3}^K h_j / h_1$ omits $h_2$ (`heights[:, 2]`, the first lateral departure from $\mathbf{e}_3$). $\Omega_{\text{chromatic}} = (\prod_{j=2}^{k-1} h_j)/h_1$ has units $\rho^{k-3}$ and scales as $\gamma^{k-3}$ for $k \neq 4$. $\ln V_{\text{adaptive}}$ retains $\ln V_3 \propto 3\ln\gamma$ and is not scale-invariant.

2. **Reciprocal Formulation `DRR` (Dominant-to-Residual Ratio: `DRR_sum` vs. `DRR_mean`)**:
   - **Why the pattern in `SCR` persisted in shadow**: The trailing orthogonal heights ($h_2 \dots h_8$ or $h_3 \dots h_8$) act as a **self-referential local residual/noise estimator** inside each $3\times 3$ tile, scaling down in cast shadows as photon shot noise and micro-texture decrease (`mean(h3:)` drops from `~0.16–0.21` in sun to `~0.07–0.08` in shadow on Lab 1).
   - **Without division by endmember count (`DRR_1_sum = h1 / sum(h2:)`, `DRR_2_sum = ||h1:2||_2 / sum(h3:)`) vs. `DRR_mean`**:
     - When `K` is fixed (`K = 9` on $3\times 3$ tiles), `DRR_p_sum` and `DRR_p_mean` differ strictly by the constant $(K - 1 - p)$, so all sunlit/shadow ratios, `ROC-AUC`, $P_D$@5%FAR, Z-shifts, and log-scale spatial maps (`lab1_drr_zoom_comparison.png`) are **mathematically identical** (`DRR_1_sum = 1 / SCR_lat_j2`).
     - When `K` varies (e.g., $5\times 5$ tiles with `K=9` vs `K=25`), `DRR_2_sum` on `lawn_red_sun` drops from `2.514` (`K=9`) to `0.840` (`K=25`) because summing 22 tail heights inflates the denominator, whereas `DRR_2_mean` stays on a consistent per-dimension residual scale (`15.08` vs `18.49`).
   - **Endmember Extraction Stopping Criterion**:
     - `extract_tile_heights` (calling `maximumDistance_cholesky_torch`) uses **no physical stopping criterion**: it extracts a fixed `num_endmembers = min(9, tile_size * tile_size)` (`K=9` for $3\times 3$ tiles: 1 origin + 8 heights $h_1 \dots h_8$), stopping early only on numerical underflow ($h_k \le 10^{-12}$). By contrast, `calculate_3d_equivalent_volume` (`V_3D`) truncates post-hoc at $h_m \ge 0.01\sqrt{C}$, and `estimate_effective_dimensionality_torch` truncates at $h_k > \kappa \sigma_n \sqrt{C - k + 1}$. Crucially, `DRR` requires keeping the full un-truncated tail in the denominator; applying `V_3D`'s $0.01\sqrt{C}$ (`0.170` on Lab 1) cutoff would zero out all shadowed tail heights (`~0.07–0.08`).
   - **Inverting `SCR` into `DRR` recovers the desired edge-highlight / dark-interior heatmap in BOTH sun and shadow**: On Lab 1, `maxVol` collapses below the sunlit lawn baseline (`0.0658`) on the shadowed red (`0.0368`) and blue (`0.0301`) panel edges, causing shadowed targets to disappear. `DRR_2_mean` (`5.10`, `4.39`) and `DRR_2_sum` (`0.850`, `0.731`) keep both shadowed panel edges cleanly above both shadowed lawn (`1.85` / `0.308`) and sunlit lawn (`2.54` / `0.423`), reducing the full-scene sun/shadow median ratio from `7.51` (`maxVol`) to `1.48` (`DRR_2`).
   - **Stronger $P_D$@5%FAR on `HLSS30`**: At $45\%$ target mixture, both `DRR_2_sum` and `DRR_2_mean` achieve identical $P_D$@5%FAR of `0.184` (Cropland), `0.190` (Developed), `0.354` (Tree Cover), and `0.487` (Wetland)—roughly **$2\times$ `maxVol`** (`0.096, 0.188, 0.188, 0.221`) on Cropland, Forest, and Wetland without an external $\sigma_{\text{noise}}$ parameter.

3. **Remaining Physical Limitations of `DRR` (and Complementary Alternatives)**:
   - **Pure illumination / shadow edges**: Because $h_1$ responds to any rank-1 magnitude jump, `DRR_2` spikes on pure cast-shadow edges over uniform grass (`shadow_edge_lawn = 19.94`, matching `lawn_red_sun_edge = 20.20`). By contrast, `Unit-Sphere MaxD Total` ($\hat{\mathbf{x}}_i = \mathbf{x}_i / \|\mathbf{x}_i\|_2$) suppresses the shadow-edge stripe (`0.38`).
   - **Local-SNR scaling vs. strict invariance**: Under fixed detector read noise, `DRR` scales with local SNR rather than remaining strictly constant under $10\times$ irradiance attenuation (`lawn_red_sun_edge = 20.20` vs. `lawn_red_shad_edge = 5.10`, a `3.96x` drop vs. `33.6x` in `maxVol`). Meanwhile, `BN_Total_L2` ($\|\mathbf{h}\|_2 / \|\bar{\mathbf{x}}\|_2$) achieves exact multiplicative invariance in the signal-dominated regime and the highest `HLSS30` `ROC-AUC` (`0.74–0.82` at $45\%$).

---

## 1. Suite 1: RIT IMGS-723 Airborne HSI (Multi-Pixel Targets, PSF Blur, Sun/Shadow & Rooftop Reference)

Evaluated on `2017-08-01_14-28-56_000011__061158-066258_radiance_fwd_proj_subset` ($234 \times 340 \times 372$) in raw calibrated radiance, full-band ELM reflectance, and high-SNR ELM reflectance (`430–900 nm`, 288 bands). In this airborne sensor, the calibration panels span multiple pixels, and the wide optical PSF blurs object boundaries so transition edges appear across adjacent $3\times 3$ windows. The rooftop panels (`(83, 275)` red, `(83, 267)` blue) provide sunlit reference spectra in a cluttered manmade background without surrounding vegetation adjacency.

### ROI Values (`ELM_REFL_GOOD`, 430–900 nm)

| ROI (`3x3`) | `maxVol` | `SCR_lat_j2` | `DRR_1_mean` | `DRR_2_mean` | `BN_Total_L2` | `Sphere_Total_L2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sun_lawn_pure` (133, 50) | 0.0658 | 3.272 | 2.140 | 2.536 | 0.139 | 0.117 |
| `shad_lawn_pure` (160, 48) | 0.0077 | 5.466 | 1.281 | 1.847 | 0.629 | 0.610 |
| `shadow_edge_lawn` (150, 50) | 0.2892 | 0.391 | 17.883 | 19.940 | 1.669 | 0.384 |
| `lawn_red_sun_ctr` (139, 55) | 0.2965 | 1.899 | 3.686 | 4.262 | 0.138 | 0.088 |
| `lawn_red_sun_edge` (141, 55) | 1.2373 | 0.375 | 18.684 | 20.202 | 0.634 | 0.302 |
| `lawn_red_shad_ctr` (161, 57) | 0.0184 | 3.020 | 2.318 | 2.738 | 0.470 | 0.404 |
| **`lawn_red_shad_edge`** (163, 57) | **0.0368** | 1.488 | **4.705** | **5.098** | 0.979 | 0.771 |
| `lawn_blue_sun_ctr` (138, 64) | 0.0958 | 3.074 | 2.277 | 2.692 | 0.153 | 0.146 |
| `lawn_blue_sun_edge` (140, 64) | 0.5462 | 1.592 | 4.396 | 6.339 | 0.303 | 0.243 |
| `lawn_blue_shad_ctr` (160, 65) | 0.0132 | 3.644 | 1.921 | 2.339 | 0.645 | 0.594 |
| **`lawn_blue_shad_edge`** (162, 65) | **0.0301** | 1.755 | **3.990** | **4.388** | 1.167 | 1.081 |
| `roof_red_ctr` (83, 275) | 0.4801 | 0.785 | 8.914 | 9.317 | 0.206 | 0.148 |
| `roof_red_edge` (85, 275) | 1.5667 | 0.224 | 31.211 | 33.520 | 1.326 | 0.251 |
| `roof_blue_ctr` (83, 267) | 0.2070 | 1.175 | 5.959 | 6.421 | 0.228 | 0.197 |
| `roof_blue_edge` (85, 267) | 0.4883 | 0.490 | 14.272 | 15.531 | 1.148 | 0.427 |

### Full-Scene Sunlit vs. Shadow Medians (`ELM_REFL_GOOD`)
* `maxVol`: sunlit median `0.1092`, shadow median `0.0145`, ratio **`7.514`**
* `SCR_lat_j2`: sunlit median `2.1494`, shadow median `3.2646`, ratio **`0.658`**
* `DRR_1_mean`: sunlit median `3.2567`, shadow median `2.1442`, ratio **`1.519`**
* `DRR_2_mean`: sunlit median `3.9328`, shadow median `2.6564`, ratio **`1.481`**
* `BN_Total_L2`: sunlit median `0.1929`, shadow median `0.6787`, ratio **`0.284`**
* `Sphere_Total_L2`: sunlit median `0.1424`, shadow median `0.5751`, ratio **`0.248`**

Visual comparisons in [lab1_spatial_maps.png](file:///f:/Resilio/IMGS%20890%20Research/Spectral-Complexity-dev/spectral_complexity_tests/parallelotope_perimeter_metric/results/lab1_spatial_maps.png) and [lab1_drr_zoom_comparison.png](file:///f:/Resilio/IMGS%20890%20Research/Spectral-Complexity-dev/spectral_complexity_tests/parallelotope_perimeter_metric/results/lab1_drr_zoom_comparison.png) confirm that `DRR_1` and `DRR_2` match `maxVol`'s edge-ring / dark-interior morphology on sunlit lawn and cluttered rooftop panels while restoring the shadowed lawn panel boundaries.

---

## 2. Suite 2: `HLSS30` Stratified Land-Cover Benchmark (`STRATIFIED_CHIP_BENCHMARK`)

Evaluated across all clear $13 \times 13$ Sentinel-2 frames (`CROPLAND`: 240, `TREE COVER`: 247, `WETLAND`: 241, `DEVELOPED`: 329), 4 decoupled $3 \times 3$ tiles per frame, 22 USGS `splib07` target spectra, and $f \in \{0.05, 0.15, 0.25, 0.35, 0.45\}$.

### Mean Directional ROC-AUC & $P_D$@5%FAR (Mean Over 5%–45%, and at 45%)

| Metric | Cropland AUC (Mean / 45%) | Developed AUC (Mean / 45%) | Forest AUC (Mean / 45%) | Wetland AUC (Mean / 45%) | $P_D$@5%FAR at 45% (C / D / F / W) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `maxVol` (Baseline) | 0.642 / 0.739 | **0.707 / 0.837** | 0.654 / 0.748 | 0.687 / 0.781 | 0.096 / 0.188 / 0.188 / 0.221 |
| `V_3D` (Baseline) | 0.631 / 0.703 | 0.706 / 0.812 | 0.635 / 0.701 | 0.657 / 0.726 | 0.120 / 0.180 / 0.182 / 0.174 |
| `SCR_memo_j3` ($\sum_{j\ge 3} h_j / h_1$) | 0.435 / 0.330 | 0.493 / 0.391 | 0.411 / 0.301 | 0.334 / 0.216 | 0.012 / 0.022 / 0.012 / 0.009 |
| `SCR_lat_j2` ($\sum_{j\ge 2} h_j / h_1$) | 0.459 / 0.374 | 0.547 / 0.502 | 0.455 / 0.365 | 0.376 / 0.276 | 0.029 / 0.015 / 0.040 / 0.034 |
| `DRR_1_mean` ($h_1 / \overline{h_{2:}}$) | 0.542 / 0.626 | 0.453 / 0.498 | 0.546 / 0.635 | 0.624 / 0.724 | 0.193 / 0.131 / 0.268 / 0.418 |
| **`DRR_2_mean`** ($\|\mathbf{h}_{1:2}\|_2 / \overline{h_{3:}}$) | 0.570 / 0.682 | 0.512 / 0.626 | 0.599 / 0.716 | 0.681 / 0.804 | **0.184 / 0.190 / 0.354 / 0.487** |
| **`DRR_3_mean`** ($\|\mathbf{h}_{1:3}\|_2 / \overline{h_{4:}}$) | 0.587 / 0.701 | 0.541 / 0.667 | 0.617 / 0.739 | 0.690 / **0.819** | **0.183 / 0.197 / 0.319 / 0.466** |
| **`BN_Total_L2`** ($\|\mathbf{h}\|_2 / \|\bar{\mathbf{x}}\|_2$) | 0.633 / **0.744** | 0.621 / 0.754 | 0.650 / **0.762** | **0.696 / 0.818** | 0.106 / 0.159 / 0.155 / 0.192 |
| `Sphere_Total_L2` (Unit-Sphere) | 0.629 / 0.732 | 0.571 / 0.653 | 0.647 / 0.742 | 0.673 / 0.780 | 0.112 / 0.128 / 0.100 / 0.163 |

---

## 3. Suite 3: Controlled Radiative-Transfer & Noise Stress Test

Under **noisy multiplicative scaling** ($\sigma_n = 0.003$, 100 bands, $\gamma = 1.0 \to 0.1$):
* `DRR_1_mean` and `DRR_2_mean` remain strictly flat on `S1_Uniform` (`1.31 -> 1.31` and `1.85 -> 1.86`) while keeping `S3_TwoMat_Target` and `S4_ThreeMat_Canopy` well above the uniform floor down to $\gamma \approx 0.25$, scaling smoothly with local SNR (`23.93 -> 3.09` on `S4` for `DRR_2_mean`).
* `BN_Total_L2` preserves exact scale invariance (`0.298733` at both $\gamma = 1.0$ and $0.1$ noiselessly), and `Sphere_Total_L2` zeroes out `S2_IllumGrad` (`1.5e-7` noiselessly) to reject pure illumination/shadow edges.

---

## 4. Scientific Synthesis & Next Steps

1. **Formalize `DRR` as a Self-Referential Orthogonal Subspace F-Ratio**: Rather than viewing `sum(h2:)` as lateral chromatic diversity, recognize `mean(h_{p+1:})` as an **illumination-adaptive local noise/clutter floor** (paralleling HFC/NWHFC and scree-tail eigenvalue normalization). The reciprocal `DRR_p = ||h_{1:p}||_2 / mean(h_{p+1:})` directly explains why the spatial pattern persisted in shadow in `lab1_spatial_maps.png`.
2. **Mitigate Pure Shadow Edges**: `DRR` still triggers on 1-material cast-shadow boundaries (`shadow_edge_lawn = 19.94`). Gating or weighting `DRR` with a spectral-angle / unit-sphere term (e.g., `Sphere_Total_L2` or SAM cosine dispersion) will suppress 1-material shadow edges while preserving shadowed material boundaries.
3. **Evaluate Adaptive Rank $p$**: On `HLSS30`, `DRR_2` and `DRR_3` consistently outperform `DRR_1` across all four land-cover strata (`+0.05` to `+0.08` AUC), confirming that a 2D or 3D leading signal subspace over the trailing noise floor captures multi-endmember transitions better than $h_1$ alone.
