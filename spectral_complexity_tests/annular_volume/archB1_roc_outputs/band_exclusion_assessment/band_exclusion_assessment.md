# HySpex Dual VNIR+SWIR Band-Exclusion Assessment (43 Evaluated Targets + Flat Calibration Panels)

**Dataset:** `HySpex_Ortho_Stack_10092025_ge18_1cm_3_01.h5` (487 native bands, 410.73–2500.00 nm, 1 cm GSD)  
**Scope:** All 19 identified targets (`T1–T9`, `L1–L5`, `BC1`, `BU1–BU4`), top 24 non-glint lead unknowns (`U1–U24`), flat calibration panels `P1_20pct` (`H5 2712, 566`) and `P2_80pct` (`H5 2733, 389`), and 200 clean background windows (100 Central Dirt + 100 Brush).  
**Supporting Artifacts:**
- Visual Montages: `sheet1a_known19_spectral_montage.png`, `sheet1b_unknown24_spectral_montage.png`, `sheet2_zoomed_artifact_shoulders.png`
- A/B Impact Chart & Tables: `ab_mask_impact_summary.png`, `ab_mask_comparison.csv`, `per_band_artifact_metrics.csv`

---

## 1. Exact Recommended Band-Exclusion Table (`Recommended_Clean`: 327 Retained / 160 Excluded)

Flat reference panels `P1_20pct` (unsaturated across the full spectrum) and `P2_80pct` (unsaturated outside 483–565 nm) expose six contaminated spectral intervals where atmospheric overcorrection horns, the VNIR/SWIR dual-detector splice, or low-SNR SWIR tail noise corrupt surface reflectance.

| # | Spectral Interval (nm) | Exact Native Band Indices (`0..486`) | Exact Wavelength Span (nm) | Bands Removed | Physical Cause | Visual & Calibration-Panel Evidence |
|---|---|---|---|---:|---|---|
| 1 | `< 425.0` | `0..4` | `410.73 – 422.36` | 5 | Blue VNIR detector edge (retained from `Current_416`) | `P1_20pct` is flat (`~0.181`, `SNR ~94`), but retaining standard `425 nm` cutoff preserves comparability with `Current_416`. |
| 2 | `922.0 – 988.0` | `176..190` | `922.41 – 985.35` | 15 | **H2O 940 nm overcorrection horn + VNIR/SWIR detector splice** | `P1_20pct` jumps `+33%` (`0.18 -> 0.24`) starting at `925 nm`, `P2_80pct` clips at `1.00` (`931–949 nm`), and both ramp downward across the `970–985 nm` splice before stabilizing flat at `990 nm`. |
| 3 | `1105.0 – 1170.0` | `214..226` | `1108.16 – 1169.57` | 13 | **H2O 1130 nm overcorrection horn** | `P1_20pct` rises from `0.18` (`1098 nm`) to `0.29` (`+60%` at `1125 nm`) and returns to baseline at `1170 nm`; `P2_80pct` clips at `1.00` across `1118–1154 nm`. All 43 objects show severe vertical spikes here. |
| 4 | `1305.0 – 1520.0` | `253..294` | `1307.73 – 1517.53` | 42 | **H2O 1400 nm band + both overcorrected shoulders** | Current `1340–1460 nm` mask leaves massive horns on both flanks: `P1_20pct` climbs from `0.18 -> 0.36` on the left (`1308–1340 nm`) and sits at `0.29` (`+60%`) on the right (`1461–1492 nm`), returning to baseline at `1518–1523 nm`. `P2_80pct` is clipped at `1.00` from `1338–1492 nm`. |
| 5 | `1755.0 – 2035.0` | `341..395` | `1758.03 – 2034.35` | 55 | **H2O 1900 nm band + both shoulders + CO2 2010 nm horn** | Current `1790–1960 nm` mask misses the left climb (`1758–1790 nm`, `P1: 0.18 -> 0.32`), the extreme right shoulder (`1962 nm`, `P1 = 0.49`, ~2.7x true reflectance), and a contiguous **CO2 2010 nm horn** (`1995–2034 nm`, `P1 -> 0.30`, `P2` clips at `1.00`), settling only at `2039 nm`. |
| 6 | `> 2350.0` | `457..486` | `2351.61 – 2500.00` | 30 | **Low-SNR SWIR tail & atmospheric noise blowup** | `P1_20pct` spatial SNR drops below `15` at `2352 nm` (`< 10` above `2408 nm`) and mean reflectance drifts upward (`0.21 -> 0.93`). All 43 objects exhibit severe red/blue noise fanning above `2350 nm`. |
| **Total** | — | **160 excluded** | **327 retained** | **160** | — | **Retains 327/487 clean bands (67.1% of native cube).** |

---

## 2. Distinction Between Artifacts vs. Real Target Signal

Visual inspection of `sheet1a`, `sheet1b`, `sheet2`, and spot-checked full diagnostic views (`L5`, `BU4`, `U1`, `U3`, `U6`) combined with the A/B simplex volume test reveals three distinct signal regimes:

1. **Atmospheric/Splice/SWIR-Tail Artifacts Primarily Inflate `Vol_Omega` (Depressing Target Scores):**
   - Because H2O/CO2 overcorrection horns (`940`, `1130`, `1310–1520`, `1760–2035 nm`) act as multiplicative scaling errors on both `W_in` and `Omega`, they partially cancel in the ratio $S_{B1} = \sqrt{\mathrm{Vol}(W_{\mathrm{in}})/\mathrm{Vol}(\Omega)}$.
   - However, **additive SWIR-tail noise (`> 2350 nm`)** and **horn-edge clipping** disproportionately inflate `Vol_Omega` on dark/brush backgrounds. Removing those 89 bands reduced Brush background IQR by **11.2%** (`0.276 -> 0.245`) and boosted **15 of 19 known targets**, including strong gains on brush and dirt targets (`BU3 +23%`, `BC1 +21%`, `BU2 +17%`, `T3 +16%`, `L3 +7%`, `T9 +6%`, `T1 +6%`, `L5 +5%`).
   - Among unknowns, `U23 (-11%)`, `U17 (-9%)`, `U24 (-9%)`, `U10 (-8%)`, and `U11 (-7%)` experienced modest atmospheric-horn inflation under `Current_416`, though all still retain `Z >= 5.0` from genuine underlying scene contrast.
2. **Genuine Clean-Window Material & Illumination Contrast Drives `U1–U24`:**
   - **Zero of the 24 lead unknowns dropped by `>= 20%`** once all atmospheric horns and SWIR noise were removed.
   - Direct visual inspection confirms why: `U1` (`Z: 12.85 -> 12.92`) is an unmapped green plant in bare dirt with a textbook chlorophyll red-edge across `700–1300 nm`; `U3` (`Z: 7.62 -> 9.00`) is a sunlit leaf patch inside shadowed brush; `U6` (`Z: 6.69 -> 7.82`) is a bright clod/pebble in dirt whose contrast persists cleanly across all 327 bands; `U7`, `U9`, `U20`, `U22` exhibit strong broadband clean-window divergence (`Z_RX = 420–680`).
3. **Visible-Band Specular Saturation (Separate Physical Phenomenon):**
   - `T2`, `T3`, `BU2`, `BU3`, `BC1`, `L3`, `L4` (and `P2_80pct` itself in `483–565 nm`) exhibit narrow-to-broad visible specular saturation (`>= 0.995` in `425–550 nm`). This is real high-albedo / specular target reflectance, not an atmospheric band artifact, and should **not** be removed by wavelength masking.

---

## 3. Verdict on `O2-A (~760 nm)` and Blue Edge (`<= 435 nm`)

- **`O2-A (~760 nm, native 119..123, 756.69–768.32 nm)` -> RETAIN:**
  - On `P1_20pct` and `P2_80pct`, O2-A is only a `+6%` smooth bump (`P1_SNR = 64–66`, `P2_SNR = 162–186`), an order of magnitude smaller than the H2O horns (`+33% to +170%`).
  - Isolating its marginal effect (`Recommended_Clean` 327b vs. `Rec_Plus_O2A` 322b) shows a slight **loss** on confirmed targets (`C15 MedZ: 5.51 -> 5.47`, `C15 MinZ: 3.26 -> 3.23`, and small drops on `L5, T8, BU1, BU4`) with negligible reduction on `U24 MedZ` (`6.76 -> 6.66`, `-1.5%`). Retaining these 5 bands preserves vegetation red-edge fidelity.
- **Blue Edge (`425–435 nm, native 5..8`) -> RETAIN (`WL_MIN_NM = 425.0`):**
  - `P1_20pct` is flat to `< 0.001` with `SNR = 92–98` down to `425 nm`. Trimming `425–435 nm` discards high-SNR blue reflectance where `T3, BC1, BU2, BU3, L3` show strong material contrast.

---

## 4. A/B Quantitative Impact Table (43 Objects + 200 Clean Background Windows)

Parity check on `Current_416` vs. precomputed full-strip `archB1_w13_fullstrip.h5`: `max_rel_err = 2.77e-05`.

| Metric | `Current_416` | `Recommended_Clean` | `Rec_Plus_O2A` | `Strict_Clean` |
|---|---:|---:|---:|---:|
| Retained Bands (`N_bands` / 487) | **416** | **327** | 322 | 300 |
| Clean BG Median (200 windows) | 0.929 | **0.928** | 0.929 | 0.920 |
| Clean BG IQR (Combined 200) | 0.277 | **0.282** | 0.284 | 0.286 |
| Clean Dirt IQR (100 windows) | 0.337 | **0.358** | 0.361 | 0.375 |
| Clean Brush IQR (100 windows) | 0.276 | **0.245 (-11.2%)** | 0.244 | 0.241 |
| Brush Volatility (`P95 / Med`) | 1.408 | **1.467** | 1.462 | 1.482 |
| **Confirmed N=15 Median Z** | 5.28 | **5.51 (+4.4%)** | 5.47 | 5.59 |
| **Confirmed N=15 Min Z (`L5`)** | 3.10 | **3.26 (+5.2%)** | 3.23 | 3.25 |
| `T7` (Primary Dirt W-N) Z | 3.77 | **3.91 (+3.7%)** | 4.05 | 3.97 |
| `T8` (Primary Dirt W-M) Z | 3.27 | **3.35 (+2.4%)** | 3.31 | 3.40 |
| `L5` (Dark Pipe) Z | 3.10 | **3.26 (+5.2%)** | 3.23 | 3.25 |
| `BC1` (Confirmed Cylinder) Z | 6.41 | **7.74 (+20.7%)** | 7.71 | 7.95 |
| `BU1` (Unconfirmed Brush 1) Z | 3.13 | **3.21 (+2.6%)** | 3.18 | 3.11 |
| `BU4` (Unconfirmed Brush 4) Z | 4.44 | **4.68 (+5.4%)** | 4.61 | 4.63 |
| `U1–U24` Median Z | 6.70 | **6.76** | 6.66 | 6.60 |
| `U1–U24` Dropping `>= 20%` in Z | 0 / 24 | **0 / 24** | 0 / 24 | 0 / 24 |

---

## 5. Final Go/No-Go Recommendation

**Recommendation: GO — Re-run full-strip `W_in = 13` with `Recommended_Clean` (327 bands).**

1. **Physical & Scientific Defensibility:** Leaving `+33% to +170%` atmospheric overcorrection horns (`940 nm`, `1130 nm`, `1400/1900 nm` shoulders, `2010 nm` CO2) and `SNR < 15` SWIR tail noise (`> 2350 nm`) inside a simplex-volume publication/briefing pipeline is a clear methodological vulnerability that any hyperspectral reviewer will immediately flag.
2. **Empirical Detection Benefit:** Removing these 89 corrupted bands tightens Brush background IQR by `11.2%`, lifts **15 of 19 known targets** (including `+21%` on `BC1`, `+17%` to `+23%` on `BU2/BU3`, and `+5.2%` on the hardest confirmed target `L5`), and cuts GPU compute/memory load by `~21%` (`327` vs. `416` bands).
3. **No False Expectation on `U1–U24`:** Do **not** expect the new mask to erase the top-24 lead unknowns — this A/B test proves `U1–U24` are genuine clean-window spectral/illumination anomalies rather than atmospheric-band artifacts.

### Drop-In Python Band Mask (`run_archB1_3em_fullstrip.py` / `stepA_fullstrip_w13_and_target_audit.py`)

```python
# Recommended_Clean HySpex Dual VNIR+SWIR band mask: 327 retained / 160 excluded (of 487 native bands)
WL_MIN_NM = 425.0
WL_MAX_NM = 2350.0
WATER_VAPOR_WINDOWS_NM = (
    (922.0, 988.0),    # H2O 940 nm overcorrection horn + VNIR/SWIR dual-detector splice
    (1105.0, 1170.0),  # H2O 1130 nm overcorrection horn
    (1305.0, 1520.0),  # H2O 1400 nm band + both overcorrected shoulders
    (1755.0, 2035.0),  # H2O 1900 nm band + both shoulders + CO2 2010 nm overcorrection horn
)

keep_band = (wl_nm >= WL_MIN_NM) & (wl_nm <= WL_MAX_NM)
for lo_nm, hi_nm in WATER_VAPOR_WINDOWS_NM:
    keep_band &= ~((wl_nm >= lo_nm) & (wl_nm <= hi_nm))
```
