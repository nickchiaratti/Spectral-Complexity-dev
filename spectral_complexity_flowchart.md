# Spectral Complexity Image-Series Processing Flowchart

This flowchart expands the spectral complexity pipeline implemented in [HLST_SC_calculations.py](file:///f:/Resilio/IMGS%20890%20Research/spectral-complexity-public/HLST_SC_calculations.py) and [SpecComplexTorch.py](file:///f:/Resilio/IMGS%20890%20Research/spectral-complexity-public/SpecComplexTorch.py) for an image series stored in an HDFEOS-compliant HDF5 container. Nodes highlighted in amber/dashed borders indicate key mathematical or algorithmic design choices where alternative formulations can be swapped in and benchmarked.

```mermaid
flowchart TD
    subgraph S1["1. Series Assembly & Frame Preparation (process_ard_cube)"]
        A1["Load Sensor Grids from HDF5 (/HDFEOS/GRIDS)"] --> A2["Sort All Frames Chronologically into Global Timeline"]
        A2 --> A3["Compute Persistent Water Mask from Fmask History (bit 5 >= 1/3 max water_sum)"]
        A3 --> A4["Loop Over Each Frame in Timeline"]
        A4 --> A5["Load Scaled Surface Reflectance & common_mask (apply persistent water mask)"]
        A5 --> A6["Prune Defective / Water-Absorption Bands via all_good_wavelengths"]
    end

    subgraph S2["2. Global Frame Endmembers (process_volume_frame)"]
        B1["Clip Reflectance to [0.0, 1.0] & Drop NaN Pixels"] --> B2["Extract Global Endmembers (sc.maximumDistance)"]
        B2 --> B3["Localize to Min-Norm Endmember (index 1) & Compute sc.calcGramLocalVolumes"]
    end

    A6 --> B1
    A6 --> C1

    subgraph S3["3. Sliding-Tile Windowing & MaxD OSP Pass (SpecComplexTorch)"]
        C1["Filter Anomalous Reflectance Outside [-1.5, 1.5] to NaN"] --> C2["Unfold Image into tile_size x tile_size Windows (stride=1)"]
        C2 --> C3{"Strict Window Validity: All Pixels & Bands Non-NaN?"}
        C3 -- "No" --> C4["Assign NaN to Center Pixel"]
        C3 -- "Yes" --> C5["Identify Seed Endmembers: Max-Norm & Min-Norm Pixels"]
        C5 --> C6["Localize Window Vectors by Subtracting Min-Norm Pixel (Origin)"]
        C6 --> C7["Iterative OSP / Gram-Schmidt Projection (k = 2..num_endmembers)"]
        C7 --> C8["Output Orthogonal Heights h_k & Cumulative Gram Volumes V_k"]
    end

    C8 --> D1
    C8 --> E1

    subgraph S4A["4A. Sliding Max-Volume Branch (process_volume_sliding_tile)"]
        D1["Select Max Volume for k >= 3: max(V[:, 2:])"] --> D2["Assign to Center Pixel -> sliding_nbhd_map"]
        D2 --> D3["Spatial Filter: tile_size x tile_size Arithmetic Mean (uniform_filter)"]
        D3 --> D4["Output sliding_volume_map"]
    end

    subgraph S4B["4B. Growing-Volume Branch (process_growing_volume_sliding_tile)"]
        E1["Stopping Threshold: h_crit = separability_threshold * sqrt(bands)"] --> E2["3-EM Floor (h_2 * h_3) + Normalized Higher-Order Terms until h_k < h_crit"]
        E2 --> E3["Assign to Center Pixel -> growing_nbhd_map"]
        E3 --> E4["Spatial Filter: tile_size x tile_size Geometric Mean exp(mean(log V))"]
        E4 --> E5["Output growing_volume_map"]
    end

    D2 --> F1
    D4 --> F1
    E3 --> F1
    E5 --> F1

    subgraph S5["5. Log-Space Global Z-Score Normalization (calculate_global_z_score)"]
        F1["Background Mask: (vol > 0) AND (frame_mask == 0)"] --> F2["Log-Transform Valid Background Volumes: log(vol)"]
        F2 --> F3["Estimate Frame Mean & Std (ddof=1, require >= 9 pixels & std > 0)"]
        F3 --> F4["Normalize All Positive Pixels: Z = (log(vol) - mean) / std"]
        F4 --> F5["Write *_z_score & Provenance Metadata to /HDFEOS/GRIDS/HARMONIZED"]
    end

    style A3 stroke-dasharray: 5 5
    style C3 stroke-dasharray: 5 5
    style C6 stroke-dasharray: 5 5
    style D1 stroke-dasharray: 5 5
    style D3 stroke-dasharray: 5 5
    style E1 stroke-dasharray: 5 5
    style E2 stroke-dasharray: 5 5
    style E4 stroke-dasharray: 5 5
    style F2 stroke-dasharray: 5 5
    style F3 stroke-dasharray: 5 5
```

---

## Swappable Components for Experimentation

The dashed nodes above correspond to the primary places where swapping an operator or assumption can materially alter sensitivity, noise resilience, and cross-sensor consistency:

| Pipeline Stage | Current Implementation | Code Reference | Candidate Alternatives to Evaluate |
| :--- | :--- | :--- | :--- |
| **Persistent Water Mask** | Fmask bit 5 frequency `>= 1/3 * max(water_sum)` | [HLST_SC_calculations.py](file:///f:/Resilio/IMGS%20890%20Research/spectral-complexity-public/HLST_SC_calculations.py#L246-L268) | Per-frame Fmask water bit, NDWI/MNDWI threshold, or fractional-water soft weighting |
| **Window Validity Policy** | Strict all-pixel non-NaN (`~isnan(...).any()`) | [SpecComplexTorch.py](file:///f:/Resilio/IMGS%20890%20Research/spectral-complexity-public/SpecComplexTorch.py#L595) | Minimum valid pixel fraction (e.g., $\ge 7$ of 9 pixels) to reduce edge/cloud-border dropout |
| **Local Origin Selection** | Min-norm pixel in window (`argmin(\|\|x\|\|^2)`) | [SpecComplexTorch.py](file:///f:/Resilio/IMGS%20890%20Research/spectral-complexity-public/SpecComplexTorch.py#L157-L170) | Window mean/median spectrum, or max-norm / spectral-centroid localization |
| **Volume Curve Reduction** | Branch A: `max(V[:, 2:])`<br>Branch B: 3-EM floor + normalized $j \ge 4$ terms with $h_{\text{crit}} = \tau\sqrt{B}$ | [SpecComplexTorch.py](file:///f:/Resilio/IMGS%20890%20Research/spectral-complexity-public/SpecComplexTorch.py#L611-L614), [SpecComplexTorch.py](file:///f:/Resilio/IMGS%20890%20Research/spectral-complexity-public/SpecComplexTorch.py#L656-L721) | Area under volume curve, fixed-$k$ volume, spectral-angle/cosine stopping rule, or band-count-normalized $\tau$ tuning |
| **Spatial Aggregation** | Branch A: `tile_size x tile_size` arithmetic mean<br>Branch B: `tile_size x tile_size` geometric mean | [SpecComplexTorch.py](file:///f:/Resilio/IMGS%20890%20Research/spectral-complexity-public/SpecComplexTorch.py#L638-L647), [SpecComplexTorch.py](file:///f:/Resilio/IMGS%20890%20Research/spectral-complexity-public/SpecComplexTorch.py#L724-L756) | Harmonic mean, spatial median / trimmed mean, Gaussian-weighted geometric mean, or unaveraged center pixel (`*_nbhd_map`) |
| **Distribution & Normalization** | Frame-level `log(V)` mean & std (`ddof=1`) over `frame_mask == 0` | [SpecComplexTorch.py](file:///f:/Resilio/IMGS%20890%20Research/spectral-complexity-public/SpecComplexTorch.py#L1191-L1224) | Robust Z-score (median / MAD in log space), Box-Cox/Yeo-Johnson transform, or land-cover-stratified / multi-frame baseline statistics |
