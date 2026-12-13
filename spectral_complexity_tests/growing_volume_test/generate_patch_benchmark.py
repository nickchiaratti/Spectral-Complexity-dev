"""
generate_patch_benchmark.py
===========================
Executes the Land-Cover Stratified Patches semi-empirical target injection experiment
and saves all chips, simulated complexity cubes, and algorithmic break detection results
directly into the master HDF5 container under the configured GROUP_OUTPUT (default: /SC_Z_CHIP_BENCHMARK).

Reuses core functions and standards from:
  - SpecComplexTorch.py: Sliding window MaxD Gramian volume unmixing on GPU.
  - SC_CCM_main.py: SC-CCM detection engine.
  - pyccd_landsat_main.py: USGS LCMAP Landsat PyCCD detection engine and QA decoding.
  - USGS Splib07 multi-sensor resampled spectral library (Landsat-8, Sentinel-2, Tanager-1).

Experimental Structure:
  - 4 Land-Cover Strata (13x13 pixels, 390 m x 390 m):
      1. AGRI: Rush Open Farmland (r0=1266, c0=225)
      2. FOREST: Mendon Ponds Park Forest (r0=1144, c0=528)
      3. WETLAND: Thousand Acre Swamp, Penfield (r0=608, c0=858)
      4. SYNTHETIC: Rochester Airport (r0=803, c0=269)
  - 4 Decoupled Injected Pixels per patch (stride = 4, 3 baseline pixels separation):
      Offsets: [(4, 4), (4, 8), (8, 4), (8, 8)]
      Inner evaluated region: rows 2..10, cols 2..10 (9x9 pixels)
      Outer 2-pixel margin: rows 0..1, 11..12, cols 0..1, 11..12 (un-evaluated by SC-CCD)
  - Target materials x Mixture fractions
  - Perturbed instances evaluated per algorithm.
"""

import os
import sys
import gc
import math
import time
import argparse
import datetime
from pathlib import Path
import h5py
import numpy as np
import scipy.interpolate
from joblib import Parallel, delayed
from tqdm import tqdm

# Ensure single-threaded BLAS/OpenMP execution for workers
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

# Ensure script directory and parent directory are on sys.path
script_dir = Path(__file__).resolve().parent
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

# Import core modules
import SpecComplexTorch as sc
import SC_CCM_main_numba as scccm
import pyccd_landsat_main as pccd
import ccd

# Apply compatibility patch for PyCCD coordinate descent and mode array
pccd.patch_pyccd()

# ==============================================================================
# PIPELINE CONFIGURATION
# ==============================================================================
MASTER_H5_PATH = "C:/satelliteImagery/HLST30/HLST_Rochesterv2.h5"
INJECTION_ONSET_DATE = "2022-06-01"
SPLIB_BASE = "C:/satelliteImagery/ground_truth/splib07/ASCIIdata"
TARGET_METRIC = "growing_volume_z_score"
GROUP_OUTPUT = None
SKIP_PYCCD = True
PYCCD_GROUP_OUTPUT = None


# Registry of supported change-detection metrics and their simulation/storage settings.
# To add a new metric, register an entry here with its HARMONIZED dataset name,
# simulator mode ("sliding_volume", "sliding_nbhd", "growing_volume", "growing_nbhd", or a callable),
# normalization flag, and default HDF5 output group.
METRIC_CONFIGS = {
    "sliding_volume_z_score": {
        "dataset_name": "sliding_volume_z_score",
        "simulator": "sliding_volume",
        "is_z_score": True,
        "default_group_output": "/SC_Z_CHIP_BENCHMARK",
        "description": "Simulated Gramian Spectral Complexity Z-scores (spatially averaged) under perturbation conditions",
    },
    "sliding_nbhd_z_score": {
        "dataset_name": "sliding_nbhd_z_score",
        "simulator": "sliding_nbhd",
        "is_z_score": True,
        "default_group_output": "/SC_NBHD_Z_CHIP_BENCHMARK",
        "description": "Simulated Gramian Spectral Complexity Neighborhood Z-scores under perturbation conditions",
    },
    "growing_volume_z_score": {
        "dataset_name": "growing_volume_z_score",
        "simulator": "growing_volume",
        "is_z_score": True,
        "default_group_output": "/GROW_Z_CHIP_BENCHMARK",
        "description": "Simulated Gramian 2 endmember equivalent Spectral Complexity Z-scores (spatially averaged) under perturbation conditions",
    },
    "growing_nbhd_z_score": {
        "dataset_name": "growing_nbhd_z_score",
        "simulator": "growing_nbhd",
        "is_z_score": True,
        "default_group_output": "/GROW_NBHD_Z_CHIP_BENCHMARK",
        "description": "Simulated Gramian 2 endmember equivalent Spectral Complexity Neighborhood Z-scores under perturbation conditions",
    },
}


def resolve_benchmark_config(target_metric=None, group_output=None, pyccd_group_output=None, skip_pyccd=None):
    """
    Resolve active metric and HDF5 output group configuration.

    Args:
        target_metric: Metric key in METRIC_CONFIGS (defaults to TARGET_METRIC).
        group_output: Target HDF5 group path (defaults to GROUP_OUTPUT, or metric default if None).
        pyccd_group_output: Target HDF5 group path for PyCCD benchmark output (defaults to PYCCD_GROUP_OUTPUT).
        skip_pyccd: If True, skip PyCCD execution and leave pyccd_group_output unmodified (defaults to SKIP_PYCCD).

    Returns:
        dict: Resolved benchmark configuration dictionary.
    """
    metric_key = TARGET_METRIC if target_metric is None else str(target_metric).strip()
    if metric_key not in METRIC_CONFIGS:
        supported = ", ".join(sorted(METRIC_CONFIGS.keys()))
        raise ValueError(f"Unsupported TARGET_METRIC '{metric_key}'. Supported metrics: {supported}")

    cfg = dict(METRIC_CONFIGS[metric_key])
    cfg["target_metric"] = metric_key

    raw_group = GROUP_OUTPUT if group_output is None else group_output
    if not raw_group:
        raw_group = cfg["default_group_output"]
    raw_group = "/" + str(raw_group).strip().lstrip("/")
    cfg["group_output"] = raw_group

    raw_pyccd_group = PYCCD_GROUP_OUTPUT if pyccd_group_output is None else pyccd_group_output
    if not raw_pyccd_group:
        raw_pyccd_group = "/PYCCD_CHIP_BENCHMARK"
    cfg["pyccd_group_output"] = "/" + str(raw_pyccd_group).strip().lstrip("/")

    cfg["skip_pyccd"] = bool(SKIP_PYCCD if skip_pyccd is None else skip_pyccd)

    return cfg

# Pipeline and patch parameters
PATCH_SIZE = 13
BORDER_MARGIN = 2
TILE_SIZE = 3
SLIDING_STRIDE = 1
NUM_ENDMEMBERS = 7
SEPARABILITY_THRESHOLD = 0.005

# Land-Cover Stratified Patches (13x13 chips with 100% clean baseline in inner 9x9 region)
LAND_COVER_PATCHES = [
    {
        "id": "CROPLAND",
        "class": "Cropland",
        "name": "Rush Open Farmland",
        "r0": 1266,
        "c0": 225,
        "color": "#e6ab02",  # Gold / Amber
        "descr": "Cycling crop production land.",
    },
    {
        "id": "TREE COVER",
        "class": "Forest",
        "name": "Mendon Ponds Park Forest",
        "r0": 1144,
        "c0": 528,
        "color": "#2ca02c",  # Forest Green
        "descr": "Deciduous forest.",
    },
    {
        "id": "WETLAND",
        "class": "Wetland",
        "name": "Thousand Acre Swamp (Penfield)",
        "r0": 608,
        "c0": 858,
        "color": "#17becf",  # Teal / Cyan
        "descr": "Saturated soil and standing water.",
    },
    {
        "id": "DEVELOPED",
        "class": "Developed Land",
        "name": "Rochester Airport",
        "r0": 803,
        "c0": 269,
        "color": "#d62728",  # Crimson Red
        "descr": "Tarmac and asphalt with minimal vegetation.",
    },
]

TARGET_MATERIALS = [
    {
        "id": "concrete",
        "name": "Concrete (WTC01-37A)",
        "contrast": "Manmade",
        "role": "Artificial",
        "asd_rel": r"ChapterA_ArtificialMaterials\s07_ASD_Concrete_WTC01-37A_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterA_ArtificialMaterials\S07LSAT8_Concrete_WTC01-37A_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterA_ArtificialMaterials\S07SNTL2_Concrete_WTC01-37A_ASDFRa_AREF.txt",
    },
    {
        "id": "asphalt shingle",
        "name": "Asphalt Shingle (GD367)",
        "contrast": "Manmade",
        "role": "Artificial",
        "asd_rel": r"ChapterA_ArtificialMaterials\s07_ASD_Asphalt_Shingle_GDS367_DkGry_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterA_ArtificialMaterials\S07LSAT8_Asphalt_Shingle_GDS367_DkGry_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterA_ArtificialMaterials\S07SNTL2_Asphalt_Shingle_GDS367_DkGry_ASDFRa_AREF.txt",
    },
    {
        "id": "painted_aluminum",
        "name": "Painted Aluminum (GDS333)",
        "contrast": "Manmade",
        "role": "Artificial",
        "asd_rel": r"ChapterA_ArtificialMaterials\s07_ASD_Painted_Aluminum_GDS333_LgGr_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterA_ArtificialMaterials\S07LSAT8_Painted_Aluminum_GDS333_LgGr_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterA_ArtificialMaterials\S07SNTL2_Painted_Aluminum_GDS333_LgGr_ASDFRa_AREF.txt",
    },
    {
        "id": "galvanized steel",
        "name": "Galvanized Sheet Metal (GDS334)",
        "contrast": "Manmade",
        "role": "Artificial",
        "asd_rel": r"ChapterA_ArtificialMaterials\s07_ASD_GalvanizedSheetMetal_GDS334_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterA_ArtificialMaterials\S07LSAT8_GalvanizedSheetMetal_GDS334_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterA_ArtificialMaterials\S07SNTL2_GalvanizedSheetMetal_GDS334_ASDFRa_AREF.txt",
    },
    {
        "id": "plywood",
        "name": "Plywood Fresh Pine (GDS365)",
        "contrast": "Manmade",
        "role": "Artificial",
        "asd_rel": r"ChapterA_ArtificialMaterials\s07_ASD_Plywood_GDS365_Fresh_Pine_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterA_ArtificialMaterials\S07LSAT8_Plywood_GDS365_Fresh_Pine_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterA_ArtificialMaterials\S07SNTL2_Plywood_GDS365_Fresh_Pine_ASDFRa_AREF.txt",
    },
    {
        "id": "green_tarp",
        "name": "Green Plastic Tarp (GDS339)",
        "contrast": "Manmade",
        "role": "Artificial",
        "asd_rel": r"ChapterA_ArtificialMaterials\s07_ASD_Plastic_Tarp_GDS339_Green_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterA_ArtificialMaterials\S07LSAT8_Plastic_Tarp_GDS339_Green_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterA_ArtificialMaterials\S07SNTL2_Plastic_Tarp_GDS339_Green_ASDFRa_AREF.txt",
    },
    {
        "id": "white_plastic",
        "name": "White Vinyl Plastic (GDS372)",
        "contrast": "Manmade",
        "role": "Artificial",
        "asd_rel": r"ChapterA_ArtificialMaterials\s07_ASD_Plastic_Vinyl_GDS372_White_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterA_ArtificialMaterials\S07LSAT8_Plastic_Vinyl_GDS372_White_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterA_ArtificialMaterials\S07SNTL2_Plastic_Vinyl_GDS372_White_ASDFRa_AREF.txt",
    },
    {
        "id": "Nylon_Fabric",
        "name": "Black Nylon Fabric (GDS436)",
        "contrast": "Manmade",
        "role": "Artificial",
        "asd_rel": r"ChapterA_ArtificialMaterials\s07_ASD_Nylon_Fabric_GDS436_BlkCoatd_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterA_ArtificialMaterials\S07LSAT8_Nylon_Fabric_GDS436_BlkCoatd_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterA_ArtificialMaterials\S07SNTL2_Nylon_Fabric_GDS436_BlkCoatd_ASDFRa_AREF.txt",
    },
    {
        "id": "dry_grass",
        "name": "Dry Golden Grass (GDS480)",
        "contrast": "senescent vegetation",
        "role": "Dry Vegetation",
        "asd_rel": r"ChapterV_Vegetation\s07_ASD_Grass_Golden_Dry_GDS480_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterV_Vegetation\S07LSAT8_Grass_Golden_Dry_GDS480_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterV_Vegetation\S07SNTL2_Grass_Golden_Dry_GDS480_ASDFRa_AREF.txt",
    },
    {
        "id": "dry_willow",
        "name": "Dried Willow Leaves (Willow-Leaves-1)",
        "contrast": "senescent vegetation",
        "role": "Dry Vegetation", 
        "asd_rel": r"ChapterV_Vegetation\s07_ASD_Willow_Willow-Leaves-1_dry_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterV_Vegetation\S07LSAT8_Willow_Willow-Leaves-1_dry_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterV_Vegetation\S07SNTL2_Willow_Willow-Leaves-1_dry_ASDFRa_AREF.txt",
    },
    {
        "id": "healthy_maple",
        "name": "Healthy Maple Leaves (DW92-1)",
        "contrast": "healthy vegetation",
        "role": "Healthy Vegetation", 
        "asd_rel": r"ChapterV_Vegetation\s07_ASD_Maple_Leaves_DW92-1_BECKa_AREF.txt",
        "l8_rel":  r"ChapterV_Vegetation\S07LSAT8_Maple_Leaves_DW92-1_BECKa_AREF.txt",
        "s2_rel":  r"ChapterV_Vegetation\S07SNTL2_Maple_Leaves_DW92-1_BECKa_AREF.txt",
    },
    {
        "id": "Pinon_Pine",
        "name": "Pinon Pine (ANP92-14A)",
        "contrast": "healthy vegetation",
        "role": "Healthy Vegetation", 
        "asd_rel": r"ChapterV_Vegetation\s07_ASD_Pinon_Pine_ANP92-14A_needle_BECKa_AREF.txt",
        "l8_rel":  r"ChapterV_Vegetation\S07LSAT8_Pinon_Pine_ANP92-14A_needle_BECKa_AREF.txt",
        "s2_rel":  r"ChapterV_Vegetation\S07SNTL2_Pinon_Pine_ANP92-14A_needle_BECKa_AREF.txt",
    },
    {
        "id": "burn_area",
        "name": "Burn Area Traverse (WRF00-01)",
        "contrast": "Burn / Pyrogenic",
        "role": "Charred Soil",
        "asd_rel": r"ChapterS_SoilsAndMixtures\s07_ASD_BurnArea_Traverse_WRF00-01_ASDFRb_AREF.txt",
        "l8_rel":  r"ChapterS_SoilsAndMixtures\S07LSAT8_BurnArea_Traverse_WRF00-01_ASDFRb_AREF.txt",
        "s2_rel":  r"ChapterS_SoilsAndMixtures\S07SNTL2_BurnArea_Traverse_WRF00-01_ASDFRb_AREF.txt",
    },
    {
        "id": "burn_area2",
        "name": "Burn Area Surface (WRF00-02)",
        "contrast": "Burn / Pyrogenic",
        "role": "Charred Soil",
        "asd_rel": r"ChapterS_SoilsAndMixtures\s07_ASD_BurnArea_TopSurface_WRF00-02_ASDFRb_AREF.txt",
        "l8_rel":  r"ChapterS_SoilsAndMixtures\S07LSAT8_BurnArea_TopSurface_WRF00-02_ASDFRb_AREF.txt",
        "s2_rel":  r"ChapterS_SoilsAndMixtures\S07SNTL2_BurnArea_TopSurface_WRF00-02_ASDFRb_AREF.txt",
    },
    {
        "id": "oak_leaves",
        "name": "Oak Leaf (Oak-Leaf-1)",
        "contrast": "Healthy Vegetation",
        "role": "Healthy Vegetation",
        "asd_rel": r"ChapterV_Vegetation\s07_ASD_Oak_Oak-Leaf-1_fresh_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterV_Vegetation\S07LSAT8_Oak_Oak-Leaf-1_fresh_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterV_Vegetation\S07SNTL2_Oak_Oak-Leaf-1_fresh_ASDFRa_AREF.txt",
    },
    {
        "id": "oak_shrub",
        "name": "Oak Shrub (CA01-QUDU-2)",
        "contrast": "Canopy Foliage",
        "role": "Dry Vegetation",
        "asd_rel": r"ChapterV_Vegetation\s07_ASD_Oak_QUDU_CA01-QUDU-2_bush_2_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterV_Vegetation\S07LSAT8_Oak_QUDU_CA01-QUDU-2_bush_2_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterV_Vegetation\S07SNTL2_Oak_QUDU_CA01-QUDU-2_bush_2_ASDFRa_AREF.txt",
    },
    {
        "id": "aspen_YellowGreenTop",
        "name": "Yellow-Green Aspen Leaf (Aspen-3)",
        "contrast": "Canopy Foliage",
        "role": "Dry Vegetation",
        "asd_rel": r"ChapterV_Vegetation\s07_ASD_Aspen_Aspen-3_yellowGreenTop_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterV_Vegetation\S07LSAT8_Aspen_Aspen-3_yellowGreenTop_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterV_Vegetation\S07SNTL2_Aspen_Aspen-3_yellowGreenTop_ASDFRa_AREF.txt",
    },
    {
        "id": "lawn_grass",
        "name": "Lawn Grass  (GDS91)",
        "contrast": "Healthy Vegetation",
        "role": "Healthy Vegetation",
        "asd_rel": r"ChapterV_Vegetation\s07_ASD_Lawn_Grass_GDS91_green_BECKa_AREF.txt",
        "l8_rel":  r"ChapterV_Vegetation\S07LSAT8_Lawn_Grass_GDS91_green_BECKa_AREF.txt",
        "s2_rel":  r"ChapterV_Vegetation\S07SNTL2_Lawn_Grass_GDS91_green_BECKa_AREF.txt",
    },
    {
        "id": "turbid_water",
        "name": "Water + 0.5g/L Montmorillonite (SWy-2+0.5g/l)",
        "contrast": "Inundation",
        "role": "Cloudy Water",
        "asd_rel": r"ChapterL_Liquids\s07_ASD_Water+Montmor_SWy-2+0.50g-l_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterL_Liquids\S07LSAT8_Water+Montmor_SWy-2+0.50g-l_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterL_Liquids\S07SNTL2_Water+Montmor_SWy-2+0.50g-l_ASDFRa_AREF.txt",
    },
    {
        "id": "turbid_water",
        "name": "Water + 1.67g/L Montmorillonite (SWy-2+1.67g/l)",
        "contrast": "Inundation",
        "role": "Cloudy Water",
        "asd_rel": r"ChapterL_Liquids\s07_ASD_Water+Montmor_SWy-2+1.67g-l_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterL_Liquids\S07LSAT8_Water+Montmor_SWy-2+1.67g-l_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterL_Liquids\S07SNTL2_Water+Montmor_SWy-2+1.67g-l_ASDFRa_AREF.txt",
    },
    {
        "id": "turbid_water",
        "name": "Water + 5.01g/L Montmorillonite (SWy-2+5.01g/l)",
        "contrast": "Inundation",
        "role": "Cloudy Water",
        "asd_rel": r"ChapterL_Liquids\s07_ASD_Water+Montmor_SWy-2+5.01g-l_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterL_Liquids\S07LSAT8_Water+Montmor_SWy-2+5.01g-l_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterL_Liquids\S07SNTL2_Water+Montmor_SWy-2+5.01g-l_ASDFRa_AREF.txt",
    },
    {
        "id": "turbid_water",
        "name": "Water + 16.5g/L Montmorillonite (SWy-2+16.5g/l)",
        "contrast": "Inundation",
        "role": "Cloudy Water",
        "asd_rel": r"ChapterL_Liquids\s07_ASD_Water+Montmor_SWy-2+16.5g-l_ASDFRa_AREF.txt",
        "l8_rel":  r"ChapterL_Liquids\S07LSAT8_Water+Montmor_SWy-2+16.5g-l_ASDFRa_AREF.txt",
        "s2_rel":  r"ChapterL_Liquids\S07SNTL2_Water+Montmor_SWy-2+16.5g-l_ASDFRa_AREF.txt",
    },
]

# Sentinel-2 band indices matching HLSS30 (10 bands):
S2_SUB_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 11, 12]

# Injected pixel local offsets inside each 13x13 patch (stride = 4, 3 baseline pixels separation)
# Inner 9x9 evaluated region is slice 2:11; outer 2-pixel margin is slice :2 and 11:
INJ_OFFSETS = [
    (4, 4),  # P1
    (4, 8),  # P2
    (8, 4),  # P3
    (8, 8),  # P4
]

# Fractional abundance levels
MIXTURE_FRACTIONS = np.arange(0.00,1.05, step=0.05)

# Compound data type for target material metadata stored in HDF5 METADATA groups
TARGET_MATERIAL_DTYPE = np.dtype([
    ("id", "S32"),
    ("name", "S64"),
    ("contrast", "S32"),
    ("role", "S32"),
])

# Compound data type for tabular instance results (1 record per test instance)
BREAK_RECORD_DTYPE = np.dtype([
    ("condition_idx", np.int16),        # 0 to num_conditions - 1
    ("material_id", "S32"),             # Target material identifier string
    ("material_name", "S48"),           # Material descriptive name
    ("mixture_fraction", np.float32),   # 0.00 to 1.00
    ("patch_id", "S16"),                # 'CROPLAND', 'TREE COVER', 'WETLAND', 'DEVELOPED'
    ("patch_name", "S48"),              # Full stratum description
    ("pixel_num", np.int8),             # 1 to 4
    ("scene_row", np.int16),            # Absolute row coordinate in master scene
    ("scene_col", np.int16),            # Absolute col coordinate in master scene
    ("break_detected", np.bool_),       # True if break detected post-onset
    ("break_timestamp", np.float64),    # Acquisition timestamp of detected post-onset break
    ("latency_days", np.float32),       # Days between onset date and detected break
    ("break_magnitude", np.float32),    # Magnitude of break or residual shift
    ("p_value", np.float32),            # Chi-square or model significance
    ("total_breaks", np.int16),         # Total number of breaks across entire time series
    ("post_onset_breaks", np.int16),    # Number of breaks occurring post-onset
    ("has_multiple_post_breaks", np.bool_), # True if post_onset_breaks > 1
    ("confirmation_timestamp", np.float64), # Timestamp of the 6th anomaly (confirmation)
    ("confirmation_latency_days", np.float32), # Days from onset to confirmation
])

# Compound data type for all temporal curve segments and breaks across the time series
SEGMENT_RECORD_DTYPE = np.dtype([
    ("condition_idx", np.int16),
    ("material_id", "S32"),
    ("material_name", "S48"),
    ("mixture_fraction", np.float32),
    ("patch_id", "S16"),
    ("patch_name", "S48"),
    ("pixel_num", np.int8),
    ("scene_row", np.int16),
    ("scene_col", np.int16),
    ("segment_num", np.int8),                  # 1, 2, ...
    ("start_timestamp", np.float64),           # Timestamp of segment start observation
    ("end_timestamp", np.float64),             # Timestamp of segment end observation
    ("has_break", np.bool_),                   # True if segment terminated by break, False if active until end
    ("break_num", np.int8),                    # 1, 2, ... (or 0 if no break)
    ("break_timestamp", np.float64),           # Timestamp of first anomaly in run
    ("confirmation_timestamp", np.float64),    # Timestamp of confirmation observation
    ("is_post_onset", np.bool_),               # True if break occurred on or after injection onset
    ("latency_days", np.float32),              # Days from onset date to break_timestamp (NaN if pre-onset)
    ("confirmation_latency_days", np.float32), # Days from onset date to confirmation (NaN if pre-onset)
    ("break_magnitude", np.float32),           # Residual jump magnitude
    ("rmse", np.float32),                      # Segment model RMSE
    ("num_observations", np.int16),            # Number of observations in segment
])


# ==============================================================================
# STEP 1: EXTRACTION OF BASELINE CHIPS & METADATA
# ==============================================================================
def get_dataset_metadata(ds):
    """
    Extracts fill value and scale factor from HDF5 dataset attributes without assumed defaults.
    Fails explicitly if mandatory attributes are missing.
    """
    # 1. Fill value extraction
    fill_val = None
    if hasattr(ds, "attrs"):
        if "_FillValue" in ds.attrs:
            fill_val = ds.attrs["_FillValue"]
        elif "fillvalue" in ds.attrs:
            fill_val = ds.attrs["fillvalue"]
        elif "fill_value" in ds.attrs:
            fill_val = ds.attrs["fill_value"]

    if fill_val is None and hasattr(ds, "fillvalue") and ds.fillvalue is not None:
        if np.issubdtype(ds.dtype, np.floating) or ds.fillvalue != 0:
            fill_val = ds.fillvalue

    if fill_val is None:
        if np.issubdtype(ds.dtype, np.integer):
            raise KeyError(f"Dataset '{getattr(ds, 'name', 'dataset')}' has integer datatype ({ds.dtype}) but lacks mandatory '_FillValue' attribute.")
        elif np.issubdtype(ds.dtype, np.floating):
            fill_val = np.nan

    if fill_val is not None:
        if np.issubdtype(ds.dtype, np.integer):
            fill_val = int(fill_val)
        elif np.issubdtype(ds.dtype, np.floating):
            fill_val = float(fill_val)

    # 2. Scale factor extraction
    if np.issubdtype(ds.dtype, np.floating):
        # Native floating-point reflectance is already unscaled [0, 1]
        scale = float(ds.attrs["scale_factor"]) if (hasattr(ds, "attrs") and "scale_factor" in ds.attrs) else 1.0
    else:
        if hasattr(ds, "attrs") and "scale_factor" in ds.attrs:
            scale = float(ds.attrs["scale_factor"])
        elif hasattr(ds, "attrs") and "scale_to_float" in ds.attrs:
            sf = float(ds.attrs["scale_to_float"])
            scale = (1.0 / sf) if sf < 1.0 else sf
        else:
            raise KeyError(f"Dataset '{getattr(ds, 'name', 'dataset')}' has integer datatype ({ds.dtype}) lacks mandatory 'scale_factor' or 'scale_to_float' attribute.")

    return fill_val, scale


def extract_baseline_chips(h5_file, benchmark_cfg=None):
    """
    Extracts the unperturbed 13x13 time series for each of the 4 patches across sensors
    along with baseline metric chips and full-frame CCD reference results.
    Dynamically identifies scale_factor and _FillValue attributes from each dataset without assumed defaults.
    """
    if benchmark_cfg is None:
        benchmark_cfg = resolve_benchmark_config()

    metric_ds_name = benchmark_cfg["dataset_name"]
    is_z_score = benchmark_cfg["is_z_score"]

    print(
        f"\n[Step 1] Extracting unperturbed {PATCH_SIZE}x{PATCH_SIZE} baseline chips "
        f"(metric='{metric_ds_name}')..."
    )

    # 1. Verify presence of HARMONIZED/Data Fields/common_mask and (when Z-score) target metric dataset
    harm_field_path = "/HDFEOS/GRIDS/HARMONIZED/Data Fields"
    if harm_field_path not in h5_file or "common_mask" not in h5_file[harm_field_path]:
        raise RuntimeError(
            f"Harmonized common_mask dataset '{harm_field_path}/common_mask' "
            f"not found in master container '{getattr(h5_file, 'filename', MASTER_H5_PATH)}'. "
            f"Please run HLST_SC_calculations.py first."
        )

    harm_grp = h5_file[harm_field_path]
    harm_cm_ds = harm_grp["common_mask"]
    harm_metric_ds = harm_grp[metric_ds_name] if metric_ds_name in harm_grp else None

    if is_z_score and harm_metric_ds is None:
        raise RuntimeError(
            f"Baseline Harmonized Z-score metric dataset '{harm_field_path}/{metric_ds_name}' "
            f"not found in master container '{getattr(h5_file, 'filename', MASTER_H5_PATH)}'. "
            f"Please run HLST_SC_calculations.py first to compute full-scene normalization statistics "
            f"('frame_global_means' and 'frame_global_stds')."
        )

    # 2. Verify presence of baseline PyCCD dataset produced by pyccd_landsat_main.py (only required when running PyCCD)
    pyccd_grp_name = "PYCCD_Results"
    has_baseline_pyccd = (
        pyccd_grp_name in h5_file
        and "change_date_timestamp" in h5_file[pyccd_grp_name]
        and "change_count" in h5_file[pyccd_grp_name]
    )
    if not benchmark_cfg.get("skip_pyccd", False) and not has_baseline_pyccd:
        raise RuntimeError(
            f"Baseline PyCCD dataset '/{pyccd_grp_name}' not found in master container "
            f"'{getattr(h5_file, 'filename', MASTER_H5_PATH)}'. "
            f"Please run pyccd_landsat_main.py first to generate full-frame PyCCD change detection results."
        )

    l30_grp = h5_file["/HDFEOS/GRIDS/HLSL30/Data Fields"]
    s30_grp = h5_file["/HDFEOS/GRIDS/HLSS30/Data Fields"]
    tan_grp = h5_file.get("/HDFEOS/GRIDS/TANAGER/Data Fields")

    l30_sr_ds = l30_grp["surface_reflectance"]
    l30_fm_ds = l30_grp["Fmask"]
    l30_cm_ds = l30_grp["common_mask"]
    s30_sr_ds = s30_grp["surface_reflectance"]
    s30_fm_ds = s30_grp["Fmask"]
    s30_cm_ds = s30_grp["common_mask"]

    n_harm_frames = harm_cm_ds.shape[0]
    n_l30_frames = l30_sr_ds.shape[0]
    n_s30_frames = s30_sr_ds.shape[0]
    n_patches = len(LAND_COVER_PATCHES)

    metric_dtype = harm_metric_ds.dtype if harm_metric_ds is not None else np.float32
    chips = {
        "HLSL30": np.zeros((n_patches, n_l30_frames, 7, PATCH_SIZE, PATCH_SIZE), dtype=l30_sr_ds.dtype),
        "HLSS30": np.zeros((n_patches, n_s30_frames, 10, PATCH_SIZE, PATCH_SIZE), dtype=s30_sr_ds.dtype),
        "HLSL30_Fmask": np.zeros((n_patches, n_l30_frames, PATCH_SIZE, PATCH_SIZE), dtype=l30_fm_ds.dtype),
        "HLSS30_Fmask": np.zeros((n_patches, n_s30_frames, PATCH_SIZE, PATCH_SIZE), dtype=s30_fm_ds.dtype),
        "HLSL30_common_mask": np.zeros((n_patches, n_l30_frames, PATCH_SIZE, PATCH_SIZE), dtype=l30_cm_ds.dtype),
        "HLSS30_common_mask": np.zeros((n_patches, n_s30_frames, PATCH_SIZE, PATCH_SIZE), dtype=s30_cm_ds.dtype),
        "HARMONIZED_metric": np.full((n_patches, n_harm_frames, PATCH_SIZE, PATCH_SIZE), np.nan, dtype=metric_dtype),
        "HARMONIZED_common_mask": np.zeros((n_patches, n_harm_frames, PATCH_SIZE, PATCH_SIZE), dtype=harm_cm_ds.dtype),
    }

    l30_fill, l30_scale = get_dataset_metadata(l30_sr_ds)
    s30_fill, s30_scale = get_dataset_metadata(s30_sr_ds)

    scale_factors = {
        "HLSL30": l30_scale,
        "HLSS30": s30_scale,
    }
    fill_values = {
        "HLSL30": l30_fill,
        "HLSS30": s30_fill,
    }

    mask_fill_values = {
        "HLSL30_Fmask": l30_fm_ds.attrs.get("_FillValue", getattr(l30_fm_ds, "fillvalue", 255)),
        "HLSL30_common_mask": l30_cm_ds.attrs.get("_FillValue", getattr(l30_cm_ds, "fillvalue", 255)),
        "HLSS30_Fmask": s30_fm_ds.attrs.get("_FillValue", getattr(s30_fm_ds, "fillvalue", 255)),
        "HLSS30_common_mask": s30_cm_ds.attrs.get("_FillValue", getattr(s30_cm_ds, "fillvalue", 255)),
        "HARMONIZED_common_mask": harm_cm_ds.attrs.get("_FillValue", getattr(harm_cm_ds, "fillvalue", 255)),
    }

    tan_sr_ds = None
    if tan_grp is not None and "surface_reflectance" in tan_grp:
        tan_sr_ds = tan_grp["surface_reflectance"]
        n_tan_frames = tan_sr_ds.shape[0]
        n_tan_bands = tan_sr_ds.shape[1]
        chips["TANAGER"] = np.zeros((n_patches, n_tan_frames, n_tan_bands, PATCH_SIZE, PATCH_SIZE), dtype=tan_sr_ds.dtype)
        tan_fill, tan_scale = get_dataset_metadata(tan_sr_ds)
        scale_factors["TANAGER"] = tan_scale
        fill_values["TANAGER"] = tan_fill

    for p_idx, p in enumerate(LAND_COVER_PATCHES):
        r0, c0 = p["r0"], p["c0"]
        chips["HLSL30"][p_idx] = l30_sr_ds[:, :, r0:r0+PATCH_SIZE, c0:c0+PATCH_SIZE]
        chips["HLSS30"][p_idx] = s30_sr_ds[:, :, r0:r0+PATCH_SIZE, c0:c0+PATCH_SIZE]
        chips["HLSL30_Fmask"][p_idx] = l30_fm_ds[:, r0:r0+PATCH_SIZE, c0:c0+PATCH_SIZE]
        chips["HLSS30_Fmask"][p_idx] = s30_fm_ds[:, r0:r0+PATCH_SIZE, c0:c0+PATCH_SIZE]
        chips["HLSL30_common_mask"][p_idx] = l30_cm_ds[:, r0:r0+PATCH_SIZE, c0:c0+PATCH_SIZE]
        chips["HLSS30_common_mask"][p_idx] = s30_cm_ds[:, r0:r0+PATCH_SIZE, c0:c0+PATCH_SIZE]
        if harm_metric_ds is not None:
            chips["HARMONIZED_metric"][p_idx] = harm_metric_ds[:, r0:r0+PATCH_SIZE, c0:c0+PATCH_SIZE]
        chips["HARMONIZED_common_mask"][p_idx] = harm_cm_ds[:, r0:r0+PATCH_SIZE, c0:c0+PATCH_SIZE]
        if tan_sr_ds is not None:
            chips["TANAGER"][p_idx] = tan_sr_ds[:, :, r0:r0+PATCH_SIZE, c0:c0+PATCH_SIZE]

    chips["HARMONIZED_z_score"] = chips["HARMONIZED_metric"]
    # Baseline SC-CCD is derived in Step 4 from the 0% mixture condition of the active target metric.
    chips["BASELINE_SCCCD"] = None

    # Extract baseline PyCCD results directly from master container /PYCCD_Results (if running PyCCD / present)
    # The outer 2-pixel surrounding region is NOT evaluated (initialized to NaN date, 0 count)
    if has_baseline_pyccd and not benchmark_cfg.get("skip_pyccd", False):
        baseline_pyccd = {
            "date": np.full((n_patches, PATCH_SIZE, PATCH_SIZE), np.nan, dtype=np.float64),
            "count": np.zeros((n_patches, PATCH_SIZE, PATCH_SIZE), dtype=np.int32),
        }
        py_date_ds = h5_file[f"{pyccd_grp_name}/change_date_timestamp"]
        py_count_ds = h5_file[f"{pyccd_grp_name}/change_count"]
        for p_idx, p in enumerate(LAND_COVER_PATCHES):
            r0, c0 = p["r0"], p["c0"]
            baseline_pyccd["date"][p_idx, 2:11, 2:11] = py_date_ds[r0+2:r0+11, c0+2:c0+11]
            baseline_pyccd["count"][p_idx, 2:11, 2:11] = py_count_ds[r0+2:r0+11, c0+2:c0+11]
        chips["BASELINE_PYCCD"] = baseline_pyccd
    else:
        chips["BASELINE_PYCCD"] = None

    def _get_harm_attr(attr_name):
        if attr_name in harm_cm_ds.attrs:
            return harm_cm_ds.attrs[attr_name]
        if harm_metric_ds is not None and attr_name in harm_metric_ds.attrs:
            return harm_metric_ds.attrs[attr_name]
        raise KeyError(
            f"Mandatory attribute '{attr_name}' not found on '{harm_field_path}/common_mask'"
            + (f" or '{harm_field_path}/{metric_ds_name}'." if harm_metric_ds is not None else ".")
        )

    if is_z_score:
        if "frame_global_means" not in harm_metric_ds.attrs or "frame_global_stds" not in harm_metric_ds.attrs:
            raise KeyError(
                f"Z-score metric dataset '{harm_field_path}/{metric_ds_name}' lacks mandatory "
                f"'frame_global_means' or 'frame_global_stds' attributes."
            )
        frame_means = harm_metric_ds.attrs["frame_global_means"][:]
        frame_stds = harm_metric_ds.attrs["frame_global_stds"][:]
    elif harm_metric_ds is not None:
        frame_means = harm_metric_ds.attrs["frame_global_means"][:] if "frame_global_means" in harm_metric_ds.attrs else None
        frame_stds = harm_metric_ds.attrs["frame_global_stds"][:] if "frame_global_stds" in harm_metric_ds.attrs else None
    else:
        frame_means = None
        frame_stds = None

    raw_source_grid = _get_harm_attr("source_grid")
    metadata = {
        "target_metric": benchmark_cfg["target_metric"],
        "metric_dataset_name": metric_ds_name,
        "harm_acq_times": _get_harm_attr("acquisition_time")[:],
        "harm_source_grid": np.array([g.decode() if isinstance(g, bytes) else str(g) for g in raw_source_grid]),
        "harm_source_idx": _get_harm_attr("source_frame_index")[:],
        "frame_global_means": frame_means,
        "frame_global_stds": frame_stds,
        "l30_acq_times": l30_sr_ds.attrs["acquisition_time"][:],
        "s30_acq_times": s30_sr_ds.attrs["acquisition_time"][:],
        "scale_factors": scale_factors,
        "fill_values": fill_values,
        "mask_fill_values": mask_fill_values,
        "GeoTransform": l30_sr_ds.attrs.get("GeoTransform"),
        "spatial_ref": l30_sr_ds.attrs.get("spatial_ref"),
    }
    if tan_sr_ds is not None:
        metadata["tan_acq_times"] = tan_sr_ds.attrs.get("acquisition_time")
        metadata["tanager_good_wavelengths"] = tan_sr_ds.attrs.get("all_good_wavelengths")
        metadata["tanager_wavelengths"] = tan_sr_ds.attrs.get("wavelengths")

    print(f"Extracted baseline chips across {n_patches} strata:")
    print(f"  HLSL30: {chips['HLSL30'].shape} ({n_l30_frames} Landsat acquisitions, scale={scale_factors['HLSL30']})")
    print(f"  HLSS30: {chips['HLSS30'].shape} ({n_s30_frames} Sentinel-2 acquisitions, scale={scale_factors['HLSS30']})")
    if tan_sr_ds is not None:
        print(f"  TANAGER: {chips['TANAGER'].shape} ({n_tan_frames} hyperspectral frames, scale={scale_factors['TANAGER']})")
    print(f"  HARMONIZED ({metric_ds_name}): {chips['HARMONIZED_metric'].shape} ({n_harm_frames} virtual constellation frames)")

    return chips, metadata

def load_all_target_spectra(splib_base=SPLIB_BASE, tanager_wavelengths=None):
    """
    Loads and resamples the 10 USGS splib07 target materials for Landsat-8,
    Sentinel-2, and Tanager-1 sensors.
    """
    asd_dir = os.path.join(splib_base, "ASCIIdata_splib07b_cvASD")
    l8_dir  = os.path.join(splib_base, "ASCIIdata_splib07b_rsLandsat8")
    s2_dir  = os.path.join(splib_base, "ASCIIdata_splib07b_rsSentinel2")

    asd_wave_f = os.path.join(asd_dir, "s07_ASD_Wavelengths_ASD_0.35-2.5_microns_2151_ch.txt")
    if not os.path.exists(asd_wave_f):
        raise FileNotFoundError(f"ASD wavelength file not found: {asd_wave_f}")

    asd_wave_nm = np.loadtxt(asd_wave_f, skiprows=1) * 1000.0

    spectra_by_material = []
    for item in TARGET_MATERIALS:
        p_asd = os.path.join(asd_dir, item["asd_rel"])
        p_l8  = os.path.join(l8_dir,  item["l8_rel"])
        p_s2  = os.path.join(s2_dir,  item["s2_rel"])

        r_asd = np.loadtxt(p_asd, skiprows=1)
        r_l8  = np.loadtxt(p_l8,  skiprows=1)
        r_s2  = np.loadtxt(p_s2,  skiprows=1)

        r_asd[r_asd < 0] = np.nan
        r_l8[r_l8 < 0]   = np.nan
        r_s2[r_s2 < 0]   = np.nan

        spec_l8 = r_l8.copy().astype(np.float32)
        spec_s2 = r_s2[S2_SUB_INDICES].astype(np.float32)

        if tanager_wavelengths is not None:
            valid_asd = ~np.isnan(r_asd)
            interp_fn = scipy.interpolate.interp1d(
                asd_wave_nm[valid_asd],
                r_asd[valid_asd],
                kind='linear',
                bounds_error=False,
                fill_value='extrapolate'
            )
            spec_tanager = interp_fn(tanager_wavelengths).astype(np.float32)
            spec_tanager = np.clip(spec_tanager, 0.0, 1.0)
        else:
            spec_tanager = None

        spectra_by_material.append({
            "id": item["id"],
            "name": item["name"],
            "contrast": item["contrast"],
            "role": item["role"],
            "spec_l8": spec_l8,
            "spec_s2": spec_s2,
            "spec_tanager": spec_tanager,
        })

    return spectra_by_material

# ==============================================================================
# STEP 2 & 3: SIMULATE TARGET METRIC CUBES (BATCHED SLIDING VOLUME)
# ==============================================================================
def _compute_metric_batch(sr_batch, benchmark_cfg):
    """Compute unnormalized metric maps for a 4D reflectance batch (B, bands, H, W)."""
    simulator = benchmark_cfg["simulator"]
    if callable(simulator):
        return simulator(
            sr_batch,
            tile_size=TILE_SIZE,
            stride=SLIDING_STRIDE,
            num_endmembers=NUM_ENDMEMBERS,
        )
    if simulator == "sliding_volume":
        return sc.process_volume_sliding_tile_batch(
            sr_batch,
            tile_size=TILE_SIZE,
            stride=SLIDING_STRIDE,
            num_endmembers=NUM_ENDMEMBERS,
            return_neighborhood=False,
        )
    if simulator == "sliding_nbhd":
        _, nbhd_maps = sc.process_volume_sliding_tile_batch(
            sr_batch,
            tile_size=TILE_SIZE,
            stride=SLIDING_STRIDE,
            num_endmembers=NUM_ENDMEMBERS,
            return_neighborhood=True,
        )
        return nbhd_maps
    if simulator == "growing_volume":
        sep_thresh = float(benchmark_cfg.get("separability_threshold", SEPARABILITY_THRESHOLD))
        return sc.process_growing_volume_sliding_tile_batch(
            sr_batch,
            tile_size=TILE_SIZE,
            stride=SLIDING_STRIDE,
            num_endmembers=NUM_ENDMEMBERS,
            separability_threshold=sep_thresh,
            return_neighborhood=False,
        )
    if simulator == "growing_nbhd":
        sep_thresh = float(benchmark_cfg.get("separability_threshold", SEPARABILITY_THRESHOLD))
        _, nbhd_maps = sc.process_growing_volume_sliding_tile_batch(
            sr_batch,
            tile_size=TILE_SIZE,
            stride=SLIDING_STRIDE,
            num_endmembers=NUM_ENDMEMBERS,
            separability_threshold=sep_thresh,
            return_neighborhood=True,
        )
        return nbhd_maps
    raise ValueError(f"Unknown simulator '{simulator}' in metric config for '{benchmark_cfg['target_metric']}'")


def _apply_metric_normalization(metric_vals, valid_mask, means_sensor, stds_sensor, is_z_score):
    """Apply log-space Z-score normalization or mask raw metric values."""
    if not is_z_score:
        return np.where(valid_mask, metric_vals, np.nan).astype(np.float32)

    m_exp = means_sensor[np.newaxis, :, np.newaxis, np.newaxis]
    s_exp = stds_sensor[np.newaxis, :, np.newaxis, np.newaxis]
    pos = (metric_vals > 0.0)
    val = pos & valid_mask & (s_exp > 0) & (~np.isnan(m_exp))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(val, (np.log(metric_vals) - m_exp) / s_exp, np.nan).astype(np.float32)


def _prepare_sensor_post_onset(chips, metadata, post_onset_indices, source_grid, source_idx,
                               grid_name, scale_factors, fill_values, means, stds, is_z_score):
    """Extract normalized float32 surface reflectance and metadata for a sensor's post-onset frames."""
    if grid_name not in chips:
        return None

    if is_z_score:
        post_idx = [
            t for t in post_onset_indices
            if source_grid[t] == grid_name and not (np.isnan(means[t]) or np.isnan(stds[t]) or stds[t] <= 0)
        ]
    else:
        post_idx = [t for t in post_onset_indices if source_grid[t] == grid_name]

    if len(post_idx) == 0:
        return None

    local_idx = [source_idx[t] for t in post_idx]
    raw_sr = chips[grid_name][:, local_idx]
    scale = float(scale_factors.get(grid_name, 1.0))
    fill_val = fill_values.get(grid_name)

    flt_sr = raw_sr.astype(np.float32) / scale
    if np.issubdtype(raw_sr.dtype, np.integer):
        flt_sr[raw_sr == fill_val] = np.nan
    elif fill_val is not None and not np.isnan(fill_val):
        flt_sr[np.isclose(raw_sr, fill_val, equal_nan=True)] = np.nan

    return {
        "post_idx": post_idx,
        "flt_sr": flt_sr,
        "means": means[post_idx] if means is not None else None,
        "stds": stds[post_idx] if stds is not None else None,
        "mask": (chips["HARMONIZED_common_mask"][:, post_idx] == 0),
    }


def _simulate_sensor_condition(sensor_bundle, spec_target, f_weight, benchmark_cfg):
    """Inject target spectrum across INJ_OFFSETS and compute simulated metric cubes for one sensor."""
    flt_sr = sensor_bundle["flt_sr"]
    inj_sr = flt_sr.copy()
    for roff, coff in INJ_OFFSETS:
        bg = flt_sr[:, :, :, roff, coff]
        inj_val = (1.0 - f_weight) * bg + f_weight * spec_target
        valid_bg = ~np.isnan(bg).any(axis=-1, keepdims=True)
        inj_sr[:, :, :, roff, coff] = np.where(valid_bg, inj_val, bg)

    n_p, n_t, n_b, H, W = inj_sr.shape
    batch_sr = inj_sr.reshape(n_p * n_t, n_b, H, W)
    metric_vals = _compute_metric_batch(batch_sr, benchmark_cfg).reshape(n_p, n_t, H, W)

    return _apply_metric_normalization(
        metric_vals,
        sensor_bundle["mask"],
        sensor_bundle["means"],
        sensor_bundle["stds"],
        benchmark_cfg["is_z_score"],
    )


def simulate_spectral_complexity_cubes(chips, metadata, target_spectra, onset_ts, benchmark_cfg=None):
    """
    Computes 9x9 sliding volume Gramian metric cubes across all perturbation conditions.
    Utilizes high-throughput batched sliding-window volume unmixing via SpecComplexTorch (GPU),
    vectorizing linear mixture simulations across all 4 patches and post-onset frames.
    """
    if benchmark_cfg is None:
        benchmark_cfg = resolve_benchmark_config()

    metric_name = benchmark_cfg["target_metric"]
    is_z_score = benchmark_cfg["is_z_score"]

    num_materials = len(target_spectra)
    num_fractions = len(MIXTURE_FRACTIONS)
    num_conditions = num_materials * num_fractions

    print(f"\n[Step 2 & 3] Simulating '{metric_name}' across {num_conditions} conditions...")

    harm_acq_times = metadata["harm_acq_times"]
    source_grid = metadata["harm_source_grid"]
    source_idx = metadata["harm_source_idx"]
    means = metadata["frame_global_means"]
    stds = metadata["frame_global_stds"]

    n_frames = len(harm_acq_times)
    n_patches = len(LAND_COVER_PATCHES)

    # 1. Identify pre-onset and post-onset frame indices
    pre_onset_mask = harm_acq_times < onset_ts
    post_onset_indices = np.where(~pre_onset_mask)[0]
    pre_onset_indices = np.where(pre_onset_mask)[0]

    print(f"Timeline partitioning: {len(pre_onset_indices)} pre-onset frames, {len(post_onset_indices)} post-onset frames.")

    # 2. Extract or precompute unperturbed baseline metric series for all patches
    baseline_chip = chips.get("HARMONIZED_metric")
    if baseline_chip is None:
        baseline_chip = chips.get("HARMONIZED_z_score")

    if baseline_chip is not None and np.count_nonzero(~np.isnan(baseline_chip)) > 0:
        print(f"Using precomputed baseline '{metric_name}' time series from master container chips...")
        unperturbed_metric = baseline_chip.copy()
    else:
        print(f"Precomputing unperturbed baseline '{metric_name}' time series for all patches...")
        unperturbed_metric = np.full((n_patches, n_frames, PATCH_SIZE, PATCH_SIZE), np.nan, dtype=np.float32)

        scale_factors = metadata["scale_factors"]
        fill_values = metadata["fill_values"]
        tan_gw = metadata.get("tanager_good_wavelengths")

        for t in range(n_frames):
            if is_z_score:
                mu_t = means[t]
                std_t = stds[t]
                if np.isnan(mu_t) or np.isnan(std_t) or std_t <= 0:
                    continue

            grid_name = source_grid[t]
            local_idx = source_idx[t]
            if grid_name not in chips:
                continue

            scale = scale_factors[grid_name]
            fill_val = fill_values[grid_name]

            raw_patches = chips[grid_name][:, local_idx]  # (n_patches, bands, H, W)
            flt_sr = raw_patches.astype(np.float32) / float(scale)
            if np.issubdtype(raw_patches.dtype, np.integer):
                flt_sr[raw_patches == fill_val] = np.nan
            elif fill_val is not None and not np.isnan(fill_val):
                flt_sr[np.isclose(raw_patches, fill_val, equal_nan=True)] = np.nan

            if grid_name == "TANAGER" and tan_gw is not None:
                gw_mask = tan_gw[local_idx].astype(bool)
                eval_sr = flt_sr[:, gw_mask, ...]
            else:
                eval_sr = flt_sr

            metric_maps = _compute_metric_batch(eval_sr, benchmark_cfg)
            valid_masks = (chips["HARMONIZED_common_mask"][:, t] == 0)
            if is_z_score:
                out_maps, _, _ = sc.calculate_global_z_score_batch(
                    metric_maps,
                    valid_pixel_mask=valid_masks,
                    array_mean=mu_t,
                    array_std=std_t,
                )
            else:
                out_maps = np.where(valid_masks, metric_maps, np.nan).astype(np.float32)
            unperturbed_metric[:, t] = out_maps

    # 3. Simulate post-onset linear mixture across all conditions using batched tensors
    simulated_cubes = np.zeros((num_conditions, n_patches, n_frames, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)

    # Initialize all conditions with unperturbed baseline metric series
    for c_idx in range(num_conditions):
        for p_idx in range(n_patches):
            simulated_cubes[c_idx, p_idx] = unperturbed_metric[p_idx].copy()

    scale_factors = metadata["scale_factors"]
    fill_values = metadata["fill_values"]

    sensor_specs = [
        ("HLSL30", "spec_l8"),
        ("HLSS30", "spec_s2"),
        ("TANAGER", "spec_tanager"),
    ]
    sensor_bundles = {
        grid_name: _prepare_sensor_post_onset(
            chips, metadata, post_onset_indices, source_grid, source_idx,
            grid_name, scale_factors, fill_values, means, stds, is_z_score,
        )
        for grid_name, _ in sensor_specs
    }

    t_start_sim = time.perf_counter()
    cond_counter = 0

    for m_idx, mat in enumerate(target_spectra):
        for f_idx, f_weight in enumerate(MIXTURE_FRACTIONS):
            for grid_name, spec_key in sensor_specs:
                bundle = sensor_bundles[grid_name]
                spec_target = mat.get(spec_key)
                if bundle is not None and spec_target is not None:
                    simulated_cubes[cond_counter][:, bundle["post_idx"]] = _simulate_sensor_condition(
                        bundle, spec_target, f_weight, benchmark_cfg
                    )
            cond_counter += 1

    t_elapsed_sim = time.perf_counter() - t_start_sim
    print(f"Completed simulation of {num_conditions} conditions in {t_elapsed_sim:.2f} s ({t_elapsed_sim/num_conditions:.3f} s/condition).")

    return simulated_cubes, unperturbed_metric


# ==============================================================================
# STEP 4: RUN HARMONIZED SC-CCD BREAK DETECTION
# ==============================================================================
def run_scccd_benchmark(sim_z_cubes, chips, metadata, target_spectra, onset_ts, baseline_scccd=None, return_spatial=True, benchmark_cfg=None):
    """
    Executes Harmonized SC-CCD break regression across all test instances.
    Evaluates the inner 9x9 region of each 13x13 patch across time to accurately characterize
    the spatial impact on neighboring pixels when modifying the reflectance of implanted pixels.
    The outer 2-pixel surrounding region is NOT evaluated by SC-CCD.
    Evaluates detected breaks against the 0% mixture baseline for the active target metric.
    """
    if benchmark_cfg is None:
        benchmark_cfg = resolve_benchmark_config()

    print(f"\n[Step 4] Running Harmonized SC-CCD break detection on '{benchmark_cfg['target_metric']}' inner 9x9 regions (outer 2px not evaluated)...")

    if baseline_scccd is None and isinstance(chips, dict):
        baseline_scccd = chips.get("BASELINE_SCCCD")

    harm_acq_times = metadata["harm_acq_times"]
    frac_years = scccm.extract_fractional_years(harm_acq_times)
    X_full = scccm.build_harmonic_matrix(frac_years)

    common_mask = chips["HARMONIZED_common_mask"]
    valid_mask_all = (common_mask == 0)

    num_materials = len(target_spectra)
    num_fractions = len(MIXTURE_FRACTIONS)
    n_patches = len(LAND_COVER_PATCHES)
    num_conditions = num_materials * num_fractions
    total_records = num_conditions * n_patches * len(INJ_OFFSETS)

    derive_baseline_from_zero = (baseline_scccd is None)
    zero_frac_indices = np.where(np.isclose(MIXTURE_FRACTIONS, 0.0))[0]
    zero_frac_idx = int(zero_frac_indices[0]) if len(zero_frac_indices) > 0 else None

    if derive_baseline_from_zero:
        baseline_scccd = {
            "date": np.full((n_patches, PATCH_SIZE, PATCH_SIZE), np.nan, dtype=np.float64),
            "count": np.zeros((n_patches, PATCH_SIZE, PATCH_SIZE), dtype=np.int32),
        }
        if zero_frac_idx == 0:
            print("Deriving SC-CCD baseline from 0% mixture condition (no full-scene SC-CCD evaluation required)...")
        else:
            src_label = f"0% mixture condition (fraction idx {zero_frac_idx})" if zero_frac_idx is not None else "unperturbed patch chips"
            print(f"Deriving SC-CCD baseline from {src_label} (no full-scene SC-CCD evaluation required)...")
            for p_idx in range(n_patches):
                if zero_frac_idx is not None:
                    y_base_patch = sim_z_cubes[zero_frac_idx, p_idx]
                else:
                    base_series = chips.get("HARMONIZED_metric", chips.get("HARMONIZED_z_score"))
                    y_base_patch = base_series[p_idx]
                y_base_inner = y_base_patch[:, 2:11, 2:11]
                valid_base_inner = valid_mask_all[p_idx, :, 2:11, 2:11] & ~np.isnan(y_base_inner)
                base_res = scccm._process_row_chunk((
                    0, 9, 9,
                    y_base_inner, valid_base_inner,
                    frac_years, X_full, harm_acq_times,
                    scccm.MIN_SAMPLES, scccm.CHANGE_PROBABILITY, scccm.CONSECUTIVE_ANOMALIES
                ))
                baseline_scccd["date"][p_idx, 2:11, 2:11] = base_res[6]
                baseline_scccd["count"][p_idx, 2:11, 2:11] = base_res[7]
            if isinstance(chips, dict):
                chips["BASELINE_SCCCD"] = baseline_scccd

    results_table = np.zeros(total_records, dtype=BREAK_RECORD_DTYPE)
    scccd_change_dates = np.full((num_conditions, n_patches, PATCH_SIZE, PATCH_SIZE), np.nan, dtype=np.float64)
    scccd_change_counts = np.zeros((num_conditions, n_patches, PATCH_SIZE, PATCH_SIZE), dtype=np.int32)
    scccd_segment_list = []

    # Prepare chunks for parallel execution
    chunk_list = []
    chunk_meta = []
    cond_idx = 0

    for m_idx, mat in enumerate(target_spectra):
        m_id = mat["id"].encode("utf-8")
        m_name = mat["name"].encode("utf-8")

        for f_idx, f_weight in enumerate(MIXTURE_FRACTIONS):
            for p_idx, p in enumerate(LAND_COVER_PATCHES):
                p_id = p["id"].encode("utf-8")
                p_name = p["name"].encode("utf-8")
                r0, c0 = p["r0"], p["c0"]

                # Run CCD row chunk ONLY across the inner 9x9 region (rows 2:11, cols 2:11)
                # The outer 2-pixel surrounding region is NOT evaluated by SC-CCD
                y_data_patch = sim_z_cubes[cond_idx, p_idx]
                valid_patch = valid_mask_all[p_idx]

                y_inner = y_data_patch[:, 2:11, 2:11]
                valid_inner = valid_patch[:, 2:11, 2:11] & ~np.isnan(y_inner)

                chunk_args = (
                    0, 9, 9,
                    y_inner, valid_inner,
                    frac_years, X_full, harm_acq_times,
                    scccm.MIN_SAMPLES, scccm.CHANGE_PROBABILITY, scccm.CONSECUTIVE_ANOMALIES
                )
                chunk_list.append(chunk_args)
                chunk_meta.append((cond_idx, p_idx, m_id, m_name, f_weight, p_id, p_name, r0, c0, y_inner, valid_inner))

            cond_idx += 1

    print(f"Parallel dispatching {len(chunk_list)} SC-CCD 9x9 chunks across all CPU cores...")
    results_gen = Parallel(n_jobs=-1, return_as='generator')(
        delayed(scccm._process_row_chunk)(args) for args in chunk_list
    )

    rec_idx = 0
    for meta, res in zip(chunk_meta, tqdm(results_gen, total=len(chunk_list), desc="SC-CCD chunks")):
        (cond_idx, p_idx, m_id, m_name, f_weight, p_id, p_name, r0, c0, y_inner, valid_inner) = meta
        chunk_pred = res[2]
        chunk_date = res[6]
        chunk_count = res[7]
        chunk_segments = res[8] if len(res) > 8 else {}

        if derive_baseline_from_zero and zero_frac_idx == 0 and cond_idx == 0:
            baseline_scccd["date"][p_idx, 2:11, 2:11] = chunk_date
            baseline_scccd["count"][p_idx, 2:11, 2:11] = chunk_count
            if p_idx == n_patches - 1 and isinstance(chips, dict):
                chips["BASELINE_SCCCD"] = baseline_scccd

        # Record spatial results for inner 9x9 evaluated region; store post-onset break date if present
        for r_in in range(9):
            for c_in in range(9):
                p_segs = chunk_segments.get((r_in, c_in), [])
                p_cnt = len([s for s in p_segs if s.get("has_break", False)])
                scccd_change_counts[cond_idx, p_idx, 2 + r_in, 2 + c_in] = p_cnt

                eff_ts_p = np.nan
                for s in p_segs:
                    if s.get("has_break", False):
                        b_ts_cand = s.get("break_date", np.nan)
                        c_ts_cand = s.get("confirm_date", np.nan)
                        if b_ts_cand >= onset_ts:
                            eff_ts_p = b_ts_cand
                            break
                        elif c_ts_cand >= onset_ts:
                            run_idx = [k for k in range(s["break_idx"], s["confirm_idx"] + 1)
                                       if valid_inner[k, r_in, c_in] and harm_acq_times[k] >= onset_ts]
                            eff_ts_p = float(harm_acq_times[run_idx[0]]) if run_idx else c_ts_cand
                            break
                scccd_change_dates[cond_idx, p_idx, 2 + r_in, 2 + c_in] = eff_ts_p

        for p_num, (roff, coff) in enumerate(INJ_OFFSETS, 1):
            scene_r = r0 + roff
            scene_c = c0 + coff

            inner_r = roff - 2
            inner_c = coff - 2
            b_count = int(chunk_count[inner_r, inner_c])
            pixel_segs = chunk_segments.get((inner_r, inner_c), [])

            # Parse all segments and identify post-onset breaks
            post_onset_breaks = []
            for s in pixel_segs:
                has_b = s.get("has_break", False)
                b_ts = s.get("break_date", np.nan)
                c_ts = s.get("confirm_date", np.nan)
                is_post = False
                eff_b_ts = np.nan

                if has_b:
                    if b_ts >= onset_ts:
                        is_post = True
                        eff_b_ts = b_ts
                    elif c_ts >= onset_ts:
                        run_idx = [k for k in range(s["break_idx"], s["confirm_idx"] + 1)
                                   if valid_inner[k, inner_r, inner_c] and harm_acq_times[k] >= onset_ts]
                        eff_b_ts = float(harm_acq_times[run_idx[0]]) if run_idx else c_ts
                        is_post = True

                    if is_post:
                        post_onset_breaks.append({
                            "segment": s,
                            "break_timestamp": eff_b_ts,
                            "confirmation_timestamp": c_ts,
                            "raw_break_timestamp": b_ts,
                        })

                # Segment residual magnitude
                s_start = s["start_idx"]
                s_end = s["end_idx"]
                v_seg = np.where(valid_inner[s_start:s_end+1, inner_r, inner_c])[0] + s_start
                if len(v_seg) > 0:
                    act_s = y_inner[v_seg, inner_r, inner_c]
                    pred_s = chunk_pred[v_seg, inner_r, inner_c]
                    mag_seg = float(np.nanmean(np.abs(act_s - pred_s)))
                else:
                    mag_seg = 0.0

                seg_rec = np.zeros(1, dtype=SEGMENT_RECORD_DTYPE)[0]
                seg_rec["condition_idx"] = cond_idx
                seg_rec["material_id"] = m_id
                seg_rec["material_name"] = m_name
                seg_rec["mixture_fraction"] = f_weight
                seg_rec["patch_id"] = p_id
                seg_rec["patch_name"] = p_name
                seg_rec["pixel_num"] = p_num
                seg_rec["scene_row"] = scene_r
                seg_rec["scene_col"] = scene_c
                seg_rec["segment_num"] = s["segment_idx"]
                seg_rec["start_timestamp"] = s["start_date"]
                seg_rec["end_timestamp"] = s["end_date"]
                seg_rec["has_break"] = has_b
                seg_rec["break_num"] = s.get("break_num", 0)
                seg_rec["break_timestamp"] = eff_b_ts if is_post else b_ts
                seg_rec["confirmation_timestamp"] = c_ts
                seg_rec["is_post_onset"] = is_post
                seg_rec["latency_days"] = float((eff_b_ts - onset_ts) / 86400.0) if is_post else np.nan
                seg_rec["confirmation_latency_days"] = float((c_ts - onset_ts) / 86400.0) if is_post else np.nan
                seg_rec["break_magnitude"] = mag_seg
                seg_rec["rmse"] = float(s["rmse"])
                seg_rec["num_observations"] = int(s["n_points"])
                scccd_segment_list.append(seg_rec)

            # Compare against 0% mixture baseline SC-CCD evaluation for the active target metric
            base_count = int(baseline_scccd["count"][p_idx, roff, coff])
            base_date = float(baseline_scccd["date"][p_idx, roff, coff])

            n_post = len(post_onset_breaks)
            has_mult = (n_post > 1)

            # Detection criteria: break occurred on or after onset date that was not already present in baseline
            if n_post > 0:
                primary_brk = post_onset_breaks[0]
                pri_b_ts = primary_brk["break_timestamp"]
                pri_c_ts = primary_brk["confirmation_timestamp"]
                is_new_break = (
                    (base_count == 0) or
                    np.isnan(base_date) or
                    (b_count > base_count) or
                    (pri_b_ts < base_date)
                )
                detected = is_new_break
                latency = float((pri_b_ts - onset_ts) / 86400.0) if detected else np.nan
                confirm_lat = float((pri_c_ts - onset_ts) / 86400.0) if detected else np.nan
            else:
                pri_b_ts = np.nan
                pri_c_ts = np.nan
                detected = False
                latency = np.nan
                confirm_lat = np.nan

            # Break magnitude: residual jump post-onset
            if detected:
                post_valid = np.where(valid_inner[:, inner_r, inner_c] & (harm_acq_times >= onset_ts))[0]
                if len(post_valid) > 0:
                    actuals = y_inner[post_valid, inner_r, inner_c]
                    preds = chunk_pred[post_valid, inner_r, inner_c]
                    mag = float(np.nanmean(np.abs(actuals - preds)))
                else:
                    mag = 0.0
            else:
                mag = 0.0

            rec = results_table[rec_idx]
            rec["condition_idx"] = cond_idx
            rec["material_id"] = m_id
            rec["material_name"] = m_name
            rec["mixture_fraction"] = f_weight
            rec["patch_id"] = p_id
            rec["patch_name"] = p_name
            rec["pixel_num"] = p_num
            rec["scene_row"] = scene_r
            rec["scene_col"] = scene_c
            rec["break_detected"] = detected
            rec["break_timestamp"] = pri_b_ts if detected else np.nan
            rec["latency_days"] = latency
            rec["break_magnitude"] = mag
            rec["p_value"] = 0.99 if detected else 0.0
            rec["total_breaks"] = b_count
            rec["post_onset_breaks"] = n_post
            rec["has_multiple_post_breaks"] = has_mult
            rec["confirmation_timestamp"] = pri_c_ts if detected else np.nan
            rec["confirmation_latency_days"] = confirm_lat

            rec_idx += 1

    detected_count = np.sum(results_table["break_detected"])
    multiple_break_count = np.sum(results_table["has_multiple_post_breaks"])
    scccd_segments = np.array(scccd_segment_list, dtype=SEGMENT_RECORD_DTYPE)
    print(f"SC-CCD complete: {detected_count}/{total_records} breaks detected ({detected_count/total_records*100:.1f}%).")
    print(f"SC-CCD multiple post-implant breaks: {multiple_break_count}/{total_records} ({multiple_break_count/total_records*100:.1f}%).")
    print(f"SC-CCD total segment models recorded: {len(scccd_segments)} across {total_records} instances.")

    spatial_results = {
        "change_date": scccd_change_dates,
        "change_count": scccd_change_counts,
    }
    if return_spatial:
        return results_table, spatial_results, scccd_segments
    return results_table, scccd_segments


# ==============================================================================
# STEP 5: RUN LANDSAT PYCCD BREAK DETECTION
# ==============================================================================
def _eval_pyccd_pixel(ordinal_dates, blues, greens, reds, nirs, swir1s, swir2s, nominal_thermals, qas_pixel, proc_params):
    """
    Worker function to execute PyCCD detection on a single pixel time series in a parallel subprocess.
    """
    pccd.patch_pyccd()
    usable_count = int(np.count_nonzero((qas_pixel == 1) | (qas_pixel == 2) | (qas_pixel == 4)))
    if usable_count < pccd.MIN_CLEAR_SAMPLES:
        return []
    try:
        res = ccd.detect(
            ordinal_dates,
            blues, greens, reds, nirs, swir1s, swir2s,
            nominal_thermals,
            qas_pixel,
            params=proc_params
        )
        return res.get("change_models", [])
    except Exception:
        return []


def run_pyccd_benchmark(chips, metadata, target_spectra, onset_ts, baseline_pyccd=None, return_spatial=True):
    """
    Executes USGS LCMAP Landsat PyCCD break detection across all 800 test instances.
    Only evaluates the 4 implanted pixels per patch for each perturbation condition.
    Because PyCCD has no spatial context for neighboring pixels, the neighboring baseline
    pixels copy the baseline PyCCD evaluation (produced by pyccd_landsat_main.py)
    to maintain the full 13x13 patch output array size.
    """
    print("\n[Step 5] Running USGS LCMAP Landsat PyCCD on 4 implanted pixels per patch...")

    if baseline_pyccd is None and isinstance(chips, dict):
        baseline_pyccd = chips.get("BASELINE_PYCCD")

    if baseline_pyccd is None:
        raise RuntimeError(
            f"Baseline PyCCD dataset '/PYCCD_Results' was not found in chips or master container '{MASTER_H5_PATH}'. "
            f"Please run pyccd_landsat_main.py first before executing the stratified patch benchmark."
        )

    l30_acq_times = metadata["l30_acq_times"]
    l30_dates = [datetime.datetime.fromtimestamp(t, tz=datetime.timezone.utc).date() for t in l30_acq_times]
    ordinal_dates = np.array([d.toordinal() for d in l30_dates])
    onset_ordinal = datetime.datetime.fromtimestamp(onset_ts, tz=datetime.timezone.utc).date().toordinal()

    n_l30_frames = len(l30_acq_times)
    nominal_thermals = np.full(n_l30_frames, pccd.NOMINAL_THERMAL_KELVIN_SCALED, dtype=np.int16)

    num_materials = len(target_spectra)
    num_fractions = len(MIXTURE_FRACTIONS)
    n_patches = len(LAND_COVER_PATCHES)
    num_conditions = num_materials * num_fractions
    total_records = num_conditions * n_patches * len(INJ_OFFSETS)

    results_table = np.zeros(total_records, dtype=BREAK_RECORD_DTYPE)
    pyccd_change_dates = np.full((num_conditions, n_patches, PATCH_SIZE, PATCH_SIZE), np.nan, dtype=np.float64)
    pyccd_change_counts = np.zeros((num_conditions, n_patches, PATCH_SIZE, PATCH_SIZE), dtype=np.int32)
    pyccd_segment_list = []

    # Initialize all condition spatial grids with baseline PyCCD results
    for p_idx in range(n_patches):
        pyccd_change_dates[:, p_idx] = baseline_pyccd["date"][p_idx]
        pyccd_change_counts[:, p_idx] = baseline_pyccd["count"][p_idx]

    proc_params = {
        "QA_BITPACKED": False,
        "QA_FILL": 0,
        "QA_CLEAR": 1,
        "QA_WATER": 2,
        "QA_SHADOW": 3,
        "QA_SNOW": 4,
        "QA_CLOUD": 5,
        "LASSO_MAX_ITER": 2000,
    }

    # Post-onset Landsat frame indices
    post_onset_l30 = np.where(l30_acq_times >= onset_ts)[0]

    l30_scale = metadata["scale_factors"]["HLSL30"]
    l30_fill = metadata["fill_values"]["HLSL30"]

    # Pre-build injected pixel time series for all evaluations
    pyccd_tasks = []
    pyccd_meta = []
    cond_idx = 0

    for m_idx, mat in enumerate(target_spectra):
        m_id = mat["id"].encode("utf-8")
        m_name = mat["name"].encode("utf-8")
        spec_l8_flt = mat["spec_l8"]

        for f_idx, f_weight in enumerate(MIXTURE_FRACTIONS):
            for p_idx, p in enumerate(LAND_COVER_PATCHES):
                p_id = p["id"].encode("utf-8")
                p_name = p["name"].encode("utf-8")
                r0, c0 = p["r0"], p["c0"]

                l30_patch = chips["HLSL30"][p_idx]          # shape: (n_frames, 7, PATCH_SIZE, PATCH_SIZE)
                fmask_patch = chips["HLSL30_Fmask"][p_idx]  # shape: (n_frames, PATCH_SIZE, PATCH_SIZE)
                cmask_patch = chips["HLSL30_common_mask"][p_idx] # shape: (n_frames, PATCH_SIZE, PATCH_SIZE)

                # ONLY evaluate the 4 implanted pixels per patch
                for p_num, (roff, coff) in enumerate(INJ_OFFSETS, 1):
                    scene_r = r0 + roff
                    scene_c = c0 + coff

                    # Extract raw 6-band time series
                    blues = l30_patch[:, 1, roff, coff].copy()
                    greens = l30_patch[:, 2, roff, coff].copy()
                    reds = l30_patch[:, 3, roff, coff].copy()
                    nirs = l30_patch[:, 4, roff, coff].copy()
                    swir1s = l30_patch[:, 5, roff, coff].copy()
                    swir2s = l30_patch[:, 6, roff, coff].copy()

                    # Inject target mixture for post-onset acquisitions
                    for t in post_onset_l30:
                        obs_pixel = np.array([blues[t], greens[t], reds[t], nirs[t], swir1s[t], swir2s[t]])
                        if not np.any(obs_pixel == l30_fill):
                            blues[t] = int(round((1.0 - f_weight) * blues[t] + f_weight * spec_l8_flt[1] * l30_scale))
                            greens[t] = int(round((1.0 - f_weight) * greens[t] + f_weight * spec_l8_flt[2] * l30_scale))
                            reds[t] = int(round((1.0 - f_weight) * reds[t] + f_weight * spec_l8_flt[3] * l30_scale))
                            nirs[t] = int(round((1.0 - f_weight) * nirs[t] + f_weight * spec_l8_flt[4] * l30_scale))
                            swir1s[t] = int(round((1.0 - f_weight) * swir1s[t] + f_weight * spec_l8_flt[5] * l30_scale))
                            swir2s[t] = int(round((1.0 - f_weight) * swir2s[t] + f_weight * spec_l8_flt[6] * l30_scale))

                    fm_pixel = fmask_patch[:, roff, coff]
                    cm_pixel = cmask_patch[:, roff, coff]
                    sr_pixel_bands = np.column_stack([blues, greens, reds, nirs, swir1s, swir2s])
                    qas_pixel = pccd.decode_categorical_qa(fm_pixel, cm_pixel, sr_pixel_bands, fill_val=l30_fill)

                    task_args = (
                        ordinal_dates, blues, greens, reds, nirs, swir1s, swir2s,
                        nominal_thermals, qas_pixel, proc_params
                    )
                    pyccd_tasks.append(task_args)
                    pyccd_meta.append((cond_idx, p_idx, m_id, m_name, f_weight, p_id, p_name, p_num, roff, coff, scene_r, scene_c))

            cond_idx += 1

    print(f"Parallel dispatching {len(pyccd_tasks)} PyCCD pixel evaluations across all CPU cores (batch_size=64)...")
    results_gen = Parallel(n_jobs=-1, batch_size=64, return_as='generator')(
        delayed(_eval_pyccd_pixel)(*task) for task in pyccd_tasks
    )

    rec_idx = 0
    for meta, models in zip(pyccd_meta, tqdm(results_gen, total=len(pyccd_tasks), desc="PyCCD pixels")):
        (cond_idx, p_idx, m_id, m_name, f_weight, p_id, p_name, p_num, roff, coff, scene_r, scene_c) = meta

        breaks = [m for m in models if m.get("change_probability", 0) > 0]
        b_count = len(breaks)
        post_onset_breaks = []

        for m_idx_seg, m in enumerate(models, 1):
            s_day = m.get("start_day")
            e_day = m.get("end_day")
            b_day = m.get("break_day")
            has_b = (b_day is not None and b_day > 0 and m.get("change_probability", 0) > 0)

            s_dt = datetime.date.fromordinal(s_day)
            s_ts = datetime.datetime(s_dt.year, s_dt.month, s_dt.day, tzinfo=datetime.timezone.utc).timestamp()
            e_dt = datetime.date.fromordinal(e_day)
            e_ts = datetime.datetime(e_dt.year, e_dt.month, e_dt.day, tzinfo=datetime.timezone.utc).timestamp()

            if has_b:
                b_dt = datetime.date.fromordinal(b_day)
                b_time = datetime.datetime(b_dt.year, b_dt.month, b_dt.day, tzinfo=datetime.timezone.utc).timestamp()
                is_post = (b_day >= onset_ordinal)
                lat_seg = float((b_time - onset_ts) / 86400.0) if is_post else np.nan
                mags = m.get("magnitudes", [0.0])
                mag_seg = float(np.linalg.norm(mags))
                if is_post:
                    post_onset_breaks.append((b_time, lat_seg, mag_seg))
            else:
                b_time = np.nan
                is_post = False
                lat_seg = np.nan
                mag_seg = 0.0

            seg_rec = np.zeros(1, dtype=SEGMENT_RECORD_DTYPE)[0]
            seg_rec["condition_idx"] = cond_idx
            seg_rec["material_id"] = m_id
            seg_rec["material_name"] = m_name
            seg_rec["mixture_fraction"] = f_weight
            seg_rec["patch_id"] = p_id
            seg_rec["patch_name"] = p_name
            seg_rec["pixel_num"] = p_num
            seg_rec["scene_row"] = scene_r
            seg_rec["scene_col"] = scene_c
            seg_rec["segment_num"] = m_idx_seg
            seg_rec["start_timestamp"] = s_ts
            seg_rec["end_timestamp"] = e_ts
            seg_rec["has_break"] = has_b
            seg_rec["break_num"] = m_idx_seg if has_b else 0
            seg_rec["break_timestamp"] = b_time
            seg_rec["confirmation_timestamp"] = b_time
            seg_rec["is_post_onset"] = is_post
            seg_rec["latency_days"] = lat_seg
            seg_rec["confirmation_latency_days"] = lat_seg
            seg_rec["break_magnitude"] = mag_seg
            rmse_val = m.get("rmse", [0.0])
            seg_rec["rmse"] = float(np.mean(rmse_val)) if hasattr(rmse_val, '__len__') else float(rmse_val)
            seg_rec["num_observations"] = int(m.get("observation_count", 0))
            pyccd_segment_list.append(seg_rec)

        # Compare against baseline PyCCD evaluation (produced by pyccd_landsat_main.py)
        base_count = int(baseline_pyccd["count"][p_idx, roff, coff])
        base_date = float(baseline_pyccd["date"][p_idx, roff, coff])

        n_post = len(post_onset_breaks)
        has_mult = (n_post > 1)

        if n_post > 0:
            pri_b_ts, pri_lat, pri_mag = post_onset_breaks[0]
            has_break_post_onset = (not np.isnan(pri_b_ts)) and (pri_b_ts >= onset_ts)
            is_new_break = has_break_post_onset and (
                (base_count == 0) or
                np.isnan(base_date) or
                (b_count > base_count) or
                (pri_b_ts < base_date)
            )
            detected = is_new_break
            break_ts = pri_b_ts if detected else np.nan
            latency = pri_lat if detected else np.nan
            mag = pri_mag if detected else 0.0
        else:
            detected = False
            break_ts = np.nan
            latency = np.nan
            mag = 0.0

        # Update the patch spatial arrays for the implanted pixel
        pyccd_change_dates[cond_idx, p_idx, roff, coff] = break_ts if detected else np.nan
        pyccd_change_counts[cond_idx, p_idx, roff, coff] = b_count

        rec = results_table[rec_idx]
        rec["condition_idx"] = cond_idx
        rec["material_id"] = m_id
        rec["material_name"] = m_name
        rec["mixture_fraction"] = f_weight
        rec["patch_id"] = p_id
        rec["patch_name"] = p_name
        rec["pixel_num"] = p_num
        rec["scene_row"] = scene_r
        rec["scene_col"] = scene_c
        rec["break_detected"] = detected
        rec["break_timestamp"] = break_ts
        rec["latency_days"] = latency
        rec["break_magnitude"] = mag
        rec["p_value"] = 1.0 if detected else 0.0
        rec["total_breaks"] = b_count
        rec["post_onset_breaks"] = n_post
        rec["has_multiple_post_breaks"] = has_mult
        rec["confirmation_timestamp"] = break_ts
        rec["confirmation_latency_days"] = latency

        rec_idx += 1

    detected_count = np.sum(results_table["break_detected"])
    multiple_break_count = np.sum(results_table["has_multiple_post_breaks"])
    pyccd_segments = np.array(pyccd_segment_list, dtype=SEGMENT_RECORD_DTYPE)
    print(f"PyCCD complete: {detected_count}/{total_records} breaks detected ({detected_count/total_records*100:.1f}%).")
    print(f"PyCCD multiple post-implant breaks: {multiple_break_count}/{total_records} ({multiple_break_count/total_records*100:.1f}%).")
    print(f"PyCCD total segment models recorded: {len(pyccd_segments)} across {total_records} instances.")

    spatial_results = {
        "change_date": pyccd_change_dates,
        "change_count": pyccd_change_counts,
    }
    if return_spatial:
        return results_table, spatial_results, pyccd_segments
    return results_table, pyccd_segments


# ==============================================================================
# STEP 6: COMMIT BENCHMARK DATASET TO MASTER HDF5 FILE
# ==============================================================================
def _build_target_materials_array(target_spectra):
    """Pack target material metadata (id, name, contrast, role) into a structured array."""
    arr = np.zeros(len(target_spectra), dtype=TARGET_MATERIAL_DTYPE)
    for idx, mat in enumerate(target_spectra):
        arr[idx]["id"] = str(mat.get("id", "")).encode("utf-8")[:32]
        arr[idx]["name"] = str(mat.get("name", "")).encode("utf-8")[:64]
        arr[idx]["contrast"] = str(mat.get("contrast", "")).encode("utf-8")[:32]
        arr[idx]["role"] = str(mat.get("role", "")).encode("utf-8")[:32]
    return arr


def _write_common_metadata(meta_grp, target_spectra):
    """Write shared experimental configuration and target_materials dataset to an HDF5 METADATA group."""
    meta_grp.attrs["patch_size"] = PATCH_SIZE
    meta_grp.attrs["stride"] = 4
    meta_grp.attrs["injection_onset_date"] = INJECTION_ONSET_DATE
    meta_grp.attrs["num_conditions"] = len(target_spectra) * len(MIXTURE_FRACTIONS)
    meta_grp.attrs["patch_ids"] = np.array([p["id"] for p in LAND_COVER_PATCHES], dtype="S16")
    meta_grp.attrs["patch_names"] = np.array([p["name"] for p in LAND_COVER_PATCHES], dtype="S48")
    meta_grp.attrs["patch_bounds"] = np.array([[p["r0"], p["c0"], PATCH_SIZE, PATCH_SIZE] for p in LAND_COVER_PATCHES], dtype=np.int32)
    meta_grp.attrs["injected_offsets"] = np.array(INJ_OFFSETS, dtype=np.int32)
    meta_grp.attrs["mixture_fractions"] = np.array(MIXTURE_FRACTIONS, dtype=np.float32)

    target_mat_arr = _build_target_materials_array(target_spectra)
    meta_grp.create_dataset("target_materials", data=target_mat_arr, compression="gzip")


def save_benchmark_to_hdf5(h5_file, chips, metadata, target_spectra, sim_z_cubes, scccd_table, pyccd_table=None,
                           scccd_spatial=None, pyccd_spatial=None,
                           scccd_segments=None, pyccd_segments=None,
                           benchmark_cfg=None):
    """
    Writes the SC-CCM benchmark hierarchy under benchmark_cfg['group_output'] and,
    unless benchmark_cfg['skip_pyccd'] is True, writes the PyCCD benchmark hierarchy
    under benchmark_cfg['pyccd_group_output'].
    Stores TARGET_MATERIALS in both groups' METADATA.
    """
    if benchmark_cfg is None:
        benchmark_cfg = resolve_benchmark_config()

    group_name = benchmark_cfg["group_output"]
    pyccd_group_name = benchmark_cfg["pyccd_group_output"]
    skip_pyccd = benchmark_cfg.get("skip_pyccd", False)
    target_metric = benchmark_cfg["target_metric"]
    metric_ds_name = benchmark_cfg["dataset_name"]

    if skip_pyccd:
        print(f"\n[Step 6] Saving '{group_name}' (metric='{target_metric}') to master HDF5 file (leaving '{pyccd_group_name}' unmodified)...")
    else:
        print(f"\n[Step 6] Saving '{group_name}' (metric='{target_metric}') and '{pyccd_group_name}' to master HDF5 file...")

    if group_name in h5_file:
        print(f"Overwriting existing '{group_name}' group...")
        del h5_file[group_name]

    base_grp = h5_file.create_group(group_name)
    base_grp.attrs["target_metric"] = target_metric
    base_grp.attrs["metric_dataset_name"] = metric_ds_name
    base_grp.attrs["baseline_source"] = "0%_mixture"
    base_grp.attrs["pyccd_group_output"] = pyccd_group_name

    # 1. METADATA Subgroup (SC-CCM group)
    meta_grp = base_grp.create_group("METADATA")
    meta_grp.attrs["target_metric"] = target_metric
    meta_grp.attrs["metric_dataset_name"] = metric_ds_name
    meta_grp.attrs["baseline_source"] = "0%_mixture"
    meta_grp.attrs["group_output"] = group_name
    meta_grp.attrs["pyccd_group_output"] = pyccd_group_name
    _write_common_metadata(meta_grp, target_spectra)
    if metadata.get("frame_global_means") is not None:
        meta_grp.attrs["frame_global_means"] = metadata["frame_global_means"]
    if metadata.get("frame_global_stds") is not None:
        meta_grp.attrs["frame_global_stds"] = metadata["frame_global_stds"]
    meta_grp.attrs["harm_acq_times"] = metadata["harm_acq_times"]

    # Target spectra datasets
    spec_l8_all = np.array([m["spec_l8"] for m in target_spectra], dtype=np.float32)
    spec_s2_all = np.array([m["spec_s2"] for m in target_spectra], dtype=np.float32)
    meta_grp.create_dataset("target_spectra_l8", data=spec_l8_all, compression="gzip")
    meta_grp.create_dataset("target_spectra_s2", data=spec_s2_all, compression="gzip")

    if target_spectra[0]["spec_tanager"] is not None:
        spec_tanager_all = np.array([m["spec_tanager"] for m in target_spectra], dtype=np.float32)
        meta_grp.create_dataset("target_spectra_tanager", data=spec_tanager_all, compression="gzip")

    # 2. BASELINE_CHIPS Subgroup
    base_chips_grp = base_grp.create_group("BASELINE_CHIPS")
    l30_ds = base_chips_grp.create_dataset(
        "HLSL30",
        data=chips["HLSL30"],
        dtype=chips["HLSL30"].dtype,
        fillvalue=metadata["fill_values"]["HLSL30"],
        compression="gzip",
        compression_opts=1
    )
    l30_ds.attrs["scale_factor"] = metadata["scale_factors"]["HLSL30"]
    l30_ds.attrs["_FillValue"] = metadata["fill_values"]["HLSL30"]

    fm_l30_ds = base_chips_grp.create_dataset(
        "HLSL30_Fmask",
        data=chips["HLSL30_Fmask"],
        dtype=chips["HLSL30_Fmask"].dtype,
        fillvalue=metadata["mask_fill_values"]["HLSL30_Fmask"],
        compression="gzip",
        compression_opts=1
    )
    fm_l30_ds.attrs["_FillValue"] = metadata["mask_fill_values"]["HLSL30_Fmask"]

    cm_l30_ds = base_chips_grp.create_dataset(
        "HLSL30_common_mask",
        data=chips["HLSL30_common_mask"],
        dtype=chips["HLSL30_common_mask"].dtype,
        fillvalue=metadata["mask_fill_values"]["HLSL30_common_mask"],
        compression="gzip",
        compression_opts=1
    )
    cm_l30_ds.attrs["_FillValue"] = metadata["mask_fill_values"]["HLSL30_common_mask"]

    s30_ds = base_chips_grp.create_dataset(
        "HLSS30",
        data=chips["HLSS30"],
        dtype=chips["HLSS30"].dtype,
        fillvalue=metadata["fill_values"]["HLSS30"],
        compression="gzip",
        compression_opts=1
    )
    s30_ds.attrs["scale_factor"] = metadata["scale_factors"]["HLSS30"]
    s30_ds.attrs["_FillValue"] = metadata["fill_values"]["HLSS30"]

    fm_s30_ds = base_chips_grp.create_dataset(
        "HLSS30_Fmask",
        data=chips["HLSS30_Fmask"],
        dtype=chips["HLSS30_Fmask"].dtype,
        fillvalue=metadata["mask_fill_values"]["HLSS30_Fmask"],
        compression="gzip",
        compression_opts=1
    )
    fm_s30_ds.attrs["_FillValue"] = metadata["mask_fill_values"]["HLSS30_Fmask"]

    cm_s30_ds = base_chips_grp.create_dataset(
        "HLSS30_common_mask",
        data=chips["HLSS30_common_mask"],
        dtype=chips["HLSS30_common_mask"].dtype,
        fillvalue=metadata["mask_fill_values"]["HLSS30_common_mask"],
        compression="gzip",
        compression_opts=1
    )
    cm_s30_ds.attrs["_FillValue"] = metadata["mask_fill_values"]["HLSS30_common_mask"]

    if "TANAGER" in chips:
        tan_ds = base_chips_grp.create_dataset(
            "TANAGER",
            data=chips["TANAGER"],
            dtype=chips["TANAGER"].dtype,
            fillvalue=metadata["fill_values"]["TANAGER"],
            compression="gzip",
            compression_opts=1
        )
        tan_ds.attrs["scale_factor"] = metadata["scale_factors"]["TANAGER"]
        tan_ds.attrs["_FillValue"] = metadata["fill_values"]["TANAGER"]

    harm_cm_ds = base_chips_grp.create_dataset(
        "HARMONIZED_common_mask",
        data=chips["HARMONIZED_common_mask"],
        dtype=chips["HARMONIZED_common_mask"].dtype,
        fillvalue=metadata["mask_fill_values"]["HARMONIZED_common_mask"],
        compression="gzip",
        compression_opts=1
    )
    harm_cm_ds.attrs["_FillValue"] = metadata["mask_fill_values"]["HARMONIZED_common_mask"]

    baseline_metric = chips.get("HARMONIZED_metric", chips.get("HARMONIZED_z_score"))
    harm_z = base_chips_grp.create_dataset(
        "HARMONIZED_z_score",
        data=baseline_metric,
        dtype=baseline_metric.dtype,
        fillvalue=np.nan,
        compression="gzip",
        compression_opts=1
    )
    harm_z.attrs["_FillValue"] = np.nan
    harm_z.attrs["target_metric"] = target_metric

    if metric_ds_name != "HARMONIZED_z_score":
        harm_metric_out = base_chips_grp.create_dataset(
            f"HARMONIZED_{metric_ds_name}",
            data=baseline_metric,
            dtype=baseline_metric.dtype,
            fillvalue=np.nan,
            compression="gzip",
            compression_opts=1,
        )
        harm_metric_out.attrs["_FillValue"] = np.nan
        harm_metric_out.attrs["target_metric"] = target_metric

    if chips.get("BASELINE_SCCCD") is not None:
        base_chips_grp.create_dataset(
            "scccd_baseline_change_date",
            data=chips["BASELINE_SCCCD"]["date"],
            compression="gzip",
            compression_opts=1
        )
        base_chips_grp.create_dataset(
            "scccd_baseline_change_count",
            data=chips["BASELINE_SCCCD"]["count"],
            compression="gzip",
            compression_opts=1
        )
    if chips.get("BASELINE_PYCCD") is not None:
        base_chips_grp.create_dataset(
            "pyccd_baseline_change_date",
            data=chips["BASELINE_PYCCD"]["date"],
            compression="gzip",
            compression_opts=1
        )
        base_chips_grp.create_dataset(
            "pyccd_baseline_change_count",
            data=chips["BASELINE_PYCCD"]["count"],
            compression="gzip",
            compression_opts=1
        )

    # 3. SIMULATED_CUBES Subgroup (Stored as native float32 with gzip level 1)
    sim_grp = base_grp.create_group("SIMULATED_CUBES")
    sim_ds = sim_grp.create_dataset(
        metric_ds_name,
        data=sim_z_cubes,
        dtype=sim_z_cubes.dtype,
        fillvalue=np.nan,
        compression="gzip",
        compression_opts=1,
        chunks=(1, 1, min(sim_z_cubes.shape[2], 128), PATCH_SIZE, PATCH_SIZE),
    )
    sim_ds.attrs["_FillValue"] = np.nan
    sim_ds.attrs["target_metric"] = target_metric
    sim_ds.attrs["description"] = benchmark_cfg["description"]

    # 4. RESULTS Subgroup (SC-CCM group)
    res_grp = base_grp.create_group("RESULTS")
    res_grp.create_dataset("scccd_break_table", data=scccd_table, compression="gzip")
    if scccd_segments is not None:
        res_grp.create_dataset("scccd_break_segments", data=scccd_segments, compression="gzip")

    if scccd_spatial is not None:
        for k, arr in scccd_spatial.items():
            res_grp.create_dataset(
                f"scccd_{k}",
                data=arr,
                compression="gzip",
                compression_opts=1,
                chunks=(1, 1, PATCH_SIZE, PATCH_SIZE),
            )

    # 5. Dedicated PyCCD Benchmark Group (metric-independent; skipped if skip_pyccd=True)
    if not skip_pyccd and pyccd_table is not None:
        if pyccd_group_name in h5_file:
            print(f"Overwriting existing '{pyccd_group_name}' group...")
            del h5_file[pyccd_group_name]

        pyccd_grp = h5_file.create_group(pyccd_group_name)
        pyccd_grp.attrs["group_output"] = pyccd_group_name

        pyccd_meta_grp = pyccd_grp.create_group("METADATA")
        pyccd_meta_grp.attrs["group_output"] = pyccd_group_name
        _write_common_metadata(pyccd_meta_grp, target_spectra)
        pyccd_meta_grp.attrs["l30_acq_times"] = metadata["l30_acq_times"]
        pyccd_meta_grp.create_dataset("target_spectra_l8", data=spec_l8_all, compression="gzip")

        if chips.get("BASELINE_PYCCD") is not None:
            pyccd_base_grp = pyccd_grp.create_group("BASELINE_CHIPS")
            pyccd_base_grp.create_dataset(
                "pyccd_baseline_change_date",
                data=chips["BASELINE_PYCCD"]["date"],
                compression="gzip",
                compression_opts=1,
            )
            pyccd_base_grp.create_dataset(
                "pyccd_baseline_change_count",
                data=chips["BASELINE_PYCCD"]["count"],
                compression="gzip",
                compression_opts=1,
            )

        pyccd_res_grp = pyccd_grp.create_group("RESULTS")
        pyccd_res_grp.create_dataset("pyccd_break_table", data=pyccd_table, compression="gzip")
        if pyccd_segments is not None:
            pyccd_res_grp.create_dataset("pyccd_break_segments", data=pyccd_segments, compression="gzip")
        if pyccd_spatial is not None:
            for k, arr in pyccd_spatial.items():
                pyccd_res_grp.create_dataset(
                    f"pyccd_{k}",
                    data=arr,
                    compression="gzip",
                    compression_opts=1,
                    chunks=(1, 1, PATCH_SIZE, PATCH_SIZE),
                )

        print(f"Successfully committed '{group_name}' and '{pyccd_group_name}' to {getattr(h5_file, 'filename', MASTER_H5_PATH)}.")
    else:
        print(f"Successfully committed '{group_name}' to {getattr(h5_file, 'filename', MASTER_H5_PATH)} ('{pyccd_group_name}' left unmodified).")


# ==============================================================================
# STEP 7: PRINT QUANTITATIVE PERFORMANCE SUMMARY
# ==============================================================================
def print_performance_summary(scccd_table, pyccd_table=None):
    """
    Prints comparative detection accuracy, latency, and multiple-break statistics stratified by land-cover class.
    """
    has_pyccd = pyccd_table is not None and len(pyccd_table) > 0
    print("\n" + "=" * 115)
    print("LAND-COVER STRATIFIED BENCHMARK PERFORMANCE SUMMARY: SC-CCD vs. USGS PYCCD")
    print("=" * 115)

    patch_ids = [p["id"] for p in LAND_COVER_PATCHES]
    patch_names = [p["name"] for p in LAND_COVER_PATCHES]

    # 1. Performance Stratified by Land-Cover Class
    print(f"\n{'Stratum ID':<10} | {'Land-Cover Stratum':<32} | {'SC-CCD Recall':<15} | {'PyCCD Recall':<15} | {'SC Multi-Break':<15} | {'Py Multi-Break':<15} | {'Median Latency (SC / Py)'}")
    print("-" * 135)

    for p_id, p_name in zip(patch_ids, patch_names):
        sc_sub = scccd_table[scccd_table["patch_id"] == p_id.encode()]
        sc_rec = np.mean(sc_sub["break_detected"]) * 100.0
        sc_multi = np.mean(sc_sub["has_multiple_post_breaks"]) * 100.0
        sc_lat = sc_sub["latency_days"][sc_sub["break_detected"]]
        sc_med_lat = f"{np.median(sc_lat):.1f} d" if len(sc_lat) > 0 else "N/A"

        if has_pyccd:
            py_sub = pyccd_table[pyccd_table["patch_id"] == p_id.encode()]
            py_rec_str = f"{np.mean(py_sub['break_detected']) * 100.0:5.1f}% ({np.sum(py_sub['break_detected']):4d}/{len(py_sub):4d})"
            py_multi_str = f"{np.mean(py_sub['has_multiple_post_breaks']) * 100.0:5.1f}% ({np.sum(py_sub['has_multiple_post_breaks']):4d}/{len(py_sub):4d})"
            py_lat = py_sub["latency_days"][py_sub["break_detected"]]
            py_med_lat = f"{np.median(py_lat):.1f} d" if len(py_lat) > 0 else "N/A"
        else:
            py_rec_str = f"{'N/A':<15}"
            py_multi_str = f"{'N/A':<15}"
            py_med_lat = "N/A"

        print(f"{p_id:<10} | {p_name:<32} | {sc_rec:5.1f}% ({np.sum(sc_sub['break_detected']):4d}/{len(sc_sub):4d}) | "
              f"{py_rec_str} | "
              f"{sc_multi:5.1f}% ({np.sum(sc_sub['has_multiple_post_breaks']):4d}/{len(sc_sub):4d}) | "
              f"{py_multi_str} | "
              f"{sc_med_lat:<12} / {py_med_lat}")

    # 2. Performance Stratified by Target Material
    print(f"\n{'Material ID':<18} | {'Material Name':<34} | {'SC Recall':<12} | {'Py Recall':<12} | {'SC Multi %':<12} | {'Py Multi %':<12} | {'Median Latency (SC / Py)'}")
    print("-" * 135)

    mat_ids = np.unique(scccd_table["material_id"])
    for m_id in mat_ids:
        sc_sub = scccd_table[scccd_table["material_id"] == m_id]
        m_name = sc_sub["material_name"][0].decode()
        m_id_str = m_id.decode()

        sc_rec = np.mean(sc_sub["break_detected"]) * 100.0
        sc_multi = np.mean(sc_sub["has_multiple_post_breaks"]) * 100.0
        sc_lat = sc_sub["latency_days"][sc_sub["break_detected"]]
        sc_med_lat = f"{np.median(sc_lat):.1f} d" if len(sc_lat) > 0 else "N/A"

        if has_pyccd:
            py_sub = pyccd_table[pyccd_table["material_id"] == m_id]
            py_rec_str = f"{np.mean(py_sub['break_detected']) * 100.0:5.1f}% ({np.sum(py_sub['break_detected']):3d}/{len(py_sub):3d})"
            py_multi_str = f"{np.mean(py_sub['has_multiple_post_breaks']) * 100.0:5.1f}% ({np.sum(py_sub['has_multiple_post_breaks']):3d}/{len(py_sub):3d})"
            py_lat = py_sub["latency_days"][py_sub["break_detected"]]
            py_med_lat = f"{np.median(py_lat):.1f} d" if len(py_lat) > 0 else "N/A"
        else:
            py_rec_str = f"{'N/A':<14}"
            py_multi_str = f"{'N/A':<14}"
            py_med_lat = "N/A"

        print(f"{m_id_str:<18} | {m_name:<34} | {sc_rec:5.1f}% ({np.sum(sc_sub['break_detected']):3d}/{len(sc_sub):3d}) | "
              f"{py_rec_str} | "
              f"{sc_multi:5.1f}% ({np.sum(sc_sub['has_multiple_post_breaks']):3d}/{len(sc_sub):3d}) | "
              f"{py_multi_str} | "
              f"{sc_med_lat:<12} / {py_med_lat}")

    # 3. Overall Aggregate Performance
    total_n = len(scccd_table)
    total_sc_rec = np.mean(scccd_table["break_detected"]) * 100.0
    total_sc_multi = np.mean(scccd_table["has_multiple_post_breaks"]) * 100.0
    all_sc_lat = scccd_table["latency_days"][scccd_table["break_detected"]]
    sc_lat_str = f"{np.median(all_sc_lat):.1f} d" if len(all_sc_lat) > 0 else "N/A"

    if has_pyccd:
        total_py_rec = np.mean(pyccd_table["break_detected"]) * 100.0
        total_py_multi = np.mean(pyccd_table["has_multiple_post_breaks"]) * 100.0
        all_py_lat = pyccd_table["latency_days"][pyccd_table["break_detected"]]
        py_rec_str = f"{total_py_rec:5.1f}% ({np.sum(pyccd_table['break_detected']):4d}/{total_n})"
        py_multi_str = f"{total_py_multi:5.1f}% ({np.sum(pyccd_table['has_multiple_post_breaks']):4d}/{total_n})"
        py_lat_str = f"{np.median(all_py_lat):.1f} d" if len(all_py_lat) > 0 else "N/A"
    else:
        py_rec_str = f"{'N/A':<15}"
        py_multi_str = f"{'N/A':<15}"
        py_lat_str = "N/A"

    print("-" * 135)
    print(f"{'OVERALL AGGREGATE':<18} | {f'All {len(patch_ids)} Strata & {len(mat_ids)} Materials (N={total_n})':<34} | "
          f"{total_sc_rec:5.1f}% ({np.sum(scccd_table['break_detected']):4d}/{total_n}) | "
          f"{py_rec_str} | "
          f"{total_sc_multi:5.1f}% ({np.sum(scccd_table['has_multiple_post_breaks']):4d}/{total_n}) | "
          f"{py_multi_str} | "
          f"{sc_lat_str:<12} / {py_lat_str}")
    print("=" * 135 + "\n")


# ==============================================================================
# MAIN PIPELINE ENTRY POINT
# ==============================================================================
def main(target_metric=None, group_output=None, pyccd_group_output=None, skip_pyccd=None, h5_path=None):
    parser = argparse.ArgumentParser(description="Land-Cover Stratified Patch Benchmark Pipeline")
    parser.add_argument("--metric", type=str, default=None, help=f"Target metric key (default: {TARGET_METRIC})")
    parser.add_argument("--group-output", type=str, default=None, help=f"Output HDF5 group path (default: {GROUP_OUTPUT})")
    parser.add_argument("--pyccd-group-output", type=str, default=None, help=f"PyCCD output HDF5 group path (default: {PYCCD_GROUP_OUTPUT})")
    parser.add_argument("--skip-pyccd", action="store_true", default=None, help=f"Skip PyCCD processing and leave PYCCD_GROUP_OUTPUT unmodified (default: {SKIP_PYCCD})")
    parser.add_argument("--h5-path", type=str, default=None, help=f"Master HDF5 path (default: {MASTER_H5_PATH})")
    args, _ = parser.parse_known_args()

    benchmark_cfg = resolve_benchmark_config(
        target_metric=target_metric if target_metric is not None else args.metric,
        group_output=group_output if group_output is not None else args.group_output,
        pyccd_group_output=pyccd_group_output if pyccd_group_output is not None else args.pyccd_group_output,
        skip_pyccd=skip_pyccd if skip_pyccd is not None else args.skip_pyccd,
    )
    active_h5_path = h5_path if h5_path is not None else (args.h5_path or MASTER_H5_PATH)

    t_start_total = time.perf_counter()
    print("=" * 80)
    print("LAND-COVER STRATIFIED PATCHES BENCHMARK PIPELINE")
    print("Multi-Sensor Semi-Empirical Target Injection (SC-CCD vs. USGS PyCCD)")
    print(f"Target Metric : {benchmark_cfg['target_metric']} (dataset: {benchmark_cfg['dataset_name']})")
    print(f"Output Group  : {benchmark_cfg['group_output']}")
    print(f"PyCCD Group   : {benchmark_cfg['pyccd_group_output']} (skip={benchmark_cfg['skip_pyccd']})")
    print("Baseline CCD  : 0% mixture for active target metric")
    print("=" * 80)

    # 1. Parse onset timestamp
    onset_dt = datetime.datetime.strptime(INJECTION_ONSET_DATE, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
    onset_ts = onset_dt.timestamp()
    print(f"Injection onset date: {INJECTION_ONSET_DATE} (timestamp: {onset_ts:.0f})")

    # 2. Open Master HDF5 Container
    print(f"Opening master container: {active_h5_path}")
    with h5py.File(active_h5_path, "r+", locking=False) as h5_file:
        # Load Tanager wavelengths if available
        tanager_wl = None
        if "/HDFEOS/GRIDS/TANAGER/Data Fields/surface_reflectance" in h5_file:
            tanager_wl = h5_file["/HDFEOS/GRIDS/TANAGER/Data Fields/surface_reflectance"].attrs.get("wavelengths")

        # Load resampled target spectra
        print(f"Loading USGS Splib07 spectra from: {SPLIB_BASE}")
        target_spectra = load_all_target_spectra(SPLIB_BASE, tanager_wl)
        print(f"Successfully prepared {len(target_spectra)} target spectra.")

        # Step 1: Extract baseline chips and metadata
        chips, metadata = extract_baseline_chips(h5_file, benchmark_cfg=benchmark_cfg)

        # Step 2 & 3: Simulate target metric cubes on GPU
        sim_metric_cubes, unperturbed_metric = simulate_spectral_complexity_cubes(
            chips, metadata, target_spectra, onset_ts, benchmark_cfg=benchmark_cfg
        )
        chips["HARMONIZED_metric"] = unperturbed_metric
        chips["HARMONIZED_z_score"] = unperturbed_metric

        # Step 4: Run Harmonized SC-CCD break detection (full 9x9 patch across time to evaluate neighbor effects)
        scccd_table, scccd_spatial, scccd_segments = run_scccd_benchmark(
            sim_metric_cubes, chips, metadata, target_spectra, onset_ts, benchmark_cfg=benchmark_cfg
        )

        # Step 5: Run USGS LCMAP Landsat PyCCD break detection unless SKIP_PYCCD is True
        if benchmark_cfg["skip_pyccd"]:
            print(f"\n[Step 5] Skipping PyCCD processing (SKIP_PYCCD=True); leaving '{benchmark_cfg['pyccd_group_output']}' unmodified.")
            pyccd_table, pyccd_spatial, pyccd_segments = None, None, None
        else:
            pyccd_table, pyccd_spatial, pyccd_segments = run_pyccd_benchmark(chips, metadata, target_spectra, onset_ts)

        # Step 6: Commit complete benchmark group to master HDF5
        save_benchmark_to_hdf5(
            h5_file, chips, metadata, target_spectra, sim_metric_cubes, scccd_table, pyccd_table,
            scccd_spatial=scccd_spatial, pyccd_spatial=pyccd_spatial,
            scccd_segments=scccd_segments, pyccd_segments=pyccd_segments,
            benchmark_cfg=benchmark_cfg,
        )

        # Load existing PyCCD table for Step 7 summary if PyCCD was skipped
        summary_pyccd_table = pyccd_table
        if summary_pyccd_table is None:
            py_tbl_path = f"{benchmark_cfg['pyccd_group_output']}/RESULTS/pyccd_break_table"
            if py_tbl_path in h5_file:
                summary_pyccd_table = h5_file[py_tbl_path][:]

    # Step 7: Print quantitative summary
    print_performance_summary(scccd_table, summary_pyccd_table)

    t_elapsed_total = (time.perf_counter() - t_start_total) / 60.0
    print(f"Stratified benchmark pipeline completed successfully in {t_elapsed_total:.2f} minutes.")


if __name__ == "__main__":
    main()

