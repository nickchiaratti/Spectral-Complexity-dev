"""
patch_benchmark_vis.py
======================
Interactive Diagnostic Viewer for Land-Cover Stratified Patch Benchmark Results.
Visualizes results produced by generate_patch_benchmark.py:
  - Left panel: 13x13 spatial patch grid (inner 9x9 evaluated region) overlaid with
    dates of change detection, break counts, target injection markers (P1-P4),
    and interactive pixel selection.
  - Right top panel: Spectral Complexity (Z-score) Satellite Image Time Series (SITS)
    with Harmonized SC-CCD harmonic fits, confidence bounds, anomalies, and all detected breaks.
  - Right bottom panel: Landsat NIR Band (0.865 um) Surface Reflectance SITS with
    USGS LCMAP PyCCD harmonic fits, confidence bounds, and all detected breaks.
  - Controls:
      * Mouse click on spatial grid to select any pixel.
      * Keyboard interaction:
          [M] / [m] or [Right] / [Left] : Cycle Target Material
          [F] / [f] or [Up] / [Down] / [+] / [-] : Cycle Pixel Fill Fraction
          [P] / [p] or [1]-[4] : Cycle Land-Cover Stratum (Patch Location)
          [T] / [t] : Cycle through the 4 injected target pixels (P1-P4)
          [I] / [i] : Toggle Probe Injection Mode (Any Selected Pixel vs. Fixed Benchmark Targets)
          [C] / [c] : Toggle Grid Overlay Mode (Change Date vs. Total Break Count)
          [D] / [d] : Print Diagnostic Report of All Segments and Breaks for Selected Pixel
          [S] / [s] : Save current view to PNG
          [H] / [h] : Print help and shortcut guide
          [Q] / [Esc] : Exit viewer
      * Interactive clickable buttons along bottom for easy navigation.
"""

import os
import sys
import math
import argparse
import datetime
from datetime import timezone
from pathlib import Path
import h5py
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
from matplotlib.widgets import Button
from scipy.stats import chi2

# Ensure single-threaded BLAS/OpenMP execution for workers
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

# Ensure script directory and parent directory are on sys.path
script_dir = Path(__file__).resolve().parent
candidates = [
    script_dir,
    script_dir.parent / "spectral-complexity-public",
    script_dir.parent.parent / "spectral-complexity-public",
    Path("F:/Resilio/IMGS 890 Research/spectral-complexity-public"),
]
for p in candidates:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Import core modules
try:
    import SC_CCM_main as scccm
except ImportError:
    import harmonized_CCD_main as scccm

import pyccd_landsat_main as pccd
import ccd

# Apply compatibility patch for PyCCD coordinate descent and mode array
pccd.patch_pyccd()

# ==============================================================================
# CONFIGURATION DEFAULTS
# ==============================================================================
DEFAULT_H5_PATH = "C:/satelliteImagery/HLST30/HLST_Rochesterv2.h5"

# Primary and secondary benchmark inputs for the two time-series panels.
# Each may be either an HDF5 group path (e.g. "/SC_Z_CHIP_BENCHMARK")
# or a key from METRIC_CONFIGS (e.g. "sliding_volume_z_score", "pyccd").
PRIMARY_INPUT = "/SC_Z_CHIP_BENCHMARK"
SECONDARY_INPUT = "/PYCCD_CHIP_BENCHMARK"

METRIC_CONFIGS = {
    "sliding_volume_z_score": {
        "dataset_name": "sliding_volume_z_score",
        "simulator": "sliding_volume",
        "display_name": "SC(Averaged)-CCM",
        "is_z_score": True,
        "default_group_output": "/SC_Z_CHIP_BENCHMARK",
        "description": "Simulated Gramian Spectral Complexity Z-scores (spatially averaged) under perturbation conditions",
    },
    "sliding_nbhd_z_score": {
        "dataset_name": "sliding_nbhd_z_score",
        "simulator": "sliding_nbhd",
        "display_name": "SC(neighborhood)-CCM",
        "is_z_score": True,
        "default_group_output": "/SC_NBHD_Z_CHIP_BENCHMARK",
        "description": "Simulated Gramian Spectral Complexity Neighborhood Z-scores under perturbation conditions",
    },
    "pyccd": {
        "dataset_name": "pyccd",
        "simulator": "pyccd",
        "display_name": "Landsat PyCCD",
        "is_z_score": False,
        "default_group_output": "/PYCCD_CHIP_BENCHMARK",
        "description": "USGS Landsat PyCCD change detection results",
    },
}

PATCH_SIZE = 13
BORDER_MARGIN = 2
INJ_OFFSETS = [
    (4, 4),  # P1
    (4, 8),  # P2
    (8, 4),  # P3
    (8, 8),  # P4
]
INJECTION_ONSET_DATE = "2022-06-01"


def _normalize_group_path(group_path):
    """Ensure HDF5 group paths have a leading slash and no trailing slash."""
    norm = "/" + str(group_path).strip("/")
    return norm


def resolve_input_config(input_spec, h5=None):
    """
    Resolve PRIMARY_INPUT / SECONDARY_INPUT (either a METRIC_CONFIGS key or an
    HDF5 group path) into a unified configuration dictionary with keys:
    metric_key, group_path, dataset_name, simulator, display_name, is_z_score.
    """
    if not input_spec:
        return None
    spec_str = str(input_spec).strip()

    if spec_str in METRIC_CONFIGS:
        cfg = dict(METRIC_CONFIGS[spec_str])
        cfg["metric_key"] = spec_str
        cfg["group_path"] = _normalize_group_path(cfg["default_group_output"])
        return cfg

    group_path = _normalize_group_path(spec_str)

    # Match against default_group_output in METRIC_CONFIGS first
    for m_key, m_cfg in METRIC_CONFIGS.items():
        if _normalize_group_path(m_cfg["default_group_output"]) == group_path:
            cfg = dict(m_cfg)
            cfg["metric_key"] = m_key
            cfg["group_path"] = group_path
            return cfg

    # Inspect HDF5 group attributes/structure if provided
    if h5 is not None and group_path in h5:
        grp = h5[group_path]
        target_metric = grp.attrs.get("target_metric", None)
        if isinstance(target_metric, bytes):
            target_metric = target_metric.decode("utf-8")
        if target_metric and target_metric in METRIC_CONFIGS:
            cfg = dict(METRIC_CONFIGS[target_metric])
            cfg["metric_key"] = target_metric
            cfg["group_path"] = group_path
            ds_attr = grp.attrs.get("metric_dataset_name", None)
            if isinstance(ds_attr, bytes):
                ds_attr = ds_attr.decode("utf-8")
            if ds_attr:
                cfg["dataset_name"] = str(ds_attr)
            return cfg

        if "pyccd" in group_path.lower() or (
            "RESULTS" in grp and "pyccd_break_table" in grp["RESULTS"] and "scccd_break_table" not in grp["RESULTS"]
        ):
            cfg = dict(METRIC_CONFIGS["pyccd"])
            cfg["metric_key"] = "pyccd"
            cfg["group_path"] = group_path
            return cfg

        if "SIMULATED_CUBES" in grp and len(grp["SIMULATED_CUBES"].keys()) > 0:
            first_ds = list(grp["SIMULATED_CUBES"].keys())[0]
            if first_ds in METRIC_CONFIGS:
                cfg = dict(METRIC_CONFIGS[first_ds])
                cfg["metric_key"] = first_ds
                cfg["group_path"] = group_path
                return cfg
            return {
                "metric_key": first_ds,
                "group_path": group_path,
                "dataset_name": first_ds,
                "simulator": "sliding_volume",
                "display_name": first_ds,
                "is_z_score": "z_score" in first_ds.lower(),
            }

    if "pyccd" in group_path.lower():
        cfg = dict(METRIC_CONFIGS["pyccd"])
        cfg["metric_key"] = "pyccd"
        cfg["group_path"] = group_path
        return cfg

    if "nbhd" in group_path.lower():
        cfg = dict(METRIC_CONFIGS["sliding_nbhd_z_score"])
        cfg["metric_key"] = "sliding_nbhd_z_score"
        cfg["group_path"] = group_path
        return cfg

    cfg = dict(METRIC_CONFIGS["sliding_volume_z_score"])
    cfg["metric_key"] = "sliding_volume_z_score"
    cfg["group_path"] = group_path
    return cfg

LAND_COVER_PATCHES = [
    {
        "id": "CROPLAND",
        "class": "Cropland",
        "name": "Rush Open Farmland",
        "r0": 1266,
        "c0": 225,
        "color": "#e6ab02",
    },
    {
        "id": "TREE COVER",
        "class": "Forest",
        "name": "Mendon Ponds Park Forest",
        "r0": 1144,
        "c0": 528,
        "color": "#2ca02c",
    },
    {
        "id": "WETLAND",
        "class": "Wetland",
        "name": "Thousand Acre Swamp (Penfield)",
        "r0": 608,
        "c0": 858,
        "color": "#17becf",
    },
    {
        "id": "DEVELOPED",
        "class": "Developed Land",
        "name": "Rochester Airport",
        "r0": 803,
        "c0": 269,
        "color": "#d62728",
    },
]


# ==============================================================================
# DATA LOADING & PREPARATION
# ==============================================================================
def _decode_str(val):
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8")
    return str(val)


def _resolve_patch_bounds(meta_grp):
    """Return (n_patches, 4) array of [r0, c0, h, w] bounds for the 4 benchmark patches."""
    if meta_grp is not None and "patch_bounds" in meta_grp.attrs:
        return np.array(meta_grp.attrs["patch_bounds"], dtype=np.int32)
    return np.array(
        [[p["r0"], p["c0"], PATCH_SIZE, PATCH_SIZE] for p in LAND_COVER_PATCHES],
        dtype=np.int32,
    )


def _extract_pyccd_scene_subset(f, patch_bounds):
    """
    Extracts a (n_patches, PATCH_SIZE, PATCH_SIZE) subset of overall scene PyCCD
    results from /PYCCD_Results for non-implanted patch pixels.
    """
    if (
        "/PYCCD_Results/change_count" not in f
        or "/PYCCD_Results/change_date_timestamp" not in f
    ):
        return None, None

    n_patches = len(patch_bounds)
    scene_counts = np.zeros((n_patches, PATCH_SIZE, PATCH_SIZE), dtype=np.int32)
    scene_dates = np.full((n_patches, PATCH_SIZE, PATCH_SIZE), np.nan, dtype=np.float64)

    py_sc_cnt = f["/PYCCD_Results/change_count"]
    py_sc_dt = f["/PYCCD_Results/change_date_timestamp"]
    for p_i, (r0, c0, h_p, w_p) in enumerate(patch_bounds):
        h_use = min(int(h_p), PATCH_SIZE)
        w_use = min(int(w_p), PATCH_SIZE)
        scene_counts[p_i, :h_use, :w_use] = py_sc_cnt[r0:r0 + h_use, c0:c0 + w_use]
        dt_sub = py_sc_dt[r0:r0 + h_use, c0:c0 + w_use].astype(np.float64)
        dt_sub[dt_sub <= 0] = np.nan
        scene_dates[p_i, :h_use, :w_use] = dt_sub
    return scene_counts, scene_dates


def _load_slot_results(f, slot_cfg, fallback_grp=None, patch_bounds=None, slot_role="Primary"):
    """
    Loads break tables, segment metadata, precomputed spatial maps, baseline chips,
    scene-subset PyCCD maps, and optional simulated complexity cube handle.
    """
    grp_path = slot_cfg["group_path"]
    if grp_path in f:
        grp = f[grp_path]
    elif fallback_grp is not None and slot_cfg["simulator"] == "pyccd":
        if "RESULTS" in fallback_grp and "pyccd_break_table" in fallback_grp["RESULTS"]:
            grp = fallback_grp
        else:
            raise KeyError(
                f"{slot_role} benchmark group '{grp_path}' not found in container and no legacy "
                f"'pyccd_break_table' found in '{fallback_grp.name}'."
            )
    else:
        raise KeyError(
            f"{slot_role} benchmark group '{grp_path}' not found in container '{f.filename}'. "
            f"Please run generate_patch_benchmark.py first."
        )

    if "RESULTS" not in grp:
        raise KeyError(f"Group 'RESULTS' not found inside '{grp.name}'.")

    res_grp = grp["RESULTS"]
    is_pyccd = (slot_cfg["simulator"] == "pyccd")
    tbl_key = "pyccd_break_table" if is_pyccd else "scccd_break_table"
    if tbl_key not in res_grp:
        alt_key = "scccd_break_table" if is_pyccd else "pyccd_break_table"
        if alt_key in res_grp:
            tbl_key = alt_key
        else:
            raise KeyError(f"Expected break table '{tbl_key}' not found in '{res_grp.name}'.")

    prefix = "pyccd" if tbl_key.startswith("pyccd") else "scccd"
    seg_key = f"{prefix}_break_segments"
    date_key = f"{prefix}_change_date"
    count_key = f"{prefix}_change_count"

    base_grp = grp["BASELINE_CHIPS"] if "BASELINE_CHIPS" in grp else (
        fallback_grp["BASELINE_CHIPS"] if (fallback_grp is not None and "BASELINE_CHIPS" in fallback_grp) else None
    )
    base_counts = (
        base_grp[f"{prefix}_baseline_change_count"][:]
        if (base_grp is not None and f"{prefix}_baseline_change_count" in base_grp)
        else None
    )
    base_dates = (
        base_grp[f"{prefix}_baseline_change_date"][:]
        if (base_grp is not None and f"{prefix}_baseline_change_date" in base_grp)
        else None
    )

    scene_counts, scene_dates = (None, None)
    if is_pyccd and patch_bounds is not None:
        scene_counts, scene_dates = _extract_pyccd_scene_subset(f, patch_bounds)

    sim_ds = None
    if not is_pyccd:
        if "SIMULATED_CUBES" not in grp:
            raise KeyError(f"Group 'SIMULATED_CUBES' not found inside '{grp.name}'.")
        sim_grp = grp["SIMULATED_CUBES"]
        ds_name = slot_cfg["dataset_name"]
        if ds_name in sim_grp:
            sim_ds = sim_grp[ds_name]
        elif len(sim_grp.keys()) > 0:
            fallback_ds = list(sim_grp.keys())[0]
            sim_ds = sim_grp[fallback_ds]
            slot_cfg["dataset_name"] = fallback_ds
        else:
            raise KeyError(f"No simulated cube datasets found in '{sim_grp.name}'.")

    return {
        "group": grp,
        "table": res_grp[tbl_key][:],
        "segments": res_grp[seg_key][:] if seg_key in res_grp else None,
        "spatial_dates": res_grp[date_key][:] if date_key in res_grp else None,
        "spatial_counts": res_grp[count_key][:] if count_key in res_grp else None,
        "baseline_counts": base_counts,
        "baseline_dates": base_dates,
        "scene_counts": scene_counts,
        "scene_dates": scene_dates,
        "sim_ds": sim_ds,
    }


def load_benchmark_container(
    h5_path=DEFAULT_H5_PATH,
    primary_input=PRIMARY_INPUT,
    secondary_input=SECONDARY_INPUT,
):
    """
    Loads benchmark dataset hierarchy for the configured primary and secondary
    inputs, preloads metadata and baseline chips, and returns a structured
    dictionary along with an open HDF5 file handle.
    """
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"Master HDF5 container not found at: {h5_path}")

    f = h5py.File(h5_path, "r")

    primary_cfg = resolve_input_config(primary_input, h5=f)
    secondary_cfg = resolve_input_config(secondary_input, h5=f)
    if primary_cfg is None or secondary_cfg is None:
        f.close()
        raise ValueError("Both primary_input and secondary_input must be specified.")

    # Resolve patch_bounds early so PyCCD scene subsets can be sliced cleanly
    probe_meta = None
    for cand_path in (primary_cfg["group_path"], secondary_cfg["group_path"]):
        if cand_path in f and "METADATA" in f[cand_path]:
            probe_meta = f[cand_path]["METADATA"]
            break
    patch_bounds = _resolve_patch_bounds(probe_meta)

    primary_slot = _load_slot_results(
        f, primary_cfg, patch_bounds=patch_bounds, slot_role="Primary"
    )
    secondary_slot = _load_slot_results(
        f, secondary_cfg, fallback_grp=primary_slot["group"],
        patch_bounds=patch_bounds, slot_role="Secondary"
    )

    # Identify a group containing harmonized/L30 baseline chips and harmonized metadata
    bm = None
    for cand_grp in (primary_slot["group"], secondary_slot["group"]):
        if (
            "METADATA" in cand_grp
            and "harm_acq_times" in cand_grp["METADATA"].attrs
            and "BASELINE_CHIPS" in cand_grp
            and "HLSL30" in cand_grp["BASELINE_CHIPS"]
        ):
            bm = cand_grp
            break
    if bm is None:
        bm = primary_slot["group"]

    meta_grp = bm["METADATA"]
    patch_bounds = _resolve_patch_bounds(meta_grp)

    # Extract metadata attributes
    mixture_fractions = meta_grp.attrs["mixture_fractions"][:].astype(np.float32)
    zero_indices = np.where(np.isclose(mixture_fractions, 0.0))[0]
    zero_frac_idx = int(zero_indices[0]) if len(zero_indices) > 0 else 0

    harm_acq_times = meta_grp.attrs.get("harm_acq_times", None)
    if harm_acq_times is None and "/HDFEOS/GRIDS/HARMONIZED/Data Fields/common_mask" in f:
        harm_acq_times = f["/HDFEOS/GRIDS/HARMONIZED/Data Fields/common_mask"].attrs.get("acquisition_time")
    if harm_acq_times is None:
        harm_acq_times = meta_grp.attrs.get("l30_acq_times", np.array([], dtype=np.float64))
    harm_acq_times = harm_acq_times[:]

    injected_offsets = meta_grp.attrs.get("injected_offsets", np.array(INJ_OFFSETS, dtype=np.int32))
    onset_date_str = meta_grp.attrs.get("injection_onset_date", INJECTION_ONSET_DATE)
    if isinstance(onset_date_str, (bytes, np.bytes_)):
        onset_date_str = onset_date_str.decode("utf-8")

    onset_dt = datetime.datetime.strptime(onset_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    onset_ts = onset_dt.timestamp()

    # Preload target spectra
    spec_l8 = meta_grp["target_spectra_l8"][:]
    spec_s2 = meta_grp["target_spectra_s2"][:] if "target_spectra_s2" in meta_grp else None

    # Load baseline chips (with full-scene fallback when only PyCCD group is loaded)
    base_grp = bm["BASELINE_CHIPS"] if "BASELINE_CHIPS" in bm else None
    if base_grp is not None and "HLSL30" in base_grp:
        chips = {
            "HARMONIZED_z_score": base_grp["HARMONIZED_z_score"][:] if "HARMONIZED_z_score" in base_grp else None,
            "HARMONIZED_common_mask": base_grp["HARMONIZED_common_mask"][:],
            "HLSL30": base_grp["HLSL30"][:],
            "HLSL30_Fmask": base_grp["HLSL30_Fmask"][:],
            "HLSL30_common_mask": base_grp["HLSL30_common_mask"][:],
            "HLSS30": base_grp["HLSS30"][:] if "HLSS30" in base_grp else None,
        }
        l30_scale = float(base_grp["HLSL30"].attrs.get("scale_factor", 10000.0))
        l30_fill = int(base_grp["HLSL30"].attrs.get("_FillValue", -9999))
    else:
        l30_grp = f["/HDFEOS/GRIDS/HLSL30/Data Fields"]
        harm_cm_ds = f["/HDFEOS/GRIDS/HARMONIZED/Data Fields/common_mask"]
        n_patches = len(patch_bounds)
        l30_sr_ds = l30_grp["surface_reflectance"]
        l30_fm_ds = l30_grp["Fmask"]
        l30_cm_ds = l30_grp["common_mask"]
        chips = {
            "HARMONIZED_z_score": None,
            "HARMONIZED_common_mask": np.stack(
                [harm_cm_ds[:, r0:r0+PATCH_SIZE, c0:c0+PATCH_SIZE] for r0, c0, _, _ in patch_bounds], axis=0
            ),
            "HLSL30": np.stack(
                [l30_sr_ds[:, :, r0:r0+PATCH_SIZE, c0:c0+PATCH_SIZE] for r0, c0, _, _ in patch_bounds], axis=0
            ),
            "HLSL30_Fmask": np.stack(
                [l30_fm_ds[:, r0:r0+PATCH_SIZE, c0:c0+PATCH_SIZE] for r0, c0, _, _ in patch_bounds], axis=0
            ),
            "HLSL30_common_mask": np.stack(
                [l30_cm_ds[:, r0:r0+PATCH_SIZE, c0:c0+PATCH_SIZE] for r0, c0, _, _ in patch_bounds], axis=0
            ),
            "HLSS30": None,
        }
        l30_scale = float(l30_sr_ds.attrs.get("scale_factor", 10000.0))
        l30_fill = int(l30_sr_ds.attrs.get("_FillValue", -9999))

    # Resolve acquisition timestamps for Landsat-8/9 observations
    l30_times = None
    if "/HDFEOS/GRIDS/HLSL30/Data Fields/surface_reflectance" in f:
        l30_times = f["/HDFEOS/GRIDS/HLSL30/Data Fields/surface_reflectance"].attrs.get("acquisition_time")
    if l30_times is None and "HLSL30" in base_grp and "acquisition_time" in base_grp["HLSL30"].attrs:
        l30_times = base_grp["HLSL30"].attrs["acquisition_time"]
    if l30_times is None:
        l30_times = harm_acq_times[:chips["HLSL30"].shape[1]]
    else:
        l30_times = l30_times[:]

    # Resolve spacecraft source tags for harmonized observations (prefer common_mask attrs)
    spacecrafts = None
    if "/HDFEOS/GRIDS/HARMONIZED/Data Fields/common_mask" in f:
        mask_ds = f["/HDFEOS/GRIDS/HARMONIZED/Data Fields/common_mask"]
        if "source_spacecraft" in mask_ds.attrs:
            spacecrafts = [_decode_str(s) for s in mask_ds.attrs["source_spacecraft"][:]]
        elif "source_grid" in mask_ds.attrs:
            spacecrafts = [_decode_str(s) for s in mask_ds.attrs["source_grid"][:]]
    if spacecrafts is None:
        sc_ds_name = (
            primary_cfg["dataset_name"]
            if primary_cfg["simulator"] != "pyccd"
            else secondary_cfg["dataset_name"]
        )
        harm_ds_path = f"/HDFEOS/GRIDS/HARMONIZED/Data Fields/{sc_ds_name}"
        if harm_ds_path in f:
            harm_ds = f[harm_ds_path]
            if "source_spacecraft" in harm_ds.attrs:
                spacecrafts = [_decode_str(s) for s in harm_ds.attrs["source_spacecraft"][:]]
            elif "source_grid" in harm_ds.attrs:
                spacecrafts = [_decode_str(s) for s in harm_ds.attrs["source_grid"][:]]
    if spacecrafts is None:
        spacecrafts = ["Harmonized"] * len(harm_acq_times)

    primary_table = primary_slot["table"]
    secondary_table = secondary_slot["table"]

    # Parse distinct target materials from METADATA/target_materials (preferred) or break table
    materials = []
    num_fractions = len(mixture_fractions)
    num_materials = len(spec_l8)
    target_mats_ds = meta_grp["target_materials"][:] if "target_materials" in meta_grp else None
    ref_table = primary_table if len(primary_table) > 0 else secondary_table

    for m_idx in range(num_materials):
        c_idx = m_idx * num_fractions
        if target_mats_ds is not None and m_idx < len(target_mats_ds):
            tm_row = target_mats_ds[m_idx]
            tm_fields = target_mats_ds.dtype.names or ()
            id_field = "id" if "id" in tm_fields else ("material_id" if "material_id" in tm_fields else None)
            name_field = "name" if "name" in tm_fields else ("material_name" if "material_name" in tm_fields else None)
            m_id = _decode_str(tm_row[id_field]) if id_field else f"mat_{m_idx}"
            m_name = _decode_str(tm_row[name_field]) if name_field else f"Material {m_idx + 1}"
        else:
            rows = ref_table[ref_table["condition_idx"] == c_idx]
            if len(rows) > 0:
                m_id = _decode_str(rows[0]["material_id"])
                m_name = _decode_str(rows[0]["material_name"])
            else:
                m_id = f"mat_{m_idx}"
                m_name = f"Material {m_idx + 1}"
        materials.append({
            "idx": m_idx,
            "id": m_id,
            "name": m_name,
            "spec_l8": spec_l8[m_idx],
            "spec_s2": spec_s2[m_idx] if spec_s2 is not None else None,
        })

    # Prepare harmonic design matrices
    frac_years_harm = scccm.extract_fractional_years(harm_acq_times)
    X_full_scccd = scccm.build_harmonic_matrix(frac_years_harm)

    l30_dates = [datetime.datetime.fromtimestamp(t, tz=timezone.utc).date() for t in l30_times]
    ordinal_dates_l30 = np.array([d.toordinal() for d in l30_dates], dtype=np.int64)
    X_full_pyccd = pccd.build_harmonic_basis(ordinal_dates_l30)
    nominal_thermals = np.full(len(l30_times), pccd.NOMINAL_THERMAL_KELVIN_SCALED, dtype=np.int16)

    data_bundle = {
        "h5_file": f,
        "primary_cfg": primary_cfg,
        "secondary_cfg": secondary_cfg,
        "primary_sim_ds": primary_slot["sim_ds"],
        "secondary_sim_ds": secondary_slot["sim_ds"],
        "primary_table": primary_table,
        "secondary_table": secondary_table,
        "primary_segments": primary_slot["segments"],
        "secondary_segments": secondary_slot["segments"],
        "primary_spatial_dates": primary_slot["spatial_dates"],
        "primary_spatial_counts": primary_slot["spatial_counts"],
        "secondary_spatial_dates": secondary_slot["spatial_dates"],
        "secondary_spatial_counts": secondary_slot["spatial_counts"],
        "primary_baseline_counts": primary_slot["baseline_counts"],
        "primary_baseline_dates": primary_slot["baseline_dates"],
        "secondary_baseline_counts": secondary_slot["baseline_counts"],
        "secondary_baseline_dates": secondary_slot["baseline_dates"],
        "primary_scene_counts": primary_slot["scene_counts"],
        "primary_scene_dates": primary_slot["scene_dates"],
        "secondary_scene_counts": secondary_slot["scene_counts"],
        "secondary_scene_dates": secondary_slot["scene_dates"],
        "patch_bounds": patch_bounds,
        "zero_frac_idx": zero_frac_idx,
        # Legacy aliases for backwards compatibility
        "sim_z_cubes_ds": primary_slot["sim_ds"] if primary_slot["sim_ds"] is not None else secondary_slot["sim_ds"],
        "scccd_table": primary_table if primary_cfg["simulator"] != "pyccd" else secondary_table,
        "pyccd_table": secondary_table if secondary_cfg["simulator"] == "pyccd" else primary_table,
        "scccd_segments": primary_slot["segments"] if primary_cfg["simulator"] != "pyccd" else secondary_slot["segments"],
        "pyccd_segments": secondary_slot["segments"] if secondary_cfg["simulator"] == "pyccd" else primary_slot["segments"],
        "scccd_spatial_dates": primary_slot["spatial_dates"] if primary_cfg["simulator"] != "pyccd" else secondary_slot["spatial_dates"],
        "scccd_spatial_counts": primary_slot["spatial_counts"] if primary_cfg["simulator"] != "pyccd" else secondary_slot["spatial_counts"],
        "pyccd_spatial_dates": secondary_slot["spatial_dates"] if secondary_cfg["simulator"] == "pyccd" else primary_slot["spatial_dates"],
        "pyccd_spatial_counts": secondary_slot["spatial_counts"] if secondary_cfg["simulator"] == "pyccd" else primary_slot["spatial_counts"],
        "chips": chips,
        "harm_acq_times": harm_acq_times,
        "l30_times": l30_times,
        "l30_scale": l30_scale,
        "l30_fill": l30_fill,
        "spacecrafts": spacecrafts,
        "mixture_fractions": mixture_fractions,
        "materials": materials,
        "injected_offsets": [tuple(off) for off in injected_offsets],
        "onset_date_str": onset_date_str,
        "onset_dt": onset_dt,
        "onset_ts": onset_ts,
        "frac_years_harm": frac_years_harm,
        "X_full_scccd": X_full_scccd,
        "ordinal_dates_l30": ordinal_dates_l30,
        "X_full_pyccd": X_full_pyccd,
        "nominal_thermals": nominal_thermals,
    }
    return data_bundle


def generate_patch_rgb(l30_patch, cm_patch):
    """
    Generates a natural true-color RGB composite (Red=B4, Green=B3, Blue=B2)
    using the clearest available Landsat observation for background rendering.
    """
    valid_counts = np.sum((cm_patch == 0), axis=(1, 2))
    best_t = int(np.argmax(valid_counts))

    r = l30_patch[best_t, 3].astype(np.float32) / 10000.0
    g = l30_patch[best_t, 2].astype(np.float32) / 10000.0
    b = l30_patch[best_t, 1].astype(np.float32) / 10000.0

    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.clip(rgb / 0.25, 0.0, 1.0)
    return rgb, best_t


# ==============================================================================
# ALGORITHMIC TIME SERIES & BREAK EVALUATION
# ==============================================================================
class BenchmarkEngine:
    """
    Encapsulates SC-CCD and USGS PyCCD evaluation with LRU caching
    to guarantee fast interactive responsiveness during navigation.
    """
    def __init__(self, data):
        self.data = data
        self.scccd_cache = {}
        self.pyccd_cache = {}
        self.baseline_spatial_cache = {}
        self.spatial_grid_cache = {}

    def get_scccd_results(self, mat_idx, frac_idx, p_idx, slot="primary"):
        """
        Executes Harmonized SC-CCD regression across the inner 9x9 patch region.
        Operates on the simulated complexity cubes for the requested slot ('primary' or 'secondary').
        """
        sim_ds = self.data["primary_sim_ds"] if slot == "primary" else self.data["secondary_sim_ds"]
        if sim_ds is None:
            raise ValueError(f"No simulated SC cube dataset available for slot '{slot}'.")

        cond_idx = mat_idx * len(self.data["mixture_fractions"]) + frac_idx
        cache_key = (slot, cond_idx, p_idx)
        if cache_key in self.scccd_cache:
            return self.scccd_cache[cache_key]

        z_patch = sim_ds[cond_idx, p_idx]
        mask_patch = self.data["chips"]["HARMONIZED_common_mask"][p_idx]
        valid_patch = (mask_patch == 0)

        # Only evaluate the inner 9x9 region (rows 2:11, cols 2:11)
        # The outer 2-pixel margin is un-evaluated by SC-CCD; mask NaNs (e.g. neighborhood Z-score)
        y_inner = z_patch[:, 2:11, 2:11]
        valid_inner = valid_patch[:, 2:11, 2:11] & ~np.isnan(y_inner)

        chunk_args = (
            0, 9, 9,
            y_inner, valid_inner,
            self.data["frac_years_harm"],
            self.data["X_full_scccd"],
            self.data["harm_acq_times"],
            scccm.MIN_SAMPLES,
            scccm.CHANGE_PROBABILITY,
            scccm.CONSECUTIVE_ANOMALIES
        )
        res = scccm._process_row_chunk(chunk_args)

        pred_full = np.full(z_patch.shape, np.nan, dtype=np.float32)
        rmse_full = np.full(z_patch.shape, np.nan, dtype=np.float32)
        anom_full = np.zeros(z_patch.shape, dtype=np.uint8)
        date_full = np.full((PATCH_SIZE, PATCH_SIZE), np.nan, dtype=np.float64)
        first_date_full = np.full((PATCH_SIZE, PATCH_SIZE), np.nan, dtype=np.float64)
        pre_onset_mask = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=bool)
        count_full = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.int32)

        pred_full[:, 2:11, 2:11] = res[2]
        rmse_full[:, 2:11, 2:11] = res[3]
        anom_full[:, 2:11, 2:11] = res[5]
        chunk_segments = res[8] if len(res) > 8 else {}

        # Parse spatial change dates (both post-onset and earliest pre-onset) and counts
        onset_ts = self.data["onset_ts"]
        harm_acq_times = self.data["harm_acq_times"]
        for r_in in range(9):
            for c_in in range(9):
                p_segs = chunk_segments.get((r_in, c_in), [])
                break_segs_p = [s for s in p_segs if s.get("has_break", False)]
                p_cnt = len(break_segs_p)
                count_full[2 + r_in, 2 + c_in] = p_cnt

                eff_ts_p = np.nan
                first_ts_p = np.nan
                has_pre_p = False
                for s in break_segs_p:
                    b_ts_cand = s.get("break_date", np.nan)
                    c_ts_cand = s.get("confirm_date", np.nan)
                    if np.isnan(first_ts_p) and not np.isnan(b_ts_cand):
                        first_ts_p = float(b_ts_cand)
                    if b_ts_cand >= onset_ts:
                        if np.isnan(eff_ts_p):
                            eff_ts_p = b_ts_cand
                    elif not np.isnan(c_ts_cand) and c_ts_cand >= onset_ts:
                        if np.isnan(eff_ts_p):
                            run_idx = [k for k in range(s["break_idx"], s["confirm_idx"] + 1)
                                       if valid_inner[k, r_in, c_in] and harm_acq_times[k] >= onset_ts]
                            eff_ts_p = float(harm_acq_times[run_idx[0]]) if run_idx else c_ts_cand
                    elif not np.isnan(b_ts_cand) and b_ts_cand < onset_ts:
                        has_pre_p = True
                date_full[2 + r_in, 2 + c_in] = eff_ts_p
                first_date_full[2 + r_in, 2 + c_in] = eff_ts_p if not np.isnan(eff_ts_p) else first_ts_p
                pre_onset_mask[2 + r_in, 2 + c_in] = has_pre_p

        result = {
            "z_data": z_patch,
            "valid_mask": valid_patch & ~np.isnan(z_patch),
            "predicted": pred_full,
            "rmse": rmse_full,
            "anomaly": anom_full,
            "change_date": date_full,
            "first_break_date": first_date_full,
            "pre_onset_mask": pre_onset_mask,
            "change_count": count_full,
            "segments": chunk_segments,
        }
        self.scccd_cache[cache_key] = result
        return result

    def _get_stored_target_break_summary(self, slot, cond_idx, p_idx):
        """
        Extracts stored break counts, earliest break timestamp (including pre-onset),
        post-onset break timestamp, and pre-onset flag for the 4 implanted pixels
        from stored break_segments when available.
        """
        segs = self.data.get(f"{slot}_segments")
        if segs is None or len(segs) == 0:
            return {}

        patch_id_b = LAND_COVER_PATCHES[p_idx]["id"].encode("utf-8")
        sub = segs[
            (segs["condition_idx"] == cond_idx)
            & (segs["patch_id"] == patch_id_b)
            & (segs["has_break"])
        ]
        if len(sub) == 0:
            return {}

        out = {}
        onset_ts = self.data["onset_ts"]
        for p_num in range(1, len(self.data["injected_offsets"]) + 1):
            p_rows = sub[sub["pixel_num"] == p_num]
            if len(p_rows) == 0:
                continue
            b_times = p_rows["break_timestamp"].astype(np.float64)
            valid_b = b_times[~np.isnan(b_times) & (b_times > 0)]
            if "is_post_onset" in p_rows.dtype.names:
                post_mask = p_rows["is_post_onset"].astype(bool)
            else:
                post_mask = (~np.isnan(b_times)) & (b_times >= onset_ts)
            pre_mask = (~post_mask) & (~np.isnan(b_times)) & (b_times > 0)

            first_ts = float(np.min(valid_b)) if len(valid_b) > 0 else np.nan
            post_ts = float(np.min(b_times[post_mask & ~np.isnan(b_times)])) if np.any(post_mask & ~np.isnan(b_times)) else np.nan
            out[p_num] = {
                "count": int(len(p_rows)),
                "first_date": first_ts,
                "post_date": post_ts,
                "has_pre_onset": bool(np.any(pre_mask)),
            }
        return out

    def get_baseline_spatial_results(self, slot, mat_idx, p_idx):
        """
        Builds the 0% mixture baseline zero-implant spatial grid for `slot`:
          - Non-PyCCD: uses the 0% mixture results across the full inner 9x9 patch,
            preserving pre-onset break dates (< onset) from BASELINE_CHIPS / segments.
          - PyCCD: uses the 0% mixture tested results on the 4 implanted pixels and
            a subset of the overall scene results (/PYCCD_Results) for all remaining
            pixels across the 13x13 patch.
        """
        cache_key = (slot, mat_idx, p_idx)
        if cache_key in self.baseline_spatial_cache:
            return self.baseline_spatial_cache[cache_key]

        cfg = self.data[f"{slot}_cfg"]
        n_fracs = len(self.data["mixture_fractions"])
        zero_frac_idx = self.data["zero_frac_idx"]
        zero_cond_idx = mat_idx * n_fracs + zero_frac_idx
        onset_ts = self.data["onset_ts"]

        sp_counts = self.data.get(f"{slot}_spatial_counts")
        sp_dates = self.data.get(f"{slot}_spatial_dates")
        base_counts_ds = self.data.get(f"{slot}_baseline_counts")
        base_dates_ds = self.data.get(f"{slot}_baseline_dates")
        seg_summary = self._get_stored_target_break_summary(slot, zero_cond_idx, p_idx)

        if cfg["simulator"] == "pyccd":
            scene_counts = self.data.get(f"{slot}_scene_counts")
            scene_dates = self.data.get(f"{slot}_scene_dates")

            if scene_counts is not None and scene_dates is not None:
                counts = scene_counts[p_idx].copy()
                all_dates = scene_dates[p_idx].copy()
            elif base_counts_ds is not None and base_dates_ds is not None:
                counts = base_counts_ds[p_idx].copy()
                all_dates = base_dates_ds[p_idx].copy()
            elif sp_counts is not None and sp_dates is not None:
                counts = sp_counts[zero_cond_idx, p_idx].copy()
                all_dates = sp_dates[zero_cond_idx, p_idx].copy()
            else:
                counts = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.int32)
                all_dates = np.full((PATCH_SIZE, PATCH_SIZE), np.nan, dtype=np.float64)

            post_dates = np.where((~np.isnan(all_dates)) & (all_dates >= onset_ts), all_dates, np.nan)
            pre_onset_mask = (counts > 0) & (~np.isnan(all_dates)) & (all_dates > 0) & (all_dates < onset_ts)
            is_target_mask = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=bool)

            # Overwrite ONLY the 4 implanted pixels with their 0% mixture benchmark evaluation
            for p_num, (roff, coff) in enumerate(self.data["injected_offsets"], 1):
                is_target_mask[roff, coff] = True
                if p_num in seg_summary:
                    info = seg_summary[p_num]
                    counts[roff, coff] = info["count"]
                    post_dates[roff, coff] = info["post_date"]
                    all_dates[roff, coff] = info["first_date"] if info["has_pre_onset"] else info["post_date"]
                    pre_onset_mask[roff, coff] = info["has_pre_onset"]
                elif sp_counts is not None and sp_dates is not None:
                    c_val = int(sp_counts[zero_cond_idx, p_idx, roff, coff])
                    d_val = float(sp_dates[zero_cond_idx, p_idx, roff, coff])
                    if c_val > 0 and np.isnan(d_val):
                        py_res = self.get_pyccd_results(
                            mat_idx, zero_frac_idx, p_idx, roff, coff, inject_probe=True
                        )
                        b_days = [b.get("break_day", 0) for b in py_res.get("breaks", []) if b.get("break_day", 0) > 0]
                        if b_days:
                            b_timestamps = [
                                datetime.datetime.combine(datetime.date.fromordinal(d), datetime.time(0, 0), tzinfo=timezone.utc).timestamp()
                                for d in b_days
                            ]
                            d_first = float(min(b_timestamps))
                            all_dates[roff, coff] = d_first
                            pre_onset_mask[roff, coff] = (d_first < onset_ts)
                    else:
                        all_dates[roff, coff] = d_val
                        pre_onset_mask[roff, coff] = (c_val > 0) and (not np.isnan(d_val)) and (d_val < onset_ts)
                    counts[roff, coff] = c_val
                    post_dates[roff, coff] = d_val if (not np.isnan(d_val) and d_val >= onset_ts) else np.nan
                else:
                    py_res = self.get_pyccd_results(
                        mat_idx, zero_frac_idx, p_idx, roff, coff, inject_probe=True
                    )
                    b_list = [b for b in py_res.get("breaks", []) if b.get("break_day", 0) > 0]
                    counts[roff, coff] = len(b_list)
                    b_timestamps = [
                        datetime.datetime.combine(datetime.date.fromordinal(b["break_day"]), datetime.time(0, 0), tzinfo=timezone.utc).timestamp()
                        for b in b_list
                    ]
                    first_ts = float(min(b_timestamps)) if b_timestamps else np.nan
                    post_list = [t for t in b_timestamps if t >= onset_ts]
                    post_ts = float(min(post_list)) if post_list else np.nan
                    all_dates[roff, coff] = first_ts
                    post_dates[roff, coff] = post_ts
                    pre_onset_mask[roff, coff] = any(t < onset_ts for t in b_timestamps)

            target_changed = int(np.sum(counts[is_target_mask] > 0))
            scene_rem_changed = int(np.sum(counts[~is_target_mask] > 0))
            res = {
                "counts": counts,
                "post_dates": post_dates,
                "all_dates": all_dates,
                "pre_onset_mask": pre_onset_mask,
                "baseline_mask": (counts > 0),
                "is_zero_baseline": True,
                "eval_region": "full_13x13",
                "target_changed": target_changed,
                "scene_rem_changed": scene_rem_changed,
            }
            self.baseline_spatial_cache[cache_key] = res
            return res

        # Non-PyCCD metric: 0% mixture across the full inner 9x9 patch
        live_zero = None
        if sp_counts is not None and sp_dates is not None:
            counts = sp_counts[zero_cond_idx, p_idx].copy()
            post_dates = sp_dates[zero_cond_idx, p_idx].copy()
        else:
            live_zero = self.get_scccd_results(mat_idx, zero_frac_idx, p_idx, slot=slot)
            counts = live_zero["change_count"].copy()
            post_dates = live_zero["change_date"].copy()

        all_dates = post_dates.copy()
        pre_onset_mask = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=bool)

        # Recover pre-onset dates from BASELINE_CHIPS/scccd_baseline_change_date (0% mixture pre+post dates)
        if base_dates_ds is not None:
            b_dates = base_dates_ds[p_idx]
            pre_fill = (counts > 0) & np.isnan(all_dates) & (~np.isnan(b_dates))
            all_dates[pre_fill] = b_dates[pre_fill]
            pre_onset_mask |= (counts > 0) & (~np.isnan(b_dates)) & (b_dates > 0) & (b_dates < onset_ts)

        # Recover from stored break segments for the 4 implanted targets (also catches pre+post breaks)
        for p_num, (roff, coff) in enumerate(self.data["injected_offsets"], 1):
            if p_num in seg_summary:
                info = seg_summary[p_num]
                if info["has_pre_onset"]:
                    pre_onset_mask[roff, coff] = True
                    if np.isnan(all_dates[roff, coff]) or (not np.isnan(info["first_date"]) and info["first_date"] < all_dates[roff, coff]):
                        all_dates[roff, coff] = info["first_date"]

        # Fallback to live segments if any broken pixel still has NaN date
        missing_date = (counts > 0) & np.isnan(all_dates)
        if np.any(missing_date):
            if live_zero is None:
                live_zero = self.get_scccd_results(mat_idx, zero_frac_idx, p_idx, slot=slot)
            all_dates[missing_date] = live_zero["first_break_date"][missing_date]
            pre_onset_mask |= live_zero["pre_onset_mask"]

        pre_onset_mask |= (counts > 0) & (~np.isnan(all_dates)) & (all_dates > 0) & (all_dates < onset_ts)
        # Keep post-onset dates in post_dates, and show pre-onset date if pixel broke before onset
        all_dates[(counts > 0) & np.isnan(post_dates) & (~np.isnan(all_dates))] = all_dates[
            (counts > 0) & np.isnan(post_dates) & (~np.isnan(all_dates))
        ]

        res = {
            "counts": counts,
            "post_dates": post_dates,
            "all_dates": all_dates,
            "pre_onset_mask": pre_onset_mask,
            "baseline_mask": (counts > 0),
            "is_zero_baseline": True,
            "eval_region": "inner_9x9",
            "target_changed": 0,
            "scene_rem_changed": 0,
        }
        self.baseline_spatial_cache[cache_key] = res
        return res

    def get_spatial_grid_results(self, slot, mat_idx, frac_idx, p_idx):
        """
        Returns spatial change counts, dates (including pre-onset breaks),
        pre-onset masks, and 0%-baseline masks for rendering the 13x13 grid.
        """
        cache_key = (slot, mat_idx, frac_idx, p_idx)
        if cache_key in self.spatial_grid_cache:
            return self.spatial_grid_cache[cache_key]

        zero_frac_idx = self.data["zero_frac_idx"]
        base = self.get_baseline_spatial_results(slot, mat_idx, p_idx)
        if frac_idx == zero_frac_idx:
            self.spatial_grid_cache[cache_key] = base
            return base

        cfg = self.data[f"{slot}_cfg"]
        n_fracs = len(self.data["mixture_fractions"])
        cond_idx = mat_idx * n_fracs + frac_idx
        onset_ts = self.data["onset_ts"]

        sp_counts = self.data.get(f"{slot}_spatial_counts")
        sp_dates = self.data.get(f"{slot}_spatial_dates")
        seg_summary = self._get_stored_target_break_summary(slot, cond_idx, p_idx)

        if cfg["simulator"] == "pyccd":
            counts = base["counts"].copy()
            post_dates = base["post_dates"].copy()
            all_dates = base["all_dates"].copy()
            pre_onset_mask = base["pre_onset_mask"].copy()
            is_target_mask = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=bool)

            for p_num, (roff, coff) in enumerate(self.data["injected_offsets"], 1):
                is_target_mask[roff, coff] = True
                if p_num in seg_summary:
                    info = seg_summary[p_num]
                    counts[roff, coff] = info["count"]
                    post_dates[roff, coff] = info["post_date"]
                    all_dates[roff, coff] = info["post_date"] if not np.isnan(info["post_date"]) else info["first_date"]
                    pre_onset_mask[roff, coff] = info["has_pre_onset"]
                elif sp_counts is not None and sp_dates is not None:
                    c_val = int(sp_counts[cond_idx, p_idx, roff, coff])
                    d_val = float(sp_dates[cond_idx, p_idx, roff, coff])
                    counts[roff, coff] = c_val
                    post_dates[roff, coff] = d_val
                    all_dates[roff, coff] = d_val if not np.isnan(d_val) else base["all_dates"][roff, coff]
                    pre_onset_mask[roff, coff] = base["pre_onset_mask"][roff, coff] or (
                        (c_val > 0) and (not np.isnan(d_val)) and (d_val < onset_ts)
                    )
                else:
                    py_res = self.get_pyccd_results(
                        mat_idx, frac_idx, p_idx, roff, coff, inject_probe=True
                    )
                    b_list = [b for b in py_res.get("breaks", []) if b.get("break_day", 0) > 0]
                    counts[roff, coff] = len(b_list)
                    b_timestamps = [
                        datetime.datetime.combine(datetime.date.fromordinal(b["break_day"]), datetime.time(0, 0), tzinfo=timezone.utc).timestamp()
                        for b in b_list
                    ]
                    first_ts = float(min(b_timestamps)) if b_timestamps else np.nan
                    post_list = [t for t in b_timestamps if t >= onset_ts]
                    post_ts = float(min(post_list)) if post_list else np.nan
                    post_dates[roff, coff] = post_ts
                    all_dates[roff, coff] = post_ts if not np.isnan(post_ts) else first_ts
                    pre_onset_mask[roff, coff] = any(t < onset_ts for t in b_timestamps)

            res = {
                "counts": counts,
                "post_dates": post_dates,
                "all_dates": all_dates,
                "pre_onset_mask": pre_onset_mask,
                "baseline_mask": base["baseline_mask"],
                "is_zero_baseline": False,
                "eval_region": "full_13x13",
                "target_changed": int(np.sum(counts[is_target_mask] > 0)),
                "scene_rem_changed": base["scene_rem_changed"],
            }
            self.spatial_grid_cache[cache_key] = res
            return res

        # Non-PyCCD condition
        live_cond = None
        if sp_counts is not None and sp_dates is not None:
            counts = sp_counts[cond_idx, p_idx].copy()
            post_dates = sp_dates[cond_idx, p_idx].copy()
        else:
            live_cond = self.get_scccd_results(mat_idx, frac_idx, p_idx, slot=slot)
            counts = live_cond["change_count"].copy()
            post_dates = live_cond["change_date"].copy()

        all_dates = post_dates.copy()
        pre_onset_mask = base["pre_onset_mask"].copy()
        for p_num, (roff, coff) in enumerate(self.data["injected_offsets"], 1):
            if p_num in seg_summary and seg_summary[p_num]["has_pre_onset"]:
                pre_onset_mask[roff, coff] = True
                if np.isnan(all_dates[roff, coff]):
                    all_dates[roff, coff] = seg_summary[p_num]["first_date"]

        missing_date = (counts > 0) & np.isnan(all_dates)
        if np.any(missing_date):
            all_dates[missing_date] = base["all_dates"][missing_date]
            still_missing = (counts > 0) & np.isnan(all_dates)
            if np.any(still_missing):
                if live_cond is None:
                    live_cond = self.get_scccd_results(mat_idx, frac_idx, p_idx, slot=slot)
                all_dates[still_missing] = live_cond["first_break_date"][still_missing]
                pre_onset_mask |= live_cond["pre_onset_mask"]

        pre_onset_mask |= (counts > 0) & (~np.isnan(all_dates)) & (all_dates > 0) & (all_dates < onset_ts)
        res = {
            "counts": counts,
            "post_dates": post_dates,
            "all_dates": all_dates,
            "pre_onset_mask": pre_onset_mask,
            "baseline_mask": base["baseline_mask"],
            "is_zero_baseline": False,
            "eval_region": "inner_9x9",
            "target_changed": 0,
            "scene_rem_changed": 0,
        }
        self.spatial_grid_cache[cache_key] = res
        return res

    def get_slot_results(self, slot, mat_idx, frac_idx, p_idx, r, c, inject_probe=True):
        """Dispatches result evaluation for either 'primary' or 'secondary' viewer slot."""
        cfg = self.data[f"{slot}_cfg"]
        if cfg["simulator"] == "pyccd":
            return self.get_pyccd_results(
                mat_idx, frac_idx, p_idx, r, c, inject_probe=inject_probe
            )
        return self.get_scccd_results(mat_idx, frac_idx, p_idx, slot=slot)

    def get_pyccd_results(self, mat_idx, frac_idx, p_idx, r, c, inject_probe=True):
        """
        Executes USGS PyCCD 7-band detection on the selected pixel.
        Operates on patch-specific surface reflectance and injected targets across all conditions.
        If inject_probe is True or (r, c) is an injected offset, target mixture is applied.
        """
        fraction = float(self.data["mixture_fractions"][frac_idx])
        cond_idx = mat_idx * len(self.data["mixture_fractions"]) + frac_idx
        is_target = (r, c) in self.data["injected_offsets"]
        is_injected = is_target or inject_probe
        f_weight = fraction if is_injected else 0.0

        cache_key = (cond_idx, p_idx, r, c, is_injected, f_weight > 0.0)
        if cache_key in self.pyccd_cache:
            return self.pyccd_cache[cache_key]

        l30_patch = self.data["chips"]["HLSL30"][p_idx]
        fm_patch = self.data["chips"]["HLSL30_Fmask"][p_idx]
        cm_patch = self.data["chips"]["HLSL30_common_mask"][p_idx]

        blues = l30_patch[:, 1, r, c].copy()
        greens = l30_patch[:, 2, r, c].copy()
        reds = l30_patch[:, 3, r, c].copy()
        nirs = l30_patch[:, 4, r, c].copy()
        swir1s = l30_patch[:, 5, r, c].copy()
        swir2s = l30_patch[:, 6, r, c].copy()

        if is_injected and f_weight > 0.0:
            spec_l8 = self.data["materials"][mat_idx]["spec_l8"]
            l30_times = self.data["l30_times"]
            onset_ts = self.data["onset_ts"]
            post_onset_idx = np.where(l30_times >= onset_ts)[0]
            scale = self.data["l30_scale"]
            fill_val = self.data["l30_fill"]

            for t in post_onset_idx:
                obs = np.array([blues[t], greens[t], reds[t], nirs[t], swir1s[t], swir2s[t]])
                if not np.any(obs == fill_val):
                    blues[t] = int(round((1.0 - f_weight) * blues[t] + f_weight * spec_l8[1] * scale))
                    greens[t] = int(round((1.0 - f_weight) * greens[t] + f_weight * spec_l8[2] * scale))
                    reds[t] = int(round((1.0 - f_weight) * reds[t] + f_weight * spec_l8[3] * scale))
                    nirs[t] = int(round((1.0 - f_weight) * nirs[t] + f_weight * spec_l8[4] * scale))
                    swir1s[t] = int(round((1.0 - f_weight) * swir1s[t] + f_weight * spec_l8[5] * scale))
                    swir2s[t] = int(round((1.0 - f_weight) * swir2s[t] + f_weight * spec_l8[6] * scale))

        fm_pixel = fm_patch[:, r, c]
        cm_pixel = cm_patch[:, r, c]
        sr_pixel_bands = np.column_stack([blues, greens, reds, nirs, swir1s, swir2s])
        qas = pccd.decode_categorical_qa(fm_pixel, cm_pixel, sr_pixel_bands, fill_val=self.data["l30_fill"])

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

        ordinal_dates = self.data["ordinal_dates_l30"]
        nominal_thermals = self.data["nominal_thermals"]

        try:
            ccd_res = ccd.detect(
                ordinal_dates, blues, greens, reds, nirs, swir1s, swir2s,
                nominal_thermals, qas, params=proc_params
            )
            models = ccd_res.get("change_models", [])
        except Exception:
            models = []

        breaks = [m for m in models if m.get("change_probability", 0) > 0 and m.get("break_day", 0) > 0]

        actual_nir = nirs.astype(np.float32) / float(self.data["l30_scale"])
        valid_refl = (nirs != self.data["l30_fill"]) & (nirs != -9999) & (nirs != -32768) & (actual_nir > 0.0)
        valid_mask = ~cm_pixel.astype(bool) & (fm_pixel != 255) & valid_refl

        result = {
            "actual_nir": actual_nir,
            "valid_mask": valid_mask,
            "models": models,
            "breaks": breaks,
            "is_target": is_target,
            "is_injected": is_injected,
            "f_weight": f_weight,
        }
        self.pyccd_cache[cache_key] = result
        return result


# ==============================================================================
# INTERACTIVE BENCHMARK VIEWER CLASS
# ==============================================================================
class PatchBenchmarkViewer:
    """
    Main interactive visualization controller linking:
      1. Left: 13x13 Spatial change detection date/count grid with pixel selection.
      2. Top Right: Harmonized SC-CCD Z-score time series with all detected breaks.
      3. Bottom Right: USGS LCMAP Landsat NIR time series with all detected breaks.
      4. Keyboard & mouse event bindings for exploration.
    """
    def __init__(self, data, initial_patch=0, initial_mat=0, initial_frac=0, initial_pixel=(4, 4)):
        self.data = data
        self.engine = BenchmarkEngine(data)

        self.num_patches = len(LAND_COVER_PATCHES)
        self.num_materials = len(data["materials"])
        self.num_fractions = len(data["mixture_fractions"])

        self.p_idx = max(0, min(self.num_patches - 1, initial_patch))
        self.mat_idx = max(0, min(self.num_materials - 1, initial_mat))
        self.frac_idx = max(0, min(self.num_fractions - 1, initial_frac))
        self.sel_r, self.sel_c = initial_pixel
        self.grid_mode = "date"  # 'date' or 'count'
        self.grid_slot = "primary"  # 'primary' or 'secondary'
        self.inject_probe = True  # Enable on-the-fly target injection simulation on selected pixel

        # Precompute RGB composites for all 4 strata
        self.patch_rgbs = []
        for p in range(self.num_patches):
            rgb, _ = generate_patch_rgb(
                self.data["chips"]["HLSL30"][p],
                self.data["chips"]["HLSL30_common_mask"][p]
            )
            self.patch_rgbs.append(rgb)

        # Setup figure and layout
        plt.style.use("default")
        self.fig = plt.figure(figsize=(19, 10))
        prim_name = self.data["primary_cfg"]["display_name"]
        sec_name = self.data["secondary_cfg"]["display_name"]
        self.fig.canvas.manager.set_window_title(
            f"Stratified Patch Benchmark Viewer: {prim_name} vs. {sec_name}"
        )

        # GridSpec: Left (Col 0) for spatial grid & colorbar; Right (Col 1) for stacked SITS plots
        self.gs = self.fig.add_gridspec(
            2, 2,
            width_ratios=[1.0, 1.85],
            height_ratios=[1.0, 1.0],
            left=0.05, right=0.96, top=0.91, bottom=0.10,
            hspace=0.28, wspace=0.18
        )

        gs_left = self.gs[:, 0].subgridspec(2, 1, height_ratios=[1.0, 0.045], hspace=0.10)
        self.ax_grid = self.fig.add_subplot(gs_left[0])
        self.ax_cbar = self.fig.add_subplot(gs_left[1])
        self.ax_sc = self.fig.add_subplot(self.gs[0, 1])
        self.ax_nir = self.fig.add_subplot(self.gs[1, 1], sharex=self.ax_sc)

        # Interactive state elements
        self.cbar = None
        self.rect_patch = None
        self.buttons = []

        self._setup_buttons()
        self._connect_events()

    def _setup_buttons(self):
        """Creates interactive navigation buttons along the bottom."""
        p_offs = self.data["injected_offsets"]
        btn_specs = [
            ("◀ Mat", 0.035, 0.025, 0.048, 0.035, self.prev_material),
            ("Mat ▶", 0.086, 0.025, 0.048, 0.035, self.next_material),
            ("◀ Frac", 0.138, 0.025, 0.048, 0.035, self.prev_fraction),
            ("Frac ▶", 0.189, 0.025, 0.048, 0.035, self.next_fraction),
            ("◀ Patch", 0.241, 0.025, 0.052, 0.035, self.prev_patch),
            ("Patch ▶", 0.296, 0.025, 0.052, 0.035, self.next_patch),
            ("Target P1", 0.352, 0.025, 0.058, 0.035, lambda e: self.select_pixel(p_offs[0][0], p_offs[0][1])),
            ("Target P2", 0.413, 0.025, 0.058, 0.035, lambda e: self.select_pixel(p_offs[1][0], p_offs[1][1])),
            ("Target P3", 0.474, 0.025, 0.058, 0.035, lambda e: self.select_pixel(p_offs[2][0], p_offs[2][1])),
            ("Target P4", 0.535, 0.025, 0.058, 0.035, lambda e: self.select_pixel(p_offs[3][0], p_offs[3][1])),
            ("Grid: Date", 0.598, 0.025, 0.062, 0.035, self.toggle_grid_mode),
            ("Probe: Any", 0.663, 0.025, 0.065, 0.035, self.toggle_probe_mode),
            ("Details", 0.732, 0.025, 0.052, 0.035, lambda e: self.print_pixel_details()),
            ("Save PNG", 0.788, 0.025, 0.058, 0.035, lambda e: self.save_png()),
            ("Grid: Prim", 0.850, 0.025, 0.068, 0.035, self.toggle_grid_slot),
        ]

        for label, left, bottom, width, height, callback in btn_specs:
            ax_btn = self.fig.add_axes([left, bottom, width, height])
            btn = Button(ax_btn, label, color="#f0f0f0", hovercolor="#d0e0ff")
            btn.on_clicked(callback)
            btn.label.set_fontsize(8.5)
            btn.label.set_fontweight("bold")
            self.buttons.append((btn, ax_btn))

    def _connect_events(self):
        """Connects mouse click and keypress handlers to matplotlib canvas."""
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)

    # ==========================================================================
    # NAVIGATION ACTIONS
    # ==========================================================================
    def toggle_grid_mode(self, event=None):
        self.grid_mode = "count" if self.grid_mode == "date" else "date"
        for btn, ax in self.buttons:
            if btn.label.get_text() in ("Grid: Date", "Grid: Count"):
                btn.label.set_text(f"Grid: {'Date' if self.grid_mode == 'date' else 'Count'}")
        self.render(refresh_grid=True)

    def toggle_grid_slot(self, event=None):
        self.grid_slot = "secondary" if self.grid_slot == "primary" else "primary"
        for btn, ax in self.buttons:
            if btn.label.get_text() in ("Grid: Prim", "Grid: Sec"):
                btn.label.set_text(f"Grid: {'Prim' if self.grid_slot == 'primary' else 'Sec'}")
        self.render(refresh_grid=True)

    def toggle_probe_mode(self, event=None):
        self.inject_probe = not self.inject_probe
        for btn, ax in self.buttons:
            if "Probe:" in btn.label.get_text():
                btn.label.set_text(f"Probe: {'Any' if self.inject_probe else 'Fixed'}")
        self.render(refresh_grid=False)

    def next_material(self, event=None):
        self.mat_idx = (self.mat_idx + 1) % self.num_materials
        self.render()

    def prev_material(self, event=None):
        self.mat_idx = (self.mat_idx - 1) % self.num_materials
        self.render()

    def next_fraction(self, event=None):
        self.frac_idx = min(self.num_fractions - 1, self.frac_idx + 1)
        self.render()

    def prev_fraction(self, event=None):
        self.frac_idx = max(0, self.frac_idx - 1)
        self.render()

    def next_patch(self, event=None):
        self.p_idx = (self.p_idx + 1) % self.num_patches
        self.render()

    def prev_patch(self, event=None):
        self.p_idx = (self.p_idx - 1) % self.num_patches
        self.render()

    def cycle_target_pixel(self, event=None):
        targets = self.data["injected_offsets"]
        curr = (self.sel_r, self.sel_c)
        if curr in targets:
            idx = (targets.index(curr) + 1) % len(targets)
        else:
            idx = 0
        self.select_pixel(targets[idx][0], targets[idx][1])

    def select_pixel(self, r, c):
        if 0 <= r < PATCH_SIZE and 0 <= c < PATCH_SIZE:
            self.sel_r = r
            self.sel_c = c
            self.render(refresh_grid=False)

    def on_click(self, event):
        if event.inaxes != self.ax_grid or event.xdata is None or event.ydata is None:
            return
        c = int(round(event.xdata))
        r = int(round(event.ydata))
        if 0 <= r < PATCH_SIZE and 0 <= c < PATCH_SIZE:
            self.select_pixel(r, c)

    def on_key_press(self, event):
        key = event.key
        if key in ("m", "right"):
            self.next_material()
        elif key in ("M", "left"):
            self.prev_material()
        elif key in ("f", "up", "+", "="):
            self.next_fraction()
        elif key in ("F", "down", "-", "_"):
            self.prev_fraction()
        elif key in ("p", "]"):
            self.next_patch()
        elif key in ("P", "["):
            self.prev_patch()
        elif key in ("1", "2", "3", "4"):
            self.p_idx = int(key) - 1
            self.render()
        elif key in ("t", "T"):
            self.cycle_target_pixel()
        elif key in ("i", "I"):
            self.toggle_probe_mode()
        elif key in ("c", "C"):
            self.toggle_grid_mode()
        elif key in ("g", "G"):
            self.toggle_grid_slot()
        elif key in ("d", "D"):
            self.print_pixel_details()
        elif key in ("s", "S"):
            self.save_png()
        elif key in ("h", "H"):
            self.print_help()
        elif key in ("q", "escape"):
            plt.close(self.fig)

    def print_help(self):
        print("\n" + "=" * 70)
        print("STRATIFIED PATCH BENCHMARK VIEWER KEYBOARD SHORTCUTS:")
        print("  [M] / [m] or [Right] / [Left] : Cycle Target Material")
        print("  [F] / [f] or [Up] / [Down] / [+] / [-] : Cycle Pixel Fill Fraction")
        print("  [P] / [p] or [1]-[4] : Cycle Land-Cover Stratum (Patch)")
        print("  [T] / [t] : Cycle through the 4 injected target pixels (P1-P4)")
        print("  [I] / [i] : Toggle Probe Injection Mode (Any Pixel vs. Fixed Targets)")
        print("  [C] / [c] : Toggle Grid Overlay (Change Date vs. Total Break Count)")
        print("  [G] / [g] : Toggle Grid Source (Primary Input vs. Secondary Input)")
        print("  [D] / [d] : Print Diagnostic Report of All Segments for Selected Pixel")
        print("  [Mouse Click] on 13x13 grid : Select pixel to inspect SITS")
        print("  [S] / [s] : Save current figure to PNG")
        print("  [Q] / [Esc] : Exit viewer")
        print("=" * 70 + "\n")

    def _print_slot_details(self, slot_label, res, cfg):
        """Prints segment and break diagnostics for one configured input slot."""
        if cfg["simulator"] == "pyccd":
            py_models = res.get("models", [])
            print(f"\n[{slot_label}: {cfg['display_name']}] Total Model Segments: {len(py_models)}")
            for m_idx, m in enumerate(py_models, 1):
                s_dt = datetime.date.fromordinal(m["start_day"]).strftime("%Y-%m-%d")
                e_dt = datetime.date.fromordinal(m["end_day"]).strftime("%Y-%m-%d")
                b_day = m.get("break_day", 0)
                has_b = (b_day is not None and b_day > 0 and m.get("change_probability", 0) > 0)
                if has_b:
                    b_date = datetime.date.fromordinal(b_day)
                    b_ts = datetime.datetime(b_date.year, b_date.month, b_date.day, tzinfo=timezone.utc).timestamp()
                    is_post = (b_ts >= self.data["onset_ts"])
                    lat = (b_ts - self.data["onset_ts"]) / 86400.0 if is_post else np.nan
                    lat_str = f"+{lat:.1f}d" if is_post else "pre-onset"
                    b_str = b_date.strftime("%Y-%m-%d")
                    print(f"  Seg {m_idx}: [{s_dt} to {e_dt}] | BREAK: {b_str} ({lat_str}, prob={m.get('change_probability', 0):.2f}) | RMSE={m['nir']['rmse']:.1f}")
                else:
                    print(f"  Seg {m_idx}: [{s_dt} to {e_dt}] | ACTIVE (no break) | RMSE={m['nir']['rmse']:.1f}")
            return

        if 2 <= self.sel_r < 11 and 2 <= self.sel_c < 11:
            sc_segs = res.get("segments", {}).get((self.sel_r - 2, self.sel_c - 2), [])
        else:
            sc_segs = []

        print(f"\n[{slot_label}: {cfg['display_name']} ({cfg['metric_key']})] Total Segments: {len(sc_segs)}")
        for s in sc_segs:
            s_idx = s.get("segment_idx", "?")
            s_start = datetime.datetime.fromtimestamp(s["start_date"], timezone.utc).strftime("%Y-%m-%d")
            s_end = datetime.datetime.fromtimestamp(s["end_date"], timezone.utc).strftime("%Y-%m-%d")
            has_b = s.get("has_break", False)
            if has_b:
                b_dt = datetime.datetime.fromtimestamp(s["break_date"], timezone.utc).strftime("%Y-%m-%d")
                c_dt = datetime.datetime.fromtimestamp(s["confirm_date"], timezone.utc).strftime("%Y-%m-%d") if not np.isnan(s.get("confirm_date", np.nan)) else "N/A"
                is_post = (s["break_date"] >= self.data["onset_ts"])
                lat = (s["break_date"] - self.data["onset_ts"]) / 86400.0 if is_post else np.nan
                lat_str = f"+{lat:.1f}d" if is_post else "pre-onset"
                print(f"  Seg {s_idx}: [{s_start} to {s_end}] | BREAK: {b_dt} (confirm: {c_dt}, {lat_str}) | RMSE={s.get('rmse', 0):.4f} | n={s.get('n_points', 0)}")
            else:
                print(f"  Seg {s_idx}: [{s_start} to {s_end}] | ACTIVE (no break) | RMSE={s.get('rmse', 0):.4f} | n={s.get('n_points', 0)}")

    def print_pixel_details(self):
        """Prints a comprehensive diagnostic breakdown of all segments and breaks for the selected pixel."""
        patch_info = LAND_COVER_PATCHES[self.p_idx]
        mat_info = self.data["materials"][self.mat_idx]
        fraction = float(self.data["mixture_fractions"][self.frac_idx])
        cond_idx = self.mat_idx * self.num_fractions + self.frac_idx
        is_inj_target = (self.sel_r, self.sel_c) in self.data["injected_offsets"]
        target_tag = f"Target P{self.data['injected_offsets'].index((self.sel_r, self.sel_c)) + 1}" if is_inj_target else "Background / Neighbor"

        print("\n" + "=" * 80)
        print(f"PIXEL TIME SERIES & BREAK DIAGNOSTIC REPORT")
        print(f"  Patch    : [{self.p_idx + 1}/{self.num_patches}] {patch_info['class']} ({patch_info['name']})")
        print(f"  Pixel    : Row {self.sel_r}, Col {self.sel_c} [{target_tag}]")
        print(f"  Target   : [{self.mat_idx + 1}/{self.num_materials}] {mat_info['name']} (Condition ID: {cond_idx})")
        print(f"  Fraction : [{self.frac_idx + 1}/{self.num_fractions}] {fraction:.2f}")
        print(f"  Primary  : {self.data['primary_cfg']['display_name']} ({self.data['primary_cfg']['group_path']})")
        print(f"  Secondary: {self.data['secondary_cfg']['display_name']} ({self.data['secondary_cfg']['group_path']})")
        print("-" * 80)

        prim_res = self.engine.get_slot_results(
            "primary", self.mat_idx, self.frac_idx, self.p_idx, self.sel_r, self.sel_c,
            inject_probe=self.inject_probe
        )
        sec_res = self.engine.get_slot_results(
            "secondary", self.mat_idx, self.frac_idx, self.p_idx, self.sel_r, self.sel_c,
            inject_probe=self.inject_probe
        )
        self._print_slot_details("Primary", prim_res, self.data["primary_cfg"])
        self._print_slot_details("Secondary", sec_res, self.data["secondary_cfg"])
        print("=" * 80 + "\n")

    def save_png(self, output_path=None):
        if output_path is None:
            mat_id = self.data["materials"][self.mat_idx]["id"]
            p_id = LAND_COVER_PATCHES[self.p_idx]["id"].replace(" ", "_")
            frac = self.data["mixture_fractions"][self.frac_idx]
            output_path = f"benchmark_vis_{p_id}_{mat_id}_f{frac:.2f}_r{self.sel_r}c{self.sel_c}.png"

        self.fig.savefig(output_path, dpi=200, bbox_inches="tight")
        print(f"Screenshot successfully saved to: {os.path.abspath(output_path)}")

    # ==========================================================================
    # RENDERING ENGINE
    # ==========================================================================
    def _configure_timeseries_xaxis(self, ax, is_bottom):
        """Configures shared date formatting on bottom axis and hides top tick labels."""
        if is_bottom:
            ax.set_xlabel("Acquisition Date", fontsize=10, fontweight="bold")
            ax.xaxis.set_major_locator(mdates.YearLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
            ax.tick_params(axis="x", labelbottom=True)
        else:
            ax.tick_params(axis="x", labelbottom=False)

    def _render_scccd_timeseries(self, ax, scccd_res, cfg, is_bottom=False):
        """
        Renders a Harmonized SC-CCD time series and harmonic regression segments
        onto the target axis. Returns (total_breaks, post_onset_breaks).
        """
        ax.clear()
        onset_ts = self.data["onset_ts"]
        harm_times = self.data["harm_acq_times"]
        harm_dates = np.array([datetime.datetime.fromtimestamp(t, timezone.utc) for t in harm_times])

        actual_z = scccd_res["z_data"][:, self.sel_r, self.sel_c]
        valid_mask_z = scccd_res["valid_mask"][:, self.sel_r, self.sel_c]
        pred_z = scccd_res["predicted"][:, self.sel_r, self.sel_c]
        rmse_z = scccd_res["rmse"][:, self.sel_r, self.sel_c]
        anom_z = (scccd_res["anomaly"][:, self.sel_r, self.sel_c] == 1)

        spacecrafts = np.array(self.data["spacecrafts"])
        markers = [
            ("s", "Sentinel", ["sentinel", "s30", "hlss30"]),
            ("o", "Landsat", ["landsat", "l30", "hlsl30"]),
            ("D", "Tanager", ["tanager"])
        ]

        # Plot observations differentiated by sensor platform
        matched_any = np.zeros(len(spacecrafts), dtype=bool)
        for marker_type, sc_keyword, sc_aliases in markers:
            sc_mask = np.array([any(alias in str(s).lower() for alias in sc_aliases) for s in spacecrafts])
            matched_any |= sc_mask

            idx_valid_norm = valid_mask_z & sc_mask & ~anom_z
            if np.any(idx_valid_norm):
                ax.plot(
                    harm_dates[idx_valid_norm], actual_z[idx_valid_norm],
                    color="black", marker=marker_type, markersize=3.5, linestyle="None",
                    label=f"Valid ({sc_keyword})"
                )

            idx_valid_anom = valid_mask_z & sc_mask & anom_z
            if np.any(idx_valid_anom):
                ax.plot(
                    harm_dates[idx_valid_anom], actual_z[idx_valid_anom],
                    color="crimson", marker=marker_type, markersize=5.5, linestyle="None",
                    label=f"Anomaly ({sc_keyword})"
                )

            idx_invalid = ~valid_mask_z & sc_mask
            if np.any(idx_invalid):
                ax.plot(
                    harm_dates[idx_invalid], actual_z[idx_invalid],
                    color="gray", marker=marker_type, markersize=2.5, linestyle="None",
                    markerfacecolor="none", alpha=0.35, label=f"Masked ({sc_keyword})"
                )

        if not np.all(matched_any):
            sc_mask = ~matched_any
            idx_valid_norm = valid_mask_z & sc_mask & ~anom_z
            if np.any(idx_valid_norm):
                ax.plot(
                    harm_dates[idx_valid_norm], actual_z[idx_valid_norm],
                    color="black", marker="x", markersize=3.5, linestyle="None",
                    label="Valid (Other)"
                )
            idx_valid_anom = valid_mask_z & sc_mask & anom_z
            if np.any(idx_valid_anom):
                ax.plot(
                    harm_dates[idx_valid_anom], actual_z[idx_valid_anom],
                    color="crimson", marker="x", markersize=5.5, linestyle="None",
                    label="Anomaly (Other)"
                )
            idx_invalid = ~valid_mask_z & sc_mask
            if np.any(idx_invalid):
                ax.plot(
                    harm_dates[idx_invalid], actual_z[idx_invalid],
                    color="gray", marker="x", markersize=2.5, linestyle="None",
                    markerfacecolor="none", alpha=0.35, label="Masked (Other)"
                )

        # Extract true piecewise segments for this pixel from SC-CCD results
        if 2 <= self.sel_r < 11 and 2 <= self.sel_c < 11:
            pixel_segs = scccd_res.get("segments", {}).get((self.sel_r - 2, self.sel_c - 2), [])
        else:
            pixel_segs = []

        # Plot SC-CCD Harmonic Regression Segments with confidence bands
        # Split strictly by SC-CCD segment boundaries (never by np.diff(rmse), since online RLS updates RMSE per step)
        p_val = scccm.CHANGE_PROBABILITY
        df = 3
        rmse_mult = float(np.sqrt(chi2.ppf(p_val, df=df)))
        bound_label = f"Prediction \u00b1{rmse_mult:.2f}\u03c3 (p={p_val})"
        seg_colors = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]

        if len(pixel_segs) > 0:
            for i, s in enumerate(pixel_segs):
                s_start = max(0, int(s.get("start_idx", 0)))
                if i + 1 < len(pixel_segs):
                    s_end_excl = min(int(s.get("end_idx", len(pred_z) - 1)) + 1, int(pixel_segs[i + 1].get("start_idx", len(pred_z))))
                elif s.get("has_break", False) and int(s.get("break_idx", -1)) > s_start:
                    s_end_excl = int(s["break_idx"])
                else:
                    s_end_excl = min(len(pred_z), int(s.get("end_idx", len(pred_z) - 1)) + 1)

                if s_end_excl <= s_start:
                    continue

                seg_slice = slice(s_start, s_end_excl)
                seg_valid = ~np.isnan(pred_z[seg_slice])
                if not np.any(seg_valid):
                    continue

                s_dates = harm_dates[seg_slice][seg_valid]
                s_preds = pred_z[seg_slice][seg_valid]
                s_rmses = rmse_z[seg_slice][seg_valid]

                c = seg_colors[i % len(seg_colors)]
                upper = s_preds + rmse_mult * s_rmses
                lower = s_preds - rmse_mult * s_rmses

                seg_lbl = "Harmonic Fit" if i == 0 else f"Harmonic Fit (Seg {i+1})"
                ax.plot(s_dates, s_preds, color=c, linestyle="--", linewidth=1.8, label=seg_lbl)
                ax.fill_between(
                    s_dates, lower, upper, color=c, alpha=0.15,
                    label=bound_label if i == 0 else None
                )
        else:
            pred_mask = ~np.isnan(pred_z)
            if np.any(pred_mask):
                s_dates = harm_dates[pred_mask]
                s_preds = pred_z[pred_mask]
                s_rmses = rmse_z[pred_mask]
                c = seg_colors[0]
                ax.plot(s_dates, s_preds, color=c, linestyle="--", linewidth=1.8, label="Harmonic Fit")
                ax.fill_between(
                    s_dates, s_preds - rmse_mult * s_rmses, s_preds + rmse_mult * s_rmses,
                    color=c, alpha=0.15, label=bound_label
                )

        # Mark injection onset date
        ax.axvline(
            x=self.data["onset_dt"], color="darkviolet", linestyle="--", linewidth=1.8,
            label=f"Onset ({self.data['onset_date_str']})"
        )

        # Extract and mark ALL SC-CCD breaks for this pixel
        break_segs = [s for s in pixel_segs if s.get("has_break", False)]
        tot_sc_breaks = len(break_segs)
        post_sc_breaks = 0

        for b_idx, s in enumerate(break_segs, 1):
            b_ts = s.get("break_date", np.nan)
            c_ts = s.get("confirm_date", np.nan)
            if np.isnan(b_ts):
                continue

            dt_break = datetime.datetime.fromtimestamp(b_ts, timezone.utc)
            is_post = (b_ts >= onset_ts) or (not np.isnan(c_ts) and c_ts >= onset_ts)

            if is_post:
                post_sc_breaks += 1
                lat = (b_ts - onset_ts) / 86400.0
                sc_lbl = f"Break #{b_idx}: {dt_break.strftime('%Y-%m-%d')} (+{lat:.1f}d)"
                ax.axvline(
                    x=dt_break, color="crimson", linestyle=":", linewidth=2.2,
                    label=sc_lbl
                )
                if not np.isnan(c_ts) and c_ts != b_ts:
                    dt_confirm = datetime.datetime.fromtimestamp(c_ts, timezone.utc)
                    c_lat = (c_ts - onset_ts) / 86400.0
                    ax.axvline(
                        x=dt_confirm, color="#9467bd", linestyle="-.", linewidth=1.5,
                        label=f"Confirm #{b_idx}: {dt_confirm.strftime('%Y-%m-%d')} (+{c_lat:.1f}d)"
                    )
            else:
                sc_lbl = f"Pre-Onset Break #{b_idx}: {dt_break.strftime('%Y-%m-%d')}"
                ax.axvline(
                    x=dt_break, color="#e6550d", linestyle="--", linewidth=1.8,
                    label=sc_lbl
                )

        is_inj_target = (self.sel_r, self.sel_c) in self.data["injected_offsets"]
        target_tag = f"Target P{self.data['injected_offsets'].index((self.sel_r, self.sel_c)) + 1}" if is_inj_target else "Background / Neighbor"

        sc_title = (
            f"Harmonized {cfg['display_name']} ({cfg['metric_key']}) | Pixel ({self.sel_r}, {self.sel_c}) [{target_tag}] | "
            f"Total Breaks: {tot_sc_breaks} (Post-Onset: {post_sc_breaks})"
        )
        ylabel = "Spectral Complexity (Z-Score)" if cfg.get("is_z_score", True) else cfg["display_name"]
        ax.set_title(sc_title, fontsize=11, fontweight="bold", pad=6)
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)
        self._configure_timeseries_xaxis(ax, is_bottom=is_bottom)

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(
            by_label.values(), by_label.keys(),
            loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, fontsize=8
        )
        return tot_sc_breaks, post_sc_breaks

    def _render_pyccd_timeseries(self, ax, pyccd_res, cfg, is_bottom=True):
        """
        Renders a USGS LCMAP Landsat PyCCD NIR reflectance time series onto `ax`.
        Returns (total_breaks, post_onset_breaks).
        """
        ax.clear()
        fraction = float(self.data["mixture_fractions"][self.frac_idx])
        mat_info = self.data["materials"][self.mat_idx]
        onset_ts = self.data["onset_ts"]

        l30_times = self.data["l30_times"]
        l30_dates = np.array([datetime.datetime.fromtimestamp(t, timezone.utc) for t in l30_times])
        actual_nir = pyccd_res["actual_nir"]
        valid_mask_nir = pyccd_res["valid_mask"]
        models_py = pyccd_res["models"]
        breaks_py = pyccd_res["breaks"]

        is_valid_refl_val = (
            (actual_nir > 0.0)
            & ~np.isclose(actual_nir, -1.0, atol=0.05)
            & (actual_nir != self.data["l30_fill"] / float(self.data["l30_scale"]))
        )

        idx_norm_nir = valid_mask_nir & is_valid_refl_val
        if np.any(idx_norm_nir):
            ax.plot(
                l30_dates[idx_norm_nir], actual_nir[idx_norm_nir],
                color="black", marker="o", markersize=3.8, linestyle="None",
                label="Valid (Landsat NIR)"
            )

        idx_mask_nir = ~valid_mask_nir & is_valid_refl_val
        if np.any(idx_mask_nir):
            ax.plot(
                l30_dates[idx_mask_nir], actual_nir[idx_mask_nir],
                color="silver", marker="o", markersize=2.5, linestyle="None",
                markerfacecolor="none", alpha=0.4, label="Masked (Cloud/Shadow)"
            )

        seg_colors = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
        X_full = self.data["X_full_pyccd"]
        ordinal_dates = self.data["ordinal_dates_l30"]
        scale = float(self.data["l30_scale"])

        for i, m in enumerate(models_py):
            c = seg_colors[i % len(seg_colors)]
            s_day = m["start_day"]
            e_day = m["end_day"]
            b_day = m.get("break_day", 0)
            has_b = (b_day is not None and b_day > 0 and m.get("change_probability", 0) > 0)
            seg_end = b_day if has_b else e_day

            seg_indices = np.where((ordinal_dates >= s_day) & (ordinal_dates <= seg_end))[0]
            if len(seg_indices) == 0:
                continue

            b_info = m["nir"]
            theta = np.array([float(b_info["intercept"])] + list(b_info["coefficients"]), dtype=np.float64)
            preds_sub = (X_full[seg_indices] @ theta) / scale
            rmse_sub = float(b_info["rmse"]) / scale
            dates_sub = l30_dates[seg_indices]

            lbl = "PyCCD Fit" if i == 0 else f"PyCCD Fit (Seg {i+1})"
            ax.plot(dates_sub, preds_sub, color=c, linestyle="-", linewidth=2.0, label=lbl)
            ax.fill_between(
                dates_sub, preds_sub - 3.0 * rmse_sub, preds_sub + 3.0 * rmse_sub,
                color=c, alpha=0.15, label="PyCCD \u00b13\u03c3" if i == 0 else None
            )

        ax.axvline(
            x=self.data["onset_dt"], color="darkviolet", linestyle="--", linewidth=1.8,
            label=f"Onset ({self.data['onset_date_str']})"
        )

        tot_py_breaks = len(breaks_py)
        post_py_breaks = 0
        for b_idx, b in enumerate(breaks_py, 1):
            b_day = b.get("break_day", 0)
            if b_day is not None and b_day > 0 and b.get("change_probability", 0) > 0:
                dt_py_break = datetime.date.fromordinal(b_day)
                dt_py_ts = datetime.datetime(dt_py_break.year, dt_py_break.month, dt_py_break.day, tzinfo=timezone.utc).timestamp()
                dt_obj = datetime.datetime(dt_py_break.year, dt_py_break.month, dt_py_break.day, tzinfo=timezone.utc)
                if dt_py_ts >= onset_ts:
                    post_py_breaks += 1
                    latency_py = (dt_py_ts - onset_ts) / 86400.0
                    lbl = f"PyCCD Break #{b_idx}: {dt_py_break.strftime('%Y-%m-%d')} (+{latency_py:.1f}d)"
                    ax.axvline(x=dt_obj, color="crimson", linestyle=":", linewidth=2.2, label=lbl)
                else:
                    lbl = f"Pre-Onset Break #{b_idx}: {dt_py_break.strftime('%Y-%m-%d')}"
                    ax.axvline(x=dt_obj, color="#e6550d", linestyle="--", linewidth=1.8, label=lbl)

        valid_vals = actual_nir[idx_norm_nir]
        if len(valid_vals) > 5:
            q1, q99 = np.percentile(valid_vals, [1, 99])
            pad = max(0.04, 0.15 * (q99 - q1))
            ymin = max(0.0, float(q1 - pad))
            ymax = min(1.0, float(q99 + pad))
            if ymax > ymin + 0.05:
                ax.set_ylim(ymin, ymax)

        frac_str = f"{fraction:.2f} (Unperturbed Baseline)" if fraction == 0.0 else f"{fraction:.2f}"
        if pyccd_res.get("is_target", False):
            p_num = self.data["injected_offsets"].index((self.sel_r, self.sel_c)) + 1
            pixel_tag = f"Target P{p_num} (Benchmark Instance)"
        else:
            pixel_tag = "Interactive Probe Pixel" if (self.inject_probe and fraction > 0.0) else "Background Pixel"

        nir_title = (
            f"USGS LCMAP {cfg['display_name']} (NIR Band 0.865 \u03bcm) | Target: {mat_info['name']} (Fraction: {frac_str})\n"
            f"Selected Pixel: ({self.sel_r}, {self.sel_c}) [{pixel_tag}] | Total Breaks: {tot_py_breaks} (Post-Onset: {post_py_breaks})"
        )
        ax.set_title(nir_title, fontsize=10.5, fontweight="bold", pad=6)
        ax.set_ylabel("NIR Surface Reflectance", fontsize=10, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)
        self._configure_timeseries_xaxis(ax, is_bottom=is_bottom)

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(
            by_label.values(), by_label.keys(),
            loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, fontsize=8
        )
        return tot_py_breaks, post_py_breaks

    def _format_banner_slot_info(self, tbl, cfg, cond_idx, patch_info, is_inj_target, tot_breaks, post_breaks):
        """Formats per-slot summary metrics for the figure super-title banner."""
        fraction = float(self.data["mixture_fractions"][self.frac_idx])
        if is_inj_target and tbl is not None:
            p_num = self.data["injected_offsets"].index((self.sel_r, self.sel_c)) + 1
            matches = tbl[
                (tbl["condition_idx"] == cond_idx)
                & (tbl["patch_id"] == patch_info["id"].encode("utf-8"))
                & (tbl["pixel_num"] == p_num)
            ]
            if len(matches) > 0:
                row = matches[0]
                det = bool(row["break_detected"])
                lat = float(row["latency_days"])
                mag = float(row["break_magnitude"])
                n_tot = int(row["total_breaks"])
                n_post = int(row["post_onset_breaks"])
                has_mult = bool(row["has_multiple_post_breaks"])
                mult_tag = " [Multiple]" if has_mult else ""
                if det:
                    if "confirmation_latency_days" in tbl.dtype.names:
                        c_lat = float(row["confirmation_latency_days"])
                        return f"Detected: True (+{lat:.1f}d, conf=+{c_lat:.1f}d, mag={mag:.2f}) | Breaks: {n_tot} (Post: {n_post}){mult_tag}"
                    return f"Detected: True (+{lat:.1f}d, mag={mag:.2f}) | Breaks: {n_tot} (Post: {n_post}){mult_tag}"
                return f"Detected: False | Breaks: {n_tot} (Post: {n_post})"
            return f"Breaks: {tot_breaks} (Post: {post_breaks})"

        if cfg["simulator"] == "pyccd":
            role = "Probe" if (self.inject_probe and fraction > 0.0) else "Background"
            return f"{role} (Breaks: {tot_breaks}, Post: {post_breaks})"
        return f"Neighbor (Breaks: {tot_breaks}, Post: {post_breaks})"

    def render(self, refresh_grid=True):
        """
        Renders the entire 3-panel display:
          1. ax_grid: 13x13 patch with true-color background and change overlay.
          2. ax_sc: Top-right time series (PRIMARY_INPUT).
          3. ax_nir: Bottom-right time series (SECONDARY_INPUT).
        """
        fraction = float(self.data["mixture_fractions"][self.frac_idx])
        cond_idx = self.mat_idx * self.num_fractions + self.frac_idx
        mat_info = self.data["materials"][self.mat_idx]
        patch_info = LAND_COVER_PATCHES[self.p_idx]

        prim_cfg = self.data["primary_cfg"]
        sec_cfg = self.data["secondary_cfg"]

        prim_res = self.engine.get_slot_results(
            "primary", self.mat_idx, self.frac_idx, self.p_idx, self.sel_r, self.sel_c,
            inject_probe=self.inject_probe
        )
        sec_res = self.engine.get_slot_results(
            "secondary", self.mat_idx, self.frac_idx, self.p_idx, self.sel_r, self.sel_c,
            inject_probe=self.inject_probe
        )

        # Fetch spatial grid results for active grid_slot (0% baseline at f=0,
        # pre-onset breaks included for non-PyCCD, and overall scene subset for PyCCD remaining pixels)
        grid_cfg = self.data[f"{self.grid_slot}_cfg"]
        grid_res = self.engine.get_spatial_grid_results(
            self.grid_slot, self.mat_idx, self.frac_idx, self.p_idx
        )
        grid_dates = grid_res["all_dates"].copy()
        grid_counts = grid_res["counts"]
        pre_onset_mask = grid_res["pre_onset_mask"]
        baseline_mask = grid_res["baseline_mask"]
        is_full_grid = (grid_res["eval_region"] == "full_13x13")

        # ----------------------------------------------------------------------
        # 1. RENDER 13x13 SPATIAL GRID (ax_grid)
        # ----------------------------------------------------------------------
        if refresh_grid:
            self.ax_grid.clear()
            self.ax_cbar.clear()
            self.cbar = None

            rgb_base = self.patch_rgbs[self.p_idx]
            grid_extent = [-0.5, PATCH_SIZE - 0.5, PATCH_SIZE - 0.5, -0.5]
            self.ax_grid.imshow(rgb_base, interpolation="nearest", extent=grid_extent)

            if self.grid_mode == "count":
                self.ax_cbar.set_visible(True)
                counts_eval = grid_counts.astype(np.float32)
                if not is_full_grid:
                    counts_eval[:2, :] = np.nan
                    counts_eval[11:, :] = np.nan
                    counts_eval[:, :2] = np.nan
                    counts_eval[:, 11:] = np.nan
                masked_counts = np.ma.masked_invalid(counts_eval)

                max_c = max(1, int(np.nanmax(counts_eval))) if not np.all(np.isnan(counts_eval)) else 1
                cmap = plt.cm.plasma
                cmap.set_bad(color="white", alpha=0.0)
                norm = mcolors.Normalize(vmin=0, vmax=max_c)
                im = self.ax_grid.imshow(
                    masked_counts, cmap=cmap, norm=norm, alpha=0.72,
                    interpolation="nearest", extent=grid_extent
                )
                self.cbar = self.fig.colorbar(im, cax=self.ax_cbar, orientation="horizontal")
                self.cbar.set_label(f"{grid_cfg['display_name']} Total Detected Breaks", fontsize=9, fontweight="bold")
                self.cbar.set_ticks(np.arange(0, max_c + 1))
            else:
                change_dates_disp = grid_dates.copy()
                change_dates_disp[grid_counts == 0] = np.nan

                if not np.all(np.isnan(change_dates_disp)):
                    self.ax_cbar.set_visible(True)
                    cmap = plt.cm.gist_rainbow
                    cmap.set_bad(color="white", alpha=0.0)
                    masked_dates = np.ma.masked_invalid(change_dates_disp)
                    im = self.ax_grid.imshow(
                        masked_dates, cmap=cmap, alpha=0.72,
                        interpolation="nearest", extent=grid_extent
                    )
                    self.cbar = self.fig.colorbar(im, cax=self.ax_cbar, orientation="horizontal")
                    self.cbar.set_label(
                        f"{grid_cfg['display_name']} Detected Change Date (Pre & Post Onset)",
                        fontsize=9, fontweight="bold"
                    )
                    ticks = self.cbar.get_ticks()
                    min_t, max_t = np.nanmin(change_dates_disp), np.nanmax(change_dates_disp)
                    if not np.isnan(min_t) and not np.isnan(max_t):
                        if min_t == max_t:
                            valid_ticks = [min_t]
                        else:
                            valid_ticks = [t for t in ticks if min_t <= t <= max_t]
                        if len(valid_ticks) > 0:
                            self.cbar.set_ticks(valid_ticks)
                            self.cbar.set_ticklabels([
                                datetime.datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d")
                                for t in valid_ticks
                            ], fontsize=8)
                else:
                    self.ax_cbar.set_visible(False)

            r_loop = range(PATCH_SIZE) if is_full_grid else range(2, 11)
            c_loop = range(PATCH_SIZE) if is_full_grid else range(2, 11)
            for r_p in r_loop:
                for c_p in c_loop:
                    cnt = grid_counts[r_p, c_p]
                    is_pre = bool(pre_onset_mask[r_p, c_p])
                    is_base = bool(baseline_mask[r_p, c_p])

                    if cnt > 1:
                        self.ax_grid.text(
                            c_p, r_p + 0.30, f"\u00d7{cnt}",
                            color="yellow", fontsize=7.5, fontweight="bold",
                            ha="center", va="center",
                            bbox=dict(boxstyle="round,pad=0.1", facecolor="black", alpha=0.7, edgecolor="none")
                        )

                    if is_pre:
                        pre_box = mpatches.Rectangle(
                            (c_p - 0.44, r_p - 0.44), 0.88, 0.88,
                            linewidth=2.0, edgecolor="#ff8c00", facecolor="none", linestyle="-."
                        )
                        self.ax_grid.add_patch(pre_box)
                        badge_y = r_p - 0.33 if cnt > 1 else r_p + 0.32
                        self.ax_grid.text(
                            c_p, badge_y, "PRE",
                            color="#ffae42", fontsize=6.5, fontweight="bold",
                            ha="center", va="center",
                            bbox=dict(boxstyle="round,pad=0.08", facecolor="black", alpha=0.80, edgecolor="#ff8c00", linewidth=0.7)
                        )
                    elif (not grid_res["is_zero_baseline"]) and is_base:
                        base_box = mpatches.Rectangle(
                            (c_p - 0.42, r_p - 0.42), 0.84, 0.84,
                            linewidth=1.3, edgecolor="white", facecolor="none", linestyle=":"
                        )
                        self.ax_grid.add_patch(base_box)

            if not is_full_grid:
                eval_box = mpatches.Rectangle(
                    (1.5, 1.5), 9, 9,
                    linewidth=1.8, edgecolor="yellow", facecolor="none", linestyle="--",
                    label="Evaluated Region (9x9)"
                )
                self.ax_grid.add_patch(eval_box)

            for p_num, (roff, coff) in enumerate(self.data["injected_offsets"], 1):
                self.ax_grid.plot(
                    coff, roff, marker="o", markersize=9,
                    markeredgecolor="white", markeredgewidth=1.8, markerfacecolor="red"
                )
                self.ax_grid.text(
                    coff + 0.22, roff - 0.22, f"P{p_num}",
                    color="white", fontweight="bold", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#1a1a1a", alpha=0.75, edgecolor="white", linewidth=0.8)
                )

            self.ax_grid.set_xticks(np.arange(PATCH_SIZE))
            self.ax_grid.set_yticks(np.arange(PATCH_SIZE))
            self.ax_grid.set_xticks(np.arange(-0.5, PATCH_SIZE, 1.0), minor=True)
            self.ax_grid.set_yticks(np.arange(-0.5, PATCH_SIZE, 1.0), minor=True)
            self.ax_grid.grid(False, which="major")
            self.ax_grid.grid(True, which="minor", color="white", linestyle=":", linewidth=0.8, alpha=0.6)
            self.ax_grid.tick_params(which="minor", length=0)
            self.ax_grid.set_xlim(-0.5, PATCH_SIZE - 0.5)
            self.ax_grid.set_ylim(PATCH_SIZE - 0.5, -0.5)
            self.ax_grid.set_xlabel(f"Patch Column (0 to {PATCH_SIZE - 1})", fontsize=10, fontweight="bold")
            self.ax_grid.set_ylabel(f"Patch Row (0 to {PATCH_SIZE - 1})", fontsize=10, fontweight="bold")

            n_changed = int(np.sum(grid_counts > 0))
            n_pre = int(np.sum(pre_onset_mask))
            if grid_res["is_zero_baseline"]:
                if is_full_grid:
                    stats_line = (
                        f"0% Zero-Implant Baseline (4 Targets + Scene Subset, 13x13) | "
                        f"Changed: {n_changed} (4-Tgt: {grid_res['target_changed']}, Scene: {grid_res['scene_rem_changed']}, Pre-Onset: {n_pre})"
                    )
                else:
                    n_post_base = max(0, n_changed - n_pre)
                    stats_line = (
                        f"0% Zero-Implant Baseline (Inner 9x9) | "
                        f"Changed: {n_changed} (Pre-Onset: {n_pre}, Post-Onset: {n_post_base})"
                    )
            else:
                region_tag = "4-Tgt + Scene Subset 13x13" if is_full_grid else "Inner 9x9"
                n_base_px = int(np.sum(baseline_mask))
                stats_line = (
                    f"Target: {mat_info['name']} (f={fraction:.2f}) | {region_tag} | "
                    f"Changed: {n_changed} (Pre-Onset: {n_pre}, 0% Base: {n_base_px})"
                )

            grid_title = (
                f"{PATCH_SIZE}x{PATCH_SIZE} Spatial Grid [{grid_cfg['display_name']}]: {patch_info['class']} ({patch_info['name']})\n"
                f"{stats_line}"
            )
            self.ax_grid.set_title(grid_title, fontsize=10.2, fontweight="bold", pad=8)

            self.rect_patch = mpatches.Rectangle(
                (self.sel_c - 0.5, self.sel_r - 0.5), 1, 1,
                linewidth=2.8, edgecolor="cyan", facecolor="none", linestyle="-"
            )
            self.ax_grid.add_patch(self.rect_patch)
        else:
            if self.rect_patch is not None:
                self.rect_patch.set_xy((self.sel_c - 0.5, self.sel_r - 0.5))

        # ----------------------------------------------------------------------
        # 2. RENDER TOP & BOTTOM TIME SERIES (PRIMARY_INPUT & SECONDARY_INPUT)
        # ----------------------------------------------------------------------
        if prim_cfg["simulator"] == "pyccd":
            tot_prim_breaks, post_prim_breaks = self._render_pyccd_timeseries(
                self.ax_sc, prim_res, prim_cfg, is_bottom=False
            )
        else:
            tot_prim_breaks, post_prim_breaks = self._render_scccd_timeseries(
                self.ax_sc, prim_res, prim_cfg, is_bottom=False
            )

        if sec_cfg["simulator"] == "pyccd":
            tot_sec_breaks, post_sec_breaks = self._render_pyccd_timeseries(
                self.ax_nir, sec_res, sec_cfg, is_bottom=True
            )
        else:
            tot_sec_breaks, post_sec_breaks = self._render_scccd_timeseries(
                self.ax_nir, sec_res, sec_cfg, is_bottom=True
            )

        # ----------------------------------------------------------------------
        # 3. SUPER-TITLE & BENCHMARK QUANTITATIVE METRIC BANNER
        # ----------------------------------------------------------------------
        is_inj_target = (self.sel_r, self.sel_c) in self.data["injected_offsets"]
        target_tag = f"Target P{self.data['injected_offsets'].index((self.sel_r, self.sel_c)) + 1}" if is_inj_target else "Background / Neighbor"

        bench_prim_info = self._format_banner_slot_info(
            self.data["primary_table"], prim_cfg, cond_idx, patch_info, is_inj_target,
            tot_prim_breaks, post_prim_breaks
        )
        bench_sec_info = self._format_banner_slot_info(
            self.data["secondary_table"], sec_cfg, cond_idx, patch_info, is_inj_target,
            tot_sec_breaks, post_sec_breaks
        )

        frac_str = f"{fraction:.2f} (Unperturbed Patch)" if fraction == 0.0 else f"{fraction:.2f}"
        super_str = (
            f"STRATIFIED PATCH BENCHMARK | Stratum: [{self.p_idx + 1}/{self.num_patches}] {patch_info['class']} ({patch_info['name']}) | "
            f"Target: [{self.mat_idx + 1}/{self.num_materials}] {mat_info['name']} | "
            f"Fraction: [{self.frac_idx + 1}/{self.num_fractions}] {frac_str}\n"
            f"Selected Pixel: Row {self.sel_r}, Col {self.sel_c} [{target_tag}]  ⟶  "
            f"{prim_cfg['display_name']}: {bench_prim_info}  |  {sec_cfg['display_name']}: {bench_sec_info}"
        )
        self.fig.suptitle(super_str, fontsize=12, fontweight="bold", y=0.975)

        self.fig.canvas.draw()


# ==============================================================================
# MAIN COMMAND LINE INTERFACE & ENTRY POINT
# ==============================================================================
def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Interactive Diagnostic Viewer for Stratified Patch Target Injection Benchmark Results."
    )
    parser.add_argument(
        "--h5-path", type=str, default=DEFAULT_H5_PATH,
        help=f"Path to master HDF5 container (default: {DEFAULT_H5_PATH})"
    )
    parser.add_argument(
        "--primary-input", type=str, default=PRIMARY_INPUT,
        help=f"HDF5 group path or METRIC_CONFIGS key for top time series (default: {PRIMARY_INPUT})"
    )
    parser.add_argument(
        "--secondary-input", type=str, default=SECONDARY_INPUT,
        help=f"HDF5 group path or METRIC_CONFIGS key for bottom time series (default: {SECONDARY_INPUT})"
    )
    parser.add_argument(
        "--patch", type=str, default="0",
        help="Initial patch index (0-3) or stratum ID (e.g. CROPLAND, TREE COVER, WETLAND, DEVELOPED)"
    )
    parser.add_argument(
        "--material", type=str, default="0",
        help="Initial material index (0-21) or ID (e.g. concrete, asphalt shingle, etc.)"
    )
    parser.add_argument(
        "--fraction", type=float, default=0.0,
        help="Initial mixture fill fraction (default: 0.0 for unperturbed patch)"
    )
    parser.add_argument(
        "--pixel", type=int, nargs=2, default=[4, 4],
        help="Initial pixel row and col (default: 4 4 for target P1)"
    )
    parser.add_argument(
        "--save-png", type=str, default=None,
        help="Filename to export initial rendering to PNG and exit (non-interactive mode)"
    )
    parser.add_argument(
        "--no-gui", action="store_true",
        help="Disable interactive GUI display (useful for batch or headless environments)"
    )
    return parser.parse_args()


def resolve_indices(args, data):
    """Maps CLI string or index arguments to valid numeric indices."""
    # Resolve patch index
    p_arg = str(args.patch).strip().upper()
    patch_idx = 0
    if p_arg.isdigit():
        patch_idx = int(p_arg)
    else:
        for idx, p in enumerate(LAND_COVER_PATCHES):
            if p_arg in (p["id"].upper(), p["class"].upper(), p["name"].upper()):
                patch_idx = idx
                break

    # Resolve material index
    m_arg = str(args.material).strip().lower()
    mat_idx = 0
    if m_arg.isdigit():
        mat_idx = int(m_arg)
    else:
        for idx, m in enumerate(data["materials"]):
            if m_arg in (m["id"].lower(), m["name"].lower()):
                mat_idx = idx
                break

    # Resolve fraction index
    frac_val = float(args.fraction)
    fractions = data["mixture_fractions"]
    frac_idx = int(np.argmin(np.abs(fractions - frac_val)))

    # Resolve pixel coordinates
    sel_r, sel_c = args.pixel[0], args.pixel[1]
    return patch_idx, mat_idx, frac_idx, (sel_r, sel_c)


def main():
    args = parse_arguments()

    if args.save_png or args.no_gui:
        matplotlib.use("Agg")

    print(f"\n[Patch Benchmark Viewer] Loading benchmark container: {args.h5_path}")
    print(f"  Primary Input  : {args.primary_input}")
    print(f"  Secondary Input: {args.secondary_input}")
    data = load_benchmark_container(
        args.h5_path,
        primary_input=args.primary_input,
        secondary_input=args.secondary_input,
    )

    p_idx, mat_idx, frac_idx, (sel_r, sel_c) = resolve_indices(args, data)

    print(f"Loaded {len(data['materials'])} materials across {len(LAND_COVER_PATCHES)} strata.")
    print(f"  Top Plot   : {data['primary_cfg']['display_name']} ({data['primary_cfg']['group_path']})")
    print(f"  Bottom Plot: {data['secondary_cfg']['display_name']} ({data['secondary_cfg']['group_path']})")
    print(f"Initializing viewer at:")
    print(f"  Stratum : [{p_idx}] {LAND_COVER_PATCHES[p_idx]['class']} ({LAND_COVER_PATCHES[p_idx]['name']})")
    print(f"  Material: [{mat_idx}] {data['materials'][mat_idx]['name']}")
    print(f"  Fraction: [{frac_idx}] {data['mixture_fractions'][frac_idx]:.2f}")
    print(f"  Pixel   : Row {sel_r}, Col {sel_c}")

    viewer = PatchBenchmarkViewer(
        data,
        initial_patch=p_idx,
        initial_mat=mat_idx,
        initial_frac=frac_idx,
        initial_pixel=(sel_r, sel_c)
    )
    viewer.render(refresh_grid=True)

    if args.save_png:
        viewer.save_png(args.save_png)
        print(f"Export complete. Exiting...")
        data["h5_file"].close()
        return

    if not args.no_gui:
        viewer.print_help()
        plt.show()

    data["h5_file"].close()


if __name__ == "__main__":
    main()
