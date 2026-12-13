"""
plot_stratified_benchmark_results.py
====================================
Generates publication-quality figures (300 DPI) from the Land-Cover Stratified Patches
benchmark results stored under the configured PRIMARY_INPUT and SECONDARY_INPUT in H5_PATH.

Figures Generated:
  1. Figure 16: Subpixel Change Detection Sensitivity Curves (P_CD vs. Mixture Fraction f)
     Stratified across Agricultural, Forest, Wetland, and Developed biomes.
     Evaluates SC-CCM (1x1 Center Pixel) vs. USGS Landsat PyCCD.
  2. Figure 17: Material Category Sensitivity Curves (Artificial, Dry Vegetation, Healthy Vegetation, Charred Soil, Cloudy Water).
  3. Figure: Individual Target Material Sensitivity Curves (SC-CCM Cluster & Grand Mean Pixel).
  4. Figure 1c: Executive Composite Summary (2-panel synthesis figure for rapid manuscript review).
  5. Figure 3: Stratified Detection Latency Distributions (Paired boxplots: SC-CCM vs. USGS CCD).
  6. Figure 4: Material Contrast Sensitivity Matrix (f_min Heatmap at P_CD >= 75%).
  7. Figure: Strata Material Classes 2x2 Sensitivity (P_CD,tgt vs. f with McNemar paired significance).

Configured for direct execution in the IDE.
"""

import os
import sys
import shutil
import argparse
import datetime
from pathlib import Path
import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.gridspec import GridSpec
import matplotlib.colors as mcolors

# Patch matplotlib.style.core deprecation for scienceplots compatibility in matplotlib >= 3.9
import matplotlib.style as mstyle
if not hasattr(mstyle, 'core'):
    mstyle.core = mstyle

import scienceplots
plt.style.use(['science', 'ieee'])

# Ensure file locking is disabled on Windows
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
CONFIDENCE_INTERVAL = 0.99
MCNEMAR_ALPHA = 0.01

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
H5_PATH = "C:/satelliteImagery/HLST30/HLST_Rochesterv2.h5"
MEDIA_DIR = "C:/satelliteImagery/HLST30/SC-CCM"
SUBFOLDER = "GROW-Z_SC-Z"
PRIMARY_INPUT = "/GROW_Z_CHIP_BENCHMARK"
SECONDARY_INPUT = "/PYCCD_CHIP_BENCHMARK"

# Aesthetic color palette for IEEE transactions publications (Okabe-Ito colorblind-safe)
COLOR_SCCCD = "#0072B2"      # Okabe-Ito Blue (SC-CCM virtual constellation)
COLOR_PYCCD = "#D55E00"      # Okabe-Ito Vermillion (USGS Landsat PyCCD)
COLOR_NEUTRAL = "#4d4d4d"    # Charcoal Gray
COLOR_GRID = "#e0e0e0"       # Light Grid

STRATA_PALETTE = {
    "CROPLAND": "#E69F00",    # Okabe-Ito Orange (Cultivated)
    "TREE COVER": "#009E73",  # Okabe-Ito Bluish Green (Forest)
    "WETLAND": "#0072B2",     # Okabe-Ito Blue (Wetland)
    "DEVELOPED": "#CC79A7",   # Okabe-Ito Reddish Purple (Developed Land)
}

# Annual NLCD Level-1 land-cover classification mapping
STRATA_DISPLAY = {
    "CROPLAND": "Cultivated",
    "TREE COVER": "Forest",
    "WETLAND": "Wetland",
    "DEVELOPED": "Developed Land",
}

CATEGORY_PALETTE = {
    "Artificial":         "#d62728",  # Crimson / Red
    "Healthy Vegetation": "#2ca02c",  # Forest Green
    "Dry Vegetation":     "#bcbd22",  # Senescent / Olive Gold
    "Charred Soil":       "black",    # Charcoal / Black
    "Cloudy Water":       "#1f77b4",  # Blue
    "Vegetation":         "#2ca02c",  # Legacy / general vegetation
    "Turbid Water":       "#1f77b4",  # Legacy / turbid water
    "Other":              "#7f7f7f",  # Medium Gray
}

METRIC_CONFIGS = {
    "sliding_volume_z_score": {
        "dataset_name": "sliding_volume_z_score",
        "simulator": "sliding_volume",
        "display_name": "SC(Averaged)-CCM",
        "folder_abbrev": "SC-Z",
        "is_z_score": True,
        "default_group_output": "/SC_Z_CHIP_BENCHMARK",
        "description": "Simulated Gramian Spectral Complexity Z-scores (spatially averaged) under perturbation conditions",
    },
    "sliding_nbhd_z_score": {
        "dataset_name": "sliding_nbhd_z_score",
        "simulator": "sliding_nbhd",
        "display_name": "SC(neighborhood)-CCM",
        "folder_abbrev": "SC-NBHD",
        "is_z_score": True,
        "default_group_output": "/SC_NBHD_Z_CHIP_BENCHMARK",
        "description": "Simulated Gramian Spectral Complexity Neighborhood Z-scores under perturbation conditions",
    },
    "growing_volume_z_score": {
        "dataset_name": "growing_volume_z_score",
        "simulator": "growing_volume",
        "display_name": "SC-3EM(Averaged)-CCM",
        "folder_abbrev": "GROW-Z",
        "is_z_score": True,
        "default_group_output": "/GROW_Z_CHIP_BENCHMARK",
        "description": "Simulated Gramian 2 endmember equivalent Spectral Complexity Z-scores (spatially averaged) under perturbation conditions",
    },
    "growing_nbhd_z_score": {
        "dataset_name": "growing_nbhd_z_score",
        "simulator": "growing_nbhd",
        "display_name": "SC-3EM(neighborhood)-CCM",
        "folder_abbrev": "GROW-NBHD",
        "is_z_score": True,
        "default_group_output": "/GROW_NBHD_Z_CHIP_BENCHMARK",
        "description": "Simulated Gramian 2 endmember equivalent Spectral Complexity Neighborhood Z-scores under perturbation conditions",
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

def compute_binomial_ci(k, n, confidence=CONFIDENCE_INTERVAL, method="wilson"):
    """
    Computes confidence interval for binomial proportion k/n in percentage [0, 100].

    Parameters
    ----------
    k : int
        Number of successes (detected breaks).
    n : int
        Total number of trials.
    confidence : float, default=0.95
        Confidence level (e.g. 0.95 for 95% two-sided CI).
    method : str, default='wilson'
        Method to compute CI:
        - 'wilson': Wilson score interval. Strictly bounded within [0, 100]%, avoiding
                    degenerate zero width at boundary proportions (k=0 or k=n).
        - 'se': 1 standard error (+/- 1 SE).
        - 'normal': Wald normal approximation (+/- z * SE).

    Returns
    -------
    p_pct : float
        Empirical percentage [0, 100].
    ci_low : float
        Lower confidence limit [0, 100].
    ci_high : float
        Upper confidence limit [0, 100].
    """
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = float(k) / float(n)
    if method == "se":
        se = float(np.sqrt(max(0.0, p * (1.0 - p)) / n))
        ci_low = max(0.0, (p - se) * 100.0)
        ci_high = min(100.0, (p + se) * 100.0)
        return p * 100.0, ci_low, ci_high

    try:
        from scipy.stats import norm
        z = float(norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    except Exception:
        z = 1.959963984540054

    if method == "normal":
        se = float(np.sqrt(max(0.0, p * (1.0 - p)) / n))
        ci_low = max(0.0, (p - z * se) * 100.0)
        ci_high = min(100.0, (p + z * se) * 100.0)
        return p * 100.0, ci_low, ci_high
    else:  # 'wilson'
        denom = 1.0 + (z ** 2) / n
        center = (p + (z ** 2) / (2.0 * n)) / denom
        margin = (z * np.sqrt(max(0.0, (p * (1.0 - p)) / n + (z ** 2) / (4.0 * (n ** 2))))) / denom
        ci_low = max(0.0, (center - margin) * 100.0)
        ci_high = min(100.0, (center + margin) * 100.0)
        return p * 100.0, ci_low, ci_high

def load_benchmark_target_materials():
    """
    Loads TARGET_MATERIALS from generate_patch_benchmark.py to establish authoritative
    material definitions and thematic role categories.
    Prefers lightweight AST extraction (avoiding initializing heavy PyTorch/Numba/CUDA
    stacks during plotting), falling back to standard module import.
    """
    # 1. Try lightweight AST extraction from generate_patch_benchmark.py
    try:
        py_path = Path(__file__).resolve().parent / "generate_patch_benchmark.py"
        if py_path.exists():
            import ast
            with open(py_path, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if getattr(target, "id", None) == "TARGET_MATERIALS":
                            return ast.literal_eval(node.value)
    except Exception:
        pass

    # 2. Try direct module import
    try:
        from generate_patch_benchmark import TARGET_MATERIALS
        return TARGET_MATERIALS
    except Exception:
        pass

    return []


# Authoritative target materials and categories loaded from generate_patch_benchmark.py
BENCHMARK_TARGET_MATERIALS = load_benchmark_target_materials()

# Extract unique roles in definition order from TARGET_MATERIALS to establish categories
DEFAULT_ROLE_CATEGORIES = []
for _m in BENCHMARK_TARGET_MATERIALS:
    _r = str(_m.get("role", "")).strip()
    if _r and _r not in DEFAULT_ROLE_CATEGORIES:
        DEFAULT_ROLE_CATEGORIES.append(_r)

# Build fast lookup dictionary: (m_id, m_name) -> role, m_name -> role, m_id -> role
TARGET_ROLE_MAP = {}
for _m in BENCHMARK_TARGET_MATERIALS:
    _r = str(_m.get("role", "")).strip()
    _id = str(_m.get("id", "")).strip()
    _name = str(_m.get("name", "")).strip()
    if _r:
        if _id and _name:
            TARGET_ROLE_MAP[(_id.lower(), _name.lower())] = _r
            TARGET_ROLE_MAP[(_id, _name)] = _r
        if _name:
            TARGET_ROLE_MAP[_name.lower()] = _r
            TARGET_ROLE_MAP[_name] = _r
        if _id and _id.lower() not in TARGET_ROLE_MAP:
            TARGET_ROLE_MAP[_id.lower()] = _r
            TARGET_ROLE_MAP[_id] = _r


def categorize_material_role(m_id, m_name, role=""):
    """
    Categorizes a target material into its thematic group established by the role
    field in TARGET_MATERIALS from generate_patch_benchmark.py.
    """
    id_str = m_id.decode("utf-8") if isinstance(m_id, bytes) else str(m_id or "")
    name_str = m_name.decode("utf-8") if isinstance(m_name, bytes) else str(m_name or "")
    id_clean = id_str.strip()
    name_clean = name_str.strip()

    # 1. Authoritative lookup from TARGET_MATERIALS by (id, name), name, or id
    key_pair = (id_clean.lower(), name_clean.lower())
    if key_pair in TARGET_ROLE_MAP:
        return TARGET_ROLE_MAP[key_pair]

    if name_clean.lower() in TARGET_ROLE_MAP:
        return TARGET_ROLE_MAP[name_clean.lower()]

    if id_clean.lower() in TARGET_ROLE_MAP:
        return TARGET_ROLE_MAP[id_clean.lower()]

    # 2. If material is not in TARGET_MATERIALS, use explicit role if provided
    if role is not None:
        r_str = role.decode("utf-8") if isinstance(role, bytes) else str(role or "")
        r_str = r_str.strip()
        if r_str:
            for cr in DEFAULT_ROLE_CATEGORIES:
                if r_str.lower() == cr.lower():
                    return cr
            return r_str

    # 3. Fallback: Heuristic matching if unknown material
    id_low = id_clean.lower()
    name_low = name_clean.lower()
    if any(k in id_low or k in name_low for k in ["plastic", "concrete", "plywood", "shingle", "metal", "aluminum", "fabric", "nylon", "asphalt"]):
        return "Artificial"
    elif any(k in id_low or k in name_low for k in ["dry", "senescent", "shrub"]):
        return "Dry Vegetation"
    elif any(k in id_low or k in name_low for k in ["willow", "grass", "pine", "aspen", "tree", "crop", "leaf", "leaves"]):
        return "Healthy Vegetation"
    elif any(k in id_low or k in name_low for k in ["burn", "fire", "char", "soil"]):
        return "Charred Soil"
    elif any(k in id_low or k in name_low for k in ["water", "flood", "montmor"]):
        return "Cloudy Water"

    return "Other"


def extract_material_groups(sc_table=None, target_materials=None):
    """
    Builds MATERIAL_GROUPS establishing categories for aggregation from the role
    field of TARGET_MATERIALS in generate_patch_benchmark.py, populated either
    from HDF5 METADATA/target_materials or discovered from the results table.
    """
    # Categories initialized from TARGET_MATERIALS roles
    cat_order = list(DEFAULT_ROLE_CATEGORIES)
    cats = {c: [] for c in cat_order}

    def _add_material(m_id, m_name, raw_role=""):
        mid_str = m_id.decode("utf-8") if isinstance(m_id, bytes) else str(m_id or "")
        mname_str = m_name.decode("utf-8") if isinstance(m_name, bytes) else str(m_name or "")
        r_str = raw_role.decode("utf-8") if isinstance(raw_role, bytes) else str(raw_role or "")
        cat = categorize_material_role(mid_str, mname_str, r_str)
        if cat not in cats:
            cats[cat] = []
            cat_order.append(cat)
        cats[cat].append((mid_str, mname_str))

    if target_materials is not None and len(target_materials) > 0:
        for item in target_materials:
            m_id = item["id"]
            m_name = item["name"]
            raw_role = (
                item.get("role", "")
                if isinstance(item, dict)
                else (
                    item["role"]
                    if (hasattr(item, "dtype") and getattr(item.dtype, "names", None) and "role" in item.dtype.names)
                    else ""
                )
            )
            _add_material(m_id, m_name, raw_role)
    elif sc_table is not None:
        seen = set()
        for row in sc_table:
            m_id = row["material_id"]
            m_name = row["material_name"]
            pair = (m_id.decode("utf-8") if isinstance(m_id, bytes) else str(m_id),
                    m_name.decode("utf-8") if isinstance(m_name, bytes) else str(m_name))
            if pair not in seen:
                seen.add(pair)
                _add_material(pair[0], pair[1], "")
    elif BENCHMARK_TARGET_MATERIALS:
        for item in BENCHMARK_TARGET_MATERIALS:
            m_id = item.get("id", "")
            m_name = item.get("name", "")
            role = item.get("role", "")
            _add_material(m_id, m_name, role)

    groups = []
    for c in cat_order:
        if cats.get(c):
            groups.append({"group": c, "materials": cats[c]})
    return groups


# Dynamic material grouping (initialized from benchmark TARGET_MATERIALS, updated from HDF5 METADATA when loaded)
MATERIAL_GROUPS = extract_material_groups(target_materials=BENCHMARK_TARGET_MATERIALS)


def resolve_input_config(input_spec, h5=None):
    """
    Resolve an input specification (either a METRIC_CONFIGS key or an HDF5 group path)
    into a metric config dictionary with a normalized 'group_output' path.
    """
    raw = str(input_spec).strip()
    if not raw:
        raise ValueError("Input specification must be a non-empty metric key or HDF5 group path.")

    if raw in METRIC_CONFIGS:
        cfg = dict(METRIC_CONFIGS[raw])
        cfg["metric_key"] = raw
        cfg["group_output"] = "/" + str(cfg["default_group_output"]).strip().strip("/\\")
        return cfg

    group_path = "/" + raw.strip("/\\")
    if group_path == "/":
        raise ValueError("Input group path must be non-empty.")

    # 1. Inspect HDF5 group attributes for explicit target_metric if file is open
    if h5 is not None and group_path in h5:
        grp = h5[group_path]
        t_metric = grp.attrs.get("target_metric")
        if t_metric is None and "METADATA" in grp:
            t_metric = grp["METADATA"].attrs.get("target_metric")
        if isinstance(t_metric, bytes):
            t_metric = t_metric.decode("utf-8")
        if t_metric and t_metric in METRIC_CONFIGS:
            cfg = dict(METRIC_CONFIGS[t_metric])
            cfg["metric_key"] = t_metric
            cfg["group_output"] = group_path
            return cfg

    # 2. Match against default_group_output in METRIC_CONFIGS
    for key, entry in METRIC_CONFIGS.items():
        if ("/" + str(entry["default_group_output"]).strip().strip("/\\")) == group_path:
            cfg = dict(entry)
            cfg["metric_key"] = key
            cfg["group_output"] = group_path
            return cfg

    # 3. Fallback for custom/legacy HDF5 groups
    name_clean = group_path.strip("/")
    return {
        "metric_key": name_clean,
        "dataset_name": name_clean,
        "simulator": "pyccd" if "pyccd" in name_clean.lower() else "custom",
        "display_name": name_clean,
        "is_z_score": False,
        "default_group_output": group_path,
        "group_output": group_path,
        "description": f"Benchmark results from {group_path}",
    }


def get_input_labels(data):
    """Return (primary_display_name, secondary_display_name) from resolved METRIC_CONFIGS."""
    p_cfg = data.get("primary_cfg") or {}
    s_cfg = data.get("secondary_cfg") or {}
    return (
        p_cfg.get("display_name", "Primary"),
        s_cfg.get("display_name", "Secondary"),
    )


def _tex_escape(text):
    """Escape underscores for safe inclusion in LaTeX text."""
    return str(text).replace("_", r"\_")


def resolve_output_dir(media_dir=MEDIA_DIR, primary_input=PRIMARY_INPUT):
    """Resolve and normalize the primary-input-specific output directory under media_dir."""
    #cfg = resolve_input_config(primary_input)
    subfolder = SUBFOLDER
    if not subfolder:
        raise ValueError("PRIMARY_INPUT must resolve to a non-empty HDF5 group name.")
    return os.path.join(media_dir, subfolder)


def _extract_group_results(h5, group_path, cfg, fallback_res_grp=None, fallback_base_grp=None):
    """
    Extract break_table, break_segments, spatial change arrays, and baseline false-positive
    counts from an HDF5 benchmark group (supporting both scccd_* and pyccd_* layouts).
    """
    grp = h5[group_path] if (group_path and group_path in h5) else None
    res_grp = grp["RESULTS"] if (grp is not None and "RESULTS" in grp) else fallback_res_grp
    if res_grp is None:
        raise KeyError(f"RESULTS group not found for '{group_path}'.")

    is_pyccd = (cfg.get("simulator") == "pyccd")
    preferred_prefixes = ["pyccd", "scccd"] if is_pyccd else ["scccd", "pyccd"]

    prefix = None
    for cand in preferred_prefixes:
        if f"{cand}_break_table" in res_grp:
            prefix = cand
            break
    if prefix is None:
        raise KeyError(
            f"Neither 'scccd_break_table' nor 'pyccd_break_table' found in '{res_grp.name}'."
        )

    break_table = res_grp[f"{prefix}_break_table"][:]
    segments = res_grp[f"{prefix}_break_segments"][:] if f"{prefix}_break_segments" in res_grp else None
    counts = res_grp[f"{prefix}_change_count"][:] if f"{prefix}_change_count" in res_grp else None
    dates = res_grp[f"{prefix}_change_date"][:] if f"{prefix}_change_date" in res_grp else None

    base_cnt = None
    base_grp = grp["BASELINE_CHIPS"] if (grp is not None and "BASELINE_CHIPS" in grp) else fallback_base_grp
    if base_grp is not None and f"{prefix}_baseline_change_count" in base_grp:
        base_cnt = base_grp[f"{prefix}_baseline_change_count"][:]

    return {
        "grp": grp,
        "prefix": prefix,
        "break_table": break_table,
        "segments": segments,
        "counts": counts,
        "dates": dates,
        "baseline_change_count": base_cnt,
    }


# ==============================================================================
# DATA LOADER
# ==============================================================================
def load_benchmark_data(h5_path, primary_input=PRIMARY_INPUT, secondary_input=SECONDARY_INPUT):
    """
    Loads benchmark metadata, results tables, and patch baseline statistics from HDF5.
    Uses METRIC_CONFIGS to resolve metadata and display names for PRIMARY_INPUT and SECONDARY_INPUT.
    """
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"Master HDF5 file not found: {h5_path}")

    with h5py.File(h5_path, "r", locking=False) as h5:
        primary_cfg = resolve_input_config(primary_input, h5=h5)
        secondary_cfg = resolve_input_config(secondary_input, h5=h5)

        group_name = primary_cfg["group_output"]
        secondary_group_name = secondary_cfg["group_output"]

        if group_name not in h5:
            raise KeyError(f"Primary group '{group_name}' not found in master container '{h5_path}'.")

        bench_grp = h5[group_name]
        meta_grp = bench_grp["METADATA"]
        res_grp = bench_grp["RESULTS"]
        base_chips_grp = bench_grp["BASELINE_CHIPS"] if "BASELINE_CHIPS" in bench_grp else None

        primary_payload = _extract_group_results(h5, group_name, primary_cfg)

        # Allow backward-compatible fallback to primary RESULTS if secondary group is absent (legacy HDF5)
        if secondary_group_name in h5:
            secondary_payload = _extract_group_results(h5, secondary_group_name, secondary_cfg)
        elif secondary_cfg.get("simulator") == "pyccd" and "pyccd_break_table" in res_grp:
            secondary_payload = _extract_group_results(
                h5, secondary_group_name, secondary_cfg,
                fallback_res_grp=res_grp, fallback_base_grp=base_chips_grp,
            )
        else:
            raise KeyError(
                f"Secondary group '{secondary_group_name}' not found in master container '{h5_path}'."
            )

        # 1. Parse Metadata
        patch_ids = [p.decode() if isinstance(p, bytes) else str(p) for p in meta_grp.attrs["patch_ids"]]
        patch_names = [p.decode() if isinstance(p, bytes) else str(p) for p in meta_grp.attrs["patch_names"]]
        fractions = np.array(meta_grp.attrs["mixture_fractions"], dtype=np.float32)
        patch_bounds = np.array(meta_grp.attrs["patch_bounds"], dtype=np.int32)
        injected_offsets = np.array(meta_grp.attrs["injected_offsets"], dtype=np.int32)
        onset_date_str = str(meta_grp.attrs["injection_onset_date"])

        target_materials = None
        sec_grp = secondary_payload["grp"]
        if "target_materials" in meta_grp:
            raw_tm = meta_grp["target_materials"][:]
        elif sec_grp is not None and "METADATA" in sec_grp and "target_materials" in sec_grp["METADATA"]:
            raw_tm = sec_grp["METADATA/target_materials"][:]
        else:
            raw_tm = None

        if raw_tm is not None:
            target_materials = [
                {
                    "id": row["id"].decode("utf-8") if isinstance(row["id"], bytes) else str(row["id"]),
                    "name": row["name"].decode("utf-8") if isinstance(row["name"], bytes) else str(row["name"]),
                    "contrast": row["contrast"].decode("utf-8") if isinstance(row["contrast"], bytes) else str(row["contrast"]),
                    "role": row["role"].decode("utf-8") if isinstance(row["role"], bytes) else str(row["role"]),
                }
                for row in raw_tm
            ]

        # 2. Parse Structured Results Tables
        sc_table = primary_payload["break_table"]
        py_table = secondary_payload["break_table"]
        sc_segments = primary_payload["segments"]
        py_segments = secondary_payload["segments"]

        # 3. Compute 3x3 Spatial Cluster Detection Table for primary input (when spatial arrays exist)
        counts = primary_payload["counts"]
        dates = primary_payload["dates"]

        sc_table_cluster = sc_table.copy()
        if counts is not None and dates is not None:
            pid_to_idx = {pid.encode(): i for i, pid in enumerate(patch_ids)}
            from datetime import datetime, timezone
            try:
                onset_dt = datetime.strptime(str(onset_date_str), "%Y-%m-%d").replace(tzinfo=timezone.utc)
                onset_epoch = onset_dt.timestamp()
            except Exception:
                onset_epoch = 0.0

            for i, row in enumerate(sc_table):
                cond_idx = row["condition_idx"]
                p_idx = pid_to_idx[row["patch_id"]]
                p_num = row["pixel_num"] - 1
                r0, c0 = injected_offsets[p_num]
                cnt_w = counts[cond_idx, p_idx, r0-1:r0+2, c0-1:c0+2]
                dt_w = dates[cond_idx, p_idx, r0-1:r0+2, c0-1:c0+2]

                valid_breaks = (cnt_w > 0) & (~np.isnan(dt_w)) & (dt_w >= onset_epoch)
                is_detected = np.any(valid_breaks)
                sc_table_cluster["break_detected"][i] = is_detected
                if is_detected:
                    earliest_dt = float(np.min(dt_w[valid_breaks]))
                    sc_table_cluster["break_timestamp"][i] = earliest_dt
                    sc_table_cluster["latency_days"][i] = float((earliest_dt - onset_epoch) / 86400.0)

        # 4. Read Baseline Change Counts to Evaluate False Positive Rate
        baseline_fps = {"PRIMARY": 0, "SECONDARY": 0, "SC_CCM": 0, "PYCCD": 0, "TOTAL_PIXELS": 0}
        sc_base = primary_payload["baseline_change_count"]
        py_base = secondary_payload["baseline_change_count"]
        if sc_base is not None:
            p_fp = int(np.sum(sc_base > 0))
            s_fp = int(np.sum(py_base > 0)) if py_base is not None else 0
            baseline_fps["PRIMARY"] = p_fp
            baseline_fps["SECONDARY"] = s_fp
            baseline_fps["SC_CCM"] = p_fp
            baseline_fps["PYCCD"] = s_fp
            baseline_fps["TOTAL_PIXELS"] = int(sc_base.size)
        elif "SCCCD_Results/change_count" in h5 and "PYCCD_Results/change_count" in h5:
            sc_cc = h5["SCCCD_Results/change_count"]
            py_cc = h5["PYCCD_Results/change_count"]

            total_uninjected = 0
            sc_fp_count = 0
            py_fp_count = 0

            for (r0, c0, h_p, w_p) in patch_bounds:
                sc_patch = sc_cc[r0:r0+h_p, c0:c0+w_p]
                py_patch = py_cc[r0:r0+h_p, c0:c0+w_p]

                inj_mask = np.zeros((h_p, w_p), dtype=bool)
                for (roff, coff) in injected_offsets:
                    inj_mask[roff, coff] = True

                uninjected_mask = ~inj_mask
                sc_fp_count += int(np.sum(sc_patch[uninjected_mask] > 0))
                py_fp_count += int(np.sum(py_patch[uninjected_mask] > 0))
                total_uninjected += int(np.sum(uninjected_mask))

            baseline_fps["PRIMARY"] = sc_fp_count
            baseline_fps["SECONDARY"] = py_fp_count
            baseline_fps["SC_CCM"] = sc_fp_count
            baseline_fps["PYCCD"] = py_fp_count
            baseline_fps["TOTAL_PIXELS"] = total_uninjected

    # Ensure MATERIAL_GROUPS reflects materials present in the loaded dataset
    material_groups = extract_material_groups(sc_table, target_materials=target_materials)
    global MATERIAL_GROUPS
    MATERIAL_GROUPS = material_groups

    data = {
        "primary_cfg": primary_cfg,
        "secondary_cfg": secondary_cfg,
        "patch_ids": patch_ids,
        "patch_names": patch_names,
        "fractions": fractions,
        "patch_bounds": patch_bounds,
        "injected_offsets": injected_offsets,
        "onset_date_str": onset_date_str,
        "sc_table": sc_table,
        "sc_table_cluster": sc_table_cluster,
        "py_table": py_table,
        "sc_segments": sc_segments,
        "py_segments": py_segments,
        "baseline_fps": baseline_fps,
        "material_groups": material_groups,
    }
    return data


# ==============================================================================
# FIGURE 1: LAND-COVER STRATA SUBPIXEL SENSITIVITY (SC-CCM vs. PyCCD)
# ==============================================================================
def plot_figure1_recall_curves(data, save_path):
    """
    Plots subpixel change detection sensitivity curves comparing SC-CCM
    vs. USGS PyCCD across all 4 land-cover strata on a single unified coordinate system.
    """
    sc_tab_pixel = data["sc_table"]
    py_tab = data["py_table"]
    fractions = data["fractions"]
    patch_ids = data["patch_ids"]
    patch_names = data["patch_names"]
    primary_name, secondary_name = get_input_labels(data)
    f_pcts = fractions * 100.0

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    fig.patch.set_facecolor("white")

    handles_sccm = []
    handles_pyccd = []

    # Horizontal x-axis biases (dodging) to prevent overlapping error bars
    n_strata = len(patch_ids)
    x_offsets = np.linspace(-0.6, 0.6, 2 * n_strata)

    for idx, (pid, pname) in enumerate(zip(patch_ids, patch_names)):
        color = STRATA_PALETTE.get(pid, "#333333")
        display_name = STRATA_DISPLAY.get(pid, pid.title())

        pix_recs, pix_l, pix_h = [], [], []
        py_recs, py_l, py_h = [], [], []

        for f in fractions:
            sc_p_sub = sc_tab_pixel[(np.isclose(sc_tab_pixel["mixture_fraction"], f)) & (sc_tab_pixel["patch_id"] == pid.encode())]
            py_sub = py_tab[(np.isclose(py_tab["mixture_fraction"], f)) & (py_tab["patch_id"] == pid.encode())]

            # SC-CCM
            n_p = len(sc_p_sub)
            k_p = int(np.sum(sc_p_sub["break_detected"])) if n_p > 0 else 0
            p_p, pi_l, pi_h = compute_binomial_ci(k_p, n_p, confidence=CONFIDENCE_INTERVAL, method="wilson")
            pix_recs.append(p_p)
            pix_l.append(pi_l)
            pix_h.append(pi_h)

            # PyCCD
            n_py = len(py_sub)
            k_py = int(np.sum(py_sub["break_detected"])) if n_py > 0 else 0
            p_py, py_l_val, py_h_val = compute_binomial_ci(k_py, n_py, confidence=CONFIDENCE_INTERVAL, method="wilson")
            py_recs.append(p_py)
            py_l.append(py_l_val)
            py_h.append(py_h_val)

        pix_recs = np.array(pix_recs)
        pix_l = np.array(pix_l)
        pix_h = np.array(pix_h)
        py_recs = np.array(py_recs)
        py_l = np.array(py_l)
        py_h = np.array(py_h)

        x_sc = f_pcts + x_offsets[2 * idx]
        x_py = f_pcts + x_offsets[2 * idx + 1]

        # Vertical bar error bars for 95% Wilson score confidence intervals
        ax.errorbar(
            x_sc, pix_recs,
            yerr=[np.maximum(0.0, pix_recs - pix_l), np.maximum(0.0, pix_h - pix_recs)],
            fmt="none", ecolor=color, elinewidth=0.7, capsize=1.5, capthick=0.6, alpha=0.75, zorder=3
        )
        ax.errorbar(
            x_py, py_recs,
            yerr=[np.maximum(0.0, py_recs - py_l), np.maximum(0.0, py_h - py_recs)],
            fmt="none", ecolor=color, elinewidth=0.7, capsize=1.5, capthick=0.6, alpha=0.75, zorder=2
        )

        # Plot primary curve (solid line with filled circles)
        h_px, = ax.plot(x_sc, pix_recs, color=color, marker="o", markersize=3.0, linewidth=1.2,
                        linestyle="-", label=f"{display_name} ({primary_name})", zorder=5)
        handles_sccm.append(h_px)

        # Plot secondary curve (dashed line with squares)
        h_py, = ax.plot(x_py, py_recs, color=color, marker="s", markersize=2.8, linewidth=1.1,
                        linestyle="--", label=f"{display_name} ({secondary_name})", zorder=4)
        handles_pyccd.append(h_py)


    ax.set_xlabel(r"Target Mixture Fraction $f$ (\%)", fontsize=7.5)
    ax.set_ylabel(r"Detection Sensitivity $P_{\mathrm{CD}}$ (\%)", fontsize=7.5)
    ax.set_xlim(-2.0, max(f_pcts) + 3.0)
    ax.set_ylim(-3.0, 105.0)
    ax.set_xticks(np.arange(0, int(max(f_pcts)) + 1, 10))
    ax.set_xticklabels([f"{x:.0f}\\%" for x in np.arange(0, int(max(f_pcts)) + 1, 10)], fontsize=6.2)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_yticklabels([f"{y:.0f}\\%" for y in np.arange(0, 101, 20)], fontsize=6.2)
    ax.grid(True, linestyle="--", alpha=0.45, color=COLOR_GRID)

    # Order legend: Col 1 = SC-CCM, Col 2 = CCD
    all_handles = handles_sccm + handles_pyccd
    all_labels = [h.get_label() for h in all_handles]
    ax.legend(handles=all_handles, labels=all_labels, loc="lower right", fontsize=5.0, ncol=2,
              framealpha=0.92, columnspacing=0.5, handlelength=1.0, handletextpad=0.25,
              borderpad=0.25, labelspacing=0.25)

    plt.subplots_adjust(top=0.96, bottom=0.13, left=0.13, right=0.97)

    save_base = str(Path(save_path).with_suffix(""))
    plt.savefig(f"{save_base}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{save_base}.pdf", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Land-Cover Strata Figure to: {save_base}.png / .pdf")


# ==============================================================================
# FIGURE: MATERIAL CATEGORY AGGREGATED SENSITIVITY (SC-CCM vs. PyCCD)
# ==============================================================================
def plot_figure_material_categories_8curves(data, save_path):
    """
    Plots subpixel change detection sensitivity curves across the material categories
    established from the TARGET_MATERIALS roles (Artificial, Dry Vegetation,
    Healthy Vegetation, Charred Soil, Cloudy Water) comparing SC-CCM
    vs. USGS PyCCD on a single unified coordinate system.
    """
    sc_tab_pixel = data["sc_table"]
    py_tab = data["py_table"]
    fractions = data["fractions"]
    material_groups = data.get("material_groups", MATERIAL_GROUPS)
    primary_name, secondary_name = get_input_labels(data)
    f_pcts = fractions * 100.0

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    fig.patch.set_facecolor("white")

    # Milestone indicator lines at f = 10%, 25%, 45%
    milestones = [10.0, 25.0, 45.0]



    handles_sccm = []
    handles_pyccd = []

    # Horizontal x-axis biases (dodging) to prevent overlapping error bars
    n_groups = len(material_groups)
    x_offsets = np.linspace(-0.6, 0.6, 2 * n_groups)

    for idx, grp in enumerate(material_groups):
        grp_name = grp["group"]
        color = CATEGORY_PALETTE.get(grp_name, "#333333")
        mat_pairs = [(m[0].encode(), m[1].encode()) for m in grp["materials"]]
        
        sc_p_mask = np.zeros(len(sc_tab_pixel), dtype=bool)
        py_mask = np.zeros(len(py_tab), dtype=bool)
        for mid_b, mname_b in mat_pairs:
            sc_p_mask |= ((sc_tab_pixel["material_id"] == mid_b) & (sc_tab_pixel["material_name"] == mname_b))
            py_mask |= ((py_tab["material_id"] == mid_b) & (py_tab["material_name"] == mname_b))

        sc_p_grp = sc_tab_pixel[sc_p_mask]
        py_grp = py_tab[py_mask]

        pix_recs, pix_l, pix_h = [], [], []
        py_recs, py_l, py_h = [], [], []

        for f in fractions:
            sc_p_f = sc_p_grp[np.isclose(sc_p_grp["mixture_fraction"], f)]
            py_f = py_grp[np.isclose(py_grp["mixture_fraction"], f)]

            # SC-CCM with Wilson CI
            n_p = len(sc_p_f)
            k_p = int(np.sum(sc_p_f["break_detected"])) if n_p > 0 else 0
            p_p, pi_l, pi_h = compute_binomial_ci(k_p, n_p, confidence=CONFIDENCE_INTERVAL, method="wilson")
            pix_recs.append(p_p)
            pix_l.append(pi_l)
            pix_h.append(pi_h)

            # PyCCD with Wilson CI
            n_py = len(py_f)
            k_py = int(np.sum(py_f["break_detected"])) if n_py > 0 else 0
            p_py, py_l_val, py_h_val = compute_binomial_ci(k_py, n_py, confidence=CONFIDENCE_INTERVAL, method="wilson")
            py_recs.append(p_py)
            py_l.append(py_l_val)
            py_h.append(py_h_val)

        pix_recs = np.array(pix_recs)
        pix_l = np.array(pix_l)
        pix_h = np.array(pix_h)
        py_recs = np.array(py_recs)
        py_l = np.array(py_l)
        py_h = np.array(py_h)

        x_sc = f_pcts + x_offsets[2 * idx]
        x_py = f_pcts + x_offsets[2 * idx + 1]

        # Vertical bar error bars for 95% Wilson score confidence intervals
        ax.errorbar(
            x_sc, pix_recs,
            yerr=[np.maximum(0.0, pix_recs - pix_l), np.maximum(0.0, pix_h - pix_recs)],
            fmt="none", ecolor=color, elinewidth=0.7, capsize=1.5, capthick=0.6, alpha=0.75, zorder=3
        )
        ax.errorbar(
            x_py, py_recs,
            yerr=[np.maximum(0.0, py_recs - py_l), np.maximum(0.0, py_h - py_recs)],
            fmt="none", ecolor=color, elinewidth=0.7, capsize=1.5, capthick=0.6, alpha=0.75, zorder=2
        )

        # Plot primary curve (solid line with filled circles)
        h_px, = ax.plot(x_sc, pix_recs, color=color, marker="o", markersize=3.0, linewidth=1.2,
                        linestyle="-", label=f"{grp_name} ({primary_name})", zorder=5)
        handles_sccm.append(h_px)

        # Plot secondary curve (dashed line with squares)
        h_py, = ax.plot(x_py, py_recs, color=color, marker="s", markersize=2.8, linewidth=1.1,
                        linestyle="--", label=f"{grp_name} ({secondary_name})", zorder=4)
        handles_pyccd.append(h_py)

    ax.set_xlabel(r"Target Mixture Fraction $f$ (\%)", fontsize=7.5)
    ax.set_ylabel(r"Detection Sensitivity $P_{\mathrm{CD}}$ (\%)", fontsize=7.5)
    ax.set_xlim(-2.0, max(f_pcts) + 3.0)
    ax.set_ylim(-3.0, 105.0)
    ax.set_xticks(np.arange(0, int(max(f_pcts)) + 1, 10))
    ax.set_xticklabels([f"{x:.0f}\\%" for x in np.arange(0, int(max(f_pcts)) + 1, 10)], fontsize=6.2)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_yticklabels([f"{y:.0f}\\%" for y in np.arange(0, 101, 20)], fontsize=6.2)
    ax.grid(True, linestyle="--", alpha=0.45, color=COLOR_GRID)

    # Order legend: Col 1 = SC-CCM, Col 2 = CCD
    all_handles = handles_sccm + handles_pyccd
    all_labels = [h.get_label() for h in all_handles]
    ax.legend(handles=all_handles, labels=all_labels, loc="lower right", fontsize=5.0, ncol=2,
              framealpha=0.92, columnspacing=0.5, handlelength=1.0, handletextpad=0.25,
              borderpad=0.25, labelspacing=0.25)

    plt.subplots_adjust(top=0.96, bottom=0.13, left=0.13, right=0.97)

    save_base = str(Path(save_path).with_suffix(""))
    plt.savefig(f"{save_base}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{save_base}.pdf", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Material Category Figure to: {save_base}.png / .pdf")


# ==============================================================================
# FIGURE: INDIVIDUAL MATERIAL SENSITIVITY (SC-CCM ONLY)
# ==============================================================================
def plot_figure_individual_materials_scccd(data, save_path):
    """
    Plots subpixel change detection sensitivity curves for each implanted target material
    for SC-CCM (3x3 Cluster), aggregating the 4 pixels across the 4 land-cover strata,
    along with Grand Mean curves for both 3x3 Cluster and 1x1 Center Pixel.
    """
    sc_tab_pixel = data["sc_table"]
    sc_tab = data.get("sc_table_cluster", sc_tab_pixel)
    fractions = data["fractions"]
    material_groups = data.get("material_groups", MATERIAL_GROUPS)
    f_pcts = fractions * 100.0

    # Collect flat list of all materials across all groups
    flat_materials = []
    for grp in material_groups:
        for m_id, m_name in grp["materials"]:
            flat_materials.append((m_id, m_name))

    # Built-in high-contrast aesthetic styles for canonical USGS materials
    CANONICAL_STYLES = {
        # Artificial Materials
        "white_plastic":    {"color": "#e41a1c", "marker": "o", "label": "White Vinyl Plastic"},
        "concrete":         {"color": "#ff7f00", "marker": "s", "label": "Concrete (WTC01-37A)"},
        "plywood":          {"color": "#a65628", "marker": "^", "label": "Plywood Pine (Fresh)"},
        "asphalt shingle":  {"color": "#984ea3", "marker": "v", "label": "Asphalt Shingle"},
        "painted_aluminum": {"color": "#b15928", "marker": "P", "label": "Painted Aluminum"},
        "galvanized steel": {"color": "#666666", "marker": "X", "label": "Galvanized Steel"},
        "Nylon_Fabric":     {"color": "#4d4d4d", "marker": "d", "label": "Nylon Fabric"},
        # Charred Soil
        "burn_area":        {"color": "#e6550d", "marker": "D", "label": "Burn Area (WRF00-01)"},
        "burn_area2":       {"color": "#fdae6b", "marker": "D", "label": "Burn Area (WRF00-02)"},
        # Vegetation Dynamics
        "oak_leaves":       {"color": "#2ca02c", "marker": "o", "label": "Oak Leaves (Fresh)"},
        "dry_willow":       {"color": "#74c476", "marker": "s", "label": "Willow Dry (Senescent)"},
        "healthy_willow":   {"color": "#31a354", "marker": "s", "label": "Willow Healthy"},
        "dry_grass":        {"color": "#41ab5d", "marker": "^", "label": "Grass Golden Dry"},
        "Pinon_Pine":       {"color": "#006d2c", "marker": "p", "label": "Pinon Pine"},
        "oak_shrub":        {"color": "#005a32", "marker": "v", "label": "Oak Shrub Foliage"},
        "aspen_YellowGreenTop": {"color": "#a1d99b", "marker": "h", "label": "Aspen Foliage"},
        # Hydrologic Inundation
        "turbid_water":     {"color": "#1f77b4", "marker": "p", "label": "Turbid Water"},
    }

    # Distinct palette and markers for dynamic expansion
    fallback_palette = [
        "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a",
        "#d62728", "#ff9896", "#9467bd", "#c5b0d5", "#8c564b", "#c49c94",
        "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7", "#bcbd22", "#dbdb8d",
        "#17becf", "#9edae5"
    ]
    fallback_markers = ["o", "s", "^", "v", "D", "<", ">", "p", "*", "h", "H", "8", "P", "X", "d"]

    material_styles = {}
    for idx, (m_id, m_name) in enumerate(flat_materials):
        if (m_id in CANONICAL_STYLES) and (m_id != "turbid_water"):
            st = dict(CANONICAL_STYLES[m_id])
            st["label"] = m_name
        else:
            c = fallback_palette[idx % len(fallback_palette)]
            m = fallback_markers[idx % len(fallback_markers)]
            st = {"color": c, "marker": m, "label": m_name}
        material_styles[(m_id, m_name)] = st

    fig = plt.figure(figsize=(7.16, 3.4))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.8, 1.0], wspace=0.15)
    ax = fig.add_subplot(gs[0])
    ax_leg = fig.add_subplot(gs[1])
    ax_leg.axis("off")


    # Milestone indicator lines at f = 10%, 25%, 45%
    milestones = [10.0, 25.0, 45.0]

    # Plot each individual material curve (Cluster detection)
    handles = []
    for grp in material_groups:
        for m_id, m_name in grp["materials"]:
            style = material_styles.get((m_id, m_name), {"color": "#333333", "marker": "o", "label": m_name})
            sc_m = sc_tab[(sc_tab["material_id"] == m_id.encode()) & (sc_tab["material_name"] == m_name.encode())]

            sc_recs = []
            sc_se = []
            for f in fractions:
                sc_f = sc_m[np.isclose(sc_m["mixture_fraction"], f)]
                n_m = len(sc_f)
                if n_m > 0:
                    p_m = float(np.mean(sc_f["break_detected"]))
                    se_m = float(np.sqrt(max(0.0, p_m * (1.0 - p_m)) / n_m)) * 100.0
                else:
                    p_m = 0.0
                    se_m = 0.0
                sc_recs.append(p_m * 100.0)
                sc_se.append(se_m)

            sc_recs = np.array(sc_recs)
            sc_se = np.array(sc_se)
            sc_lower = np.clip(sc_recs - sc_se, 0.0, 100.0)
            sc_upper = np.clip(sc_recs + sc_se, 0.0, 100.0)

            # Shaded standard error band
            #ax.fill_between(f_pcts, sc_lower, sc_upper, color=style["color"], alpha=0.05, zorder=3)

            h, = ax.plot(f_pcts, sc_recs, color=style["color"], marker=style["marker"], markersize=3.0,
                         linewidth=1.1, linestyle="-", label=style["label"], zorder=5)
            handles.append(h)

    # Plot Grand Mean across all materials (Cluster)
    sc_comb_recs = []
    sc_comb_se = []
    # Also Grand Mean for Pixel
    pix_comb_recs = []
    pix_comb_se = []

    for f in fractions:
        sc_f_all = sc_tab[np.isclose(sc_tab["mixture_fraction"], f)]
        pix_f_all = sc_tab_pixel[np.isclose(sc_tab_pixel["mixture_fraction"], f)]

        n_all = len(sc_f_all)
        if n_all > 0:
            p_all = float(np.mean(sc_f_all["break_detected"]))
            se_all = float(np.sqrt(max(0.0, p_all * (1.0 - p_all)) / n_all)) * 100.0
        else:
            p_all = 0.0
            se_all = 0.0
        sc_comb_recs.append(p_all * 100.0)
        sc_comb_se.append(se_all)

        n_pix = len(pix_f_all)
        if n_pix > 0:
            p_pix = float(np.mean(pix_f_all["break_detected"]))
            se_pix = float(np.sqrt(max(0.0, p_pix * (1.0 - p_pix)) / n_pix)) * 100.0
        else:
            p_pix = 0.0
            se_pix = 0.0
        pix_comb_recs.append(p_pix * 100.0)
        pix_comb_se.append(se_pix)

    sc_comb_recs = np.array(sc_comb_recs)
    sc_comb_se = np.array(sc_comb_se)
    comb_lower = np.clip(sc_comb_recs - sc_comb_se, 0.0, 100.0)
    comb_upper = np.clip(sc_comb_recs + sc_comb_se, 0.0, 100.0)

    pix_comb_recs = np.array(pix_comb_recs)
    pix_comb_se = np.array(pix_comb_se)

    # Shaded standard error band for Grand Mean Cluster
    #ax.fill_between(f_pcts, comb_lower, comb_upper, color="#111111", alpha=0.16, zorder=4)

    grand_n = len(sc_tab[np.isclose(sc_tab["mixture_fraction"], fractions[0])]) if len(fractions) > 0 else 0
    h_g_cl, = ax.plot(f_pcts, sc_comb_recs, color="#111111", marker="X", markersize=4.0, linewidth=1.6,
                      linestyle="--", label=rf"Grand Mean $3\times 3$ ($N={grand_n}$)", zorder=6)
    h_g_px, = ax.plot(f_pcts, pix_comb_recs, color="#555555", marker="o", fillstyle="none", markersize=3.5, linewidth=1.3,
                      linestyle=":", label=rf"Grand Mean $1\times 1$ ($N={grand_n}$)", zorder=6)
    handles.extend([h_g_cl, h_g_px])

    ax.set_xlabel(r"Target Mixture Fraction $f$ (\%)", fontsize=7.5)
    ax.set_ylabel(r"Detection Sensitivity $P_{\mathrm{CD}}$ (\%)", fontsize=7.5)
    ax.set_xlim(-2.0, max(f_pcts) + 3.0)
    ax.set_ylim(-3.0, 105.0)
    ax.set_xticks(np.arange(0, int(max(f_pcts)) + 1, 10))
    ax.set_xticklabels([f"{x:.0f}\\%" for x in np.arange(0, int(max(f_pcts)) + 1, 10)], fontsize=6.2)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_yticklabels([f"{y:.0f}\\%" for y in np.arange(0, 101, 20)], fontsize=6.2)
    ax.grid(True, linestyle="--", alpha=0.45, color=COLOR_GRID)

    labels = [h.get_label() for h in handles]
    ax_leg.legend(handles=handles, labels=labels, loc="center left", fontsize=5.0, ncol=1,
                  framealpha=0.92, labelspacing=0.22, handlelength=1.1, handletextpad=0.25, borderpad=0.3)

    plt.subplots_adjust(top=0.96, bottom=0.12, left=0.08, right=0.98)

    save_base = str(Path(save_path).with_suffix(""))
    plt.savefig(f"{save_base}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{save_base}.pdf", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved SC-CCM Individual Materials Figure to: {save_base}.png / .pdf")


# ==============================================================================
# FIGURE: TWO-PANEL COMPOSITE BENCHMARK SENSITIVITY (STRATA + MATERIAL CATEGORIES)
# ==============================================================================
def plot_figure_composite_sensitivity(data, save_path):
    """
    Combines the Land-Cover Strata and Material Category sensitivity comparisons
    into a space-efficient 2-panel side-by-side publication figure for IEEE JSTARS.
    """
    sc_tab_pixel = data["sc_table"]
    sc_tab_clust = data.get("sc_table_cluster", sc_tab_pixel)
    py_tab = data["py_table"]
    fractions = data["fractions"]
    patch_ids = data["patch_ids"]
    patch_names = data["patch_names"]
    primary_name, secondary_name = get_input_labels(data)
    f_pcts = fractions * 100.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.9), sharey=True)
    fig.patch.set_facecolor("white")

    # --------------------------------------------------------------------------
    # Panel (a): Land-Cover Strata
    # --------------------------------------------------------------------------

    milestones = [10.0, 25.0, 45.0]

    class_handles_a = []

    for pid in patch_ids:
        color = STRATA_PALETTE.get(pid, "#333333")
        display_name = STRATA_DISPLAY.get(pid, pid.title())

        clust_recs, clust_l, clust_h = [], [], []
        pix_recs, py_recs, py_l, py_h = [], [], [], []

        for f in fractions:
            sc_c_sub = sc_tab_clust[(np.isclose(sc_tab_clust["mixture_fraction"], f)) & (sc_tab_clust["patch_id"] == pid.encode())]
            sc_p_sub = sc_tab_pixel[(np.isclose(sc_tab_pixel["mixture_fraction"], f)) & (sc_tab_pixel["patch_id"] == pid.encode())]
            py_sub = py_tab[(np.isclose(py_tab["mixture_fraction"], f)) & (py_tab["patch_id"] == pid.encode())]

            n_c = len(sc_c_sub)
            k_c = int(np.sum(sc_c_sub["break_detected"])) if n_c > 0 else 0
            p_c, cl_l, cl_h = compute_binomial_ci(k_c, n_c, confidence=CONFIDENCE_INTERVAL, method="wilson")
            clust_recs.append(p_c)
            clust_l.append(cl_l)
            clust_h.append(cl_h)

            n_p = len(sc_p_sub)
            k_p = int(np.sum(sc_p_sub["break_detected"])) if n_p > 0 else 0
            p_p, _, _ = compute_binomial_ci(k_p, n_p, confidence=CONFIDENCE_INTERVAL, method="wilson")
            pix_recs.append(p_p)

            n_py = len(py_sub)
            k_py = int(np.sum(py_sub["break_detected"])) if n_py > 0 else 0
            p_py, py_l_val, py_h_val = compute_binomial_ci(k_py, n_py, confidence=CONFIDENCE_INTERVAL, method="wilson")
            py_recs.append(p_py)
            py_l.append(py_l_val)
            py_h.append(py_h_val)

        clust_recs = np.array(clust_recs)
        clust_l = np.array(clust_l)
        clust_h = np.array(clust_h)
        pix_recs = np.array(pix_recs)
        py_recs = np.array(py_recs)
        py_l = np.array(py_l)
        py_h = np.array(py_h)

        #ax1.fill_between(f_pcts, clust_l, clust_h, color=color, alpha=0.10, zorder=3)
        #ax1.fill_between(f_pcts, py_l, py_h, color=color, alpha=0.06, zorder=2)

        ax1.plot(f_pcts, clust_recs, color=color, marker="o", markersize=2.8, linewidth=1.2,
                 linestyle="-", zorder=6)
        ax1.plot(f_pcts, pix_recs, color=color, marker="o", fillstyle="none", markersize=2.5, linewidth=1.0,
                 linestyle=":", zorder=5)
        ax1.plot(f_pcts, py_recs, color=color, marker="s", markersize=2.6, linewidth=1.1,
                 linestyle="--", zorder=4)

        class_handles_a.append(mlines.Line2D([], [], color=color, marker="s", markersize=3.2,
                                             linewidth=0, label=display_name))

    method_handles = [
        mlines.Line2D([], [], color="#222222", linestyle="-", marker="o", markersize=2.8,
                      linewidth=1.2, label=rf"{primary_name} $3\times 3$ Cluster"),
        mlines.Line2D([], [], color="#222222", linestyle=":", marker="o", fillstyle="none",
                      markersize=2.5, linewidth=1.0, label=rf"{primary_name} $1\times 1$ Center"),
        mlines.Line2D([], [], color="#222222", linestyle="--", marker="s", markersize=2.6,
                      linewidth=1.1, label=secondary_name)
    ]

    ax1.set_title(r"(a) Land-Cover Strata Sensitivity", fontsize=8.0, fontweight="bold", pad=6)
    ax1.set_xlabel(r"Target Mixture Fraction $f$ (\%)", fontsize=7.5)
    ax1.set_ylabel(r"Detection Sensitivity $P_{\mathrm{CD}}$ (\%)", fontsize=7.5)
    ax1.set_xlim(-2.0, max(f_pcts) + 3.0)
    ax1.set_ylim(-3.0, 105.0)
    ax1.set_xticks(np.arange(0, int(max(f_pcts)) + 1, 10))
    ax1.set_xticklabels([f"{x:.0f}\\%" for x in np.arange(0, int(max(f_pcts)) + 1, 10)], fontsize=6.2)
    ax1.set_yticks(np.arange(0, 101, 20))
    ax1.set_yticklabels([f"{y:.0f}\\%" for y in np.arange(0, 101, 20)], fontsize=6.2)
    ax1.grid(True, linestyle="--", alpha=0.45, color=COLOR_GRID)

    all_h_a = class_handles_a + method_handles
    ax1.legend(handles=all_h_a, loc="lower right", fontsize=4.8, ncol=2,
               framealpha=0.92, columnspacing=0.6, handlelength=1.1, handletextpad=0.25,
               borderpad=0.25, labelspacing=0.22)

    # --------------------------------------------------------------------------
    # Panel (b): Target Material Categories
    # --------------------------------------------------------------------------

    material_groups = data.get("material_groups", MATERIAL_GROUPS)
    class_handles_b = []

    for grp in material_groups:
        grp_name = grp["group"]
        color = CATEGORY_PALETTE.get(grp_name, "#333333")
        mat_pairs = [(m[0].encode(), m[1].encode()) for m in grp["materials"]]
        
        sc_c_mask = np.zeros(len(sc_tab_clust), dtype=bool)
        sc_p_mask = np.zeros(len(sc_tab_pixel), dtype=bool)
        py_mask = np.zeros(len(py_tab), dtype=bool)
        for mid_b, mname_b in mat_pairs:
            sc_c_mask |= ((sc_tab_clust["material_id"] == mid_b) & (sc_tab_clust["material_name"] == mname_b))
            sc_p_mask |= ((sc_tab_pixel["material_id"] == mid_b) & (sc_tab_pixel["material_name"] == mname_b))
            py_mask |= ((py_tab["material_id"] == mid_b) & (py_tab["material_name"] == mname_b))

        sc_c_grp = sc_tab_clust[sc_c_mask]
        sc_p_grp = sc_tab_pixel[sc_p_mask]
        py_grp = py_tab[py_mask]

        clust_recs, clust_l, clust_h = [], [], []
        pix_recs, py_recs, py_l, py_h = [], [], [], []

        for f in fractions:
            sc_c_f = sc_c_grp[np.isclose(sc_c_grp["mixture_fraction"], f)]
            sc_p_f = sc_p_grp[np.isclose(sc_p_grp["mixture_fraction"], f)]
            py_f = py_grp[np.isclose(py_grp["mixture_fraction"], f)]

            n_c = len(sc_c_f)
            k_c = int(np.sum(sc_c_f["break_detected"])) if n_c > 0 else 0
            p_c, cl_l, cl_h = compute_binomial_ci(k_c, n_c, confidence=CONFIDENCE_INTERVAL, method="wilson")
            clust_recs.append(p_c)
            clust_l.append(cl_l)
            clust_h.append(cl_h)

            n_p = len(sc_p_f)
            k_p = int(np.sum(sc_p_f["break_detected"])) if n_p > 0 else 0
            p_p, _, _ = compute_binomial_ci(k_p, n_p, confidence=CONFIDENCE_INTERVAL, method="wilson")
            pix_recs.append(p_p)

            n_py = len(py_f)
            k_py = int(np.sum(py_f["break_detected"])) if n_py > 0 else 0
            p_py, py_l_val, py_h_val = compute_binomial_ci(k_py, n_py, confidence=CONFIDENCE_INTERVAL, method="wilson")
            py_recs.append(p_py)
            py_l.append(py_l_val)
            py_h.append(py_h_val)

        clust_recs = np.array(clust_recs)
        clust_l = np.array(clust_l)
        clust_h = np.array(clust_h)
        pix_recs = np.array(pix_recs)
        py_recs = np.array(py_recs)
        py_l = np.array(py_l)
        py_h = np.array(py_h)

        ax2.fill_between(f_pcts, clust_l, clust_h, color=color, alpha=0.10, zorder=3)
        ax2.fill_between(f_pcts, py_l, py_h, color=color, alpha=0.06, zorder=2)

        ax2.plot(f_pcts, clust_recs, color=color, marker="o", markersize=2.8, linewidth=1.2,
                 linestyle="-", zorder=6)
        ax2.plot(f_pcts, pix_recs, color=color, marker="o", fillstyle="none", markersize=2.5, linewidth=1.0,
                 linestyle=":", zorder=5)
        ax2.plot(f_pcts, py_recs, color=color, marker="s", markersize=2.6, linewidth=1.1,
                 linestyle="--", zorder=4)

        class_handles_b.append(mlines.Line2D([], [], color=color, marker="s", markersize=3.2,
                                             linewidth=0, label=grp_name))

    ax2.set_title(r"(b) Target Material Category Sensitivity", fontsize=8.0, fontweight="bold", pad=6)
    ax2.set_xlabel(r"Target Mixture Fraction $f$ (\%)", fontsize=7.5)
    ax2.set_xlim(-2.0, max(f_pcts) + 3.0)
    ax2.set_ylim(-3.0, 105.0)
    ax2.set_xticks(np.arange(0, int(max(f_pcts)) + 1, 10))
    ax2.set_xticklabels([f"{x:.0f}\\%" for x in np.arange(0, int(max(f_pcts)) + 1, 10)], fontsize=6.2)
    ax2.grid(True, linestyle="--", alpha=0.45, color=COLOR_GRID)

    all_h_b = class_handles_b + method_handles
    ax2.legend(handles=all_h_b, loc="lower right", fontsize=4.8, ncol=2,
               framealpha=0.92, columnspacing=0.6, handlelength=1.1, handletextpad=0.25,
               borderpad=0.25, labelspacing=0.22)

    plt.subplots_adjust(top=0.92, bottom=0.13, left=0.07, right=0.98, wspace=0.10)

    save_base = str(Path(save_path).with_suffix(""))
    plt.savefig(f"{save_base}.png", dpi=300, pad_inches=0, bbox_inches="tight")
    plt.savefig(f"{save_base}.pdf", dpi=600, pad_inches=0, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 2-Panel Composite Sensitivity Figure to: {save_base}.png / .pdf")


# ==============================================================================
# FIGURE 3: STRATIFIED DETECTION LATENCY DISTRIBUTIONS
# ==============================================================================
def plot_figure3_latency_distributions(data, save_path):
    """
    Plots 1x1 center-pixel detection latency distributions and paired statistical
    significance across land-cover strata and the overall scene:
      (a) Horizontal quantile summary (10th-90th percentile whiskers, IQR bar,
          median marker, and mean diamond) for 1x1 center-pixel detections.
      (b) Paired latency difference (Delta t = t_primary - t_secondary) on mutually
          detected 1x1 pixels with 99% CI and paired Wilcoxon signed-rank test
          significance markers (alpha = MCNEMAR_ALPHA).
    """
    from scipy.stats import wilcoxon, norm

    sc_tab = data["sc_table"]
    py_tab = data["py_table"]
    patch_ids = data["patch_ids"]
    primary_name, secondary_name = get_input_labels(data)

    alpha_sig = MCNEMAR_ALPHA
    ci_pct = int(round(CONFIDENCE_INTERVAL * 100))
    z_ci = float(norm.ppf(1.0 - (1.0 - CONFIDENCE_INTERVAL) / 2.0))

    categories = list(patch_ids) + ["OVERALL"]
    cat_labels = [STRATA_DISPLAY.get(p, p) for p in patch_ids] + ["Overall Scene"]
    n_cats = len(categories)
    # Plot top-to-bottom: Cultivated at top, Overall Scene at bottom
    y_positions = np.arange(n_cats - 1, -1, -1, dtype=float)

    sc_stats, py_stats, paired_stats = [], [], []

    for cat in categories:
        if cat == "OVERALL":
            m_sc = sc_tab["break_detected"] & ~np.isnan(sc_tab["latency_days"])
            m_py = py_tab["break_detected"] & ~np.isnan(py_tab["latency_days"])
        else:
            pid_b = cat.encode()
            m_sc = (sc_tab["patch_id"] == pid_b) & sc_tab["break_detected"] & ~np.isnan(sc_tab["latency_days"])
            m_py = (py_tab["patch_id"] == pid_b) & py_tab["break_detected"] & ~np.isnan(py_tab["latency_days"])

        l_sc = sc_tab["latency_days"][m_sc]
        l_py = py_tab["latency_days"][m_py]

        def _summarize(arr):
            if len(arr) == 0:
                return {"n": 0, "q10": np.nan, "q25": np.nan, "med": np.nan, "q75": np.nan, "q90": np.nan, "mean": np.nan}
            return {
                "n": int(len(arr)),
                "q10": float(np.percentile(arr, 10)),
                "q25": float(np.percentile(arr, 25)),
                "med": float(np.median(arr)),
                "q75": float(np.percentile(arr, 75)),
                "q90": float(np.percentile(arr, 90)),
                "mean": float(np.mean(arr)),
            }

        sc_stats.append(_summarize(l_sc))
        py_stats.append(_summarize(l_py))

        # Paired differences on mutually detected 1x1 center pixels
        m_both = m_sc & m_py
        diffs = sc_tab["latency_days"][m_both] - py_tab["latency_days"][m_both]
        n_both = int(len(diffs))
        if n_both > 0:
            mean_d = float(np.mean(diffs))
            se_d = float(np.std(diffs, ddof=1) / np.sqrt(n_both)) if n_both > 1 else 0.0
            ci_half = z_ci * se_d
            nz = int(np.sum(diffs != 0))
            if nz > 0:
                _, p_val = wilcoxon(diffs)
                p_val = float(p_val)
            else:
                p_val = 1.0
        else:
            mean_d, ci_half, p_val = np.nan, 0.0, 1.0

        paired_stats.append({
            "n_both": n_both,
            "mean": mean_d,
            "ci": ci_half,
            "p_val": p_val,
            "sig": bool(n_both > 0 and p_val < alpha_sig),
        })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 3.35), sharey=True,
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.08}
    )
    fig.patch.set_facecolor("white")

    # Divider separating individual strata from Overall Scene
    sep_y = 0.5
    for ax in (ax1, ax2):
        ax.axhline(sep_y, color="#888888", linestyle="--", linewidth=0.7, zorder=1)
        ax.grid(True, linestyle="--", alpha=0.45, color=COLOR_GRID, axis="x", zorder=0)

    # ------------------------------------------------------------------
    # Panel (a): 1x1 Center-Pixel Latency Quantiles (10-90%, IQR, Median, Mean)
    # ------------------------------------------------------------------
    offset = 0.16
    max_q90 = 0.0
    for y_pos, st_sc, st_py in zip(y_positions, sc_stats, py_stats):
        for st, y_off, color, marker in [
            (st_sc, +offset, COLOR_SCCCD, "o"),
            (st_py, -offset, COLOR_PYCCD, "s"),
        ]:
            if st["n"] == 0:
                continue
            y = y_pos + y_off
            max_q90 = max(max_q90, st["q90"], st["mean"])
            # 10th-90th percentile whisker
            ax1.plot([st["q10"], st["q90"]], [y, y], color=color, linewidth=1.2, alpha=0.75, zorder=2)
            ax1.plot([st["q10"], st["q10"]], [y - 0.05, y + 0.05], color=color, linewidth=1.0, alpha=0.75, zorder=2)
            ax1.plot([st["q90"], st["q90"]], [y - 0.05, y + 0.05], color=color, linewidth=1.0, alpha=0.75, zorder=2)
            # IQR bar (25th-75th)
            ax1.plot([st["q25"], st["q75"]], [y, y], color=color, linewidth=4.2, solid_capstyle="butt", alpha=0.88, zorder=3)
            # Median marker
            ax1.scatter(st["med"], y, color=color, marker=marker, s=28, edgecolors="black", linewidths=0.7, zorder=5)
            # Mean marker
            ax1.scatter(st["mean"], y, color="white", marker="D", s=20, edgecolors=color, linewidths=1.1, zorder=6)

    x1_max = max(160.0, max_q90 * 1.12)
    ax1.set_xlim(-5.0, x1_max)
    ax1.set_ylim(-0.6, n_cats - 0.4)
    ax1.set_yticks(y_positions)
    ax1.set_yticklabels(cat_labels, fontsize=7.5)
    ax1.set_xlabel(r"Detection Latency $\Delta t$ (Days Post-Onset)", fontsize=7.5)
    ax1.set_title(r"(a) $1\times 1$ Center-Pixel Latency Distribution", fontsize=8.0, fontweight="bold", pad=6)
    ax1.tick_params(axis="x", labelsize=6.5)

    handles_a = [
        mlines.Line2D([], [], color=COLOR_SCCCD, marker="o", markersize=4.5, markeredgecolor="black",
                      markeredgewidth=0.6, linewidth=2.5, label=primary_name),
        mlines.Line2D([], [], color=COLOR_PYCCD, marker="s", markersize=4.2, markeredgecolor="black",
                      markeredgewidth=0.6, linewidth=2.5, label=secondary_name),
        mlines.Line2D([], [], color="#333333", linewidth=4.0, label="IQR (25th–75th)"),
        mlines.Line2D([], [], color="#333333", linewidth=1.1, label="10th–90th Pct."),
        mlines.Line2D([], [], color="white", marker="D", markersize=4.2, markeredgecolor="#333333",
                      markeredgewidth=1.0, linewidth=0, label="Mean"),
    ]
    ax1.legend(handles=handles_a, loc="lower right", fontsize=5.6, ncol=2,
               framealpha=0.93, borderpad=0.3, handlelength=1.4, columnspacing=0.8)

    # ------------------------------------------------------------------
    # Panel (b): Paired Latency Difference & Wilcoxon Significance
    # ------------------------------------------------------------------
    ax2.axvline(0.0, color="black", linestyle="-", linewidth=0.9, zorder=2)

    valid_lo = [ps["mean"] - ps["ci"] for ps in paired_stats if not np.isnan(ps["mean"])]
    valid_hi = [ps["mean"] + ps["ci"] for ps in paired_stats if not np.isnan(ps["mean"])]
    min_d = min(valid_lo + [-10.0])
    max_d = max(valid_hi + [10.0])
    span = max(abs(min_d), abs(max_d), 15.0)
    pad_left = max(8.0, 0.28 * span)
    pad_right = max(8.0, 0.28 * span)
    x2_min = min(min_d - pad_left, -15.0)
    x2_max = max(max_d + pad_right, 15.0)

    ax2.axvspan(x2_min, 0.0, color="#e6f2ff", alpha=0.45, zorder=0)
    ax2.axvspan(0.0, x2_max, color="#fff0e6", alpha=0.45, zorder=0)

    for y_pos, ps in zip(y_positions, paired_stats):
        if ps["n_both"] == 0 or np.isnan(ps["mean"]):
            ax2.text(0.0, y_pos, "No paired detections", ha="center", va="center", fontsize=6.0, color="#666666")
            continue

        mean_d = ps["mean"]
        ci_h = ps["ci"]
        is_sig = ps["sig"]

        if is_sig:
            col = COLOR_SCCCD if mean_d < 0 else COLOR_PYCCD
            edge_col = "black"
            face_col = col
            ew = 0.8
        else:
            col = "#666666"
            edge_col = "#666666"
            face_col = "white"
            ew = 1.0

        ax2.errorbar(
            mean_d, y_pos, xerr=ci_h, fmt="none",
            ecolor=col, elinewidth=1.4 if is_sig else 1.0,
            capsize=3.0, capthick=1.0, zorder=4
        )
        ax2.scatter(
            mean_d, y_pos, s=36 if is_sig else 28,
            facecolor=face_col, edgecolor=edge_col, linewidths=ew,
            marker="o" if is_sig else "o", zorder=5
        )

        # Format concise significance annotation cleanly above each CI bar
        if ps["p_val"] < 1e-4:
            p_str = r"$p < 10^{-4}$"
        elif is_sig:
            p_str = rf"$p = {ps['p_val']:.4f}$"
        else:
            p_str = rf"n.s. ($p = {ps['p_val']:.2f}$)"

        lbl = rf"${mean_d:+.1f}$ d ({p_str}, $n={ps['n_both']}$)"
        # Keep label inside axes bounds cleanly above the point
        x_txt = float(np.clip(mean_d, x2_min + 0.25 * (x2_max - x2_min), x2_max - 0.25 * (x2_max - x2_min)))
        ax2.text(
            x_txt, y_pos + 0.24, lbl, ha="center", va="bottom",
            fontsize=5.8, fontweight="bold" if is_sig else "normal",
            color=col if is_sig else "#444444", zorder=6
        )

    ax2.set_xlim(x2_min, x2_max)
    ax2.set_xlabel(r"Mean Paired Latency Diff. $\overline{\Delta t}$ (d) [" + f"{ci_pct}% CI]", fontsize=7.5)
    ax2.set_title(rf"(b) Paired Latency Difference (Wilcoxon $\alpha = {alpha_sig:.2f}$)", fontsize=8.0, fontweight="bold", pad=6)
    ax2.tick_params(axis="x", labelsize=6.5)

    # Directional cues cleanly pinned at top corners of Panel (b)
    ax2.text(0.02, 0.96, rf"$\leftarrow$ {primary_name} faster", transform=ax2.transAxes,
             ha="left", va="top", fontsize=5.8, fontweight="bold", color="#004080")
    ax2.text(0.98, 0.96, rf"{secondary_name} faster $\rightarrow$", transform=ax2.transAxes,
             ha="right", va="top", fontsize=5.8, fontweight="bold", color="#993300")

    handles_b = [
        mlines.Line2D([], [], color=COLOR_SCCCD, marker="o", markersize=4.5, markeredgecolor="black",
                      markeredgewidth=0.7, linewidth=1.2, label=rf"{primary_name} Faster ($p < {alpha_sig:.2f}$)"),
        mlines.Line2D([], [], color=COLOR_PYCCD, marker="o", markersize=4.5, markeredgecolor="black",
                      markeredgewidth=0.7, linewidth=1.2, label=rf"{secondary_name} Faster ($p < {alpha_sig:.2f}$)"),
        mlines.Line2D([], [], color="#666666", marker="o", markersize=4.2, markerfacecolor="white",
                      markeredgecolor="#666666", markeredgewidth=1.0, linewidth=1.0, label="Not Significant"),
    ]
    ax2.legend(handles=handles_b, loc="lower left", fontsize=5.4, ncol=1,
               framealpha=0.93, borderpad=0.3, handlelength=1.2)

    plt.subplots_adjust(top=0.90, bottom=0.14, left=0.14, right=0.98)

    save_base = str(Path(save_path).with_suffix(""))
    plt.savefig(f"{save_base}.png", dpi=300, pad_inches=0.02, bbox_inches="tight")
    plt.savefig(f"{save_base}.pdf", dpi=600, pad_inches=0.02, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 3 to: {save_base}.png / .pdf")


# ==============================================================================
# FIGURE 4: MATERIAL CONTRAST SENSITIVITY MATRIX (f_min HEATMAP)
# ==============================================================================
def plot_figure4_material_sensitivity_heatmap(data, save_path):
    """
    Plots dual heatmaps comparing the minimum detectable mixture fraction (f_min)
    on the center 1x1 target pixel between primary and secondary methods across
    target materials and land-cover strata.
    """
    sc_tab = data["sc_table"]
    py_tab = data["py_table"]
    fractions = data["fractions"]
    patch_ids = data["patch_ids"]
    material_groups = data.get("material_groups", MATERIAL_GROUPS)
    primary_name, secondary_name = get_input_labels(data)

    # 1. Sort material list in the table by canonical role categories
    cat_order = list(DEFAULT_ROLE_CATEGORIES)
    materials_by_cat = {c: [] for c in cat_order}

    for grp in material_groups:
        for m_id, m_name in grp["materials"]:
            cat = categorize_material_role(m_id, m_name)
            if cat not in materials_by_cat:
                materials_by_cat[cat] = []
                cat_order.append(cat)
            if (m_id, m_name) not in materials_by_cat[cat]:
                materials_by_cat[cat].append((m_id, m_name))

    # Benchmark ordering lookup to preserve canonical material order within each role category
    tm_order = {}
    for idx, tm in enumerate(BENCHMARK_TARGET_MATERIALS):
        tid = tm.get("id", "").strip().lower()
        tname = tm.get("name", "").strip().lower()
        if tid and tname:
            tm_order[(tid, tname)] = idx
        if tname and tname not in tm_order:
            tm_order[tname] = idx
        if tid and tid not in tm_order:
            tm_order[tid] = idx

    def _mat_sort_key(pair):
        mid, mname = pair
        mid_clean = mid.strip().lower()
        mname_clean = mname.strip().lower()
        if (mid_clean, mname_clean) in tm_order:
            return tm_order[(mid_clean, mname_clean)]
        if mname_clean in tm_order:
            return tm_order[mname_clean]
        if mid_clean in tm_order:
            return tm_order[mid_clean]
        return 9999

    flat_materials = []
    group_labels = []
    group_boundaries = []
    curr_idx = 0

    for c in cat_order:
        mats = materials_by_cat.get(c, [])
        if not mats:
            continue
        mats.sort(key=_mat_sort_key)
        mid_pos = curr_idx + len(mats) / 2.0 - 0.5
        group_labels.append((mid_pos, c, len(mats)))
        for m_id, m_name in mats:
            flat_materials.append((m_id, m_name))
            curr_idx += 1
        group_boundaries.append(curr_idx - 0.5)

    n_mats = len(flat_materials)
    n_cols = len(patch_ids) + 1  # 4 strata + overall

    col_names = [STRATA_DISPLAY.get(p, p).replace(" ", "\n") for p in patch_ids] + ["Overall\nScene"]

    # Maximum fraction and undetected sentinel value dynamically derived from fractions
    f_max = float(np.max(fractions)) if len(fractions) > 0 else 1.0
    f_step = float(np.min(np.diff(fractions))) if len(fractions) > 1 else 0.05
    undetected_val = round(f_max + f_step, 4)

    # Matrices of f_min initialized to undetected_val
    matrix_sc = np.full((n_mats, n_cols), undetected_val, dtype=np.float32)
    matrix_py = np.full((n_mats, n_cols), undetected_val, dtype=np.float32)

    matrix_sc_rec = np.zeros((n_mats, n_cols), dtype=np.float32)
    matrix_py_rec = np.zeros((n_mats, n_cols), dtype=np.float32)

    for m_idx, (m_id, m_name) in enumerate(flat_materials):
        for c_idx in range(n_cols):
            if c_idx < len(patch_ids):
                pid = patch_ids[c_idx]
                sc_sub = sc_tab[(sc_tab["material_id"] == m_id.encode()) & 
                                (sc_tab["material_name"] == m_name.encode()) & 
                                (sc_tab["patch_id"] == pid.encode())]
                py_sub = py_tab[(py_tab["material_id"] == m_id.encode()) & 
                                (py_tab["material_name"] == m_name.encode()) & 
                                (py_tab["patch_id"] == pid.encode())]
            else:
                sc_sub = sc_tab[(sc_tab["material_id"] == m_id.encode()) & 
                                (sc_tab["material_name"] == m_name.encode())]
                py_sub = py_tab[(py_tab["material_id"] == m_id.encode()) & 
                                (py_tab["material_name"] == m_name.encode())]

            # Determine f_min for P_CD >= 0.75
            for f in fractions:
                rec_sc = np.mean(sc_sub["break_detected"][sc_sub["mixture_fraction"] == f]) if len(sc_sub) > 0 else 0.0
                if rec_sc >= 0.75 and matrix_sc[m_idx, c_idx] >= undetected_val:
                    matrix_sc[m_idx, c_idx] = f
                    matrix_sc_rec[m_idx, c_idx] = rec_sc

                rec_py = np.mean(py_sub["break_detected"][py_sub["mixture_fraction"] == f]) if len(py_sub) > 0 else 0.0
                if rec_py >= 0.75 and matrix_py[m_idx, c_idx] >= undetected_val:
                    matrix_py[m_idx, c_idx] = f
                    matrix_py_rec[m_idx, c_idx] = rec_py

    # Colormap and boundaries spanning the entire range of fractions (e.g. 0.05 to 1.00) + undetected
    bounds_cm = [0.0]
    for f in fractions:
        bounds_cm.append(float(f + f_step / 2.0))
    bounds_cm.append(float(undetected_val + f_step / 2.0))

    base_cmap = plt.colormaps["RdYlGn_r"]
    norm_colors = base_cmap(np.linspace(0.02, 0.98, len(fractions)))
    undetected_color = np.array([[0.93, 0.93, 0.93, 1.0]])  # Light neutral gray for undetected
    all_colors = np.vstack([norm_colors, undetected_color])

    cmap = mcolors.ListedColormap(all_colors)
    norm = mcolors.BoundaryNorm(bounds_cm, cmap.N)

    # Dynamically scale figure height according to the number of materials (IEEE 2-column width: 7.16 inches)
    fig_h = max(5.4, 2.5 + n_mats * 0.17)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, fig_h), sharey=True)
    fig.patch.set_facecolor("white")

    # Left: primary
    im1 = ax1.imshow(matrix_sc, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax1.set_title(rf"(a) {primary_name} Limit of Detection $f_{{\min}}$ ($P_{{\mathrm{{CD}}}} \ge 75\%$)",
                  fontsize=7.2, fontweight="bold", pad=7)
    ax1.set_xticks(np.arange(n_cols))
    ax1.set_xticklabels(col_names, fontsize=6.2)
    ax1.set_yticks(np.arange(n_mats))
    ax1.set_yticklabels([m[1] for m in flat_materials], fontsize=5.8)

    # Right: secondary
    im2 = ax2.imshow(matrix_py, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax2.set_title(rf"(b) {secondary_name} Limit of Detection $f_{{\min}}$ ($P_{{\mathrm{{CD}}}} \ge 75\%$)",
                  fontsize=7.2, fontweight="bold", pad=7)
    ax2.set_xticks(np.arange(n_cols))
    ax2.set_xticklabels(col_names, fontsize=6.2)

    # Annotate cell values with luminance-aware contrast
    for ax, mat, mat_rec in [(ax1, matrix_sc, matrix_sc_rec), (ax2, matrix_py, matrix_py_rec)]:
        for r in range(n_mats):
            for c in range(n_cols):
                val = mat[r, c]
                if val <= f_max:
                    txt = f"{val:.2f}"
                    c_idx = norm(val)
                    rgba = cmap(c_idx)
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    text_color = "black" if lum > 0.52 else "white"
                    font_weight = "bold"
                else:
                    txt = f">{f_max:.2f}" if f_max < 1.0 else "Undet."
                    text_color = "black"
                    font_weight = "normal"
                ax.text(c, r, txt, ha="center", va="center", fontsize=5.2, color=text_color, fontweight=font_weight)

        # Draw prominent horizontal lines between role categories
        for b in group_boundaries[:-1]:
            ax.axhline(b, color="black", linewidth=1.5, linestyle="-", zorder=10)

    # Right-side category labels via twinx to clearly identify the role categories
    ax2_cat = ax2.twinx()
    ax2_cat.set_ylim(ax2.get_ylim())
    ax2_cat.set_yticks([pos for pos, name, _ in group_labels])
    ax2_cat.set_yticklabels([name for pos, name, _ in group_labels], fontsize=6.2, fontweight="bold")
    ax2_cat.tick_params(length=0)
    for tick, (pos, name, _) in zip(ax2_cat.get_yticklabels(), group_labels):
        tick.set_color(CATEGORY_PALETTE.get(name, "#222222"))
    for spine in ax2_cat.spines.values():
        spine.set_visible(False)

    for b in group_boundaries[:-1]:
        ax2_cat.axhline(b, color="black", linewidth=1.5, linestyle="-", zorder=10)

    # Colorbar
    cbar_ax = fig.add_axes([0.22, 0.05, 0.63, 0.025])
    if len(fractions) > 10:
        cbar_ticks = [f for f in fractions if np.isclose(f % 0.10, 0.0) or np.isclose(f, fractions[0])]
    else:
        cbar_ticks = list(fractions)
    cbar_ticks.append(undetected_val)

    cbar = fig.colorbar(im1, cax=cbar_ax, orientation="horizontal", ticks=cbar_ticks)
    tick_labels = []
    for val in cbar_ticks:
        if np.isclose(val, fractions[0]):
            tick_labels.append(f"$f = {val:.2f}$\n(High Sens.)")
        elif val <= f_max:
            tick_labels.append(f"{val:.2f}")
        else:
            tick_labels.append(f"Undet.\n($>{f_max:.2f}$)")
    cbar.ax.set_xticklabels(tick_labels, fontsize=5.2)

    fig.subplots_adjust(left=0.22, right=0.85, top=0.92, bottom=0.15, wspace=0.08)
    fig.suptitle(r"Material Contrast Sensitivity Matrix across Land-Cover Strata ($f_{\min}$ at $P_{\mathrm{CD}} \ge 75\%$)",
                 fontsize=8.0, fontweight="bold", y=0.98)

    save_base = str(Path(save_path).with_suffix(""))
    plt.savefig(f"{save_base}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{save_base}.pdf", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 4 to: {save_base}.png / .pdf")


# ==============================================================================
# FIGURE: STATISTICALLY SIGNIFICANT PAIRED SENSITIVITY (MCNEMAR'S TEST)
# ==============================================================================
def compute_mcnemar_test(x, y):
    """
    Computes McNemar's test with continuity correction for paired binary classifications.

    Parameters
    ----------
    x : np.ndarray
        Binary array of detections for Model 1 (SC-CCM on-target).
    y : np.ndarray
        Binary array of detections for Model 2 (USGS PyCCD on-target).

    Returns
    -------
    b : int
        Discordant count: detected by SC-CCM, missed by PyCCD.
    c : int
        Discordant count: missed by SC-CCM, detected by PyCCD.
    chi2_stat : float
        McNemar chi-square test statistic with Edwards continuity correction.
    p_val : float
        Two-sided asymptotic p-value from chi-square distribution with 1 DOF.
    """
    from scipy.stats import chi2
    b = int(np.sum((x == 1) & (y == 0)))
    c = int(np.sum((x == 0) & (y == 1)))
    bc = b + c
    if bc == 0:
        return 0, 0, 0.0, 1.0
    if abs(b - c) < 1.0:
        stat = 0.0
    else:
        stat = ((abs(b - c) - 1.0) ** 2) / float(bc)
    p_val = float(chi2.sf(stat, df=1))
    return b, c, stat, p_val


def plot_land_class_mcnemar_paired_significance(data, save_path):
    """
    Plots stratified change detection sensitivity (SC-CCM on-target vs. USGS Landsat PyCCD)
    on a single upper plot across Cultivated, Forest, Wetland, and Developed strata,
    and below it at reduced height, the paired sensitivity differences (Delta P_CD).
    Shaded bands illustrate confidence intervals with coverage CONFIDENCE_INTERVAL for P_CD.
    Discrete markers are plotted strictly at fractions where the paired difference
    is statistically significant (McNemar test with Edwards continuity correction, p < MCNEMAR_ALPHA).
    Excludes the overall combined series in both plots.
    """
    from scipy.stats import norm
    sc_tab_pixel = data["sc_table"]
    py_tab = data["py_table"]
    fractions = data["fractions"]
    patch_ids = data["patch_ids"]
    patch_names = data["patch_names"]
    primary_name, secondary_name = get_input_labels(data)
    f_pcts = fractions * 100.0

    fig = plt.figure(figsize=(3.5, 3.8))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 1, height_ratios=[2.0, 1.2], hspace=0.22)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    handles_sccm = []
    handles_pyccd = []

    ci_pct = int(round(CONFIDENCE_INTERVAL * 100))
    z_ci = float(norm.ppf(1.0 - (1.0 - CONFIDENCE_INTERVAL) / 2.0))

    for pid in patch_ids:
        color = STRATA_PALETTE.get(pid, "#333333")
        display_name = STRATA_DISPLAY.get(pid, pid.title())

        sc_pts, sc_ci_l, sc_ci_h = [], [], []
        py_pts, py_ci_l, py_ci_h = [], [], []
        deltas, delta_ci_l, delta_ci_h = [], [], []
        sig_f, sig_sc, sig_py = [], [], []
        sig_f_d, sig_d = [], []

        for f in fractions:
            m = (sc_tab_pixel["patch_id"] == pid.encode()) & np.isclose(sc_tab_pixel["mixture_fraction"], f)
            x = sc_tab_pixel["break_detected"][m].astype(int)
            y = py_tab["break_detected"][m].astype(int)

            n = len(x)
            k_sc = int(np.sum(x))
            k_py = int(np.sum(y))

            p_sc, sl, sh = compute_binomial_ci(k_sc, n, confidence=CONFIDENCE_INTERVAL, method="wilson")
            p_py, pl, ph = compute_binomial_ci(k_py, n, confidence=CONFIDENCE_INTERVAL, method="wilson")

            b, c, stat, pval = compute_mcnemar_test(x, y)
            d = p_sc - p_py
            var_d = (float(b + c) - float((b - c) ** 2) / float(n)) / float(n ** 2) if n > 0 else 0.0
            se_d = np.sqrt(max(0.0, var_d)) * 100.0
            dl = d - z_ci * se_d
            dh = d + z_ci * se_d

            sc_pts.append(p_sc)
            sc_ci_l.append(sl)
            sc_ci_h.append(sh)
            py_pts.append(p_py)
            py_ci_l.append(pl)
            py_ci_h.append(ph)
            deltas.append(d)
            delta_ci_l.append(dl)
            delta_ci_h.append(dh)

            if pval < MCNEMAR_ALPHA:
                sig_f.append(f * 100.0)
                sig_sc.append(p_sc)
                sig_py.append(p_py)
                sig_f_d.append(f * 100.0)
                sig_d.append(d)

        sc_pts = np.array(sc_pts)
        sc_ci_l = np.array(sc_ci_l)
        sc_ci_h = np.array(sc_ci_h)
        py_pts = np.array(py_pts)
        py_ci_l = np.array(py_ci_l)
        py_ci_h = np.array(py_ci_h)
        deltas = np.array(deltas)
        delta_ci_l = np.array(delta_ci_l)
        delta_ci_h = np.array(delta_ci_h)

        # Shaded Wilson score confidence intervals for P_CD
        #ax1.fill_between(f_pcts, sc_ci_l, sc_ci_h, color=color, alpha=0.10, zorder=2)
        #ax1.fill_between(f_pcts, py_ci_l, py_ci_h, color=color, alpha=0.06, zorder=1)

        # Top plot: Sensitivity curves
        h_sc, = ax1.plot(f_pcts, sc_pts, color=color, linestyle="-", linewidth=1.4, zorder=4,
                         label=f"{display_name} ({primary_name})")
        h_py, = ax1.plot(f_pcts, py_pts, color=color, linestyle="--", linewidth=1.2, zorder=3,
                         label=f"{display_name} ({secondary_name})")
        handles_sccm.append(h_sc)
        handles_pyccd.append(h_py)

        # Discrete markers plotted strictly where pval < MCNEMAR_ALPHA
        if len(sig_f) > 0:
            ax1.scatter(sig_f, sig_sc, color=color, marker="o", s=18, edgecolors="black", linewidths=0.5, zorder=5)
            ax1.scatter(sig_f, sig_py, color=color, marker="s", s=16, edgecolors="black", linewidths=0.5, zorder=5)

        # Bottom plot: Paired difference curve and confidence band
        #ax2.fill_between(f_pcts, delta_ci_l, delta_ci_h, color=color, alpha=0.08, zorder=2)
        ax2.plot(f_pcts, deltas, color=color, linestyle="-", linewidth=1.3, alpha=0.85, zorder=3, label=display_name)
        if len(sig_f_d) > 0:
            ax2.scatter(sig_f_d, sig_d, color=color, s=16, edgecolors="black", linewidths=0.5, zorder=5)

    # Top plot styling
    ax1.set_ylabel(r"$P_{\mathrm{CD, tgt}}$ (\%)", fontsize=8.0)
    ax1.set_xlim(-2.0, max(f_pcts) + 3.0)
    ax1.set_ylim(-3.0, 105.0)
    ax1.set_yticks(np.arange(0, 101, 20))
    ax1.set_yticklabels([f"{y:.0f}\\%" for y in np.arange(0, 101, 20)], fontsize=6.5)
    ax1.grid(True, linestyle="--", alpha=0.5, color=COLOR_GRID)

    # Order legend: Col 1 = primary, Col 2 = secondary, with entries for McNemar statistically significant marks
    h_sig_sc = plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="black", markerfacecolor=None,
                          markersize=4.0, label=rf"{primary_name} Advantage ($\alpha = {MCNEMAR_ALPHA:.2f}$)")
    h_sig_py = plt.Line2D([0], [0], marker="s", color="w", markeredgecolor="black", markerfacecolor=None,
                          markersize=3.5, label=rf"{secondary_name} Advantage ($\alpha = {MCNEMAR_ALPHA:.2f}$)")
    all_handles = handles_sccm + [h_sig_sc] + handles_pyccd + [h_sig_py]
    all_labels = [h.get_label() for h in all_handles]
    ax1.legend(handles=all_handles, labels=all_labels, loc="lower right", fontsize=4.8, ncol=2, framealpha=0.92,
               borderpad=0.25, labelspacing=0.2, handlelength=1.0, handletextpad=0.3, columnspacing=0.6)


    # Bottom plot styling
    ax2.axhline(0.0, color="black", linestyle="-", linewidth=0.8, zorder=2)
    ax2.axhspan(0.0, 35.0, color="#e6f2ff", alpha=0.45, zorder=0)
    ax2.axhspan(-45.0, 0.0, color="#fff0e6", alpha=0.45, zorder=0)
    ax2.text(100, 25.0, rf"{primary_name} Advantage", fontsize=5.8, color="#004080", fontweight="bold", ha="right", va="center")
    ax2.text(100, -22.0, rf"{secondary_name} Advantage", fontsize=5.8, color="#993300", fontweight="bold", ha="right", va="center")

    ax2.set_xlabel(r"Target Mixture Fraction $f$ (\%)", fontsize=8.0)
    ax2.set_ylabel(r"$\Delta P_{\mathrm{CD, tgt}}$ (\%)", fontsize=8.0)
    #ax2.set_ylim(-45.0, 32.0)
    ax2.set_xticks(np.arange(0, int(max(f_pcts)) + 1, 10))
    ax2.set_xticklabels([f"{x:.0f}\\%" for x in np.arange(0, int(max(f_pcts)) + 1, 10)], fontsize=6.5)
    ax2.set_yticks(np.arange(-40, 31, 20))
    ax2.set_yticklabels([f"{y:+d}\\%" for y in np.arange(-40, 31, 20)], fontsize=6.5)
    ax2.grid(True, linestyle="--", alpha=0.5, color=COLOR_GRID)

    # Legend for bottom plot with entry for McNemar significant marks
    h_sig_d = plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="black", markerfacecolor="white",
                         markersize=4.0, label=rf"McNemar $\alpha = {MCNEMAR_ALPHA:.2f}$")
    handles_ax2, labels_ax2 = ax2.get_legend_handles_labels()
    ax2.legend(handles=handles_ax2 + [h_sig_d], labels=labels_ax2 + [h_sig_d.get_label()],
               loc="lower right", bbox_to_anchor=(0.99, 0.04), fontsize=4.8, ncol=3, framealpha=0.92,
               borderpad=0.25, labelspacing=0.2, handlelength=0.9, handletextpad=0.25, columnspacing=0.5)

    plt.subplots_adjust(top=0.97, bottom=0.10, left=0.12, right=0.97)

    save_base = str(Path(save_path).with_suffix(""))
    plt.savefig(f"{save_base}.png", dpi=300, pad_inches=0, bbox_inches="tight")
    plt.savefig(f"{save_base}.pdf", dpi=600, pad_inches=0, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Land Class McNemar Paired Significance Figure to: {save_base}.png / .pdf")


def plot_material_category_mcnemar_paired_significance(data, save_path):
    """
    Plots stratified change detection sensitivity (SC-CCM on-target vs. USGS Landsat PyCCD)
    on a single upper plot across aggregated material classes established from the TARGET_MATERIALS
    roles (Artificial, Dry Vegetation, Healthy Vegetation, Charred Soil, Cloudy Water), and below
    it at reduced height, the paired sensitivity differences (Delta P_CD).
    Discrete markers are plotted strictly at fractions where the paired difference
    is statistically significant (McNemar test with continuity correction, p < 1 - CONFIDENCE_INTERVAL).
    """
    sc_tab_pixel = data["sc_table"]
    py_tab = data["py_table"]
    fractions = data["fractions"]
    material_groups = data.get("material_groups", MATERIAL_GROUPS)
    primary_name, secondary_name = get_input_labels(data)
    f_pcts = fractions * 100.0

    fig = plt.figure(figsize=(3.5, 3.8))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 1, height_ratios=[2.0, 1.2], hspace=0.22)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    handles_sccm = []
    handles_pyccd = []

    for grp in material_groups:
        grp_name = grp["group"]
        color = CATEGORY_PALETTE.get(grp_name, "#333333")
        display_name = grp_name
        mat_pairs = [(m[0].encode(), m[1].encode()) for m in grp["materials"]]

        m_cat = np.zeros(len(sc_tab_pixel), dtype=bool)
        for mid_b, mname_b in mat_pairs:
            m_cat |= ((sc_tab_pixel["material_id"] == mid_b) & (sc_tab_pixel["material_name"] == mname_b))

        sc_pts, py_pts = [], []
        sig_f, sig_sc, sig_py = [], [], []
        deltas, sig_f_d, sig_d = [], [], []

        for f in fractions:
            m = m_cat & np.isclose(sc_tab_pixel["mixture_fraction"], f)
            x = sc_tab_pixel["break_detected"][m].astype(int)
            y = py_tab["break_detected"][m].astype(int)

            p_sc = float(np.mean(x)) * 100.0
            p_py = float(np.mean(y)) * 100.0
            sc_pts.append(p_sc)
            py_pts.append(p_py)
            d = p_sc - p_py
            deltas.append(d)

            b, c, stat, pval = compute_mcnemar_test(x, y)
            if pval < (1 - CONFIDENCE_INTERVAL):
                sig_f.append(f * 100.0)
                sig_sc.append(p_sc)
                sig_py.append(p_py)
                sig_f_d.append(f * 100.0)
                sig_d.append(d)

        # Top plot: Sensitivity curves
        h_sc, = ax1.plot(f_pcts, sc_pts, color=color, linestyle="-", linewidth=1.4, zorder=3,
                         label=f"{display_name} ({primary_name})")
        h_py, = ax1.plot(f_pcts, py_pts, color=color, linestyle="--", linewidth=1.2, zorder=3,
                         label=f"{display_name} ({secondary_name})")
        handles_sccm.append(h_sc)
        handles_pyccd.append(h_py)

        # Discrete markers plotted strictly where p < (1 - CONFIDENCE_INTERVAL)
        if len(sig_f) > 0:
            ax1.scatter(sig_f, sig_sc, color=color, marker="o", s=18, edgecolors="black", linewidths=0.5, zorder=5)
            ax1.scatter(sig_f, sig_py, color=color, marker="s", s=16, edgecolors="black", linewidths=0.5, zorder=5)

        # Bottom plot: Paired difference curve
        ax2.plot(f_pcts, deltas, color=color, linestyle="-", linewidth=1.3, alpha=0.85, zorder=3, label=display_name)
        if len(sig_f_d) > 0:
            ax2.scatter(sig_f_d, sig_d, color=color, s=16, edgecolors="black", linewidths=0.5, zorder=5)

    # Top plot styling
    ax1.set_ylabel(r"$P_{\mathrm{CD, tgt}}$ (\%)", fontsize=8.0)
    ax1.set_xlim(-2.0, max(f_pcts) + 3.0)
    ax1.set_ylim(-3.0, 105.0)
    ax1.set_yticks(np.arange(0, 101, 20))
    ax1.set_yticklabels([f"{y:.0f}\\%" for y in np.arange(0, 101, 20)], fontsize=6.5)
    ax1.grid(True, linestyle="--", alpha=0.5, color=COLOR_GRID)

    # Order legend: Col 1 = primary, Col 2 = secondary, with entries for McNemar statistically significant marks
    alpha_sig = 1 - CONFIDENCE_INTERVAL
    h_sig_sc = plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="black", markerfacecolor="white",
                          markersize=4.0, label=rf"{primary_name} Advantage ($\alpha = {alpha_sig:.2f}$)")
    h_sig_py = plt.Line2D([0], [0], marker="s", color="w", markeredgecolor="black", markerfacecolor="white",
                          markersize=3.5, label=rf"{secondary_name} Advantage ($\alpha = {alpha_sig:.2f}$)")
    all_handles = handles_sccm + [h_sig_sc] + handles_pyccd + [h_sig_py]
    all_labels = [h.get_label() for h in all_handles]
    ax1.legend(handles=all_handles, labels=all_labels, loc="lower right", fontsize=4.8, ncol=2, framealpha=0.92,
               borderpad=0.25, labelspacing=0.2, handlelength=1.0, handletextpad=0.3, columnspacing=0.6)

    # Bottom plot styling
    ax2.axhline(0.0, color="black", linestyle="-", linewidth=0.8, zorder=2)
    ax2.axhspan(0.0, 35.0, color="#e6f2ff", alpha=0.45, zorder=0)
    ax2.axhspan(-35.0, 0.0, color="#fff0e6", alpha=0.45, zorder=0)
    ax2.text(99.0, 24.0, rf"{primary_name} Advantage ($\alpha = {alpha_sig:.2f}$)", fontsize=5.8, color="#004080", fontweight="bold", ha="right", va="center")
    ax2.text(99.0, -13.0, rf"{secondary_name} Advantage ($\alpha = {alpha_sig:.2f}$)", fontsize=5.8, color="#993300", fontweight="bold", ha="right", va="center")

    ax2.set_xlabel(r"Target Mixture Fraction $f$ (\%)", fontsize=8.0)
    ax2.set_ylabel(r"$\Delta P_{\mathrm{CD, tgt}}$ (\%)", fontsize=8.0)
    #ax2.set_ylim(-35.0, 35.0)
    ax2.set_xticks(np.arange(0, int(max(f_pcts)) + 1, 10))
    ax2.set_xticklabels([f"{x:.0f}\\%" for x in np.arange(0, int(max(f_pcts)) + 1, 10)], fontsize=6.5)
    ax2.set_yticks(np.arange(-30, 31, 10))
    ax2.set_yticklabels([f"{y:+d}\\%" for y in np.arange(-30, 31, 10)], fontsize=6.5)
    ax2.grid(True, linestyle="--", alpha=0.5, color=COLOR_GRID)

    # Legend for bottom plot with entry for McNemar significant marks
    h_sig_d = plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="black", markerfacecolor="white",
                         markersize=4.0, label=rf"McNemar $\alpha = {alpha_sig:.2f}$")
    handles_ax2, labels_ax2 = ax2.get_legend_handles_labels()
    ax2.legend(handles=handles_ax2 + [h_sig_d], labels=labels_ax2 + [h_sig_d.get_label()],
               loc="lower right", bbox_to_anchor=(0.99, 0.04), fontsize=4.8, ncol=3, framealpha=0.92,
               borderpad=0.25, labelspacing=0.2, handlelength=0.9, handletextpad=0.25, columnspacing=0.5)

    plt.subplots_adjust(top=0.97, bottom=0.10, left=0.12, right=0.97)

    save_base = str(Path(save_path).with_suffix(""))
    plt.savefig(f"{save_base}.png", dpi=300, pad_inches=0, bbox_inches="tight")
    plt.savefig(f"{save_base}.pdf", dpi=600, pad_inches=0, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Material Category McNemar Paired Significance Figure to: {save_base}.png / .pdf")


# Maintain backward compatibility alias
plot_material_class_mcnemar_paired_significance = plot_material_category_mcnemar_paired_significance


# ==============================================================================
# FIGURE: STRATA-MATERIAL CLASS SENSITIVITY (2x2 GRID, MCNEMAR SIGNIFICANCE ONLY)
# ==============================================================================
def plot_strata_material_classes_mcnemar_2x2(data, save_path):
    """
    Plots subpixel change detection sensitivity curves (P_CD,tgt vs. mixture fraction f)
    for each material class across the four land-cover strata in a 2x2 small-multiples grid.
    Compares SC-CCM (1x1 on-target center pixel) against USGS Landsat PyCCD.
    Discrete markers are plotted strictly at mixture fractions where the paired difference
    is statistically significant according to the McNemar test with Edwards continuity correction
    (p < MCNEMAR_ALPHA).
    """
    sc_tab_pixel = data["sc_table"]
    py_tab = data["py_table"]
    fractions = data["fractions"]
    patch_ids = data["patch_ids"]
    material_groups = data.get("material_groups", MATERIAL_GROUPS)
    primary_name, secondary_name = get_input_labels(data)
    f_pcts = fractions * 100.0


    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.65), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")

    panel_tags = ["(a) Cultivated", "(b) Forest", "(c) Wetland", "(d) Developed Land"]
    axes_flat = axes.flatten()

    for idx, (ax, pid) in enumerate(zip(axes_flat, patch_ids)):
        for grp in material_groups:
            grp_name = grp["group"]
            color = CATEGORY_PALETTE.get(grp_name, "#333333")
            mat_pairs = [(m[0].encode(), m[1].encode()) for m in grp["materials"]]

            m_cat = np.zeros(len(sc_tab_pixel), dtype=bool)
            for mid_b, mname_b in mat_pairs:
                m_cat |= ((sc_tab_pixel["material_id"] == mid_b) & (sc_tab_pixel["material_name"] == mname_b))
            m_stratum = m_cat & (sc_tab_pixel["patch_id"] == pid.encode())

            sc_pts, py_pts = [], []
            sig_f, sig_sc, sig_py = [], [], []

            for f in fractions:
                m = m_stratum & np.isclose(sc_tab_pixel["mixture_fraction"], f)
                x = sc_tab_pixel["break_detected"][m].astype(int)
                y = py_tab["break_detected"][m].astype(int)

                p_sc = float(np.mean(x)) * 100.0 if len(x) > 0 else 0.0
                p_py = float(np.mean(y)) * 100.0 if len(y) > 0 else 0.0
                sc_pts.append(p_sc)
                py_pts.append(p_py)

                b, c, stat, pval = compute_mcnemar_test(x, y)
                if pval < MCNEMAR_ALPHA:
                    sig_f.append(f * 100.0)
                    sig_sc.append(p_sc)
                    sig_py.append(p_py)

            ax.plot(f_pcts, sc_pts, color=color, linestyle="-", linewidth=1.1, zorder=3)
            ax.plot(f_pcts, py_pts, color=color, linestyle="--", linewidth=0.9, dashes=(3.0, 1.5), zorder=3)

            if len(sig_f) > 0:
                ax.scatter(sig_f, sig_sc, color=color, marker="o", s=13, edgecolors="black", linewidths=0.5, zorder=5)
                ax.scatter(sig_f, sig_py, color=color, marker="s", s=11, edgecolors="black", linewidths=0.5, zorder=5)

        ax.text(0.04, 0.91, panel_tags[idx], transform=ax.transAxes, fontsize=6.2, fontweight="bold",
                zorder=5, bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
        ax.set_xlim(-2, 103)
        ax.set_ylim(-2, 115)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_xticklabels([f"{x:.0f}\\%" for x in np.arange(0, 101, 20)], fontsize=5.5)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_yticklabels([f"{y:.0f}\\%" for y in np.arange(0, 101, 20)], fontsize=5.5)
        ax.grid(True, linestyle="--", alpha=0.45, color=COLOR_GRID, zorder=0)

    # Left column y-labels
    axes[0, 0].set_ylabel(r"$P_{\mathrm{CD, tgt}}$ (\%)", fontsize=7.2)
    axes[1, 0].set_ylabel(r"$P_{\mathrm{CD, tgt}}$ (\%)", fontsize=7.2)

    # Bottom row x-labels
    axes[1, 0].set_xlabel(r"Target Abundance $f$ (\%)", fontsize=7.0)
    axes[1, 1].set_xlabel(r"Target Abundance $f$ (\%)", fontsize=7.0)

    # Build structured legend handles: 4 columns x 2 rows
    alpha_str = rf"{MCNEMAR_ALPHA:.2f}"
    mat_handles = [
        mlines.Line2D([0], [0], color=CATEGORY_PALETTE.get(g["group"], "#333333"),
                      linestyle="-", linewidth=1.2, label=g["group"])
        for g in material_groups
    ]
    style_handles = [
        mlines.Line2D([0], [0], color="#222222", linestyle="-", linewidth=1.1, label=primary_name),
        mlines.Line2D([0], [0], color="#222222", linestyle="--", linewidth=1.0, dashes=(3.0, 1.5), label=secondary_name),
        mlines.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="black",
                      markeredgewidth=0.5, markersize=3.4, label=rf"{primary_name} Advantage ($p < {alpha_str}$)"),
        mlines.Line2D([0], [0], marker="s", color="w", markerfacecolor="white", markeredgecolor="black",
                      markeredgewidth=0.5, markersize=3.2, label=rf"{secondary_name} Advantage ($p < {alpha_str}$)")
    ]

    n_cols = max(len(mat_handles), len(style_handles))
    interleaved_handles = []
    for c_idx in range(n_cols):
        if c_idx < len(mat_handles):
            interleaved_handles.append(mat_handles[c_idx])
        if c_idx < len(style_handles):
            interleaved_handles.append(style_handles[c_idx])

    fig.legend(handles=interleaved_handles, loc="lower center", bbox_to_anchor=(0.50, 0.03),
               fontsize=4.4, ncol=n_cols, framealpha=0.92)

               

    plt.subplots_adjust(top=0.97, bottom=0.17, left=0.13, right=0.98, hspace=0.05, wspace=0.09)

    save_base = str(Path(save_path).with_suffix(""))
    plt.savefig(f"{save_base}.png", dpi=300, pad_inches=0, bbox_inches="tight")
    plt.savefig(f"{save_base}.pdf", dpi=600, pad_inches=0, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Strata Material Classes McNemar (2x2) Figure to: {save_base}.png / .pdf")


# Aliases
plot_material_classes_strata_2x2 = plot_strata_material_classes_mcnemar_2x2
plot_stratified_material_mcnemar_2x2 = plot_strata_material_classes_mcnemar_2x2


# ==============================================================================
# FIGURES: SC-CCM SPATIAL SUPPORT EVALUATION (TARGET 1x1 vs. NEIGHBORHOOD 3x3)
# ==============================================================================
def plot_sccm_spatial_support_facets(data, save_path):
    """
    Plots SC-CCM change detection sensitivity comparing 3x3 spatial cluster (P_CD,nbh)
    vs. 1x1 on-target center pixel (P_CD,tgt) across the four land-cover strata
    as a compact 2x2 small-multiples grid formatted for single-column IEEE manuscript placement.
    """
    sc_pixel = data["sc_table"]
    sc_clust = data.get("sc_table_cluster", sc_pixel)
    fractions = data["fractions"]
    patch_ids = data["patch_ids"]
    f_pcts = fractions * 100.0

    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.4), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")

    panel_tags = ["(a) Cultivated", "(b) Forest", "(c) Wetland", "(d) Developed Land"]
    axes_flat = axes.flatten()

    for idx, (ax, pid) in enumerate(zip(axes_flat, patch_ids)):
        color = STRATA_PALETTE.get(pid, "#333333")

        p_tgt, p_nbh = [], []
        for f in fractions:
            m = (sc_pixel["patch_id"] == pid.encode()) & np.isclose(sc_pixel["mixture_fraction"], f)
            p_tgt.append(float(np.mean(sc_pixel["break_detected"][m])) * 100.0)
            p_nbh.append(float(np.mean(sc_clust["break_detected"][m])) * 100.0)

        p_tgt = np.array(p_tgt)
        p_nbh = np.array(p_nbh)

        # Plot curves
        ax.plot(f_pcts, p_nbh, color=color, linestyle="-", linewidth=1.3,
                markersize=2.8, zorder=3)
        ax.plot(f_pcts, p_tgt, color=color, linestyle="--", linewidth=1.1,
                markerfacecolor="white", markeredgecolor=color, markeredgewidth=0.8,
                markersize=2.8, zorder=3)

        # Shaded spatial dispersion gain
        ax.fill_between(f_pcts, p_tgt, p_nbh, color=color, alpha=0.20, zorder=2)


        # Internal panel label to eliminate external margin
        ax.text(0.04, 0.91, panel_tags[idx], transform=ax.transAxes, fontsize=6.2, fontweight="bold",
                zorder=5, bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))

        ax.set_xlim(-2, 103)
        ax.set_ylim(-2, 105)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_xticklabels([f"{x:.0f}\\%" for x in np.arange(0, 101, 20)], fontsize=5.5)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_yticklabels([f"{y:.0f}\\%" for y in np.arange(0, 101, 20)], fontsize=5.5)
        ax.grid(True, linestyle="--", alpha=0.45, color=COLOR_GRID, zorder=0)

    # Left column y-labels
    axes[0, 0].set_ylabel(r"$P_{\mathrm{CD}}$ (\%)", fontsize=7.2)
    axes[1, 0].set_ylabel(r"$P_{\mathrm{CD}}$ (\%)", fontsize=7.2)

    # Bottom row x-labels
    axes[1, 0].set_xlabel(r"Target Abundance $f$ (\%)", fontsize=7.0)
    axes[1, 1].set_xlabel(r"Target Abundance $f$ (\%)", fontsize=7.0)

    # Global neutral legend handles (neutral dark charcoal so it unambiguously applies to all 4 strata)
    neutral_handles = [
        plt.Line2D([0], [0], color="black", linestyle="-", linewidth=1.2,
                   label=r"$3\times 3$ Neighborhood ($P_{\mathrm{CD, nbh}}$)"),
        plt.Line2D([0], [0], color="black", linestyle="--", linewidth=1.1, dashes=(3.0, 1.5),
                   label=r"$1\times 1$ Center Target ($P_{\mathrm{CD, tgt}}$)"),
        mpatches.Patch(facecolor="#666666", alpha=0.25, edgecolor="none",
                       label=r"Spatial Gain ($\Delta P_{\mathrm{CD}}$)")
    ]

    fig.legend(handles=neutral_handles, loc="lower center", bbox_to_anchor=(0.51, 0.008),
               ncol=3, fontsize=5.0, columnspacing=0.55, handlelength=2.4, handletextpad=0.22,
               borderpad=0.2, framealpha=0.92)

    plt.subplots_adjust(top=0.97, bottom=0.15, left=0.13, right=0.98, hspace=0.14, wspace=0.11)

    save_base = str(Path(save_path).with_suffix(""))
    plt.savefig(f"{save_base}.png", dpi=300, pad_inches=0, bbox_inches="tight")
    plt.savefig(f"{save_base}.pdf", dpi=600, pad_inches=0, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved SC-CCM Spatial Support Facets (2x2) Figure to: {save_base}.png / .pdf")


# Maintain alias
plot_sccm_spatial_support_2x2 = plot_sccm_spatial_support_facets


def plot_sccm_spatial_support_stacked(data, save_path):
    """
    Plots SC-CCM change detection sensitivity comparing 3x3 spatial cluster (P_CD,nbh)
    vs. 1x1 on-target center pixel (P_CD,tgt) on a two-panel stacked figure:
      Upper panel (a): Absolute sensitivity curves with Wilson score confidence intervals.
      Lower panel (b): Spatial gain (Delta P_spatial = P_CD,nbh - P_CD,tgt) across target mixture fraction f
    """
    sc_pixel = data["sc_table"]
    sc_clust = data.get("sc_table_cluster", sc_pixel)
    fractions = data["fractions"]
    patch_ids = data["patch_ids"]
    f_pcts = fractions * 100.0

    fig = plt.figure()
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1.1], hspace=0.18)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    handles_nbh = []
    handles_tgt = []

    n_strata = len(patch_ids)
    x_offsets = np.linspace(-0.6, 0.6, 2 * n_strata)

    for idx, pid in enumerate(patch_ids):
        color = STRATA_PALETTE.get(pid, "#333333")
        display_name = STRATA_DISPLAY.get(pid, pid.title())

        nbh_pts, nbh_l, nbh_h = [], [], []
        tgt_pts, tgt_l, tgt_h = [], [], []
        deltas = []

        for f in fractions:
            m = (sc_pixel["patch_id"] == pid.encode()) & np.isclose(sc_pixel["mixture_fraction"], f)

            # Target 1x1
            k_t = int(np.sum(sc_pixel["break_detected"][m]))
            n_t = len(sc_pixel["break_detected"][m])
            p_t, tl, th = compute_binomial_ci(k_t, n_t, confidence=CONFIDENCE_INTERVAL, method="wilson")
            tgt_pts.append(p_t)
            tgt_l.append(tl)
            tgt_h.append(th)

            # Neighborhood 3x3
            k_n = int(np.sum(sc_clust["break_detected"][m]))
            n_n = len(sc_clust["break_detected"][m])
            p_n, nl, nh = compute_binomial_ci(k_n, n_n, confidence=CONFIDENCE_INTERVAL, method="wilson")
            nbh_pts.append(p_n)
            nbh_l.append(nl)
            nbh_h.append(nh)

            deltas.append(p_n - p_t)

        nbh_pts = np.array(nbh_pts)
        tgt_pts = np.array(tgt_pts)
        deltas = np.array(deltas)

        x_nbh = f_pcts + x_offsets[2 * idx]
        x_tgt = f_pcts + x_offsets[2 * idx + 1]

        # Error bars for upper panel
        ax1.errorbar(x_nbh, nbh_pts,
                     yerr=[np.maximum(0.0, nbh_pts - np.array(nbh_l)), np.maximum(0.0, np.array(nbh_h) - nbh_pts)],
                     fmt="none", ecolor=color, elinewidth=1.0, capsize=2.0, capthick=0.8, alpha=0.75, zorder=3)
        ax1.errorbar(x_tgt, tgt_pts,
                     yerr=[np.maximum(0.0, tgt_pts - np.array(tgt_l)), np.maximum(0.0, np.array(tgt_h) - tgt_pts)],
                     fmt="none", ecolor=color, elinewidth=1.0, capsize=2.0, capthick=0.8, alpha=0.75, zorder=2)

        # Sensitivity curves
        h_n, = ax1.plot(x_nbh, nbh_pts, color=color, linestyle="-", linewidth=2.0,
                        markersize=5.0, zorder=5, label=f"{display_name} ($3\\times 3$ Cluster)")
        h_t, = ax1.plot(x_tgt, tgt_pts, color=color, linestyle="--", linewidth=1.6,
                        markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.2,
                        markersize=4.5, zorder=4, label=f"{display_name} ($1\\times 1$ Center)")
        handles_nbh.append(h_n)
        handles_tgt.append(h_t)

        # Bottom plot: spatial gain delta curve
        ax2.plot(f_pcts, deltas, color=color, linestyle="-", linewidth=1.8, marker="o", markersize=4.0,
                 alpha=0.9, zorder=3, label=display_name)

    # Upper plot styling
    ax1.text(0.015, 0.93, "(a)", transform=ax1.transAxes, fontsize=11.0, fontweight="bold")
    ax1.set_ylabel(r"Detection Sensitivity $P_{\mathrm{CD}}$ (%)", fontsize=10.5)
    ax1.set_xlim(-2.0, 103.0)
    ax1.set_ylim(-3.0, 105.0)
    ax1.set_yticks(np.arange(0, 101, 20))
    ax1.set_yticklabels([f"{y:.0f}%" for y in np.arange(0, 101, 20)], fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.5, color=COLOR_GRID)

    all_handles = handles_nbh + handles_tgt
    all_labels = [h.get_label() for h in all_handles]
    ax1.legend(handles=all_handles, labels=all_labels, loc="lower right", fontsize=8.0, ncol=2, framealpha=0.92)

    # Lower plot styling
    ax2.text(0.015, 0.86, "(b)", transform=ax2.transAxes, fontsize=11.0, fontweight="bold")
    ax2.axhline(0.0, color="black", linestyle="-", linewidth=1.1, zorder=2)

    ax2.set_xlabel(r"Target Mixture Fraction $f$ (%)", fontsize=10.0)
    ax2.set_ylabel(r"$\Delta P_{\mathrm{spatial}}$ (%)", fontsize=10.5)
    ax2.set_xlim(-2.0, 103.0)
    ax2.set_ylim(0.0, 25.0)
    ax2.set_xticks(np.arange(0, 101, 10))
    ax2.set_xticklabels([f"{x:.0f}%" for x in np.arange(0, 101, 10)], fontsize=9)
    ax2.set_yticks(np.arange(0, 26, 5))
    ax2.set_yticklabels([f"{y:.0f}%" for y in np.arange(0, 26, 5)], fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.5, color=COLOR_GRID)

    ax2.legend(loc="upper right", fontsize=8.0, ncol=2, framealpha=0.92)

    plt.subplots_adjust(top=0.97, bottom=0.08, left=0.09, right=0.97)

    save_base = str(Path(save_path).with_suffix(""))
    plt.savefig(f"{save_base}.png", dpi=300, pad_inches=0, bbox_inches="tight")
    plt.savefig(f"{save_base}.pdf", dpi=600, pad_inches=0, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved SC-CCM Spatial Support Stacked Figure to: {save_base}.png / .pdf")


# ==============================================================================
# REPORTING: SUBPIXEL CHANGE DETECTION SENSITIVITY TABLES
# ==============================================================================
def print_and_export_subpixel_sensitivity_tables(data, out_dir, alpha=(1-CONFIDENCE_INTERVAL), fractions=(0.2, 0.4, 0.6, 0.8)):
    """
    Computes and formats Subpixel Change Detection Sensitivity P_CD(f) at reference abundance fractions:
      e.g. f in [0.20, 0.40, 0.60, 0.80] (20%, 40%, 60%, 80% target abundance)
    Evaluates on-target SC-CCM (P_CD,tgt) vs. USGS Landsat PyCCD on identical center pixels.
    Identifies statistically significant differences via paired McNemar tests with Edwards continuity correction.
    Bolds percentages where differences are statistically significant (p < alpha).
    Exports structured tables for publication in IEEE JSTARS without multi-row confidence interval brackets.
    """
    sc_tab_pixel = data["sc_table"]
    sc_tab_clust = data.get("sc_table_cluster", sc_tab_pixel)
    py_tab = data["py_table"]
    patch_ids = data["patch_ids"]
    patch_names = data["patch_names"]
    primary_name, secondary_name = get_input_labels(data)
    if fractions is None:
        fractions = [0.2, 0.4, 0.6, 0.8]
    else:
        fractions = list(fractions)

    def compute_reference_sensitivities(sc_c_sub, sc_p_sub, py_sub):
        res = {}
        for f in fractions:
            sc_c_f = sc_c_sub[np.isclose(sc_c_sub["mixture_fraction"], f)]
            sc_p_f = sc_p_sub[np.isclose(sc_p_sub["mixture_fraction"], f)]
            py_f = py_sub[np.isclose(py_sub["mixture_fraction"], f)]

            xc = sc_c_f["break_detected"].astype(int)
            xp = sc_p_f["break_detected"].astype(int)
            yp = py_f["break_detected"].astype(int)

            n_c = len(xc)
            k_c = int(np.sum(xc)) if n_c > 0 else 0
            p_c, c_l, c_h = compute_binomial_ci(k_c, n_c, confidence=CONFIDENCE_INTERVAL, method="wilson")

            n_p = len(xp)
            k_p = int(np.sum(xp)) if n_p > 0 else 0
            p_p, p_l, p_h = compute_binomial_ci(k_p, n_p, confidence=CONFIDENCE_INTERVAL, method="wilson")

            n_py = len(yp)
            k_py = int(np.sum(yp)) if n_py > 0 else 0
            p_py, py_l, py_h = compute_binomial_ci(k_py, n_py, confidence=CONFIDENCE_INTERVAL, method="wilson")

            # Paired McNemar tests with Edwards continuity correction against PyCCD
            _, _, _, pval_c_py = compute_mcnemar_test(xc, yp)
            _, _, _, pval_p_py = compute_mcnemar_test(xp, yp)

            bold_c = bool((pval_c_py < alpha) and (p_c > p_py))
            bold_p = bool((pval_p_py < alpha) and (p_p > p_py))
            bold_py = bool((pval_p_py < alpha) and (p_py > p_p))

            diff = p_p - p_py
            res[f] = {
                "c": (p_c, c_l, c_h, bold_c),
                "p": (p_p, p_l, p_h, bold_p),
                "py": (p_py, py_l, py_h, bold_py),
                "diff": diff,
                "pval_c": pval_c_py,
                "pval_p": pval_p_py,
            }
        return res

    print("\n" + "=" * 125)
    print(f"SUBPIXEL CHANGE DETECTION SENSITIVITY REPORTING: {primary_name} (P_CD,tgt) vs. {secondary_name}")
    print(f"Confidence Intervals: {int(CONFIDENCE_INTERVAL * 100)}% Wilson Score Interval (stored in res dict)")
    print(f"Statistical Significance: Paired McNemar test (alpha = {alpha:.2f}, Edwards continuity correction)")
    print("Reference Target Abundance Fractions:")
    for f in fractions:
        print(f"  f = {f:.2f} ({int(round(f * 100))}% target abundance)")
    print("=" * 125)

    def _fmt_term(item):
        p = item[0]
        sig = "*" if (len(item) > 3 and item[3]) else " "
        return f"{p:5.1f}%{sig}"

    # 1. Land-Cover Strata
    print("\n[TABLE 1: Land Cover Class SUBPIXEL SENSITIVITY]")
    col_width = 22
    header_cols = [f"{'P_CD,tgt(f=' + f'{f:.2f}' + ')':<{col_width}}" for f in fractions]
    header = f"{'Land-Cover Class':<18} | " + " | ".join(header_cols)
    subhead_cols = [f"{primary_name[:10]:<10} {secondary_name[:10]:<10}" for _ in fractions]
    subhead = f"{'':<18} | " + " | ".join(subhead_cols)
    print(header)
    print(subhead)
    print("-" * len(subhead))

    strata_labels = STRATA_DISPLAY

    strata_rows = []
    for pid in patch_ids:
        label = strata_labels.get(pid, pid.title())
        sc_c_p = sc_tab_clust[sc_tab_clust["patch_id"] == pid.encode()]
        sc_p_p = sc_tab_pixel[sc_tab_pixel["patch_id"] == pid.encode()]
        py_p = py_tab[py_tab["patch_id"] == pid.encode()]
        st = compute_reference_sensitivities(sc_c_p, sc_p_p, py_p)
        strata_rows.append((label, st))
        row_str = f"{label:<18} | " + "  | ".join([f"{_fmt_term(st[f]['p'])}  {_fmt_term(st[f]['py'])}" for f in fractions])
        print(row_str)

    st_all = compute_reference_sensitivities(sc_tab_clust, sc_tab_pixel, py_tab)
    print("-" * len(subhead))
    first_f = fractions[0] if len(fractions) > 0 else 0.2
    grand_n = len(sc_tab_pixel[np.isclose(sc_tab_pixel["mixture_fraction"], first_f)]) if np.any(np.isclose(sc_tab_pixel["mixture_fraction"], first_f)) else len(sc_tab_pixel) // max(len(data["fractions"]), 1)
    overall_str = f"{'Overall (N=' + str(grand_n) + ')':<18} | " + "  | ".join([f"{_fmt_term(st_all[f]['p'])}  {_fmt_term(st_all[f]['py'])}" for f in fractions])
    print(overall_str)

    # 2. Material Categories
    print("\n[TABLE 2: TARGET MATERIAL CATEGORIES SUBPIXEL SENSITIVITY]")
    header_mat = f"{'Thematic Category':<18} | " + " | ".join(header_cols)
    print(header_mat)
    print(subhead)
    print("-" * len(subhead))

    material_groups = data.get("material_groups", MATERIAL_GROUPS)

    cat_rows = []
    for grp in material_groups:
        gname = grp["group"]
        mat_pairs = [(m[0].encode(), m[1].encode()) for m in grp["materials"]]
        sc_c_mask = np.zeros(len(sc_tab_clust), dtype=bool)
        sc_p_mask = np.zeros(len(sc_tab_pixel), dtype=bool)
        py_mask = np.zeros(len(py_tab), dtype=bool)
        for mid_b, mname_b in mat_pairs:
            sc_c_mask |= ((sc_tab_clust["material_id"] == mid_b) & (sc_tab_clust["material_name"] == mname_b))
            sc_p_mask |= ((sc_tab_pixel["material_id"] == mid_b) & (sc_tab_pixel["material_name"] == mname_b))
            py_mask |= ((py_tab["material_id"] == mid_b) & (py_tab["material_name"] == mname_b))

        sc_c_m = sc_tab_clust[sc_c_mask]
        sc_p_m = sc_tab_pixel[sc_p_mask]
        py_m = py_tab[py_mask]
        st = compute_reference_sensitivities(sc_c_m, sc_p_m, py_m)
        cat_rows.append((gname, st))
        row_str = f"{gname:<18} | " + "  | ".join([f"{_fmt_term(st[f]['p'])}  {_fmt_term(st[f]['py'])}" for f in fractions])
        print(row_str)

    # 3. Export LaTeX Table
    # Export to table_subpixel_change_detection_sensitivity.tex and table_milestone_subpixel_recall.tex
    export_filenames = [
        "table_subpixel_change_detection_sensitivity.tex",
        "table_milestone_subpixel_recall.tex",
    ]

    def _format_cell(val_tuple, is_bold=None):
        p = val_tuple[0]
        bold = val_tuple[3] if (len(val_tuple) > 3 and is_bold is None) else (is_bold if is_bold is not None else False)
        if bold:
            return f"\\textbf{{{p:.1f}\\%}}"
        else:
            return f"{p:.1f}\\%"

    p_tex = _tex_escape(primary_name)
    s_tex = _tex_escape(secondary_name)
    col_spec = "l " + " ".join(["cc"] * len(fractions))
    multicol_headers = " & ".join([f"\\multicolumn{{2}}{{c}}{{$P_{{\\mathrm{{CD, tgt}}}}(f = {f:.2f})$}}" for f in fractions])
    cline_strs = " ".join([f"\\cline{{{2*i+2}-{2*i+3}}}" for i in range(len(fractions))])
    method_headers = " & ".join([f"{p_tex} & {s_tex}"] * len(fractions))
    empty_cells = " & ".join([""] * (2 * len(fractions)))

    latex_content = [
        "\\begin{table*}[!t]\n",
        "\\centering\n",
        f"\\caption{{Subpixel Change Detection Sensitivity ($P_{{\\mathrm{{CD, tgt}}}}$) at Selected Abundance Fractions Across Land Cover Class and Material Categories for {p_tex} vs. {s_tex}. Bold values indicate statistically significant differences ($\\alpha = "+f"{alpha:.2f}"+"$).}}\n",
        "\\label{tab_subpixel_sensitivity}\n",
        "\\setlength{\\tabcolsep}{6pt}\n",
        "\\renewcommand{\\arraystretch}{1.2}\n",
        f"\\begin{{tabular}}{{{col_spec}}}\n",
        "\\hline\\hline\n",
        f"& {multicol_headers} \\\\\n",
        f"{cline_strs}\n",
        f"Class Aggregated & {method_headers} \\\\\n",
        "\\hline\n",
        f"\\textit{{Land Cover Class}} & {empty_cells} \\\\\n" if empty_cells else "\\textit{Land Cover Class} \\\\\n",
    ]

    for gname, st in cat_rows:
        gname_tex = gname.replace("&", r"\&")
        cells = " & ".join([f"{_format_cell(st[f]['p'])} & {_format_cell(st[f]['py'])}" for f in fractions])
        row_str = f"\\quad {gname_tex} & {cells} \\\\\n"
        latex_content.append(row_str)
    
    latex_content.append("\\hline\n")
    latex_content.append(f"\\textit{{Target Material Class}} & {empty_cells} \\\\\n" if empty_cells else "\\textit{Target Material Class} \\\\\n")

    for pname, st in strata_rows:
        cells = " & ".join([f"{_format_cell(st[f]['p'])} & {_format_cell(st[f]['py'])}" for f in fractions])
        row_str = f"\\quad {pname} & {cells} \\\\\n"
        latex_content.append(row_str)

    overall_cells = " & ".join([f"{_format_cell(st_all[f]['p'])} & {_format_cell(st_all[f]['py'])}" for f in fractions])
    overall_row = f"\\quad \\textbf{{Overall Combined ($N={grand_n}$)}} & {overall_cells} \\\\\n"
    latex_content.append("\\hline\n")
    latex_content.append(overall_row)

    latex_content.append("\\hline\\hline\n")
    latex_content.append("\\end{tabular}\n")
    latex_content.append("\\end{table*}\n")

    full_tex = "".join(latex_content)
    for fname in export_filenames:
        target_path = os.path.join(out_dir, fname)
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(full_tex)
        print(f"Saved LaTeX Subpixel Change Detection Sensitivity Table to: {target_path}")

# Maintain backward compatibility alias
print_and_export_milestone_tables = print_and_export_subpixel_sensitivity_tables


def print_and_export_target_materials_table(data, out_dir):
    """
    Prints the target materials and their thematic categories to the terminal console
    and exports publication-quality LaTeX tables (.tex) to the media directory.
    Exports:
      - table_target_materials.tex (double-column description IEEE table* format)
      - table_target_materials_and_categories.tex (alias for convenient reference)
      - table_target_materials_wide.tex (alias for convenient reference)
    """
    material_groups = data.get("material_groups", MATERIAL_GROUPS)

    # 1. Print formatted ASCII table to terminal console (omitting raw identifier)
    print("\n" + "=" * 80)
    print("TARGET ENDMEMBER MATERIALS (USGS splib07a)")
    print("=" * 80)
    print(f"{'Thematic Category':<22} | {'USGS splib07 Description':<50}")
    print("-" * 80)
    total_materials = 0
    for grp in material_groups:
        cat_name = grp["group"]
        for idx, (m_id, m_name) in enumerate(grp["materials"]):
            cat_display = cat_name if idx == 0 else ""
            print(f"{cat_display:<22} | {m_name:<50}")
            total_materials += 1
        print("-" * 80)
    print(f"Total Target Materials: {total_materials} across {len(material_groups)} thematic categories.")
    print("=" * 80)

    # 2. Build Single IEEE Column Width Table with 2 Internal Description Columns
    latex_2col_desc = [
        "% IEEE JSTARS Table: Target Materials and Thematic Categories (1 IEEE Column Width, 2 Columns Internally)\n",
        "\\begin{table}[!t]\n",
        "\\centering\n",
        "\\caption{Endmember Materials Selected from the USGS Spectral Library (splib07a) for Subpixel Implanted Target Benchmarking.}\n",
        "\\label{tab_target_materials}\n",
        "\\setlength{\\tabcolsep}{2.5pt}\n",
        "\\renewcommand{\\arraystretch}{1.1}\n",
        "\\footnotesize\n",
        "\\begin{tabular}{ll}\n",
        "\\hline\\hline\n",
    ]

    for grp in material_groups:
        cat_name = grp["group"]
        mats = grp["materials"]
        n_mats = len(mats)
        cat_header = f"{cat_name} Materials ($n={n_mats}$)" if cat_name == "Artificial" else f"{cat_name} ($n={n_mats}$)"
        latex_2col_desc.append(f"\\multicolumn{{2}}{{l}}{{\\textit{{{cat_header}}}}} \\\\\n")
        latex_2col_desc.append("\\hline\n")

        # Pair materials into two columns
        for idx in range(0, n_mats, 2):
            m1_name = mats[idx][1].replace("_", r"\_")
            m2_name = mats[idx + 1][1].replace("_", r"\_") if (idx + 1 < n_mats) else ""
            latex_2col_desc.append(f"{m1_name} & {m2_name} \\\\\n")
        latex_2col_desc.append("\\hline\\hline\n")

    latex_2col_desc.append("\\end{tabular}\n")
    latex_2col_desc.append("\\end{table}\n")

    # Write files
    desc_tex_str = "".join(latex_2col_desc)

    primary_path = os.path.join(out_dir, "table_target_materials.tex")
    with open(primary_path, "w", encoding="utf-8") as f:
        f.write(desc_tex_str)
    print(f"Saved LaTeX Target Materials Table (Double-Column Description) to: {primary_path}")

    alias_path = os.path.join(out_dir, "table_target_materials_and_categories.tex")
    with open(alias_path, "w", encoding="utf-8") as f:
        f.write(desc_tex_str)
    print(f"Saved LaTeX Target Materials Table Alias to: {alias_path}")

    wide_path = os.path.join(out_dir, "table_target_materials_wide.tex")
    with open(wide_path, "w", encoding="utf-8") as f:
        f.write(desc_tex_str)
    print(f"Saved LaTeX Target Materials Table Wide to: {wide_path}")


def print_and_export_multiple_breaks_summary(data, out_dir):
    """
    Summarizes single vs. multiple post-implant break segment behavior for SC-CCM and USGS PyCCD,
    printing quantitative metrics to the terminal and exporting a LaTeX table.
    """
    sc_table = data["sc_table"]
    py_table = data["py_table"]
    sc_segments = data.get("sc_segments")
    py_segments = data.get("py_segments")

    patch_ids = data["patch_ids"]
    patch_names = data["patch_names"]
    primary_name, secondary_name = get_input_labels(data)

    has_multi_col = ("has_multiple_post_breaks" in sc_table.dtype.names)
    if not has_multi_col:
        print("\nNote: Multi-break columns not present in results table. Skipping multi-break summary.")
        return

    print("\n" + "=" * 115)
    print("TEMPORAL BREAK SEGMENTS AND POST-IMPLANT MULTIPLICITY ANALYSIS")
    print("=" * 115)
    print(f"{'Stratum / Class':<22} | {'Algorithm':<8} | {'P_CD (%)':<10} | {'1 Break (%)':<12} | {'2+ Breaks (%)':<14} | {'Med Lat (d)':<12} | {'Med Conf Lat (d)'}")
    print("-" * 115)

    summary_rows = []

    def _summarize_slice(sc_sub, py_sub, label):
        n_tot = len(sc_sub)
        # SC-CCM
        sc_det = np.sum(sc_sub["break_detected"])
        sc_det_pct = (sc_det / n_tot) * 100.0 if n_tot > 0 else 0.0
        sc_single = np.sum(sc_sub["break_detected"] & (sc_sub["post_onset_breaks"] == 1))
        sc_single_pct = (sc_single / n_tot) * 100.0 if n_tot > 0 else 0.0
        sc_multi = np.sum(sc_sub["has_multiple_post_breaks"])
        sc_multi_pct = (sc_multi / n_tot) * 100.0 if n_tot > 0 else 0.0
        sc_lats = sc_sub["latency_days"][sc_sub["break_detected"]]
        sc_med_lat = float(np.median(sc_lats)) if len(sc_lats) > 0 else np.nan
        sc_clats = sc_sub["confirmation_latency_days"][sc_sub["break_detected"]]
        sc_med_clat = float(np.median(sc_clats)) if len(sc_clats) > 0 else np.nan

        # PyCCD
        py_det = np.sum(py_sub["break_detected"])
        py_det_pct = (py_det / n_tot) * 100.0 if n_tot > 0 else 0.0
        py_single = np.sum(py_sub["break_detected"] & (py_sub["post_onset_breaks"] == 1))
        py_single_pct = (py_single / n_tot) * 100.0 if n_tot > 0 else 0.0
        py_multi = np.sum(py_sub["has_multiple_post_breaks"])
        py_multi_pct = (py_multi / n_tot) * 100.0 if n_tot > 0 else 0.0
        py_lats = py_sub["latency_days"][py_sub["break_detected"]]
        py_med_lat = float(np.median(py_lats)) if len(py_lats) > 0 else np.nan
        py_clats = py_sub["confirmation_latency_days"][py_sub["break_detected"]]
        py_med_clat = float(np.median(py_clats)) if len(py_clats) > 0 else np.nan

        print(f"{label:<22} | {primary_name:<18} | {sc_det_pct:6.1f}%    | {sc_single_pct:6.1f}%      | {sc_multi_pct:6.1f}%        | {sc_med_lat:6.1f} d      | {sc_med_clat:6.1f} d")
        print(f"{'':<22} | {secondary_name:<18} | {py_det_pct:6.1f}%    | {py_single_pct:6.1f}%      | {py_multi_pct:6.1f}%        | {py_med_lat:6.1f} d      | {py_med_clat:6.1f} d")
        print("-" * 115)

        return {
            "label": label,
            "sc_det": sc_det_pct, "sc_single": sc_single_pct, "sc_multi": sc_multi_pct, "sc_lat": sc_med_lat, "sc_clat": sc_med_clat,
            "py_det": py_det_pct, "py_single": py_single_pct, "py_multi": py_multi_pct, "py_lat": py_med_lat, "py_clat": py_med_clat,
        }

    for p_id in patch_ids:
        disp_name = STRATA_DISPLAY.get(p_id, p_id)
        sc_sub = sc_table[sc_table["patch_id"] == p_id.encode()]
        py_sub = py_table[py_table["patch_id"] == p_id.encode()]
        summary_rows.append(_summarize_slice(sc_sub, py_sub, disp_name))

    # Overall Aggregate
    all_summary = _summarize_slice(sc_table, py_table, "Overall Combined")
    summary_rows.append(all_summary)

    # Segment model statistics if available
    if sc_segments is not None and len(sc_segments) > 0:
        print(f"\nRecorded Segment Models in HDF5:")
        print(f"  SC-CCM Segments: {len(sc_segments)} total models (mean {len(sc_segments)/len(sc_table):.2f} segments/instance)")
        if py_segments is not None and len(py_segments) > 0:
            print(f"  USGS PyCCD Segments: {len(py_segments)} total models (mean {len(py_segments)/len(py_table):.2f} segments/instance)")

    # Build LaTeX Table
    p_tex = _tex_escape(primary_name)
    s_tex = _tex_escape(secondary_name)
    tex_lines = [
        "% IEEE JSTARS Table: Temporal Break Multiplicity and Latency\n",
        "\\begin{table*}[!t]\n",
        "\\centering\n",
        "\\caption{Post-Implantation Break Multiplicity and Latency Comparison Across Land-Cover Strata.}\n",
        "\\label{tab_break_multiplicity}\n",
        "\\setlength{\\tabcolsep}{5pt}\n",
        "\\renewcommand{\\arraystretch}{1.15}\n",
        "\\footnotesize\n",
        "\\begin{tabular}{l cccc cccc}\n",
        "\\hline\\hline\n",
        f"& \\multicolumn{{4}}{{c}}{{\\textbf{{{p_tex}}}}} & \\multicolumn{{4}}{{c}}{{\\textbf{{{s_tex}}}}} \\\\\n",
        "\\cline{2-5} \\cline{6-9}\n",
        "Land-Cover Stratum & $P_{\\mathrm{CD}}$ (\\%) & 1 Break (\\%) & $\\ge 2$ Breaks (\\%) & Latency (d) & $P_{\\mathrm{CD}}$ (\\%) & 1 Break (\\%) & $\\ge 2$ Breaks (\\%) & Latency (d) \\\\\n",
        "\\hline\n",
    ]

    for row in summary_rows:
        lbl = row["label"]
        prefix = "\\textbf{" if "Overall" in lbl else ""
        suffix = "}" if "Overall" in lbl else ""
        if "Overall" in lbl:
            tex_lines.append("\\hline\n")
        sc_lat_str = f"{row['sc_lat']:.1f}" if not np.isnan(row['sc_lat']) else "--"
        py_lat_str = f"{row['py_lat']:.1f}" if not np.isnan(row['py_lat']) else "--"
        tex_lines.append(
            f"{prefix}{lbl}{suffix} & "
            f"{row['sc_det']:.1f} & {row['sc_single']:.1f} & {row['sc_multi']:.1f} & {sc_lat_str} & "
            f"{row['py_det']:.1f} & {row['py_single']:.1f} & {row['py_multi']:.1f} & {py_lat_str} \\\\\n"
        )

    tex_lines.append("\\hline\\hline\n")
    tex_lines.append("\\end{tabular}\n")
    tex_lines.append("\\end{table*}\n")

    out_tex_path = os.path.join(out_dir, "table_break_multiplicity.tex")
    with open(out_tex_path, "w", encoding="utf-8") as f:
        f.write("".join(tex_lines))
    print(f"Saved LaTeX Break Multiplicity Table to: {out_tex_path}")


# ==============================================================================
# MAIN EXECUTION ENTRY POINT
# ==============================================================================
def main(h5_path=None, media_dir=None, primary_input=None, secondary_input=None):
    parser = argparse.ArgumentParser(description="Plot Stratified Benchmark Results")
    parser.add_argument("--h5-path", type=str, default=None, help=f"Master HDF5 path (default: {H5_PATH})")
    parser.add_argument("--media-dir", type=str, default=None, help=f"Root media directory (default: {MEDIA_DIR})")
    parser.add_argument("--primary-input", type=str, default=None, help=f"Primary metric key or HDF5 group (default: {PRIMARY_INPUT})")
    parser.add_argument("--secondary-input", type=str, default=None, help=f"Secondary metric key or HDF5 group (default: {SECONDARY_INPUT})")
    args, _ = parser.parse_known_args()

    active_h5_path = h5_path if h5_path is not None else (args.h5_path or H5_PATH)
    active_media_dir = media_dir if media_dir is not None else (args.media_dir or MEDIA_DIR)
    active_primary_input = primary_input if primary_input is not None else (args.primary_input or PRIMARY_INPUT)
    active_secondary_input = secondary_input if secondary_input is not None else (args.secondary_input or SECONDARY_INPUT)

    # 1. Load data (resolves PRIMARY_INPUT & SECONDARY_INPUT via METRIC_CONFIGS)
    data = load_benchmark_data(
        active_h5_path,
        primary_input=active_primary_input,
        secondary_input=active_secondary_input,
    )
    primary_cfg = data["primary_cfg"]
    secondary_cfg = data["secondary_cfg"]
    primary_name, secondary_name = get_input_labels(data)

    out_dir = resolve_output_dir(active_media_dir, primary_cfg["group_output"])
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 80)
    print(f"PLOTTING STRATIFIED BENCHMARK RESULTS ({primary_name} vs. {secondary_name})")
    print(f"Source          : {active_h5_path}")
    print(f"Primary Input   : {primary_cfg['group_output']} ({primary_name}, metric={primary_cfg['metric_key']})")
    print(f"Secondary Input : {secondary_cfg['group_output']} ({secondary_name}, metric={secondary_cfg['metric_key']})")
    print(f"Target Directory: {out_dir}")
    print("=" * 80)
    print(f"Loaded benchmark data: {len(data['sc_table'])} {primary_name} records, {len(data['py_table'])} {secondary_name} records.")

    # 2. Output Paths (fig16.pdf and fig17.pdf for IEEE J-STARS submission)
    fig1_path = os.path.join(out_dir, "Figure_stratified_recall_curves.png")
    fig_mat_path = os.path.join(out_dir, "Figure_stratified_materials_sensitivity.png")
    fig_ind_mat_path = os.path.join(out_dir, "Figure_scccd_individual_materials.png")
    fig_comp_path = os.path.join(out_dir, "Figure_stratified_benchmark_composite.png")
    fig3_path = os.path.join(out_dir, "Figure_stratified_latency_distributions.png")
    fig4_path = os.path.join(out_dir, "Figure_stratified_material_heatmap.png")
    fig_mcnemar_path = os.path.join(out_dir, "Figure_mcnemar_paired_significance.png")
    fig_mat_mcnemar_path = os.path.join(out_dir, "Figure_material_category_mcnemar_paired_significance.png")
    fig_strata_mat_mcnemar_path = os.path.join(out_dir, "Figure_strata_material_classes_mcnemar_2x2.png")
    fig_spatial_facets_path = os.path.join(out_dir, "Figure_sccm_spatial_support_facets.png")
    fig_spatial_stacked_path = os.path.join(out_dir, "Figure_sccm_spatial_support_stacked.png")

    # 3. Generate All Figures
    print("\nGenerating Figure 16: Land-Cover Strata Sensitivity (SC-CCM vs. PyCCD)...")
    plot_figure1_recall_curves(data, fig1_path)

    print("\nGenerating Figure 17: Material Category Sensitivity (SC-CCM vs. PyCCD)...")
    plot_figure_material_categories_8curves(data, fig_mat_path)

    n_total_mats = sum(len(g["materials"]) for g in data.get("material_groups", MATERIAL_GROUPS))
    print(f"\nGenerating Figure: Individual Material Performance (SC-CCM, {n_total_mats} Curves)...")
    plot_figure_individual_materials_scccd(data, fig_ind_mat_path)

    

    print("\nGenerating Figure 1c: Two-Panel Composite Sensitivity Figure...")
    plot_figure_composite_sensitivity(data, fig_comp_path)

    print("\nGenerating Figure: Land Class McNemar Paired Statistical Significance (SC-CCM on-target vs. PyCCD)...")
    plot_land_class_mcnemar_paired_significance(data, fig_mcnemar_path)

    print("\nGenerating Figure: Material Category McNemar Paired Statistical Significance (SC-CCM on-target vs. PyCCD)...")
    plot_material_category_mcnemar_paired_significance(data, fig_mat_mcnemar_path)

    print("\nGenerating Figure: Strata Material Classes McNemar Significance (2x2 Small Multiples)...")
    plot_strata_material_classes_mcnemar_2x2(data, fig_strata_mat_mcnemar_path)
    shutil.copyfile(os.path.join(out_dir, "Figure_strata_material_classes_mcnemar_2x2.png"), os.path.join(out_dir, "Figure_strata_material_classes_2x2.png"))
    shutil.copyfile(os.path.join(out_dir, "Figure_strata_material_classes_mcnemar_2x2.pdf"), os.path.join(out_dir, "Figure_strata_material_classes_2x2.pdf"))

    print("\nGenerating Figure: SC-CCM Spatial Support Facets (2x2 Small Multiples)...")
    plot_sccm_spatial_support_facets(data, fig_spatial_facets_path)
    shutil.copyfile(os.path.join(out_dir, "Figure_sccm_spatial_support_facets.png"), os.path.join(out_dir, "Figure_sccm_spatial_support_2x2.png"))
    shutil.copyfile(os.path.join(out_dir, "Figure_sccm_spatial_support_facets.pdf"), os.path.join(out_dir, "Figure_sccm_spatial_support_2x2.pdf"))

    print("\nGenerating Figure: SC-CCM Spatial Support Stacked (Sensitivity + Spatial Gain)...")
    plot_sccm_spatial_support_stacked(data, fig_spatial_stacked_path)

    print("\nGenerating Figure 3: Stratified Detection Latency Distributions...")
    plot_figure3_latency_distributions(data, fig3_path)

    print("\nGenerating Figure 4: Material Contrast Sensitivity Matrix...")
    plot_figure4_material_sensitivity_heatmap(data, fig4_path)

    # Maintain descriptive filename copies for reference
    shutil.copyfile(os.path.join(out_dir, "Figure_mcnemar_paired_significance.pdf"), os.path.join(out_dir, "fig20.pdf"))
    shutil.copyfile(os.path.join(out_dir, "Figure_mcnemar_paired_significance.png"), os.path.join(out_dir, "fig20.png"))
    shutil.copyfile(os.path.join(out_dir, "Figure_sccm_spatial_support_facets.pdf"), os.path.join(out_dir, "fig21.pdf"))
    shutil.copyfile(os.path.join(out_dir, "Figure_sccm_spatial_support_facets.png"), os.path.join(out_dir, "fig21.png"))

    # 4. Generate and Export Subpixel Change Detection Sensitivity Tables
    print_and_export_subpixel_sensitivity_tables(data, out_dir)

    # 5. Generate and Export Target Materials and Thematic Categories Table
    print_and_export_target_materials_table(data, out_dir)

    # 6. Generate and Export Break Multiplicity and Segment Model Summary Table
    print_and_export_multiple_breaks_summary(data, out_dir)

    print("\n" + "=" * 80)
    print("BENCHMARK FIGURES AND TABLES GENERATED SUCCESSFULLY AT 300 DPI:")
    print(f"  Land Classes Curves:             {fig1_path} / .pdf")
    print(f"  Material Categories Curves:         {fig_mat_path} / .pdf")
    print(f"  Figure (SC-CCM Individual Mats):    {fig_ind_mat_path} / .pdf")
    print(f"  Figure 1c (Composite 2-Panel):         {fig_comp_path}")
    print(f"  Land Class McNemar Figure:          {fig_mcnemar_path} / .pdf")
    print(f"  Material Class McNemar Figure:      {fig_mat_mcnemar_path} / .pdf")
    print(f"  Strata Material Classes 2x2:        {fig_strata_mat_mcnemar_path} / .pdf")
    print(f"  Spatial Support Facets Figure:      {fig_spatial_facets_path} / .pdf")
    print(f"  Spatial Support Stacked Figure:     {fig_spatial_stacked_path} / .pdf")
    print(f"  Figure 3 (Latency Boxplots):           {fig3_path}")
    print(f"  Figure 4 (Sensitivity Heatmap):        {fig4_path}")
    print(f"  Target Materials Table:             {os.path.join(out_dir, 'table_target_materials.tex')}")
    print(f"  Subpixel Sensitivity Table:         {os.path.join(out_dir, 'table_subpixel_change_detection_sensitivity.tex')}")
    print(f"  Break Multiplicity Table:           {os.path.join(out_dir, 'table_break_multiplicity.tex')}")
    print("=" * 80)


if __name__ == "__main__":
    main()

