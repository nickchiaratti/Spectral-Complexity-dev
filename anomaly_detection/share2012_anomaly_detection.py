"""
Visualize SHARE 2012 SpecTIR PM (0920-1857) true-color RGB imagery with
overlaid ground-truth target locations, AFRL target array bounds, and
anomaly detection heatmaps from CF-1.8 NetCDF4 swath files.

Inputs (defaults):
    - NetCDF4 swath file: C:\\satelliteImagery\\share2012\\SpecTIR\\SpecTIR_0920-1857.nc
      (produced by spectir_netcdf4_conversion.py).
    - Illumination targets shapefile:
      C:\\satelliteImagery\\share2012\\ground_truth\\Illumination_targets_afternoon_shapefile\\emmett.shp
    - Spectra measurement KMZs:
      C:\\satelliteImagery\\share2012\\ground_truth\\SPECTRA_MEASUREMENT_LOCATION_KML_FORMAT\\*.kmz
      (Emmett, Erin, Kelly, Shea — unfilled point markers; Backgrounds.kmz excluded).
    - AFRL PM KMZ:
      C:\\satelliteImagery\\share2012\\ground_truth\\SHARE_20120920_PM.kmz
      (Overlays any KML Polygon boundaries if present, and unfilled markers
      on the overview panels; the AFRL 5x5 close-up panel is shown cleanly
      without marker overlays).

Output:
    - Saves anomaly detector score maps as new 2D datasets in the source .nc file.
    - Saves a three-panel RGB + GT overview PNG and a 7x2 anomaly comparison PNG.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
from pyproj import CRS, Transformer
from shapely.geometry import Point, Polygon

_SCRIPT_DIR = Path(__file__).resolve().parent
_AVR_DIR = _SCRIPT_DIR / "annular_volume_ratio"
if str(_AVR_DIR) not in sys.path:
    sys.path.insert(0, str(_AVR_DIR))

from volume_ratio import detect_volume_ratio

DEFAULT_NC_PATH = Path(r"C:\satelliteImagery\share2012\SpecTIR\SpecTIR_0920-1857.nc")
DEFAULT_GT_SHP_DIR = Path(
    r"C:\satelliteImagery\share2012\ground_truth\Illumination_targets_afternoon_shapefile"
)
DEFAULT_KML_DIR = Path(
    r"C:\satelliteImagery\share2012\ground_truth\SPECTRA_MEASUREMENT_LOCATION_KML_FORMAT"
)
DEFAULT_PM_KMZ = Path(
    r"C:\satelliteImagery\share2012\ground_truth\SHARE_20120920_PM.kmz"
)
DEFAULT_OUT_PNG = _SCRIPT_DIR / "share2012_0920_1857_gt_rgb.png"
DEFAULT_OUT_ANOMALY_PNG = _SCRIPT_DIR / "share2012_0920_1857_anomaly_heatmaps.png"

# Target true-color wavelengths in micrometers (matching NetCDF4 wavelength units)
RGB_TARGET_UM = (0.650, 0.550, 0.450)


class SwathBounds(NamedTuple):
    left: float
    bottom: float
    right: float
    top: float

# Distinct unfilled marker styles per spectra measurement KMZ layer
KML_LAYER_STYLES: Dict[str, Dict[str, object]] = {
    "Emmett": {"marker": "o", "edgecolor": "#00FFFF", "size": 65},
    "Erin": {"marker": "^", "edgecolor": "#FF00FF", "size": 55},
    "Kelly": {"marker": "D", "edgecolor": "#FFD700", "size": 55},
    "Shea": {"marker": "v", "edgecolor": "#00FF7F", "size": 65},
}


def _find_single_file(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matching '{pattern}' found in {directory}")
    if len(matches) > 1:
        raise ValueError(
            f"Expected 1 file matching '{pattern}' in {directory}, found {len(matches)}: {matches}"
        )
    return matches[0]


def load_netcdf_swath(
    nc_path: Path,
    rgb_target_um: Tuple[float, float, float] = RGB_TARGET_UM,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    SwathBounds,
    CRS,
    Tuple[float, float, float],
]:
    """Load SpecTIR reflectance cube, swath UTM coordinates, CRS, and stretched RGB from NetCDF4."""
    if not nc_path.is_file():
        raise FileNotFoundError(f"NetCDF4 file not found: {nc_path}")

    with netCDF4.Dataset(nc_path, mode="r") as ds:
        wl = np.asarray(ds.variables["wavelength"][:], dtype=np.float32)
        band_indices = [int(np.argmin(np.abs(wl - target))) for target in rgb_target_um]
        actual_wl_um = tuple(float(wl[idx]) for idx in band_indices)

        raw_cube = np.asarray(ds.variables["reflectance"][:], dtype=np.float32)
        easting = np.asarray(ds.variables["easting"][:], dtype=np.float64)
        northing = np.asarray(ds.variables["northing"][:], dtype=np.float64)

        crs_var = ds.variables["crs"]
        if "epsg_code" in crs_var.ncattrs():
            crs = CRS.from_user_input(str(crs_var.getncattr("epsg_code")))
        elif "crs_wkt" in crs_var.ncattrs():
            crs = CRS.from_wkt(str(crs_var.getncattr("crs_wkt")))
        else:
            raise ValueError(f"No epsg_code or crs_wkt found in 'crs' variable of {nc_path}")

    rgb_swath = raw_cube[:, :, band_indices].copy()
    for ch in range(3):
        vals = rgb_swath[:, :, ch]
        lo, hi = np.percentile(vals, [2.0, 98.0])
        if hi <= lo:
            raise ValueError(f"Channel {ch} has zero dynamic range ({lo}..{hi}).")
        rgb_swath[:, :, ch] = np.clip((vals - lo) / (hi - lo), 0.0, 1.0)

    bounds = SwathBounds(
        left=float(np.min(easting)),
        bottom=float(np.min(northing)),
        right=float(np.max(easting)),
        top=float(np.max(northing)),
    )
    return raw_cube, rgb_swath, easting, northing, bounds, crs, actual_wl_um


def load_ground_truth_shapefile(
    gt_dir: Path, target_crs: CRS
) -> gpd.GeoDataFrame:
    """Load the illumination targets shapefile and project into ``target_crs``."""
    shp_path = _find_single_file(gt_dir, "*.shp")
    gdf = gpd.read_file(shp_path)
    if gdf.empty:
        raise ValueError(f"Shapefile {shp_path} contains no features.")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf.to_crs(target_crs)


def _parse_kml_coord_string(coord_text: str) -> List[Tuple[float, float]]:
    coords: List[Tuple[float, float]] = []
    for tok in coord_text.strip().split():
        parts = tok.split(",")
        if len(parts) >= 2:
            coords.append((float(parts[0]), float(parts[1])))
    return coords


def load_kmz_features(
    kmz_path: Path, target_crs: CRS
) -> gpd.GeoDataFrame:
    """
    Parse Point and Polygon placemarks from a KMZ/KML file and project from
    WGS-84 (EPSG:4326) to ``target_crs``.
    """
    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)

    kml_blobs: List[bytes] = []
    if kmz_path.suffix.lower() == ".kmz":
        with zipfile.ZipFile(kmz_path) as zf:
            for member in zf.namelist():
                if member.lower().endswith(".kml"):
                    kml_blobs.append(zf.read(member))
    else:
        kml_blobs.append(kmz_path.read_bytes())

    rows = []
    for blob in kml_blobs:
        tree = ET.fromstring(blob)
        for pm in tree.iter():
            if pm.tag.split("}")[-1] != "Placemark":
                continue
            name = ""
            style_url = ""
            desc = ""
            for child in pm:
                tag = child.tag.split("}")[-1]
                if tag == "name" and child.text:
                    name = child.text.strip()
                elif tag == "styleUrl" and child.text:
                    style_url = child.text.strip().lstrip("#")
                elif tag == "description" and child.text:
                    desc = child.text.strip()

            # Check for Polygon geometries first
            found_geom = False
            for poly_el in pm.iter():
                if poly_el.tag.split("}")[-1] != "Polygon":
                    continue
                for coord_el in poly_el.iter():
                    if coord_el.tag.split("}")[-1] == "coordinates" and coord_el.text:
                        lonlat = _parse_kml_coord_string(coord_el.text)
                        if len(lonlat) >= 3:
                            xs, ys = transformer.transform(
                                [c[0] for c in lonlat], [c[1] for c in lonlat]
                            )
                            rows.append(
                                {
                                    "name": name,
                                    "style": style_url,
                                    "description": desc,
                                    "geometry": Polygon(zip(xs, ys)),
                                }
                            )
                            found_geom = True
                            break

            # Otherwise parse Point geometries
            if not found_geom:
                for pt_el in pm.iter():
                    if pt_el.tag.split("}")[-1] != "Point":
                        continue
                    for coord_el in pt_el.iter():
                        if coord_el.tag.split("}")[-1] == "coordinates" and coord_el.text:
                            lonlat = _parse_kml_coord_string(coord_el.text)
                            if lonlat:
                                x, y = transformer.transform(lonlat[0][0], lonlat[0][1])
                                rows.append(
                                    {
                                        "name": name,
                                        "style": style_url,
                                        "description": desc,
                                        "geometry": Point(x, y),
                                    }
                                )

    if not rows:
        raise ValueError(f"No Point or Polygon features found in {kmz_path}")

    return gpd.GeoDataFrame(rows, crs=target_crs)


def _afrl_marker_for_style(style: str) -> Tuple[str, str]:
    """Map AFRL KMZ icon style name to (matplotlib marker, edge color)."""
    s = style.lower()
    color = "#33CCFF" if "blue" in s else ("#FF9933" if "brown" in s else "#CCCCCC")
    if "triangle" in s:
        marker = "v" if "rot180" in s else "^"
    elif "square" in s:
        marker = "D" if "rot45" in s else "s"
    elif "circle" in s:
        marker = "o"
    elif "asymmetric" in s:
        marker = "p"
    else:
        marker = "x"
    return marker, color


def _plot_pm_kmz_overlay(
    ax: plt.Axes,
    pm_gdf: gpd.GeoDataFrame,
    show_individual_markers: bool,
    annotate: bool,
    add_legend_labels: bool,
) -> None:
    """
    Overlay SHARE_20120920_PM.kmz:
      - Draws any native Polygon boundaries unfilled.
      - Optionally plots unfilled shape-matched markers for each AFRL target.
    """
    polys = pm_gdf[pm_gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    pts = pm_gdf[pm_gdf.geometry.geom_type == "Point"]

    if not polys.empty:
        polys.boundary.plot(
            ax=ax,
            color="#FF4040",
            linewidth=1.8,
            zorder=6,
            label="SHARE_20120920_PM polygons" if add_legend_labels else None,
        )

    if not pts.empty and show_individual_markers:
        # Deduplicate identical coordinates (e.g. '35 at 1D' appears twice)
        seen = set()
        labeled = False
        for _, row in pts.iterrows():
            x, y = row.geometry.x, row.geometry.y
            key = (round(x, 2), round(y, 2))
            if key in seen:
                continue
            seen.add(key)
            marker, color = _afrl_marker_for_style(str(row["style"]))
            lbl = "SHARE_20120920_PM.kmz (25)" if (add_legend_labels and not labeled) else None
            labeled = True
            if marker == "x":
                ax.scatter(
                    [x], [y], s=40, marker=marker, color=color, linewidths=1.2, zorder=7, label=lbl
                )
            else:
                ax.scatter(
                    [x],
                    [y],
                    s=95 if annotate else 32,
                    marker=marker,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=1.6 if annotate else 1.0,
                    zorder=7,
                    label=lbl,
                )
            if annotate and row["name"]:
                ax.annotate(
                    str(row["name"]),
                    xy=(x, y),
                    xytext=(5, 4),
                    textcoords="offset points",
                    color="#FFFFFF",
                    fontsize=7.2,
                    fontweight="bold",
                    bbox=dict(
                        boxstyle="round,pad=0.12",
                        facecolor="black",
                        edgecolor=color,
                        alpha=0.68,
                        linewidth=0.6,
                    ),
                    zorder=8,
                )


def _plot_point_layers(
    ax: plt.Axes,
    kml_layers: Dict[str, gpd.GeoDataFrame],
    emmett_shp_gdf: gpd.GeoDataFrame,
    scale: float,
    add_legend_labels: bool,
) -> None:
    """Plot all point layers as unfilled markers with distinct colors and shapes."""
    for layer_name, gdf in kml_layers.items():
        style = KML_LAYER_STYLES.get(
            layer_name, {"marker": "o", "edgecolor": "#FFFFFF", "size": 55}
        )
        pts = gdf[gdf.geometry.geom_type == "Point"]
        if pts.empty:
            continue
        ax.scatter(
            pts.geometry.x.to_numpy(),
            pts.geometry.y.to_numpy(),
            s=float(style["size"]) * scale,
            marker=str(style["marker"]),
            facecolors="none",
            edgecolors=str(style["edgecolor"]),
            linewidths=1.5 if scale >= 1.0 else 1.1,
            zorder=5,
            label=f"{layer_name}.kmz ({len(pts)})" if add_legend_labels else None,
        )

    # Also plot afternoon shapefile points (distinct dashed-ring style if any extra points)
    pts_shp = emmett_shp_gdf[emmett_shp_gdf.geometry.geom_type == "Point"]
    if not pts_shp.empty:
        ax.scatter(
            pts_shp.geometry.x.to_numpy(),
            pts_shp.geometry.y.to_numpy(),
            s=115.0 * scale,
            marker="o",
            facecolors="none",
            edgecolors="#FFFF00",
            linewidths=1.2 if scale >= 1.0 else 0.9,
            linestyles="--",
            zorder=4,
            label=f"emmett.shp ({len(pts_shp)})" if add_legend_labels else None,
        )


def _compute_panel_extents(
    bounds: SwathBounds,
    emmett_shp_gdf: gpd.GeoDataFrame,
    kml_layers: Dict[str, gpd.GeoDataFrame],
    pm_kmz_gdf: gpd.GeoDataFrame,
) -> Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]]:
    """Compute Panel 2 (all GT) and Panel 3 (AFRL 5x5 close-up) UTM extents."""
    all_bounds = [emmett_shp_gdf.total_bounds, pm_kmz_gdf.total_bounds] + [
        g.total_bounds for g in kml_layers.values()
    ]
    all_minx = min(b[0] for b in all_bounds)
    all_miny = min(b[1] for b in all_bounds)
    all_maxx = max(b[2] for b in all_bounds)
    all_maxy = max(b[3] for b in all_bounds)

    margin_all = 35.0
    z_left = max(bounds.left, all_minx - margin_all)
    z_right = 274400.0
    z_bottom = max(bounds.bottom, all_miny - margin_all)
    z_top = min(bounds.top, all_maxy + margin_all)

    pm_minx, pm_miny, pm_maxx, pm_maxy = pm_kmz_gdf.total_bounds
    margin_pm = 14.0
    pm_left = max(bounds.left, pm_minx - margin_pm)
    pm_right = min(bounds.right, pm_maxx + margin_pm)
    pm_bottom = max(bounds.bottom, pm_miny - margin_pm)
    pm_top = min(bounds.top, pm_maxy + margin_pm)

    return (z_left, z_right, z_bottom, z_top), (pm_left, pm_right, pm_bottom, pm_top)


def plot_and_save(
    rgb_swath: np.ndarray,
    easting: np.ndarray,
    northing: np.ndarray,
    bounds: SwathBounds,
    actual_wl_um: Tuple[float, float, float],
    emmett_shp_gdf: gpd.GeoDataFrame,
    kml_layers: Dict[str, gpd.GeoDataFrame],
    pm_kmz_gdf: gpd.GeoDataFrame,
    out_png: Path,
    show: bool = True,
) -> None:
    """Render three-panel true-color figure with all unfilled GT overlays and save PNG."""
    (z_left, z_right, z_bottom, z_top), (pm_left, pm_right, pm_bottom, pm_top) = (
        _compute_panel_extents(bounds, emmett_shp_gdf, kml_layers, pm_kmz_gdf)
    )

    fig, (ax_full, ax_all, ax_pm) = plt.subplots(
        1,
        3,
        figsize=(18, 8.5),
        gridspec_kw={"width_ratios": [0.95, 1.35, 1.15]},
        constrained_layout=True,
    )

    # Panel 1: Full strip
    ax_full.pcolormesh(easting, northing, rgb_swath, shading="nearest")
    ax_full.set_facecolor("black")
    _plot_point_layers(ax_full, kml_layers, emmett_shp_gdf, scale=0.55, add_legend_labels=False)
    _plot_pm_kmz_overlay(
        ax_full, pm_kmz_gdf, show_individual_markers=True, annotate=False, add_legend_labels=False
    )
    ax_full.add_patch(
        mpatches.Rectangle(
            (z_left, z_bottom),
            z_right - z_left,
            z_top - z_bottom,
            linewidth=1.5,
            edgecolor="#FFFF00",
            facecolor="none",
            linestyle="--",
            zorder=7,
        )
    )
    ax_full.set_aspect("equal")
    ax_full.set_title("0920-1857 Full Swath (NetCDF4)", fontsize=11)
    ax_full.set_xlabel("UTM 18N Easting (m)")
    ax_full.set_ylabel("UTM 18N Northing (m)")

    # Panel 2: All ground-truth measurement points + AFRL PM close-up region
    ax_all.pcolormesh(easting, northing, rgb_swath, shading="nearest")
    ax_all.set_facecolor("black")
    _plot_point_layers(ax_all, kml_layers, emmett_shp_gdf, scale=1.0, add_legend_labels=True)
    _plot_pm_kmz_overlay(
        ax_all, pm_kmz_gdf, show_individual_markers=True, annotate=False, add_legend_labels=True
    )
    ax_all.add_patch(
        mpatches.Rectangle(
            (pm_left, pm_bottom),
            pm_right - pm_left,
            pm_top - pm_bottom,
            linewidth=1.2,
            edgecolor="#FF4040",
            facecolor="none",
            linestyle=":",
            zorder=7,
            label="AFRL 5x5 close-up region",
        )
    )
    ax_all.set_xlim(z_left, z_right)
    ax_all.set_ylim(z_bottom, z_top)
    ax_all.set_aspect("equal")
    ax_all.set_title("All Ground-Truth Point Layers", fontsize=11)
    ax_all.set_xlabel("UTM 18N Easting (m)")
    ax_all.set_ylabel("UTM 18N Northing (m)")
    ax_all.legend(loc="lower left", fontsize=8.0, framealpha=0.85, facecolor="#181818", labelcolor="white")

    # Panel 3: Clean close-up on AFRL 5x5 target grid (no marker overlays)
    ax_pm.pcolormesh(easting, northing, rgb_swath, shading="nearest")
    ax_pm.set_facecolor("black")
    ax_pm.set_xlim(pm_left, pm_right)
    ax_pm.set_ylim(pm_bottom, pm_top)
    ax_pm.set_aspect("equal")
    ax_pm.set_title("AFRL 5x5 Array Close-Up (No Markers)", fontsize=11)
    ax_pm.set_xlabel("UTM 18N Easting (m)")
    ax_pm.set_ylabel("UTM 18N Northing (m)")

    fig.suptitle(
        f"SHARE 2012 (0920-1857) True Color RGB "
        f"({actual_wl_um[0]*1000:.0f}, {actual_wl_um[1]*1000:.0f}, {actual_wl_um[2]*1000:.0f} nm) "
        f"+ Unfilled Ground-Truth Overlays (EPSG:32618)",
        fontsize=12.5,
        fontweight="bold",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    print(f"Saved figure to: {out_png}")

    if show:
        plt.show()
    else:
        plt.close(fig)


BASELINE_DATASETS: List[Tuple[str, str]] = [
    ("FCBAD", "anomaly_fcbad"),
    ("GRX", "anomaly_grx"),
    ("LRX", "anomaly_lrx"),
    ("LSUNRSORAD", "anomaly_lsunrsorad"),
    ("OSP-GoDec", "anomaly_osp_godec"),
]


def load_baselines_and_run_volume_ratio(
    raw_cube: np.ndarray,
    nc_path: Path,
) -> List[Tuple[str, np.ndarray]]:
    """
    Load precomputed baseline anomaly score datasets from ``nc_path`` (computed
    by ``reference_methods/calculate_baseline_metrics.py``), run
    ``detect_volume_ratio`` on ``raw_cube``, and store ``anomaly_volume_ratio``
    in ``nc_path``.
    """
    results: List[Tuple[str, np.ndarray]] = []
    with netCDF4.Dataset(nc_path, mode="a") as ds:
        n_lines = len(ds.dimensions["line"])
        n_samples = len(ds.dimensions["sample"])
        chunk_2d = (min(256, n_lines), min(256, n_samples))

        for label, var_name in BASELINE_DATASETS:
            if var_name not in ds.variables:
                raise KeyError(
                    f"Missing baseline dataset '{var_name}' in {nc_path}. "
                    "Run reference_methods/calculate_baseline_metrics.py first."
                )
            scores = np.asarray(ds.variables[var_name][:], dtype=np.float32)
            results.append((label, scores))

        vr_label = "Annular Volume Ratio (Arch B)"
        vr_var = "anomaly_volume_ratio"
        print(f"Running {vr_label} on source cube {raw_cube.shape}...")
        vr_scores = np.asarray(detect_volume_ratio(raw_cube), dtype=np.float32)
        if vr_scores.shape != (n_lines, n_samples):
            raise ValueError(
                f"Detector '{vr_label}' returned shape {vr_scores.shape}, expected {(n_lines, n_samples)}."
            )

        if vr_var in ds.variables:
            v_out = ds.variables[vr_var]
        else:
            v_out = ds.createVariable(
                vr_var,
                "f4",
                ("line", "sample"),
                zlib=True,
                complevel=4,
                shuffle=True,
                chunksizes=chunk_2d,
                fill_value=np.nan,
            )
        v_out[:, :] = vr_scores
        v_out.setncattr("long_name", f"{vr_label} anomaly detection score")
        v_out.setncattr("units", "1")
        v_out.setncattr("coordinates", "latitude longitude")
        v_out.setncattr("grid_mapping", "crs")
        print(f"  Saved dataset '{vr_var}' to {nc_path.name}")
        results.append((vr_label, vr_scores))

    return results


def plot_anomaly_heatmaps(
    rgb_swath: np.ndarray,
    easting: np.ndarray,
    northing: np.ndarray,
    anomaly_maps: List[Tuple[str, np.ndarray]],
    bounds: SwathBounds,
    actual_wl_um: Tuple[float, float, float],
    emmett_shp_gdf: gpd.GeoDataFrame,
    kml_layers: Dict[str, gpd.GeoDataFrame],
    pm_kmz_gdf: gpd.GeoDataFrame,
    out_png: Path,
    show: bool = True,
) -> None:
    """
    Render 7x2 comparison figure:
      - Row 0: True-color RGB panels matching Panel 2 and Panel 3 of the prior figure.
      - Rows 1-6: Heatmaps for all 6 anomaly detectors using the exact same two extents.
    """
    (z_left, z_right, z_bottom, z_top), (pm_left, pm_right, pm_bottom, pm_top) = (
        _compute_panel_extents(bounds, emmett_shp_gdf, kml_layers, pm_kmz_gdf)
    )

    n_rows = 1 + len(anomaly_maps)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(13.5, 4.2 * n_rows),
        gridspec_kw={"width_ratios": [1.35, 1.15]},
        constrained_layout=True,
    )

    # Row 0, Col 0: Panel 2 (All GT point layers)
    ax_all = axes[0, 0]
    ax_all.pcolormesh(easting, northing, rgb_swath, shading="nearest")
    ax_all.set_facecolor("black")
    _plot_point_layers(ax_all, kml_layers, emmett_shp_gdf, scale=1.0, add_legend_labels=True)
    _plot_pm_kmz_overlay(
        ax_all, pm_kmz_gdf, show_individual_markers=True, annotate=False, add_legend_labels=True
    )
    ax_all.add_patch(
        mpatches.Rectangle(
            (pm_left, pm_bottom),
            pm_right - pm_left,
            pm_top - pm_bottom,
            linewidth=1.2,
            edgecolor="#FF4040",
            facecolor="none",
            linestyle=":",
            zorder=7,
            label="AFRL 5x5 close-up region",
        )
    )
    ax_all.set_xlim(z_left, z_right)
    ax_all.set_ylim(z_bottom, z_top)
    ax_all.set_aspect("equal")
    ax_all.set_title("True Color RGB — All Ground-Truth Point Layers", fontsize=11)
    ax_all.set_ylabel("UTM 18N Northing (m)")
    ax_all.legend(loc="lower left", fontsize=7.5, framealpha=0.85, facecolor="#181818", labelcolor="white")

    # Row 0, Col 1: Panel 3 (AFRL 5x5 close-up, no markers)
    ax_pm = axes[0, 1]
    ax_pm.pcolormesh(easting, northing, rgb_swath, shading="nearest")
    ax_pm.set_facecolor("black")
    ax_pm.set_xlim(pm_left, pm_right)
    ax_pm.set_ylim(pm_bottom, pm_top)
    ax_pm.set_aspect("equal")
    ax_pm.set_title("True Color RGB — AFRL 5x5 Array Close-Up", fontsize=11)

    cmap = plt.get_cmap("gist_rainbow").copy()
    cmap.set_bad(color="black")

    in_z_region = (
        (easting >= z_left)
        & (easting <= z_right)
        & (northing >= z_bottom)
        & (northing <= z_top)
    )

    for idx, (label, score_swath) in enumerate(anomaly_maps, start=1):
        sub_vals = score_swath[in_z_region]
        fin = sub_vals[np.isfinite(sub_vals)]
        if fin.size == 0:
            raise ValueError(f"Detector '{label}' produced no finite scores in the ROI.")
        vmin, vmax = np.percentile(fin, [2.0, 98.0])
        if vmax <= vmin:
            vmin, vmax = float(np.min(fin)), float(np.max(fin))

        ax_l = axes[idx, 0]
        im_l = ax_l.pcolormesh(
            easting,
            northing,
            score_swath,
            shading="nearest",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax_l.set_facecolor("black")
        ax_l.set_xlim(z_left, z_right)
        ax_l.set_ylim(z_bottom, z_top)
        ax_l.set_aspect("equal")
        ax_l.set_title(f"{label} — All GT Region", fontsize=11)
        ax_l.set_ylabel("UTM 18N Northing (m)")

        ax_r = axes[idx, 1]
        ax_r.pcolormesh(
            easting,
            northing,
            score_swath,
            shading="nearest",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax_r.set_facecolor("black")
        ax_r.set_xlim(pm_left, pm_right)
        ax_r.set_ylim(pm_bottom, pm_top)
        ax_r.set_aspect("equal")
        ax_r.set_title(f"{label} — AFRL 5x5 Close-Up", fontsize=11)
        fig.colorbar(im_l, ax=[ax_l, ax_r], fraction=0.02, pad=0.015, label="Anomaly Score")

        if idx == n_rows - 1:
            ax_l.set_xlabel("UTM 18N Easting (m)")
            ax_r.set_xlabel("UTM 18N Easting (m)")

    fig.suptitle(
        f"SHARE 2012 (0920-1857) Anomaly Detection Comparison "
        f"(RGB {actual_wl_um[0]*1000:.0f}/{actual_wl_um[1]*1000:.0f}/{actual_wl_um[2]*1000:.0f} nm, EPSG:32618)",
        fontsize=13,
        fontweight="bold",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    print(f"Saved anomaly comparison figure to: {out_png}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Display and save SHARE 2012 0920-1857 RGB and anomaly heatmaps from NetCDF4."
    )
    parser.add_argument("--nc-path", type=Path, default=DEFAULT_NC_PATH)
    parser.add_argument("--gt-dir", type=Path, default=DEFAULT_GT_SHP_DIR)
    parser.add_argument("--kml-dir", type=Path, default=DEFAULT_KML_DIR)
    parser.add_argument("--pm-kmz", type=Path, default=DEFAULT_PM_KMZ)
    parser.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    parser.add_argument("--out-anomaly-png", type=Path, default=DEFAULT_OUT_ANOMALY_PNG)
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save PNGs without opening an interactive matplotlib window.",
    )
    args = parser.parse_args()

    raw_cube, rgb_swath, easting, northing, bounds, crs, actual_wl_um = load_netcdf_swath(
        args.nc_path
    )
    emmett_shp_gdf = load_ground_truth_shapefile(args.gt_dir, target_crs=crs)

    kml_layers: Dict[str, gpd.GeoDataFrame] = {}
    for kmz_file in sorted(args.kml_dir.glob("*.kmz")):
        if kmz_file.stem == "Backgrounds":
            continue
        kml_layers[kmz_file.stem] = load_kmz_features(kmz_file, target_crs=crs)

    pm_kmz_gdf = load_kmz_features(args.pm_kmz, target_crs=crs)

    print(
        f"Loaded NetCDF4 swath: shape={raw_cube.shape}, dtype={raw_cube.dtype}, "
        f"CRS={crs.to_string()}"
    )
    for name, gdf in kml_layers.items():
        print(f"  {name}.kmz: {len(gdf)} features ({gdf.geometry.geom_type.unique().tolist()})")
    print(
        f"  {args.pm_kmz.name}: {len(pm_kmz_gdf)} features "
        f"({pm_kmz_gdf.geometry.geom_type.unique().tolist()})"
    )

    plot_and_save(
        rgb_swath=rgb_swath,
        easting=easting,
        northing=northing,
        bounds=bounds,
        actual_wl_um=actual_wl_um,
        emmett_shp_gdf=emmett_shp_gdf,
        kml_layers=kml_layers,
        pm_kmz_gdf=pm_kmz_gdf,
        out_png=args.out_png,
        show=not args.no_show,
    )

    anomaly_maps = load_baselines_and_run_volume_ratio(
        raw_cube=raw_cube,
        nc_path=args.nc_path,
    )
    plot_anomaly_heatmaps(
        rgb_swath=rgb_swath,
        easting=easting,
        northing=northing,
        anomaly_maps=anomaly_maps,
        bounds=bounds,
        actual_wl_um=actual_wl_um,
        emmett_shp_gdf=emmett_shp_gdf,
        kml_layers=kml_layers,
        pm_kmz_gdf=pm_kmz_gdf,
        out_png=args.out_anomaly_png,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
