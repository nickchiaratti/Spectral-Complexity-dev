"""Convert RIT SHARE 2012 SpecTIR ENVI pushbroom hyperspectral imagery to CF-1.8 NetCDF4.

Stores surface reflectance in native unrectified sensor geometry (swath space)
with paired 2D WGS-84 geographic coordinates and native UTM coordinates, without
orthorectification or NaN-padded bounding-box resampling.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np
from pyproj import CRS, Transformer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from spectir_band_mask import (
    BAND_MASK_TAG,
    EXCLUDED_WINDOWS_NM,
    WL_MAX_NM,
    WL_MIN_NM,
    get_spectir_clean_band_mask,
)

LOGGER = logging.getLogger("spectir_netcdf4_conversion")

DEFAULT_INPUT_DIR = Path(r"C:\satelliteImagery\share2012\SpecTIR")
DEFAULT_OUTPUT_DIR = Path(r"C:\satelliteImagery\share2012\SpecTIR")
DEFAULT_FLIGHTLINES: tuple[str, ...] = (
    "0920-1631",
    "0920-1638",
    "0920-1646",
    "0920-1654",
    "0920-1701",
    "0920-1706",
    "0920-1826",
    "0920-1836",
    "0920-1844",
    "0920-1851",
    "0920-1857",
)

ENVI_DTYPE_MAP: dict[int, str] = {
    1: "u1",
    2: "i2",
    3: "i4",
    4: "f4",
    5: "f8",
    12: "u2",
    13: "u4",
    14: "i8",
    15: "u8",
}

REFLECTANCE_SCALE_FACTOR = 1.0e-4
STREAM_BLOCK_LINES = 256


def parse_envi_header(hdr_path: Path) -> dict[str, str]:
    """Parse an ENVI ASCII header file into a lowercase-key dictionary.

    Handles single-line values and multi-line brace-delimited blocks without
    rejecting non-standard ``file type`` entries (e.g., ``file type = Other``).
    """
    if not hdr_path.is_file():
        raise FileNotFoundError(f"ENVI header not found: {hdr_path}")

    text = hdr_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    if not lines or not lines[0].strip().upper().startswith("ENVI"):
        raise ValueError(f"File does not begin with ENVI magic header: {hdr_path}")

    metadata: dict[str, str] = {}
    i = 1
    n_lines = len(lines)
    while i < n_lines:
        line = lines[i].strip()
        if not line or line.startswith(";"):
            i += 1
            continue
        if "=" not in line:
            raise ValueError(
                f"Malformed line {i + 1} in ENVI header {hdr_path}: {line!r}"
            )
        key_part, val_part = line.split("=", 1)
        key = key_part.strip().lower()
        val = val_part.strip()

        if val.startswith("{"):
            brace_depth = val.count("{") - val.count("}")
            parts = [val]
            while brace_depth > 0:
                i += 1
                if i >= n_lines:
                    raise ValueError(
                        f"Unclosed brace for key {key!r} in ENVI header {hdr_path}"
                    )
                next_line = lines[i].strip()
                parts.append(next_line)
                brace_depth += next_line.count("{") - next_line.count("}")
            val = " ".join(parts)

        metadata[key] = val
        i += 1

    return metadata


def _strip_braces(value: str) -> str:
    value = value.strip()
    if value.startswith("{") and value.endswith("}"):
        return value[1:-1].strip()
    return value


def _parse_str_list(value: str) -> list[str]:
    inner = _strip_braces(value)
    if not inner:
        return []
    return [item.strip() for item in inner.split(",") if item.strip()]


def _parse_float_array(value: str) -> np.ndarray:
    items = _parse_str_list(value)
    return np.array([float(x) for x in items], dtype=np.float32)


def envi_numpy_dtype(data_type: int, byte_order: int) -> np.dtype:
    """Resolve ENVI ``data type`` and ``byte order`` codes to a NumPy dtype."""
    if data_type not in ENVI_DTYPE_MAP:
        raise ValueError(f"Unsupported ENVI data type code: {data_type}")
    if byte_order == 0:
        endian = "<"
    elif byte_order == 1:
        endian = ">"
    else:
        raise ValueError(f"Unsupported ENVI byte order code: {byte_order}")
    return np.dtype(endian + ENVI_DTYPE_MAP[data_type])


def open_envi_memmap(
    dat_path: Path,
    hdr: dict[str, str],
) -> tuple[np.memmap, str, tuple[int, int, int]]:
    """Open an ENVI binary cube as a read-only ``np.memmap`` after size validation.

    Returns ``(memmap, interleave, (lines, samples, bands))``.
    """
    if not dat_path.is_file():
        raise FileNotFoundError(f"ENVI binary not found: {dat_path}")

    lines = int(hdr["lines"])
    samples = int(hdr["samples"])
    bands = int(hdr["bands"])
    header_offset = int(hdr.get("header offset", "0"))
    data_type = int(hdr["data type"])
    byte_order = int(hdr.get("byte order", "0"))
    interleave = hdr["interleave"].strip().lower()

    dtype = envi_numpy_dtype(data_type, byte_order)
    expected_bytes = header_offset + lines * samples * bands * dtype.itemsize
    actual_bytes = dat_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Binary size mismatch for {dat_path}: expected {expected_bytes} bytes "
            f"({lines}L x {samples}S x {bands}B x {dtype.itemsize}B + {header_offset}B), "
            f"found {actual_bytes} bytes."
        )

    if interleave == "bil":
        disk_shape = (lines, bands, samples)
    elif interleave == "bsq":
        disk_shape = (bands, lines, samples)
    elif interleave == "bip":
        disk_shape = (lines, samples, bands)
    else:
        raise ValueError(f"Unsupported ENVI interleave {interleave!r} in {dat_path}")

    mm = np.memmap(
        dat_path,
        dtype=dtype,
        mode="r",
        offset=header_offset,
        shape=disk_shape,
    )
    return mm, interleave, (lines, samples, bands)


def parse_crs_from_glt_header(glt_hdr_path: Path) -> tuple[CRS, int]:
    """Extract the source projected CRS from ``map info`` in ``*_rad_glt.hdr``."""
    glt_hdr = parse_envi_header(glt_hdr_path)
    if "map info" not in glt_hdr:
        raise KeyError(f"Missing 'map info' in GLT header: {glt_hdr_path}")

    fields = _parse_str_list(glt_hdr["map info"])
    if len(fields) < 10:
        raise ValueError(f"Unexpected 'map info' format in {glt_hdr_path}: {fields!r}")

    projection = fields[0].upper()
    if projection != "UTM":
        raise ValueError(
            f"Unsupported projection {projection!r} in {glt_hdr_path}; expected 'UTM'."
        )

    zone = int(fields[7])
    hemisphere = fields[8].strip().lower()
    datum = fields[9].strip().upper()

    if datum not in ("WGS-84", "WGS84", "WGS 84"):
        raise ValueError(
            f"Unsupported datum {datum!r} in {glt_hdr_path}; expected WGS-84."
        )
    if hemisphere == "north":
        epsg = 32600 + zone
    elif hemisphere == "south":
        epsg = 32700 + zone
    else:
        raise ValueError(f"Invalid UTM hemisphere {hemisphere!r} in {glt_hdr_path}")

    return CRS.from_epsg(epsg), epsg


def parse_atcor_description(description: str) -> dict[str, Any]:
    """Parse ATCOR4 provenance fields from the reflectance header ``description``."""
    clean = _strip_braces(description)
    parsed: dict[str, Any] = {"raw_description": clean}

    date_match = re.search(r"(\d{2})[\\/](\d{2})[\\/](\d{2,4})", clean)
    if date_match:
        day, month, year_str = date_match.groups()
        year = int(year_str) + 2000 if len(year_str) == 2 else int(year_str)
        parsed["acquisition_date"] = f"{year:04d}-{int(month):02d}-{int(day):02d}"

    zen_match = re.search(r"solar\s+zen\s*=\s*([-+]?\d*\.?\d+)", clean, re.I)
    if zen_match:
        parsed["solar_zenith_deg"] = float(zen_match.group(1))

    azi_match = re.search(r"solar\s+azi\s*=\s*([-+]?\d*\.?\d+)", clean, re.I)
    if azi_match:
        parsed["solar_azimuth_deg"] = float(azi_match.group(1))

    sensor_match = re.search(r"sensorid\s*=\s*([^,\s}]+)", clean, re.I)
    if sensor_match:
        parsed["sensor_id"] = sensor_match.group(1).strip()

    fcref_match = re.search(r"fcref\s*=\s*([-+]?\d*\.?\d+)", clean, re.I)
    if fcref_match:
        parsed["atcor_fcref"] = float(fcref_match.group(1))

    fctem_match = re.search(r"fctem\s*=\s*([-+]?\d*\.?\d+)", clean, re.I)
    if fctem_match:
        parsed["atcor_fctem"] = float(fctem_match.group(1))

    return parsed


def parse_atcor_log(log_path: Path) -> dict[str, Any]:
    """Extract summary atmospheric and flight parameters from ``*_pol_ref.log``."""
    if not log_path.is_file():
        return {}

    text = log_path.read_text(encoding="utf-8", errors="replace")
    meta: dict[str, Any] = {}

    patterns: list[tuple[str, str, type]] = [
        ("atcor_version", r"ATCOR-4f.*?\((Version\s+[^)]+)\)", str),
        ("atcor_atmosphere", r"Atmosphere\s*:\s*(\S+)", str),
        ("atcor_aerosol_type", r"Aerosol type\s*:\s*(\S+)", str),
        ("atcor_visibility_km", r"Final visibility \[km\]\s*=\s*([-+]?\d*\.?\d+)", float),
        (
            "atcor_water_vapor_cm",
            r"Scene-average water vapor column \(land pixels\) \[cm\]\s*=\s*([-+]?\d*\.?\d+)",
            float,
        ),
        (
            "atcor_aot_550nm",
            r"Average aerosol optical thickness \(550nm\)\s*=\s*([-+]?\d*\.?\d+)",
            float,
        ),
        ("flight_altitude_km_asl", r"Flight altitude\s*\[km asl\]\s*=\s*([-+]?\d*\.?\d+)", float),
        (
            "average_ground_elevation_km",
            r"Average ground elevation \[km\]\s*=\s*([-+]?\d*\.?\d+)",
            float,
        ),
        ("flight_heading_deg", r"Flight heading\s*\[degree\]\s*=\s*([-+]?\d*\.?\d+)", float),
        ("nominal_pixel_size_m", r"Pixel size \[m\]\s*=\s*([-+]?\d*\.?\d+)", float),
    ]

    for key, pattern, caster in patterns:
        match = re.search(pattern, text)
        if match:
            meta[key] = caster(match.group(1).strip())

    return meta


def parse_nav_file(nav_path: Path, expected_lines: int) -> tuple[dict[str, np.ndarray] | None, str]:
    """Parse ``*_rad_parsed_nav.txt`` if its row count matches ``expected_lines``."""
    if not nav_path.is_file():
        msg = f"Navigation file not found: {nav_path.name}"
        LOGGER.warning(msg)
        return None, msg

    data = np.loadtxt(nav_path, skiprows=1, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 9:
        msg = (
            f"Unexpected navigation table shape {data.shape} in {nav_path.name}; "
            "expected (lines, 9)."
        )
        LOGGER.warning(msg)
        return None, msg

    if data.shape[0] != expected_lines:
        msg = (
            f"Navigation row count mismatch in {nav_path.name}: "
            f"{data.shape[0]} rows != {expected_lines} image lines; skipping nav arrays."
        )
        LOGGER.warning(msg)
        return None, msg

    line_indices = np.rint(data[:, 0]).astype(np.int64)
    if not np.array_equal(line_indices, np.arange(expected_lines, dtype=np.int64)):
        msg = (
            f"Navigation line column in {nav_path.name} is not contiguous "
            f"0..{expected_lines - 1}; skipping nav arrays."
        )
        LOGGER.warning(msg)
        return None, msg

    nav_arrays = {
        "nav_gps_time": data[:, 1],
        "nav_platform_latitude": data[:, 2],
        "nav_platform_longitude": data[:, 3],
        "nav_platform_altitude": data[:, 4],
        "nav_platform_heading": data[:, 5],
        "nav_platform_roll": data[:, 6],
        "nav_platform_pitch": data[:, 7],
        "nav_platform_speed": data[:, 8],
    }
    return nav_arrays, f"Loaded {expected_lines} synchronized scan-line nav records from {nav_path.name}"


def _write_crs_variable(ds: netCDF4.Dataset, src_crs: CRS, epsg: int) -> None:
    """Create the scalar CF-1.8 ``crs`` grid_mapping variable."""
    crs_var = ds.createVariable("crs", "i4", ())
    crs_var[:] = 0
    cf_dict = src_crs.to_cf()
    for attr_name, attr_val in cf_dict.items():
        if isinstance(attr_val, (list, tuple)):
            crs_var.setncattr(attr_name, np.asarray(attr_val))
        else:
            crs_var.setncattr(attr_name, attr_val)
    crs_var.setncattr("spatial_ref", src_crs.to_wkt())
    crs_var.setncattr("epsg_code", f"EPSG:{epsg}")


def convert_flightline(
    flightline_id: str,
    input_dir: Path,
    output_dir: Path,
    as_float32: bool = False,
    overwrite: bool = False,
    complevel: int = 4,
) -> Path:
    """Convert a single SpecTIR flightline folder to a CF-1.8 NetCDF4 swath file."""
    folder = input_dir / flightline_id
    if not folder.is_dir():
        raise FileNotFoundError(f"Flightline folder not found: {folder}")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"SpecTIR_{flightline_id}.nc"
    if out_path.exists() and not overwrite:
        LOGGER.info("Skipping %s (output already exists: %s)", flightline_id, out_path)
        return out_path

    ref_hdr_path = folder / f"{flightline_id}_pol_ref.hdr"
    ref_dat_path = folder / f"{flightline_id}_pol_ref.dat"
    ref_log_path = folder / f"{flightline_id}_pol_ref.log"
    igm_hdr_path = folder / f"{flightline_id}_rad_igm.hdr"
    igm_dat_path = folder / f"{flightline_id}_rad_igm.dat"
    glt_hdr_path = folder / f"{flightline_id}_rad_glt.hdr"
    nav_txt_path = folder / f"{flightline_id}_rad_parsed_nav.txt"

    # 1. Parse headers and validate geometry
    ref_hdr = parse_envi_header(ref_hdr_path)
    igm_hdr = parse_envi_header(igm_hdr_path)
    src_crs, epsg = parse_crs_from_glt_header(glt_hdr_path)

    ref_mm, ref_interleave, (n_lines, n_samples, n_bands) = open_envi_memmap(
        ref_dat_path, ref_hdr
    )
    igm_mm, igm_interleave, (igm_lines, igm_samples, igm_bands) = open_envi_memmap(
        igm_dat_path, igm_hdr
    )

    if (igm_lines, igm_samples) != (n_lines, n_samples):
        raise ValueError(
            f"IGM/reflectance shape mismatch for {flightline_id}: "
            f"ref=({n_lines}, {n_samples}), igm=({igm_lines}, {igm_samples})"
        )
    if igm_bands != 2:
        raise ValueError(
            f"Expected 2 bands (Easting, Northing) in IGM for {flightline_id}, found {igm_bands}"
        )
    if ref_mm.dtype != np.dtype("<i2"):
        raise ValueError(
            f"Expected little-endian int16 reflectance data for {flightline_id}, found {ref_mm.dtype}"
        )
    if "data ignore value" in ref_hdr:
        raise ValueError(
            f"Unexpected 'data ignore value' ({ref_hdr['data ignore value']}) in {ref_hdr_path}; "
            "explicit nodata handling must be confirmed before writing _FillValue."
        )

    # 2. Spectral metadata and ATCOR4 band flags
    wavelengths = _parse_float_array(ref_hdr["wavelength"])
    fwhm = _parse_float_array(ref_hdr["fwhm"])
    band_names = _parse_str_list(ref_hdr["band names"])

    if len(wavelengths) != n_bands or len(fwhm) != n_bands or len(band_names) != n_bands:
        raise ValueError(
            f"Spectral metadata length mismatch for {flightline_id}: "
            f"bands={n_bands}, wavelength={len(wavelengths)}, fwhm={len(fwhm)}, "
            f"band_names={len(band_names)}"
        )

    atcor_flagged = np.array(
        [1 if "band*" in name else 0 for name in band_names], dtype=np.int8
    )
    band_numbers = np.arange(1, n_bands + 1, dtype=np.int16)

    keep_mask = get_spectir_clean_band_mask(
        wavelengths.astype(np.float64) * 1000.0,
        atcor_flagged=atcor_flagged,
    )
    n_out_bands = int(keep_mask.sum())
    wavelengths_out = wavelengths[keep_mask]
    fwhm_out = fwhm[keep_mask]
    band_numbers_out = band_numbers[keep_mask]
    band_names_out = [name for name, k in zip(band_names, keep_mask) if k]
    atcor_flagged_out = atcor_flagged[keep_mask]
    good_band_mask_out = (1 - atcor_flagged_out).astype(np.int8)

    # 3. Geolocation arrays (UTM -> WGS-84)
    if igm_interleave == "bsq":
        easting = np.array(igm_mm[0, :, :], dtype=np.float64, copy=True)
        northing = np.array(igm_mm[1, :, :], dtype=np.float64, copy=True)
    elif igm_interleave == "bil":
        easting = np.array(igm_mm[:, 0, :], dtype=np.float64, copy=True)
        northing = np.array(igm_mm[:, 1, :], dtype=np.float64, copy=True)
    else:  # bip
        easting = np.array(igm_mm[:, :, 0], dtype=np.float64, copy=True)
        northing = np.array(igm_mm[:, :, 1], dtype=np.float64, copy=True)

    if not (np.isfinite(easting).all() and np.isfinite(northing).all()):
        raise ValueError(f"Non-finite IGM coordinates detected in {flightline_id}")
    if (easting == 0.0).any() or (northing == 0.0).any():
        raise ValueError(f"Zero sentinel IGM coordinates detected in {flightline_id}")

    transformer = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
    longitude, latitude = transformer.transform(easting, northing)
    longitude = np.asarray(longitude, dtype=np.float64)
    latitude = np.asarray(latitude, dtype=np.float64)

    # 4. Provenance & navigation metadata
    atcor_desc = parse_atcor_description(ref_hdr.get("description", ""))
    log_meta = parse_atcor_log(ref_log_path)
    nav_arrays, nav_status = parse_nav_file(nav_txt_path, n_lines)

    # 5. Atomic NetCDF4 write
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    chunk_3d = (min(64, n_lines), min(64, n_samples), n_out_bands)
    chunk_2d = (min(256, n_lines), min(256, n_samples))

    LOGGER.info(
        "Converting %s: (%d, %d, %d -> %d clean bands) -> %s [%s, complevel=%d]",
        flightline_id,
        n_lines,
        n_samples,
        n_bands,
        n_out_bands,
        out_path.name,
        "float32" if as_float32 else "CF-packed int16",
        complevel,
    )

    try:
        with netCDF4.Dataset(tmp_path, mode="w", format="NETCDF4") as ds:
            # Dimensions
            ds.createDimension("line", n_lines)
            ds.createDimension("sample", n_samples)
            ds.createDimension("wavelength", n_out_bands)

            # Index coordinates
            v_line = ds.createVariable("line", "i4", ("line",), fill_value=False)
            v_line[:] = np.arange(n_lines, dtype=np.int32)
            v_line.setncattr("long_name", "along-track scan line index")
            v_line.setncattr("units", "1")

            v_sample = ds.createVariable("sample", "i4", ("sample",), fill_value=False)
            v_sample[:] = np.arange(n_samples, dtype=np.int32)
            v_sample.setncattr("long_name", "across-track pixel sample index")
            v_sample.setncattr("units", "1")

            # Spectral coordinates and band metadata
            v_wl = ds.createVariable(
                "wavelength", "f4", ("wavelength",), fill_value=False
            )
            v_wl[:] = wavelengths_out
            v_wl.setncattr("standard_name", "radiation_wavelength")
            v_wl.setncattr("long_name", "band center wavelength")
            v_wl.setncattr("units", "um")

            v_fwhm = ds.createVariable("fwhm", "f4", ("wavelength",), fill_value=False)
            v_fwhm[:] = fwhm_out
            v_fwhm.setncattr("long_name", "band full width at half maximum")
            v_fwhm.setncattr("units", "um")

            v_bnum = ds.createVariable(
                "band_number", "i2", ("wavelength",), fill_value=False
            )
            v_bnum[:] = band_numbers_out
            v_bnum.setncattr("long_name", "1-based original ENVI spectral band number")
            v_bnum.setncattr("units", "1")

            v_bname = ds.createVariable("band_name", str, ("wavelength",))
            for idx, name in enumerate(band_names_out):
                v_bname[idx] = name
            v_bname.setncattr("long_name", "original ENVI header band name")

            v_flagged = ds.createVariable(
                "atcor_flagged_band", "i1", ("wavelength",), fill_value=False
            )
            v_flagged[:] = atcor_flagged_out
            v_flagged.setncattr("long_name", "ATCOR4 flagged spectral band indicator")
            v_flagged.setncattr("flag_values", np.array([0, 1], dtype=np.int8))
            v_flagged.setncattr("flag_meanings", "unflagged_band atcor4_flagged_band")
            v_flagged.setncattr(
                "comment",
                "1 = atmospheric absorption or interpolated band marked with 'band*' by ATCOR4; 0 = unflagged",
            )

            v_good = ds.createVariable(
                "good_band_mask", "i1", ("wavelength",), fill_value=False
            )
            v_good[:] = good_band_mask_out
            v_good.setncattr("long_name", "unflagged good spectral band mask")
            v_good.setncattr("flag_values", np.array([0, 1], dtype=np.int8))
            v_good.setncattr("flag_meanings", "atcor4_flagged_band good_unflagged_band")
            v_good.setncattr(
                "comment",
                "1 = good unflagged band; 0 = ATCOR4-flagged atmospheric absorption/interpolated band",
            )

            # CRS and 2D swath geolocation
            _write_crs_variable(ds, src_crs, epsg)

            v_lat = ds.createVariable(
                "latitude",
                "f8",
                ("line", "sample"),
                zlib=True,
                complevel=complevel,
                shuffle=True,
                chunksizes=chunk_2d,
                fill_value=False,
            )
            v_lat[:, :] = latitude
            v_lat.setncattr("standard_name", "latitude")
            v_lat.setncattr("long_name", "WGS84 pixel center latitude")
            v_lat.setncattr("units", "degrees_north")

            v_lon = ds.createVariable(
                "longitude",
                "f8",
                ("line", "sample"),
                zlib=True,
                complevel=complevel,
                shuffle=True,
                chunksizes=chunk_2d,
                fill_value=False,
            )
            v_lon[:, :] = longitude
            v_lon.setncattr("standard_name", "longitude")
            v_lon.setncattr("long_name", "WGS84 pixel center longitude")
            v_lon.setncattr("units", "degrees_east")

            v_east = ds.createVariable(
                "easting",
                "f8",
                ("line", "sample"),
                zlib=True,
                complevel=complevel,
                shuffle=True,
                chunksizes=chunk_2d,
                fill_value=False,
            )
            v_east[:, :] = easting
            v_east.setncattr("standard_name", "projection_x_coordinate")
            v_east.setncattr("long_name", "UTM Easting coordinate from IGM")
            v_east.setncattr("units", "m")
            v_east.setncattr("grid_mapping", "crs")

            v_north = ds.createVariable(
                "northing",
                "f8",
                ("line", "sample"),
                zlib=True,
                complevel=complevel,
                shuffle=True,
                chunksizes=chunk_2d,
                fill_value=False,
            )
            v_north[:, :] = northing
            v_north.setncattr("standard_name", "projection_y_coordinate")
            v_north.setncattr("long_name", "UTM Northing coordinate from IGM")
            v_north.setncattr("units", "m")
            v_north.setncattr("grid_mapping", "crs")

            # Optional 1D scan-line navigation variables
            if nav_arrays is not None:
                nav_specs: dict[str, tuple[str, str]] = {
                    "nav_gps_time": ("s", "GPS seconds of week at scan-line sync"),
                    "nav_platform_latitude": (
                        "degrees_north",
                        "aircraft platform WGS84 latitude",
                    ),
                    "nav_platform_longitude": (
                        "degrees_east",
                        "aircraft platform WGS84 longitude",
                    ),
                    "nav_platform_altitude": (
                        "m",
                        "aircraft platform altitude above sea level",
                    ),
                    "nav_platform_heading": ("degree", "aircraft platform heading"),
                    "nav_platform_roll": ("degree", "aircraft platform roll angle"),
                    "nav_platform_pitch": ("degree", "aircraft platform pitch angle"),
                    "nav_platform_speed": ("m s-1", "aircraft platform ground speed"),
                }
                for var_name, (units, long_name) in nav_specs.items():
                    v_nav = ds.createVariable(
                        var_name,
                        "f8",
                        ("line",),
                        zlib=True,
                        complevel=complevel,
                        shuffle=True,
                        fill_value=False,
                    )
                    v_nav[:] = nav_arrays[var_name]
                    v_nav.setncattr("units", units)
                    v_nav.setncattr("long_name", long_name)

            # Reflectance cube (streamed in line blocks)
            ref_dtype = "f4" if as_float32 else "i2"
            v_ref = ds.createVariable(
                "reflectance",
                ref_dtype,
                ("line", "sample", "wavelength"),
                zlib=True,
                complevel=complevel,
                shuffle=True,
                chunksizes=chunk_3d,
                fill_value=False,
            )
            v_ref.setncattr("long_name", "surface_reflectance")
            v_ref.setncattr("units", "1")
            v_ref.setncattr("coordinates", "latitude longitude")

            if not as_float32:
                v_ref.setncattr("scale_factor", np.float64(REFLECTANCE_SCALE_FACTOR))
                v_ref.setncattr("add_offset", np.float64(0.0))
                # Write raw int16 counts directly without auto-scaling
                v_ref.set_auto_maskandscale(False)

            for l0 in range(0, n_lines, STREAM_BLOCK_LINES):
                l1 = min(l0 + STREAM_BLOCK_LINES, n_lines)
                if ref_interleave == "bil":
                    block = np.transpose(ref_mm[l0:l1, :, :], (0, 2, 1))
                elif ref_interleave == "bsq":
                    block = np.transpose(ref_mm[:, l0:l1, :], (1, 2, 0))
                else:  # bip
                    block = ref_mm[l0:l1, :, :]

                block = block[:, :, keep_mask]

                if as_float32:
                    v_ref[l0:l1, :, :] = (
                        block.astype(np.float32) * np.float32(REFLECTANCE_SCALE_FACTOR)
                    )
                else:
                    v_ref[l0:l1, :, :] = np.ascontiguousarray(block, dtype=np.int16)

            # Global attributes
            utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            ds.setncattr("Conventions", "CF-1.8")
            ds.setncattr(
                "title",
                f"RIT SHARE 2012 SpecTIR Hyperspectral Swath ({flightline_id})",
            )
            ds.setncattr("source", "RIT SHARE 2012 SpecTIR")
            ds.setncattr("flightline_id", flightline_id)
            ds.setncattr("source_folder", str(folder))
            ds.setncattr("geometry_mode", "native_unrectified_swath")
            ds.setncattr("nav_file_status", nav_status)
            ds.setncattr("band_mask_name", BAND_MASK_TAG)
            ds.setncattr("n_bands_native", int(n_bands))
            ds.setncattr("n_bands_retained", int(n_out_bands))
            ds.setncattr("n_bands_excluded", int(n_bands - n_out_bands))
            ds.setncattr("wl_min_nm", float(WL_MIN_NM))
            ds.setncattr("wl_max_nm", float(WL_MAX_NM))
            ds.setncattr(
                "excluded_windows_nm",
                "; ".join(f"{lo:.1f}-{hi:.1f}" for lo, hi in EXCLUDED_WINDOWS_NM),
            )
            ds.setncattr("n_atcor_flagged_bands_native", int(atcor_flagged.sum()))
            ds.setncattr("n_good_bands", int(good_band_mask_out.sum()))
            ds.setncattr(
                "history",
                f"{utc_now}: Converted from ENVI BIL + IGM to CF-1.8 NetCDF4 swath "
                f"by spectir_netcdf4_conversion.py",
            )

            if "spectir smoothing" in ref_hdr:
                ds.setncattr("spectir_smoothing", ref_hdr["spectir smoothing"])
            if "savgolay version number" in ref_hdr:
                ds.setncattr(
                    "savgolay_version_number", ref_hdr["savgolay version number"]
                )

            for key, val in atcor_desc.items():
                ds.setncattr(key, val)
            for key, val in log_meta.items():
                ds.setncattr(key, val)

        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    size_mb = out_path.stat().st_size / (1024 * 1024)
    LOGGER.info("Wrote %s (%.2f MB)", out_path, size_mb)
    return out_path


def verify_netcdf_output(
    flightline_id: str,
    input_dir: Path,
    nc_path: Path,
    n_samples_check: int = 25,
    seed: int = 42,
) -> None:
    """Run post-write integrity checks against the source ENVI BIL and IGM binaries."""
    import xarray as xr

    folder = input_dir / flightline_id
    ref_hdr = parse_envi_header(folder / f"{flightline_id}_pol_ref.hdr")
    igm_hdr = parse_envi_header(folder / f"{flightline_id}_rad_igm.hdr")
    src_crs, _ = parse_crs_from_glt_header(folder / f"{flightline_id}_rad_glt.hdr")

    ref_mm, ref_interleave, (n_lines, n_samples, n_bands) = open_envi_memmap(
        folder / f"{flightline_id}_pol_ref.dat", ref_hdr
    )
    igm_mm, igm_interleave, _ = open_envi_memmap(
        folder / f"{flightline_id}_rad_igm.dat", igm_hdr
    )

    wavelengths = _parse_float_array(ref_hdr["wavelength"])
    band_names = _parse_str_list(ref_hdr["band names"])
    atcor_flagged = np.array(
        [1 if "band*" in name else 0 for name in band_names], dtype=np.int8
    )
    keep_mask = get_spectir_clean_band_mask(
        wavelengths.astype(np.float64) * 1000.0,
        atcor_flagged=atcor_flagged,
    )
    kept_native_indices = np.flatnonzero(keep_mask)
    n_out_bands = int(kept_native_indices.size)

    rng = np.random.default_rng(seed)
    check_l = rng.integers(0, n_lines, size=n_samples_check)
    check_s = rng.integers(0, n_samples, size=n_samples_check)
    check_b = rng.integers(0, n_out_bands, size=n_samples_check)

    # 1. Verify via netCDF4.Dataset
    with netCDF4.Dataset(nc_path, mode="r") as ds:
        assert ds.Conventions == "CF-1.8"
        assert ds.variables["reflectance"].shape == (n_lines, n_samples, n_out_bands)
        flagged = np.asarray(ds.variables["atcor_flagged_band"][:], dtype=np.int8)
        good = np.asarray(ds.variables["good_band_mask"][:], dtype=np.int8)
        assert np.array_equal(flagged + good, np.ones(n_out_bands, dtype=np.int8))

    # 2. Verify via xarray with CF decoding
    with xr.open_dataset(nc_path, decode_cf=True) as xds:
        ref_da = xds["reflectance"]
        assert ref_da.shape == (n_lines, n_samples, n_out_bands)

        for li, si, bi in zip(check_l, check_s, check_b):
            native_bi = int(kept_native_indices[int(bi)])
            if ref_interleave == "bil":
                raw_val = int(ref_mm[li, native_bi, si])
            elif ref_interleave == "bsq":
                raw_val = int(ref_mm[native_bi, li, si])
            else:
                raw_val = int(ref_mm[li, si, native_bi])
            expected = raw_val * REFLECTANCE_SCALE_FACTOR
            actual = float(ref_da.isel(line=int(li), sample=int(si), wavelength=int(bi)))
            if not np.isclose(actual, expected, rtol=0.0, atol=1e-6):
                raise AssertionError(
                    f"Reflectance mismatch at ({li}, {si}, {bi}): "
                    f"got {actual}, expected {expected} (raw={raw_val})"
                )

        lat = xds["latitude"].values
        lon = xds["longitude"].values
        assert np.isfinite(lat).all() and np.isfinite(lon).all()

        transformer = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
        for li, si in zip(check_l[:10], check_s[:10]):
            if igm_interleave == "bsq":
                e_val = float(igm_mm[0, li, si])
                n_val = float(igm_mm[1, li, si])
            elif igm_interleave == "bil":
                e_val = float(igm_mm[li, 0, si])
                n_val = float(igm_mm[li, 1, si])
            else:
                e_val = float(igm_mm[li, si, 0])
                n_val = float(igm_mm[li, si, 1])
            exp_lon, exp_lat = transformer.transform(e_val, n_val)
            if not (
                np.isclose(lat[li, si], exp_lat, rtol=0.0, atol=1e-9)
                and np.isclose(lon[li, si], exp_lon, rtol=0.0, atol=1e-9)
            ):
                raise AssertionError(
                    f"Geolocation mismatch at ({li}, {si}): "
                    f"got ({lat[li, si]}, {lon[li, si]}), expected ({exp_lat}, {exp_lon})"
                )

    LOGGER.info("Verification passed for %s (%s)", flightline_id, nc_path.name)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert RIT SHARE 2012 SpecTIR ENVI hyperspectral imagery to "
            "CF-1.8 NetCDF4 swath files."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Root directory containing SpecTIR flightline folders (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for output SpecTIR_<id>.nc files (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--folders",
        nargs="+",
        default=list(DEFAULT_FLIGHTLINES),
        help="One or more flightline subfolder names to convert (default: all 11 flightlines).",
    )
    parser.add_argument(
        "--float32",
        action="store_true",
        help="Store unpacked float32 physical reflectance instead of CF-packed int16.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .nc output files.",
    )
    parser.add_argument(
        "--complevel",
        type=int,
        default=4,
        choices=range(0, 10),
        metavar="0-9",
        help="NetCDF4 zlib compression level (default: 4).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run post-write integrity verification against source ENVI binaries.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_arg_parser().parse_args(argv)

    for flightline_id in args.folders:
        out_path = convert_flightline(
            flightline_id=flightline_id,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            as_float32=args.float32,
            overwrite=args.overwrite,
            complevel=args.complevel,
        )
        if args.verify:
            verify_netcdf_output(
                flightline_id=flightline_id,
                input_dir=args.input_dir,
                nc_path=out_path,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
