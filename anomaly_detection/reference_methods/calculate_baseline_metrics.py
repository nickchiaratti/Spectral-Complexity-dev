"""
Calculate baseline hyperspectral anomaly detection metrics across all SpecTIR
CF-1.8 NetCDF4 swath files produced by ``spectir_netcdf4_conversion.py``.

Runs the 5 reference anomaly detectors on each ``SpecTIR_*.nc`` reflectance
cube and stores the resulting 2D ``(line, sample)`` score maps as datasets in
each source ``.nc`` file:
    - ``anomaly_fcbad``      (``fcbad.detect_fcbad``)
    - ``anomaly_grx``        (``grx.detect_grx``)
    - ``anomaly_lrx``        (``lrx.detect_lrx``)
    - ``anomaly_lsunrsorad`` (``lsunrsorad.detect_lsunrsorad``)
    - ``anomaly_osp_godec``  (``osp_godec.detect_osp_godec``)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable, List, Tuple

import netCDF4
import numpy as np

_REF_DIR = Path(__file__).resolve().parent
if str(_REF_DIR) not in sys.path:
    sys.path.insert(0, str(_REF_DIR))

from fcbad import detect_fcbad
from grx import detect_grx
from lrx import detect_lrx
from lsunrsorad import detect_lsunrsorad
from osp_godec import detect_osp_godec

DEFAULT_NC_DIR = Path(r"C:\satelliteImagery\share2012\SpecTIR")

BASELINE_DETECTORS: List[Tuple[str, str, Callable[[np.ndarray], np.ndarray]]] = [
    ("FCBAD", "anomaly_fcbad", detect_fcbad),
    ("GRX", "anomaly_grx", detect_grx),
    ("LRX", "anomaly_lrx", detect_lrx),
    ("LSUNRSORAD", "anomaly_lsunrsorad", detect_lsunrsorad),
    ("OSP-GoDec", "anomaly_osp_godec", detect_osp_godec),
]


def process_netcdf_file(nc_path: Path, skip_existing: bool = False) -> None:
    """Run all 5 baseline anomaly detectors on ``nc_path`` and store results in-place."""
    if not nc_path.is_file():
        raise FileNotFoundError(f"NetCDF4 file not found: {nc_path}")

    with netCDF4.Dataset(nc_path, mode="a") as ds:
        if "reflectance" not in ds.variables:
            raise KeyError(f"Missing 'reflectance' dataset in {nc_path}")

        n_lines = len(ds.dimensions["line"])
        n_samples = len(ds.dimensions["sample"])
        chunk_2d = (min(256, n_lines), min(256, n_samples))

        pending = [
            (label, var_name, fn)
            for label, var_name, fn in BASELINE_DETECTORS
            if not (skip_existing and var_name in ds.variables)
        ]
        if not pending:
            print(f"[{nc_path.name}] All 5 baseline datasets already exist; skipping.")
            return

        raw_cube = np.asarray(ds.variables["reflectance"][:], dtype=np.float32)
        print(f"[{nc_path.name}] Loaded reflectance cube shape={raw_cube.shape}, dtype={raw_cube.dtype}")

        for label, var_name, fn in pending:
            t0 = time.perf_counter()
            print(f"  Running {label}...")
            scores = np.asarray(fn(raw_cube), dtype=np.float32)
            if scores.shape != (n_lines, n_samples):
                raise ValueError(
                    f"Detector '{label}' returned shape {scores.shape}, "
                    f"expected {(n_lines, n_samples)}."
                )

            if var_name in ds.variables:
                v_out = ds.variables[var_name]
            else:
                v_out = ds.createVariable(
                    var_name,
                    "f4",
                    ("line", "sample"),
                    zlib=True,
                    complevel=4,
                    shuffle=True,
                    chunksizes=chunk_2d,
                    fill_value=np.nan,
                )
            v_out[:, :] = scores
            v_out.setncattr("long_name", f"{label} anomaly detection score")
            v_out.setncattr("units", "1")
            v_out.setncattr("coordinates", "latitude longitude")
            v_out.setncattr("grid_mapping", "crs")
            elapsed = time.perf_counter() - t0
            print(f"  Saved '{var_name}' to {nc_path.name} ({elapsed:.2f}s)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute and store 5 baseline anomaly detector score maps in SpecTIR NetCDF4 files."
    )
    parser.add_argument(
        "--nc-dir",
        type=Path,
        default=DEFAULT_NC_DIR,
        help="Directory containing SpecTIR_*.nc files.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="SpecTIR_*.nc",
        help="Glob pattern for NetCDF4 files in --nc-dir.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip baseline datasets that already exist in a file.",
    )
    args = parser.parse_args()

    if not args.nc_dir.is_dir():
        raise FileNotFoundError(f"NetCDF4 directory not found: {args.nc_dir}")

    nc_files = sorted(args.nc_dir.glob(args.pattern))
    if not nc_files:
        raise FileNotFoundError(
            f"No files matching '{args.pattern}' found in {args.nc_dir}"
        )

    print(f"Found {len(nc_files)} NetCDF4 file(s) in {args.nc_dir}")
    for nc_path in nc_files:
        process_netcdf_file(nc_path, skip_existing=args.skip_existing)


if __name__ == "__main__":
    main()
