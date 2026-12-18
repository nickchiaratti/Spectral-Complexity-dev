"""Single-source-of-truth clean spectral band mask for RIT SHARE 2012 SpecTIR NetCDF4 cubes.

Extends the 117 native ATCOR4-flagged (`band*`) bands with conservative shoulder,
detector-splice, blue-edge, O2-A/H2O-island, and low-SNR SWIR-tail exclusions.
"""

from __future__ import annotations

import numpy as np

WL_MIN_NM: float = 435.0
WL_MAX_NM: float = 2300.0
EXCLUDED_WINDOWS_NM: tuple[tuple[float, float], ...] = (
    (688.0, 838.0),    # ATCOR4 690-737 + O2-A (751-770) + H2O (794-836) + unflagged 742-746 & 775-789 islands
    (882.0, 1018.0),   # ATCOR4 884-990 (940 nm H2O) + VNIR/SWIR splice jump (996.5-1015.5 nm)
    (1084.0, 1220.0),  # ATCOR4 1098-1174 (1130 nm H2O) + overcorrection/dip shoulders
    (1305.0, 1520.0),  # ATCOR4 1333-1484 (1400 nm H2O) + shoulder flares
    (1740.0, 2085.0),  # ATCOR4 1786-1968 (1900 nm H2O) + shoulders + CO2 2010/2060 nm doublet
)
EXPECTED_CLEAN_BANDS: int = 157
BAND_MASK_TAG: str = "spectir_clean157"


def get_spectir_clean_band_mask(
    wl_nm: np.ndarray,
    atcor_flagged: np.ndarray | None = None,
    expected_count: int | None = EXPECTED_CLEAN_BANDS,
) -> np.ndarray:
    """Build the boolean retained-band mask for the conservative SpecTIR clean subset.

    Parameters
    ----------
    wl_nm : np.ndarray
        1D array of SpecTIR center wavelengths in nanometers (length 360).
        If reading ``wavelength`` from ``SpecTIR_*.nc`` (which is in ``um``),
        multiply by ``1000.0`` first.
    atcor_flagged : np.ndarray | None
        Optional 1D array where non-zero marks ATCOR4 ``band*`` flagged bands.
    expected_count : int | None
        If not None, raises ValueError unless ``int(keep.sum()) == expected_count``.
    """
    wl = np.asarray(wl_nm, dtype=np.float64)
    if wl.ndim != 1:
        raise ValueError(f"Expected 1D wavelength array, got shape {wl.shape}")

    keep = np.isfinite(wl) & (wl >= WL_MIN_NM) & (wl <= WL_MAX_NM)
    for lo_nm, hi_nm in EXCLUDED_WINDOWS_NM:
        keep &= ~((wl >= lo_nm) & (wl <= hi_nm))

    if atcor_flagged is not None:
        flagged = np.asarray(atcor_flagged, dtype=bool)
        if flagged.shape != wl.shape:
            raise ValueError(
                f"atcor_flagged shape {flagged.shape} does not match wl_nm shape {wl.shape}"
            )
        keep &= ~flagged

    n_ret = int(keep.sum())
    if expected_count is not None and n_ret != expected_count:
        raise ValueError(
            f"Clean band-mask count mismatch for '{BAND_MASK_TAG}': "
            f"retained {n_ret}/{wl.size} bands, expected {expected_count}."
        )
    return keep
