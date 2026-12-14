"""
Single-Source-of-Truth HySpex Dual VNIR+SWIR Clean 319-Band Mask
================================================================
Defines the verified 319-band clean spectral subset (of 487 native bands,
410.73 - 2500.00 nm) for the 1 cm GSD HySpex collection, excluding:
  - < 425.0 nm          : Blue VNIR detector edge (5 bands)
  - 922.0 - 988.0 nm    : H2O 940 nm overcorrection horn + VNIR/SWIR splice (15 bands)
  - 1105.0 - 1170.0 nm  : H2O 1130 nm overcorrection horn (13 bands)
  - 1305.0 - 1520.0 nm  : H2O 1400 nm band + both overcorrected shoulders (42 bands)
  - 1755.0 - 2080.0 nm  : H2O 1900 nm band + shoulders + CO2 2010/2060 nm doublet (63 bands)
  - > 2350.0 nm         : Low-SNR SWIR tail (30 bands)
Total: 319 retained / 168 excluded bands.
"""

from __future__ import annotations

import numpy as np

WL_MIN_NM: float = 425.0
WL_MAX_NM: float = 2350.0
EXCLUDED_WINDOWS_NM: tuple[tuple[float, float], ...] = (
    (922.0, 988.0),
    (1105.0, 1170.0),
    (1305.0, 1520.0),
    (1755.0, 2080.0),
)
EXPECTED_CLEAN_BANDS: int = 319
BAND_MASK_TAG: str = "clean319"


def get_hyspex_clean_band_mask(
    wl_nm: np.ndarray,
    raw_fill_invalid_mask: np.ndarray | None = None,
    expected_count: int | None = EXPECTED_CLEAN_BANDS,
) -> np.ndarray:
    """
    Build the boolean retained-band mask for the verified 319-band clean HySpex subset.

    Parameters
    ----------
    wl_nm : np.ndarray
        1D array of native HySpex center wavelengths in nanometers (length 487).
    raw_fill_invalid_mask : np.ndarray | None
        Optional 1D boolean mask where True marks bands that are globally invalid/fill.
    expected_count : int | None
        If not None, raises ValueError unless int(keep.sum()) == expected_count.

    Returns
    -------
    np.ndarray
        1D boolean array of shape (len(wl_nm),) with True for retained clean bands.
    """
    wl = np.asarray(wl_nm, dtype=np.float64)
    if wl.ndim != 1:
        raise ValueError(f"Expected 1D wavelength array, got shape {wl.shape}")

    keep = np.isfinite(wl) & (wl >= WL_MIN_NM) & (wl <= WL_MAX_NM)
    for lo_nm, hi_nm in EXCLUDED_WINDOWS_NM:
        keep &= ~((wl >= lo_nm) & (wl <= hi_nm))

    if raw_fill_invalid_mask is not None:
        inv = np.asarray(raw_fill_invalid_mask, dtype=bool)
        if inv.shape != wl.shape:
            raise ValueError(
                f"raw_fill_invalid_mask shape {inv.shape} does not match wl_nm shape {wl.shape}"
            )
        keep &= ~inv

    n_ret = int(keep.sum())
    if expected_count is not None and n_ret != expected_count:
        raise ValueError(
            f"Clean band-mask count mismatch for '{BAND_MASK_TAG}': "
            f"retained {n_ret}/{wl.size} bands, expected {expected_count}."
        )
    return keep


def get_band_mask_metadata(
    wl_nm: np.ndarray,
    raw_fill_invalid_mask: np.ndarray | None = None,
    expected_count: int | None = EXPECTED_CLEAN_BANDS,
) -> dict[str, object]:
    """
    Return standardized HDF5 attribute metadata describing the clean 319-band mask.
    """
    wl = np.asarray(wl_nm, dtype=np.float64)
    keep = get_hyspex_clean_band_mask(
        wl, raw_fill_invalid_mask=raw_fill_invalid_mask, expected_count=expected_count
    )
    return {
        "band_mask_name": BAND_MASK_TAG,
        "n_bands_native": int(wl.size),
        "n_bands_retained": int(keep.sum()),
        "n_bands_excluded": int((~keep).sum()),
        "wl_min_nm": float(WL_MIN_NM),
        "wl_max_nm": float(WL_MAX_NM),
        "excluded_windows_nm": np.asarray(EXCLUDED_WINDOWS_NM, dtype=np.float64),
        "retained_wavelengths_nm": wl[keep].astype(np.float64),
        "retained_band_mask": keep.astype(np.uint8),
    }


def write_band_mask_attrs(
    h5_obj,
    wl_nm: np.ndarray,
    raw_fill_invalid_mask: np.ndarray | None = None,
    expected_count: int | None = EXPECTED_CLEAN_BANDS,
) -> dict[str, object]:
    """Write standardized clean-319 band-mask attributes onto an open HDF5 file/group."""
    md = get_band_mask_metadata(
        wl_nm, raw_fill_invalid_mask=raw_fill_invalid_mask, expected_count=expected_count
    )
    for k, v in md.items():
        h5_obj.attrs[k] = v
    return md
