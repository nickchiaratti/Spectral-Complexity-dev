"""
Global Reed-Xiaoli (GRX) Anomaly Detector — Spectral Python Reference Wrapper.

Reference:
    I. S. Reed and X. Yu, "Adaptive multiple-band CFAR detection of an optical
    pattern with unknown spectral distribution," IEEE Transactions on Acoustics,
    Speech, and Signal Processing, vol. 38, no. 10, pp. 1760-1770, Oct. 1990.

Source Implementation:
    Spectral Python (SPy) library: ``spectral.rx`` and ``spectral.calc_stats``
    (https://www.spectralpython.net/).

Engineering Notes:
    - Calls ``spectral.rx`` and ``spectral.calc_stats`` directly without
      re-implementing the RX Mahalanobis distance or modifying covariance
      estimation (SPy uses unbiased sample covariance with ``ddof=1`` and
      matrix inversion via ``numpy.linalg.inv``).
    - When ``valid_mask`` is provided (or non-finite pixels exist), background
      statistics are computed strictly over valid finite pixels using SPy's
      integer class-mask convention (``mask=effective_mask.astype(np.uint8),
      index=1``), and invalid output pixels are assigned ``np.nan``.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import spectral


def _validate_cube_and_mask(
    cube: np.ndarray,
    valid_mask: Optional[np.ndarray],
    band_first: bool,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    arr = np.asarray(cube)
    if arr.ndim != 3:
        raise ValueError(
            f"Expected 3D hyperspectral cube of shape (H, W, B)"
            f"{' or (B, H, W) when band_first=True' if band_first else ''}, "
            f"got shape {arr.shape}."
        )
    if band_first:
        arr = np.moveaxis(arr, 0, -1)

    H, W, B = arr.shape
    if H < 1 or W < 1 or B < 1:
        raise ValueError(f"Cube dimensions must be positive, got shape {(H, W, B)}.")

    finite_mask = np.all(np.isfinite(arr), axis=-1)
    if valid_mask is not None:
        mask_arr = np.asarray(valid_mask)
        if mask_arr.ndim != 2 or mask_arr.shape != (H, W):
            raise ValueError(
                f"valid_mask must have shape {(H, W)}, got {mask_arr.shape}."
            )
        if mask_arr.dtype != np.bool_:
            raise ValueError(
                f"valid_mask must have boolean dtype, got {mask_arr.dtype}."
            )
        effective_mask = mask_arr & finite_mask
    else:
        effective_mask = finite_mask

    all_valid = bool(np.all(effective_mask))
    if not np.any(effective_mask):
        raise ValueError("No valid finite pixels available for GRX estimation.")

    return arr, effective_mask, all_valid


def detect_grx(
    cube: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    window: Optional[Tuple[int, int]] = None,
    band_first: bool = False,
    return_info: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Compute Global RX anomaly detection scores via Spectral Python (``spectral.rx``).

    Parameters
    ----------
    cube : np.ndarray
        3D hyperspectral image cube of shape ``(H, W, B)`` (or ``(B, H, W)``
        when ``band_first=True``).
    valid_mask : np.ndarray of bool, optional
        Boolean mask of shape ``(H, W)`` where ``True`` marks valid swath pixels
        and ``False`` marks NoData/fill pixels. Invalid pixels are excluded from
        background statistics and assigned ``np.nan`` in the output.
    window : tuple of (int, int), optional
        Optional SPy local sliding-window specification ``(inner, outer)``.
        Defaults to ``None`` (strictly Global RX). Cannot be combined with
        masked or non-finite pixels.
    band_first : bool, default False
        If ``True``, interpret ``cube`` as ``(B, H, W)`` and transpose to
        ``(H, W, B)``.
    return_info : bool, default False
        If ``True``, return ``(scores, info)`` with diagnostic metadata.

    Returns
    -------
    scores : np.ndarray
        2D array of shape ``(H, W)`` containing squared Mahalanobis distances
        (``np.nan`` on invalid pixels).
    info : dict, optional
        Returned only when ``return_info=True``. Contains parameters, runtime,
        valid pixel count, and background statistics (in global mode).
    """
    t0 = time.perf_counter()
    arr, effective_mask, all_valid = _validate_cube_and_mask(
        cube, valid_mask, band_first
    )
    H, W, B = arr.shape
    n_valid = int(np.sum(effective_mask))
    n_masked = int(H * W - n_valid)

    bg = None
    if window is not None:
        if not all_valid:
            raise ValueError(
                "spectral.rx `window` mode does not support masked or non-finite pixels; "
                "use global mode (window=None) or lrx_gatorsense.detect_lrx."
            )
        scores = np.asarray(spectral.rx(arr, window=window), dtype=np.float64)
    else:
        if n_valid < 2:
            raise ValueError(
                f"At least 2 valid pixels are required for covariance estimation, got {n_valid}."
            )
        if all_valid:
            bg = spectral.calc_stats(arr)
            scores = np.asarray(spectral.rx(arr, background=bg), dtype=np.float64)
        else:
            # SPy calc_stats uses an integer class mask where index=1 selects valid pixels.
            spy_mask = effective_mask.astype(np.uint8)
            bg = spectral.calc_stats(arr, mask=spy_mask, index=1)
            scores = np.full((H, W), np.nan, dtype=np.float64)
            valid_pixels = arr[effective_mask]
            scores[effective_mask] = np.asarray(
                spectral.rx(valid_pixels, background=bg), dtype=np.float64
            )

    runtime_sec = time.perf_counter() - t0
    if not return_info:
        return scores

    info: Dict[str, Any] = {
        "method": "grx_spectral",
        "spectral_version": getattr(spectral, "__version__", "unknown"),
        "window": window,
        "shape": (H, W, B),
        "n_valid_pixels": n_valid,
        "n_masked_pixels": n_masked,
        "background_mean": None if bg is None else np.asarray(bg.mean, dtype=np.float64),
        "background_cov": None if bg is None else np.asarray(bg.cov, dtype=np.float64),
        "background_nsamples": None if bg is None else int(bg.nsamples),
        "runtime_sec": runtime_sec,
    }
    return scores, info
