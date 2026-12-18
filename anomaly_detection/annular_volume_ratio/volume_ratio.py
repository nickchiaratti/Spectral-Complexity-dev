"""
Annular Volume Ratio Anomaly Detector (Architecture B / B1-Direct).

Implements the standalone Architecture B1-Direct hyperspectral anomaly detector
using the Three-Endmember Normalized Volume Metric (``Vol_{n*}^{3EM}``, default
``n* = 5``) over a dense inner square window ``W_in`` and a 4-bar outer annulus
``Omega`` separated by a guard band.

Score Definition:
    For each valid interior pixel ``(r, c)``, the detector extracts ``n*``
    endmembers via sequential Max-D orthogonal projection (anchored at the
    minimum-norm spectrum) independently on ``W_in`` and ``Omega``, obtaining
    orthogonal simplex heights ``h_1, ..., h_{n*-1}``. The normalized volume
    metric is:

        Vol_{n*}^{3EM}(S) = sum_{m=3}^{n*} (prod_{j=1}^{m-1} h_j)^{2 / (m - 1)}

    For ``n* = 5``:
        Vol_5^{3EM}(S) = h_1 h_2 + (h_1 h_2 h_3)^{2/3} + (h_1 h_2 h_3 h_4)^{1/2}

    The anomaly score is the scale-invariant square-root volume ratio:

        Score(r, c) = sqrt( Vol_{n*}^{3EM}(W_in) / (Vol_{n*}^{3EM}(Omega)) )

Engineering Notes:
    - Self-contained: depends only on ``numpy`` and the Python standard library
      (no dependency on ``SpecComplex.py`` or other project modules).
    - Preserves border handling: only interior pixels with a complete outer
      4-bar annulus are evaluated; unscored border pixels and masked pixels are
      assigned ``np.nan``.
    - ``valid_mask`` excludes masked/non-finite pixels from both ``W_in`` and
      ``Omega``; windows failing ``min_valid_frac_in`` or ``min_valid_frac_omega``
      are assigned ``np.nan`` and counted in ``info["insufficient_windows"]``.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np


def _validate_inputs(
    cube: np.ndarray,
    inner_width: int,
    guard_width: int,
    bar_thickness: int,
    bar_spacing: int,
    n_endmembers: int,
    valid_mask: Optional[np.ndarray],
    band_first: bool,
    min_valid_frac_in: float,
    min_valid_frac_omega: float,
) -> Tuple[np.ndarray, np.ndarray, np.dtype]:
    raw_arr = np.asarray(cube)
    input_dtype = raw_arr.dtype
    arr = np.asarray(raw_arr, dtype=np.float64)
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

    if not isinstance(inner_width, (int, np.integer)) or inner_width < 3 or inner_width % 2 != 1:
        raise ValueError(f"inner_width must be an odd integer >= 3, got {inner_width}.")
    if not isinstance(guard_width, (int, np.integer)) or guard_width < 0:
        raise ValueError(f"guard_width must be an integer >= 0, got {guard_width}.")
    if not isinstance(bar_thickness, (int, np.integer)) or bar_thickness < 1:
        raise ValueError(f"bar_thickness must be an integer >= 1, got {bar_thickness}.")
    if not isinstance(bar_spacing, (int, np.integer)) or bar_spacing < 0:
        raise ValueError(f"bar_spacing must be an integer >= 0, got {bar_spacing}.")
    if not isinstance(n_endmembers, (int, np.integer)) or n_endmembers < 3:
        raise ValueError(f"n_endmembers must be an integer >= 3, got {n_endmembers}.")
    if not (0.0 < min_valid_frac_in <= 1.0):
        raise ValueError(
            f"min_valid_frac_in must be in (0, 1], got {min_valid_frac_in}."
        )
    if not (0.0 < min_valid_frac_omega <= 1.0):
        raise ValueError(
            f"min_valid_frac_omega must be in (0, 1], got {min_valid_frac_omega}."
        )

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

    if not np.any(effective_mask):
        raise ValueError("No valid finite pixels available for annular volume ratio.")

    return arr, effective_mask, input_dtype


def _build_inner_kernel(inner_width: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build dense ``inner_width x inner_width`` square offset kernel."""
    hw = inner_width // 2
    gy, gx = np.meshgrid(
        np.arange(-hw, hw + 1, dtype=np.int64),
        np.arange(-hw, hw + 1, dtype=np.int64),
        indexing="ij",
    )
    return gy.ravel(), gx.ravel()


def _build_4bar_kernel(
    inner_width: int,
    guard_width: int,
    bar_thickness: int,
    bar_spacing: int,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """
    Build 4-bar outer annulus offset kernel around ``W_in``.

    Each bar spans length ``L = inner_width + 2 * guard_width`` (corners
    omitted) at radial offsets ``g0, g0 + 1, ..., g0 + bar_thickness - 1``,
    where ``g0 = (inner_width // 2) + guard_width + 1``.

    Along each bar of length ``L``:
      - ``bar_spacing == 0`` selects all ``L`` pixels.
      - ``bar_spacing > 0`` skips ``bar_spacing`` pixels between consecutive
        selections (``step = bar_spacing + 1``) and distributes any leftover
        unselected pixels equally at the two ends of the bar.
    """
    bar_length = inner_width + 2 * guard_width
    half_bar = (bar_length - 1) // 2
    g0 = (inner_width // 2) + guard_width + 1
    half_width = g0 + bar_thickness - 1

    step = bar_spacing + 1
    n_sel = (bar_length - 1) // step + 1
    span = (n_sel - 1) * step
    remainder = (bar_length - 1) - span
    start_pad = remainder // 2
    pos = (start_pad + np.arange(n_sel, dtype=np.int64) * step) - half_bar

    drs = []
    dcs = []
    for dt in range(bar_thickness):
        g = g0 + dt
        # Top bar (-g, pos) and Bottom bar (+g, pos)
        drs.append(np.full(n_sel, -g, dtype=np.int64))
        dcs.append(pos)
        drs.append(np.full(n_sel, +g, dtype=np.int64))
        dcs.append(pos)
        # Left bar (pos, -g) and Right bar (pos, +g)
        drs.append(pos)
        dcs.append(np.full(n_sel, -g, dtype=np.int64))
        drs.append(pos)
        dcs.append(np.full(n_sel, +g, dtype=np.int64))

    return np.concatenate(drs), np.concatenate(dcs), half_width, int(n_sel)


def _vol_3em_single(
    samples: np.ndarray,
    n_endmembers: int,
    eps_h: float,
) -> float:
    """
    Compute ``Vol_{n*}^{3EM}(S)`` for a 2D array ``samples`` of shape ``(N, B)``
    using sequential Max-D orthogonal projection anchored at the minimum-norm
    spectrum.
    """
    cnt, n_bands = samples.shape
    if cnt < 2:
        return 0.0

    sq_norms = np.einsum("ij,ij->i", samples, samples)
    idx_max = int(np.argmax(sq_norms))
    idx_min = int(np.argmin(sq_norms))
    if idx_max == idx_min:
        return 0.0

    r_loc = samples - samples[idx_min]
    res_sq = np.einsum("ij,ij->i", r_loc, r_loc)
    res_sq[idx_min] = -np.inf
    res_sq[idx_max] = -np.inf

    n_heights = n_endmembers - 1
    heights = np.zeros(n_heights, dtype=np.float64)
    basis = np.zeros((n_heights, n_bands), dtype=np.float64)

    v0 = r_loc[idx_max]
    h1 = float(np.linalg.norm(v0))
    if h1 > eps_h:
        heights[0] = h1
        u0 = v0 / h1
        basis[0] = u0
        dots = r_loc @ u0
        res_sq -= dots * dots
        res_sq[idx_min] = -np.inf
        res_sq[idx_max] = -np.inf

        for k in range(1, n_heights):
            best_j = int(np.argmax(res_sq))
            if not np.isfinite(res_sq[best_j]):
                break
            res_sq[best_j] = -np.inf

            vec = r_loc[best_j]
            v_new = vec - (basis[:k] @ vec) @ basis[:k]
            hj = float(np.linalg.norm(v_new))
            if hj > eps_h:
                heights[k] = hj
                uk = v_new / hj
                basis[k] = uk
                if k < n_heights - 1:
                    dots = r_loc @ uk
                    res_sq -= dots * dots
                    res_sq[best_j] = -np.inf
            else:
                break

    vol = 0.0
    prod = heights[0]
    for m in range(3, n_endmembers + 1):
        prod *= heights[m - 2]
        vol += prod ** (2.0 / (m - 1))
    return float(vol)


def detect_volume_ratio(
    cube: np.ndarray,
    inner_width: int = 3,
    guard_width: int = 3,
    bar_thickness: int = 1,
    bar_spacing: int = 0,
    n_endmembers: int = 5,
    valid_mask: Optional[np.ndarray] = None,
    band_first: bool = False,
    min_valid_frac_in: float = 1,
    min_valid_frac_omega: float = 1,
    return_info: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Compute Architecture B (B1-Direct) annular volume ratio anomaly scores.

    Parameters
    ----------
    cube : np.ndarray
        3D hyperspectral image cube of shape ``(H, W, B)`` (or ``(B, H, W)``
        when ``band_first=True``).
    inner_width : int, default 13
        Side length of the dense inner square window ``W_in`` (odd integer >= 3).
    guard_width : int, default 5
        Guard band thickness (pixels) on each side of ``W_in``. The guard
        square has side ``inner_width + 2 * guard_width``.
    bar_thickness : int, default 1
        Radial thickness (pixels) of each of the 4 outer annulus bars.
    bar_spacing : int, default 0
        Number of pixels skipped between consecutive selected pixels along each
        bar. ``0`` selects all pixels in each bar; values ``> 0`` skip
        ``bar_spacing`` pixels between selections and distribute any leftover
        unselected pixels equally at the two ends of each bar.
    n_endmembers : int, default 5
        Number of Max-D endmembers ``n*`` used in ``Vol_{n*}^{3EM}`` (>= 3).
    valid_mask : np.ndarray of bool, optional
        Boolean mask of shape ``(H, W)`` where ``True`` marks valid pixels.
        Masked or non-finite pixels are excluded from ``W_in`` and ``Omega``
        and assigned ``np.nan`` in the output.
    band_first : bool, default False
        If ``True``, interpret ``cube`` as ``(B, H, W)`` and transpose to
        ``(H, W, B)``.
    min_valid_frac_in : float, default 0.90
        Minimum fraction of valid pixels required inside ``W_in``.
    min_valid_frac_omega : float, default 0.85
        Minimum fraction of valid pixels required inside ``Omega``.
    return_info : bool, default False
        If ``True``, return ``(scores, info)`` with diagnostic metadata.

    Returns
    -------
    scores : np.ndarray
        2D float64 array of shape ``(H, W)`` containing annular volume ratio
        anomaly scores (``np.nan`` on unscored border or invalid pixels).
    info : dict, optional
        Returned only when ``return_info=True``.
    """
    t0 = time.perf_counter()
    arr, effective_mask, input_dtype = _validate_inputs(
        cube=cube,
        inner_width=inner_width,
        guard_width=guard_width,
        bar_thickness=bar_thickness,
        bar_spacing=bar_spacing,
        n_endmembers=n_endmembers,
        valid_mask=valid_mask,
        band_first=band_first,
        min_valid_frac_in=min_valid_frac_in,
        min_valid_frac_omega=min_valid_frac_omega,
    )
    H, W, B = arr.shape
    eps = float(np.finfo(input_dtype).eps)

    dr_in, dc_in = _build_inner_kernel(inner_width)
    dr_om, dc_om, half_width, n_bar_selected = _build_4bar_kernel(
        inner_width=inner_width,
        guard_width=guard_width,
        bar_thickness=bar_thickness,
        bar_spacing=bar_spacing,
    )

    n_in_nominal = int(dr_in.size)
    n_om_nominal = int(dr_om.size)
    min_cnt_in = int(math.ceil(min_valid_frac_in * n_in_nominal - 1e-9))
    min_cnt_om = int(math.ceil(min_valid_frac_omega * n_om_nominal - 1e-9))
    eps_h = math.sqrt(float(B)) * float(np.finfo(np.float64).eps)

    scores = np.full((H, W), np.nan, dtype=np.float64)
    all_valid = bool(np.all(effective_mask))

    evaluated_windows = 0
    insufficient_windows = 0

    for row in range(half_width, H - half_width):
        rows_in = row + dr_in
        rows_om = row + dr_om
        for col in range(half_width, W - half_width):
            if not effective_mask[row, col]:
                continue

            cols_in = col + dc_in
            cols_om = col + dc_om

            if all_valid:
                in_samples = arr[rows_in, cols_in, :]
                om_samples = arr[rows_om, cols_om, :]
            else:
                sel_in = effective_mask[rows_in, cols_in]
                if int(np.count_nonzero(sel_in)) < min_cnt_in:
                    insufficient_windows += 1
                    continue
                sel_om = effective_mask[rows_om, cols_om]
                if int(np.count_nonzero(sel_om)) < min_cnt_om:
                    insufficient_windows += 1
                    continue
                in_samples = arr[rows_in[sel_in], cols_in[sel_in], :]
                om_samples = arr[rows_om[sel_om], cols_om[sel_om], :]

            v_in = _vol_3em_single(in_samples, n_endmembers, eps_h)
            v_om = _vol_3em_single(om_samples, n_endmembers, eps_h)
            scores[row, col] = math.sqrt(v_in / (v_om))
            evaluated_windows += 1

    runtime_sec = time.perf_counter() - t0
    if not return_info:
        return scores

    n_valid = int(np.sum(effective_mask))
    info: Dict[str, Any] = {
        "method": "annular_volume_ratio_archB",
        "inner_width": int(inner_width),
        "guard_width": int(guard_width),
        "bar_thickness": int(bar_thickness),
        "bar_spacing": int(bar_spacing),
        "n_endmembers": int(n_endmembers),
        "guard_window_size": int(inner_width + 2 * guard_width),
        "outer_window_size": int(2 * half_width + 1),
        "nominal_inner_pixels": n_in_nominal,
        "nominal_bar_pixels_per_side": n_bar_selected,
        "nominal_annulus_pixels": n_om_nominal,
        "shape": (H, W, B),
        "n_valid_pixels": n_valid,
        "n_masked_pixels": int(H * W - n_valid),
        "evaluated_windows": int(evaluated_windows),
        "insufficient_windows": int(insufficient_windows),
        "runtime_sec": runtime_sec,
    }
    return scores, info
