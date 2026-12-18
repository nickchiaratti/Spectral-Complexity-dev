"""
Fuzzy Cluster Based Anomaly Detection (FCBAD) — GatorSense Translation.

Reference:
    P. C. Hytla, R. C. Hardie, M. T. Eismann, and J. Meola, "Anomaly detection
    in hyperspectral imagery: comparison of methods using diurnal and seasonal
    data," Journal of Applied Remote Sensing, vol. 3, no. 1, 033546, 2009.

Source Implementation Translated:
    ``fcbad_anomaly.m`` from GatorSense ``hsi_toolkit``
    (https://github.com/GatorSense/hsi_toolkit/blob/master/anomaly_detectors/fcbad_anomaly.m),
    authored by Taylor C. Glenn (2012-08-08) and edited by Alina Zare (2018-05-05).

Engineering Notes:
    - Replicates GatorSense's ``util/img_det.m`` masking behavior: extracts only
      valid finite pixels before clustering and covariance estimation, then maps
      output scores back to ``(H, W)`` with ``np.nan`` on invalid pixels.
    - Replicates MATLAB Fuzzy Logic Toolbox ``fcm(data, n_cluster, opt)``
      (``initfcm`` + ``stepfcm``) in pure NumPy with exact canonical options
      from ``fcbad_anomaly.m`` line 35: ``fuzzifier=2.0``, ``max_iter=500``,
      ``min_impro=1e-6``, Euclidean distance, and optional ``random_state`` for
      reproducibility.
    - Preserves the exact membership-weighted covariance formula in
      ``fcbad_anomaly.m`` lines 50-59: linear membership weights ``U(i, j)``
      (not ``U(i, j)^m``), normalized by ``sum(U(i, :))``, followed by
      Moore-Penrose pseudoinverse ``np.linalg.pinv(sigma)`` with no added
      regularization.
    - Note on ``fcbad_anomaly.m`` line 40: MATLAB ``idx = max(U, [], 1)``
      returns maximum membership values rather than argmax indices; in Python,
      ``info`` exposes both crisp cluster labels ``cluster_labels`` (argmax)
      and full membership matrix ``memberships`` / ``cluster_centers``.
    - ``fcbad_anomaly.m`` defines no default for ``n_cluster``; default
      ``n_clusters=5`` is provided for convenience.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np


def _validate_inputs(
    cube: np.ndarray,
    valid_mask: Optional[np.ndarray],
    n_clusters: int,
    fuzzifier: float,
    max_iter: int,
    min_impro: float,
    band_first: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(cube, dtype=np.float64)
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

    if not isinstance(n_clusters, (int, np.integer)) or n_clusters < 1:
        raise ValueError(f"n_clusters must be an integer >= 1, got {n_clusters}.")
    if fuzzifier <= 1.0:
        raise ValueError(f"fuzzifier (m) must be > 1.0, got {fuzzifier}.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter}.")
    if min_impro < 0.0:
        raise ValueError(f"min_impro must be >= 0.0, got {min_impro}.")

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

    n_valid = int(np.sum(effective_mask))
    if n_valid < n_clusters:
        raise ValueError(
            f"Number of valid pixels ({n_valid}) must be >= n_clusters ({n_clusters})."
        )

    return arr, effective_mask


def _matlab_fcm(
    data: np.ndarray,
    n_clusters: int,
    fuzzifier: float = 2.0,
    max_iter: int = 500,
    min_impro: float = 1e-6,
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure-NumPy replication of MATLAB Fuzzy Logic Toolbox ``fcm(data, c, opt)``.

    Parameters
    ----------
    data : np.ndarray of shape (N, B)
        Input pixel spectra (matches ``hsi_data'`` passed to MATLAB ``fcm``).
    n_clusters : int
        Number of fuzzy clusters ``c``.
    fuzzifier : float, default 2.0
        Partition matrix exponent ``m`` (``opt(1)``).
    max_iter : int, default 500
        Maximum iterations (``opt(2)``).
    min_impro : float, default 1e-6
        Minimum objective improvement stopping tolerance (``opt(3)``).
    random_state : int, optional
        Seed for ``np.random.default_rng`` initializing ``U`` (``initfcm``).

    Returns
    -------
    centers : np.ndarray of shape (c, B)
        Final cluster centers ``C``.
    U : np.ndarray of shape (c, N)
        Final fuzzy membership matrix ``U`` (columns sum to 1).
    obj_history : np.ndarray
        Objective function values ``J_t`` per iteration.
    """
    n_samples, n_bands = data.shape
    rng = np.random.default_rng(random_state)

    # MATLAB initfcm: random uniform (c, N) normalized across clusters per sample
    U = rng.random((n_clusters, n_samples), dtype=np.float64)
    U /= np.sum(U, axis=0, keepdims=True)

    obj_history = []
    inv_exp = -2.0 / (fuzzifier - 1.0)
    centers = np.zeros((n_clusters, n_bands), dtype=np.float64)

    for it in range(max_iter):
        # MATLAB stepfcm:
        # mf = U .^ expo
        mf = U ** fuzzifier
        # center = mf * data ./ sum(mf, 2)
        mf_sum = np.sum(mf, axis=1, keepdims=True)
        centers = (mf @ data) / mf_sum

        # dist = distfcm(center, data) -> Euclidean distance (c, N)
        # ||x_j - c_i||_2^2 = ||x_j||^2 + ||c_i||^2 - 2 c_i . x_j
        diff_sq = (
            np.sum(centers ** 2, axis=1, keepdims=True)
            + np.sum(data ** 2, axis=1)[np.newaxis, :]
            - 2.0 * (centers @ data.T)
        )
        np.maximum(diff_sq, 0.0, out=diff_sq)
        dist = np.sqrt(diff_sq)

        # obj_fcn = sum(sum((dist .^ 2) .* mf))
        obj_val = float(np.sum(diff_sq * mf))
        obj_history.append(obj_val)

        # U_new = dist .^ (-2 / (expo - 1)) normalized across clusters
        zero_mask = dist == 0.0
        if np.any(zero_mask):
            U_new = np.zeros_like(dist)
            has_zero_col = np.any(zero_mask, axis=0)
            # Samples coinciding with one or more centers share membership equally
            z_counts = np.sum(zero_mask[:, has_zero_col], axis=0, keepdims=True)
            U_new[:, has_zero_col] = zero_mask[:, has_zero_col] / z_counts
            if np.any(~has_zero_col):
                tmp = dist[:, ~has_zero_col] ** inv_exp
                U_new[:, ~has_zero_col] = tmp / np.sum(tmp, axis=0, keepdims=True)
        else:
            tmp = dist ** inv_exp
            U_new = tmp / np.sum(tmp, axis=0, keepdims=True)

        U = U_new

        if it > 0 and abs(obj_history[-1] - obj_history[-2]) < min_impro:
            break

    return centers, U, np.asarray(obj_history, dtype=np.float64)


def detect_fcbad(
    cube: np.ndarray,
    n_clusters: int = 5,
    fuzzifier: float = 2.0,
    max_iter: int = 500,
    min_impro: float = 1e-6,
    random_state: Optional[int] = 42,
    valid_mask: Optional[np.ndarray] = None,
    band_first: bool = False,
    return_info: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Compute Fuzzy Cluster Based Anomaly Detection (FCBAD) scores matching
    GatorSense ``fcbad_anomaly.m``.

    Parameters
    ----------
    cube : np.ndarray
        3D hyperspectral image cube of shape ``(H, W, B)`` (or ``(B, H, W)``
        when ``band_first=True``).
    n_clusters : int, default 5
        Number of fuzzy clusters (``n_cluster`` in ``fcbad_anomaly.m``).
    fuzzifier : float, default 2.0
        FCM partition exponent ``m`` (``opt(1) = 2`` in ``fcbad_anomaly.m``).
    max_iter : int, default 500
        FCM maximum iterations (``opt(2) = 500`` in ``fcbad_anomaly.m``).
    min_impro : float, default 1e-6
        FCM minimum objective improvement (``opt(3) = 1e-6`` in ``fcbad_anomaly.m``).
    random_state : int, optional, default 42
        Random seed for FCM membership initialization. Set to ``None`` for
        non-deterministic initialization.
    valid_mask : np.ndarray of bool, optional
        Boolean mask of shape ``(H, W)`` where ``True`` marks valid pixels.
        Masked pixels are excluded before clustering and assigned ``np.nan``.
    band_first : bool, default False
        If ``True``, interpret ``cube`` as ``(B, H, W)`` and transpose to
        ``(H, W, B)``.
    return_info : bool, default False
        If ``True``, return ``(scores, info)`` with diagnostic metadata.

    Returns
    -------
    scores : np.ndarray
        2D array of shape ``(H, W)`` containing membership-weighted Mahalanobis
        distances (``np.nan`` on invalid pixels).
    info : dict, optional
        Returned only when ``return_info=True``.
    """
    t0 = time.perf_counter()
    arr, effective_mask = _validate_inputs(
        cube, valid_mask, n_clusters, fuzzifier, max_iter, min_impro, band_first
    )
    H, W, B = arr.shape

    # Extract valid pixels matching GatorSense img_det.m
    X_valid = arr[effective_mask]  # (N_valid, B)
    n_valid = X_valid.shape[0]

    # fcbad_anomaly.m lines 35-37: [C, U] = fcm(hsi_data', n_cluster, [2 500 1e-6 0])
    centers, U, obj_history = _matlab_fcm(
        X_valid,
        n_clusters=n_clusters,
        fuzzifier=fuzzifier,
        max_iter=max_iter,
        min_impro=min_impro,
        random_state=random_state,
    )

    # fcbad_anomaly.m lines 43-60: per-cluster membership-weighted covariance + pinv
    # sigma = (sum_j U(i, j) * z_j * z_j^T) / sum_j U(i, j)
    # siginv{i} = pinv(sigma)
    siginv_list = []
    for i in range(n_clusters):
        mu_i = centers[i]  # (B,)
        Z = X_valid - mu_i  # (N_valid, B)
        w = U[i]  # (N_valid,)
        w_sum = float(np.sum(w))
        sigma = (Z.T * w) @ Z / w_sum
        siginv_list.append(np.linalg.pinv(sigma))

    # fcbad_anomaly.m lines 63-74: total membership-weighted Mahalanobis distance
    # fcbad_data(j) = sum_i U(i, j) * (z_{ij}^T * siginv{i} * z_{ij})
    fcbad_valid = np.zeros(n_valid, dtype=np.float64)
    for i in range(n_clusters):
        Z = X_valid - centers[i]
        m_dist_i = np.einsum("nj,jk,nk->n", Z, siginv_list[i], Z)
        fcbad_valid += U[i] * m_dist_i

    scores = np.full((H, W), np.nan, dtype=np.float64)
    scores[effective_mask] = fcbad_valid

    runtime_sec = time.perf_counter() - t0
    if not return_info:
        return scores

    cluster_labels = np.full((H, W), -1, dtype=np.int32)
    cluster_labels[effective_mask] = np.argmax(U, axis=0).astype(np.int32)

    info: Dict[str, Any] = {
        "method": "fcbad_gatorsense",
        "n_clusters": int(n_clusters),
        "fuzzifier": float(fuzzifier),
        "max_iter": int(max_iter),
        "min_impro": float(min_impro),
        "random_state": random_state,
        "fcm_iterations": int(obj_history.size),
        "fcm_final_objective": float(obj_history[-1]),
        "cluster_centers": centers,
        "memberships": U,
        "cluster_labels": cluster_labels,
        "shape": (H, W, B),
        "n_valid_pixels": int(n_valid),
        "n_masked_pixels": int(H * W - n_valid),
        "runtime_sec": runtime_sec,
    }
    return scores, info
