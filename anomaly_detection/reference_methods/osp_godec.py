"""
Orthogonal Subspace Projection-Based Go-Decomposition (OSP-GoDec) Anomaly
Detector — Chang et al. (2021).

Reference:
    C.-I. Chang, H. Cao, S. Chen, X. Shang, C. Yu, and M. Song,
    "Orthogonal Subspace Projection-Based Go-Decomposition Approach to Finding
    Low-Rank and Sparsity Matrices for Hyperspectral Anomaly Detection,"
    IEEE Transactions on Geoscience and Remote Sensing, vol. 59, no. 3,
    pp. 2403-2429, March 2021. DOI: 10.1109/TGRS.2020.3002724.

Algorithm:
    Decomposes the valid hyperspectral data matrix ``X`` of shape ``(N, B)``
    into ``X = L + S + N`` subject to ``rank(L) <= m`` and ``card(S) <= k = j * N``
    via alternating orthogonal subspace projection (random Gaussian projection
    ``Psi`` of shape ``(B, m)`` + reduced QR ``Q (Q^T (X - S))`` with SVD
    fallback on ``LinAlgError``) and hard thresholding of the top ``k`` entries
    by magnitude. Pixel-wise anomaly scores are computed as the L2 norm of each
    sparse spectrum in ``S``.

Engineering Notes:
    - ``valid_mask`` extension: excludes masked/non-finite pixels prior to
      flattening and decomposition so invalid swath borders never enter the
      low-rank subspace or sparse cardinality budget, and restores ``(H, W)``
      outputs with ``np.nan`` at invalid positions.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np


def _validate_inputs(
    cube: np.ndarray,
    valid_mask: Optional[np.ndarray],
    m: int,
    j: int,
    eps: float,
    max_iter: int,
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

    H, W, L_bands = arr.shape
    if H < 1 or W < 1 or L_bands < 1:
        raise ValueError(
            f"Cube dimensions must be positive, got shape {(H, W, L_bands)}."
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

    n_valid = int(np.sum(effective_mask))
    if n_valid < 1:
        raise ValueError("No valid finite pixels available for OSP-GoDec.")

    if not isinstance(m, (int, np.integer)) or not (1 <= m <= min(n_valid, L_bands)):
        raise ValueError(
            f"Low-rank order `m` must satisfy 1 <= m <= min(N_valid, L) "
            f"({min(n_valid, L_bands)}), got {m}."
        )
    if not isinstance(j, (int, np.integer)) or j < 1:
        raise ValueError(f"Sparsity order `j` must be an integer >= 1, got {j}.")
    if eps < 0:
        raise ValueError(f"Tolerance `eps` must be non-negative, got {eps}.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError(f"`max_iter` must be an integer >= 1, got {max_iter}.")

    return arr, effective_mask


def detect_osp_godec(
    cube: np.ndarray,
    m: int = 5,
    j: int = 1,
    eps: float = 1e-3,
    max_iter: int = 100,
    seed: Optional[int] = 42,
    valid_mask: Optional[np.ndarray] = None,
    band_first: bool = False,
    return_info: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Compute OSP-GoDec (Chang et al., 2021 Algorithm 1) anomaly detection scores.

    Parameters
    ----------
    cube : np.ndarray
        3D hyperspectral image cube of shape ``(H, W, B)`` (or ``(B, H, W)``
        when ``band_first=True``).
    m : int, default 5
        Rank of the low-rank background matrix ``L`` (``1 <= m <= min(N_valid, B)``).
    j : int, default 1
        Sparsity order per pixel; total cardinality of ``S`` is
        ``k = min(j * N_valid, N_valid * B)``.
    eps : float, default 1e-3
        Stopping threshold for relative squared Frobenius error
        ``||X - L - S||_F^2 / ||X||_F^2``.
    max_iter : int, default 100
        Maximum alternating projection iterations.
    seed : int or None, default 42
        Random seed for generating the Gaussian projection matrix ``Psi`` of
        shape ``(B, m)``.
    valid_mask : np.ndarray of bool, optional
        Boolean mask of shape ``(H, W)`` where ``True`` marks valid pixels.
        Masked pixels are excluded prior to decomposition and assigned ``np.nan``.
    band_first : bool, default False
        If ``True``, interpret ``cube`` as ``(B, H, W)`` and transpose to
        ``(H, W, B)``.
    return_info : bool, default False
        If ``True``, return ``(scores, info)`` with diagnostic metadata and
        reconstructed ``low_rank`` / ``sparse`` cubes.

    Returns
    -------
    scores : np.ndarray
        2D array of shape ``(H, W)`` containing pixel-wise L2 norms of the
        sparse component ``S`` (``np.nan`` on invalid pixels).
    info : dict, optional
        Returned only when ``return_info=True``.
    """
    t0 = time.perf_counter()
    arr, effective_mask = _validate_inputs(
        cube, valid_mask, m, j, eps, max_iter, band_first
    )
    H, W, L_bands = arr.shape

    X = arr[effective_mask]  # (N_valid, L_bands)
    N = X.shape[0]
    k = int(min(j * N, N * L_bands))

    # --- Step 1: Initialization ---
    rng = np.random.default_rng(seed)
    Psi = rng.standard_normal((L_bands, m))

    L_mat = X.copy()
    S_mat = np.zeros_like(X)

    norm_X_sq = float(np.sum(X ** 2))
    n_iter = 0
    rel_err = 0.0
    if norm_X_sq > 1e-16:
        prev_err = np.inf
        # --- Steps 2-4: Alternating OSP & Hard Thresholding ---
        for it in range(1, max_iter + 1):
            n_iter = it
            X_minus_S = X - S_mat
            U = X_minus_S @ Psi  # (N, m)

            try:
                Q, _ = np.linalg.qr(U, mode="reduced")
            except np.linalg.LinAlgError:
                Q, _, _ = np.linalg.svd(U, full_matrices=False)
            L_mat = Q @ (Q.T @ X_minus_S)

            E = X - L_mat
            if k < E.size:
                flat_abs = np.abs(E).ravel()
                top_k_idx = np.argpartition(flat_abs, -k)[-k:]
                S_mat = np.zeros_like(E)
                S_mat.ravel()[top_k_idx] = E.ravel()[top_k_idx]
            else:
                S_mat = E.copy()

            residual = X - L_mat - S_mat
            rel_err = float(np.sum(residual ** 2)) / norm_X_sq

            if rel_err <= eps or abs(prev_err - rel_err) < 1e-7:
                break
            prev_err = rel_err

        anomaly_valid = np.linalg.norm(S_mat, axis=1)
    else:
        anomaly_valid = np.zeros(N, dtype=np.float64)

    scores = np.full((H, W), np.nan, dtype=np.float64)
    scores[effective_mask] = anomaly_valid

    runtime_sec = time.perf_counter() - t0
    if not return_info:
        return scores

    L_cube = np.full((H, W, L_bands), np.nan, dtype=np.float64)
    S_cube = np.full((H, W, L_bands), np.nan, dtype=np.float64)
    L_cube[effective_mask] = L_mat
    S_cube[effective_mask] = S_mat

    info: Dict[str, Any] = {
        "method": "osp_godec_chang2021",
        "m": int(m),
        "j": int(j),
        "k": int(k),
        "eps": float(eps),
        "max_iter": int(max_iter),
        "seed": seed,
        "n_iter": int(n_iter),
        "final_rel_err": float(rel_err),
        "low_rank": L_cube,
        "sparse": S_cube,
        "shape": (H, W, L_bands),
        "n_valid_pixels": int(N),
        "n_masked_pixels": int(H * W - N),
        "runtime_sec": runtime_sec,
    }
    return scores, info
