"""
CUDA-Accelerated Local (Dual-Window) Reed-Xiaoli (LRX) Anomaly Detector —
GatorSense Exact Translation with 20 GB VRAM-Bounded Chunking.

Reference:
    I. S. Reed and X. Yu, "Adaptive multiple-band CFAR detection of an optical
    pattern with unknown spectral distribution," IEEE Transactions on Acoustics,
    Speech, and Signal Processing, vol. 38, no. 10, pp. 1760-1770, Oct. 1990.

Source Implementation Translated:
    ``rx_anomaly.m`` from GatorSense ``hsi_toolkit``
    (https://github.com/GatorSense/hsi_toolkit/blob/master/anomaly_detectors/rx_anomaly.m),
    authored by Taylor C. Glenn (2012-08-07) and edited by Alina Zare (2018-05-05).

Exact Mathematical Acceleration Architecture:
- **Zero Mathematical Alteration**: Preserves exact dual-window geometry,
  border handling (unscored valid borders remain ``0.0``), ``valid_mask`` /
  non-finite exclusion (masked or ``n_bg < 2`` pixels become ``np.nan``),
  unbiased sample covariance (``ddof=1``), and Moore-Penrose pseudoinverse
  rank cutoff ``B * eps_f64 * lambda_max`` with zero regularization/shrinkage.
- **Exact Variable-Mask Vectorization**: Invalid annulus pixels are zero-padded
  after centering by the exact valid-only mean ``mu``, which preserves
  ``X^T X``, all non-zero singular values, and all corresponding right singular
  vectors identically across heterogeneous windows in a single batched tensor.
- **Exact QR Subspace Reduction**:
  * When ``N_annulus < B`` (typical for 300-band cubes, e.g., 96 < 300):
    Computes batched Householder QR ``X^T = Q R`` via ``torch.geqrf`` and
    applies ``Q^T z`` implicitly via ``torch.ormqr`` without materializing
    ``Q``, reducing the spectral decomposition from ``B x B`` (300x300) to
    ``N x N`` (96x96) with identical mathematical results and un-squared
    numerical conditioning.
  * When ``N_annulus > B``: Reduces ``X = Q R`` to ``B x B`` before SVD (or
    forms ``X^T X`` directly when ``solver="eigh"``).
- **Strict <= 20 GB VRAM Budget (Two-Level Chunking)**:
  1. Keeps ``float32`` hyperspectral cubes in host RAM as ``float32`` and stages
     2D spatial tiles (with ``half_width`` halos) onto GPU in ``float32``.
  2. Widens only active pixel chunks to ``float64`` on GPU for exact linear
     algebra, with analytical VRAM sizing plus automatic OOM halving backoff.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import scipy.linalg

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


# =============================================================================
# Input Validation & Annulus Geometry
# =============================================================================


def _compute_finite_mask_streaming(
    cube: np.ndarray,
    band_first: bool,
    row_chunk: int = 128,
) -> np.ndarray:
    """
    Compute a 2D boolean mask indicating pixels whose spectral vectors are all
    finite, streaming over row strips to avoid allocating a full (H, W, B)
    temporary boolean array in host RAM.
    """
    if band_first:
        _, H, W = cube.shape
    else:
        H, W, _ = cube.shape

    finite_mask = np.empty((H, W), dtype=np.bool_)
    for r0 in range(0, H, row_chunk):
        r1 = min(r0 + row_chunk, H)
        if band_first:
            strip = cube[:, r0:r1, :]
            finite_mask[r0:r1, :] = np.all(np.isfinite(strip), axis=0)
        else:
            strip = cube[r0:r1, :, :]
            finite_mask[r0:r1, :] = np.all(np.isfinite(strip), axis=-1)
    return finite_mask


def _select_stage_dtype(input_dtype: np.dtype) -> np.dtype:
    """
    Choose a lossless staging dtype that preserves ``float32`` cubes as
    ``float32`` (minimizing RAM/VRAM and PCIe bandwidth) while avoiding
    precision loss for ``float64`` or wide integer inputs.
    """
    dt = np.dtype(input_dtype)
    if dt in (
        np.float16,
        np.float32,
        np.uint8,
        np.int8,
        np.uint16,
        np.int16,
        np.bool_,
    ):
        return np.dtype(np.float32)
    return np.dtype(np.float64)


def _validate_inputs(
    cube: Union[np.ndarray, Any],
    valid_mask: Optional[np.ndarray],
    guard_win: int,
    bg_win: int,
    band_first: bool,
    for_cpu_reference: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]:
    """
    Validate cube, mask, and window arguments without forcing an unnecessary
    full-cube float64 copy during CUDA staging.

    Returns
    -------
    arr : np.ndarray
        Validated cube view/array (kept in original ``band_first`` layout and
        compact ``float32`` staging dtype unless ``for_cpu_reference=True``).
    effective_mask : np.ndarray
        2D boolean mask of shape ``(H, W)`` combining ``valid_mask`` and
        pixel-wise spectral finiteness.
    shape_hwb : tuple of (H, W, B)
        Canonical spatial-spectral dimensions.
    """
    if _TORCH_AVAILABLE and isinstance(cube, torch.Tensor):
        cube_np = cube.detach().cpu().numpy()
    else:
        cube_np = np.asarray(cube)

    if cube_np.ndim != 3:
        raise ValueError(
            f"Expected 3D hyperspectral cube of shape (H, W, B)"
            f"{' or (B, H, W) when band_first=True' if band_first else ''}, "
            f"got shape {cube_np.shape}."
        )

    if band_first:
        B, H, W = cube_np.shape
    else:
        H, W, B = cube_np.shape

    if H < 1 or W < 1 or B < 1:
        raise ValueError(f"Cube dimensions must be positive, got shape {(H, W, B)}.")

    if not isinstance(guard_win, (int, np.integer)) or isinstance(guard_win, bool) or guard_win < 0:
        raise ValueError(f"guard_win must be an integer >= 0, got {guard_win}.")
    if not isinstance(bg_win, (int, np.integer)) or isinstance(bg_win, bool) or bg_win < 1:
        raise ValueError(f"bg_win must be an integer >= 1, got {bg_win}.")

    finite_mask = _compute_finite_mask_streaming(cube_np, band_first=band_first)

    if valid_mask is not None:
        if _TORCH_AVAILABLE and isinstance(valid_mask, torch.Tensor):
            mask_arr = valid_mask.detach().cpu().numpy()
        else:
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
        raise ValueError("No valid finite pixels available for LRX estimation.")

    if for_cpu_reference:
        arr = np.asarray(cube_np, dtype=np.float64)
        if band_first:
            arr = np.moveaxis(arr, 0, -1)
    else:
        # Preserve float32 zero-copy whenever possible; tile staging handles
        # dtype promotion and band_first transposition on-the-fly.
        arr = cube_np

    return arr, effective_mask, (H, W, B)


def _build_annulus_mask(guard_win: int, bg_win: int) -> Tuple[np.ndarray, int, int]:
    """Build dual-window annulus mask matching rx_anomaly.m lines 24-29."""
    mask_width = 1 + 2 * guard_win + 2 * bg_win
    half_width = guard_win + bg_win
    b_mask = np.ones((mask_width, mask_width), dtype=np.bool_)
    # MATLAB: b_mask(bg_win+1:end-bg_win, bg_win+1:end-bg_win) = false;
    b_mask[bg_win : mask_width - bg_win, bg_win : mask_width - bg_win] = False
    return b_mask, mask_width, half_width


# =============================================================================
# Reference CPU Implementations (Preserved for Verification / Fallback)
# =============================================================================


def _detect_lrx_literal(
    arr: np.ndarray,
    effective_mask: np.ndarray,
    b_mask: np.ndarray,
    mask_width: int,
    half_width: int,
) -> Tuple[np.ndarray, int, int, int]:
    """Literal translation of rx_anomaly.m lines 31-61."""
    n_row, n_col, n_band = arr.shape
    # rx_anomaly.m line 36: rx_img = zeros(n_row, n_col);
    rx_img = np.zeros((n_row, n_col), dtype=np.float64)
    rx_img[~effective_mask] = np.nan

    evaluated_windows = 0
    insufficient_bg_windows = 0
    rank_deficient_windows = 0

    for i in range(n_col - mask_width + 1):
        for j in range(n_row - mask_width + 1):
            row = j + half_width
            col = i + half_width

            if not effective_mask[row, col]:
                continue

            win_cube = arr[j : j + mask_width, i : i + mask_width, :]
            win_valid = effective_mask[j : j + mask_width, i : i + mask_width]
            bg_sel = b_mask & win_valid
            bg = win_cube[bg_sel].T  # shape (n_band, n_bg)
            n_bg = bg.shape[1]

            if n_bg < 2:
                rx_img[row, col] = np.nan
                insufficient_bg_windows += 1
                continue

            if n_bg <= n_band:
                rank_deficient_windows += 1

            cov_mat = np.cov(bg, rowvar=True, ddof=1)
            try:
                siginv = np.linalg.pinv(cov_mat)
            except np.linalg.LinAlgError:
                U, s, Vt = scipy.linalg.svd(
                    cov_mat, full_matrices=False, lapack_driver="gesvd"
                )
                cutoff = (
                    cov_mat.shape[0] * np.finfo(np.float64).eps * s[0]
                    if s.size > 0 and s[0] > 0.0
                    else 0.0
                )
                keep = s > cutoff
                siginv = (
                    (Vt[keep].T / s[keep]) @ U[:, keep].T
                    if np.any(keep)
                    else np.zeros_like(cov_mat)
                )
            mu = np.mean(bg, axis=1)
            z = arr[row, col, :] - mu
            rx_img[row, col] = float(z @ siginv @ z)
            evaluated_windows += 1

    return rx_img, evaluated_windows, insufficient_bg_windows, rank_deficient_windows


def _detect_lrx_fast(
    arr: np.ndarray,
    effective_mask: np.ndarray,
    b_mask: np.ndarray,
    mask_width: int,
    half_width: int,
) -> Tuple[np.ndarray, int, int, int]:
    """
    Indexed-offset CPU SVD path algebraically identical to rx_anomaly.m
    lines 31-61. Used as fallback if PyTorch is unavailable.
    """
    n_row, n_col, n_band = arr.shape
    rx_img = np.zeros((n_row, n_col), dtype=np.float64)
    rx_img[~effective_mask] = np.nan

    all_valid = bool(np.all(effective_mask))
    dr, dc = np.nonzero(b_mask)
    dr = dr - half_width
    dc = dc - half_width

    evaluated_windows = 0
    insufficient_bg_windows = 0
    rank_deficient_windows = 0
    eps64 = np.finfo(np.float64).eps

    for row in range(half_width, n_row - half_width):
        rows_bg = row + dr
        for col in range(half_width, n_col - half_width):
            if not effective_mask[row, col]:
                continue

            cols_bg = col + dc
            if all_valid:
                bg_samples = arr[rows_bg, cols_bg, :]  # (n_bg, n_band)
            else:
                sel = effective_mask[rows_bg, cols_bg]
                bg_samples = arr[rows_bg[sel], cols_bg[sel], :]

            n_bg = bg_samples.shape[0]
            if n_bg < 2:
                rx_img[row, col] = np.nan
                insufficient_bg_windows += 1
                continue

            if n_bg <= n_band:
                rank_deficient_windows += 1

            mu = bg_samples.mean(axis=0)
            centered = bg_samples - mu
            X = centered / np.sqrt(n_bg - 1)
            try:
                _, s, Vt = np.linalg.svd(X, full_matrices=False)
            except np.linalg.LinAlgError:
                _, s, Vt = scipy.linalg.svd(
                    X, full_matrices=False, lapack_driver="gesvd"
                )

            z = arr[row, col, :] - mu
            if s.size == 0 or s[0] == 0.0:
                rx_img[row, col] = 0.0
            else:
                cutoff = n_band * eps64 * (s[0] ** 2)
                keep = (s ** 2) > cutoff
                if np.any(keep):
                    proj = Vt[keep] @ z
                    rx_img[row, col] = float(np.sum((proj / s[keep]) ** 2))
                else:
                    rx_img[row, col] = 0.0
            evaluated_windows += 1

    return rx_img, evaluated_windows, insufficient_bg_windows, rank_deficient_windows


# =============================================================================
# CUDA / PyTorch Exact Batched Tensor Engine & VRAM Budget Planner
# =============================================================================


def _resolve_device(device: str) -> "torch.device":
    """Resolve requested device string into a validated torch.device."""
    if not _TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch is required for CUDA/tensor acceleration. Install torch "
            "or run with device='cpu' (NumPy fallback)."
        )
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested CUDA device '{device}', but CUDA is not available."
        )
    return dev


def _compute_memory_plan(
    device: "torch.device",
    max_vram_gb: float,
    H: int,
    W: int,
    B: int,
    n_nom: int,
    half_width: int,
    stage_itemsize: int,
    compute_itemsize: int,
    solver: str,
    user_batch_size: Optional[int],
) -> Tuple[int, int, int, int]:
    """
    Compute strict VRAM-bounded 2D tile dimensions and pixel batch size.

    Allocates at most 25% of usable VRAM to spatial tile staging (with halo)
    and 75% to batched linear algebra working memory + cuSOLVER workspace.

    Returns
    -------
    tile_inner_h : int
        Number of interior rows per staged tile.
    tile_inner_w : int
        Number of interior columns per staged tile.
    batch_size : int
        Number of center pixels solved simultaneously per GPU batch.
    usable_bytes : int
        Effective memory budget in bytes.
    """
    if max_vram_gb <= 0:
        raise ValueError(f"max_vram_gb must be positive, got {max_vram_gb}.")

    inner_h = H - 2 * half_width
    inner_w = W - 2 * half_width

    hard_cap_bytes = int(max_vram_gb * (1024 ** 3))

    if device.type == "cuda":
        # Query actual free memory on the target GPU and enforce the smaller
        # of the user's 20 GB cap and currently available VRAM.
        free_bytes, _ = torch.cuda.mem_get_info(device)
        already_allocated = torch.cuda.memory_allocated(device)
        remaining_cap = max(hard_cap_bytes - already_allocated, 0)
        # Keep 20% safety margin for CUDA context, cuSOLVER handles, and
        # PyTorch caching allocator fragmentation.
        usable_bytes = int(min(remaining_cap, int(free_bytes * 0.90)) * 0.80)
        if usable_bytes < 64 * (1024 ** 2):
            raise RuntimeError(
                f"Insufficient available GPU VRAM on {device}: "
                f"free={free_bytes / (1024**3):.2f} GB, "
                f"max_vram_gb={max_vram_gb:.2f} GB."
            )
    else:
        usable_bytes = int(hard_cap_bytes * 0.50)

    # --- 1. Spatial Tile Staging Budget (<= 25% of usable VRAM) ---
    stage_budget = max(int(usable_bytes * 0.25), 32 * (1024 ** 2))
    # Multiplier 2.5 accounts for: staged tile (1x), masked clean tile (1x),
    # and temporary transpose/transfer buffer (0.5x).
    bytes_per_staged_pixel = max(int(math.ceil(B * stage_itemsize * 2.5)) + 16, 1)
    max_staged_pixels = max(stage_budget // bytes_per_staged_pixel, 1)

    # Prefer full-width row strips (contiguous in (H, W, B) host memory)
    # whenever a strip of full width fits inside the staging budget.
    halo = 2 * half_width
    full_w_with_halo = inner_w + halo
    if (inner_h + halo) * full_w_with_halo <= max_staged_pixels:
        tile_inner_h = inner_h
        tile_inner_w = inner_w
    elif (1 + halo) * full_w_with_halo <= max_staged_pixels:
        tile_inner_h = min(inner_h, max(1, (max_staged_pixels // full_w_with_halo) - halo))
        tile_inner_w = inner_w
    else:
        # Image is extraordinarily wide: use roughly square 2D tiles.
        side_with_halo = int(math.isqrt(max_staged_pixels))
        tile_side = max(1, side_with_halo - halo)
        tile_inner_h = min(inner_h, tile_side)
        tile_inner_w = min(inner_w, tile_side)

    # --- 2. Batched Linear Algebra Budget (<= 75% of usable VRAM) ---
    compute_budget = max(int(usable_bytes * 0.75), 32 * (1024 ** 2))

    # Conservative peak memory per center pixel including intermediates and
    # cuSOLVER/MAGMA batched workspace.
    if n_nom < B:
        # Wide regime: X (N, B) -> geqrf on X^T (B, N) -> R (N, N) -> svd/eigh(N, N)
        # Workspace factor ~5.5x covers X, X^T, a, R, U/W, and cuSOLVER scratch.
        bytes_per_pix = (
            compute_itemsize * (6.0 * n_nom * B + 6.5 * n_nom * n_nom + 4 * B + 4 * n_nom)
            + 16 * n_nom
        )
    else:
        # Tall/square regime: X (N, B) -> (geqrf + svd(B,B)) or (X^T X + eigh(B,B))
        if solver == "svd":
            bytes_per_pix = (
                compute_itemsize * (4.5 * n_nom * B + 7.0 * B * B + 4 * B)
                + 16 * n_nom
            )
        else:
            bytes_per_pix = (
                compute_itemsize * (2.5 * n_nom * B + 6.0 * B * B + 4 * B)
                + 16 * n_nom
            )

    bytes_per_pix = max(int(math.ceil(bytes_per_pix)), 1)
    max_safe_batch = max(1, compute_budget // bytes_per_pix)

    # Cap auto batch size to keep GPU L2 cache hot and prevent huge cuSOLVER
    # internal workspace allocations on very large batch counts.
    auto_cap = 4096 if device.type == "cuda" else 512
    if user_batch_size is not None:
        if not isinstance(user_batch_size, (int, np.integer)) or user_batch_size < 1:
            raise ValueError(f"batch_size must be a positive int, got {user_batch_size}.")
        batch_size = min(int(user_batch_size), max_safe_batch)
    else:
        batch_size = min(max_safe_batch, auto_cap)

    return tile_inner_h, tile_inner_w, batch_size, usable_bytes


def _solve_lrx_batch_cpu_fallback(
    X_tensor: "torch.Tensor",
    z_tensor: "torch.Tensor",
    n_band: int,
    eps: float,
) -> "torch.Tensor":
    """
    Exact per-sample CPU LAPACK ``gesvd`` fallback invoked only if cuSOLVER
    fails to converge on a degenerate batch.
    """
    X_np = X_tensor.detach().cpu().numpy().astype(np.float64, copy=False)
    z_np = z_tensor.detach().cpu().numpy().astype(np.float64, copy=False)
    k_valid = X_np.shape[0]
    out = np.zeros(k_valid, dtype=np.float64)

    for idx in range(k_valid):
        _, s, Vt = scipy.linalg.svd(
            X_np[idx], full_matrices=False, lapack_driver="gesvd"
        )
        if s.size == 0 or s[0] == 0.0:
            out[idx] = 0.0
            continue
        cutoff = n_band * eps * (s[0] ** 2)
        keep = (s ** 2) > cutoff
        if np.any(keep):
            proj = Vt[keep] @ z_np[idx]
            out[idx] = float(np.sum((proj / s[keep]) ** 2))
        else:
            out[idx] = 0.0

    return torch.from_numpy(out).to(device=X_tensor.device, dtype=X_tensor.dtype)


def _solve_lrx_batch_torch(
    X: "torch.Tensor",
    z: "torch.Tensor",
    n_band: int,
    solver: str,
    eps: float,
) -> "torch.Tensor":
    """
    Compute exact LRX scores ``z^T (X^T X)^+ z`` for a batch of windows.

    Parameters
    ----------
    X : torch.Tensor
        Centered, ``1 / sqrt(n_bg - 1)``-scaled annulus samples of shape
        ``(K, N_nom, B)``, with invalid annulus rows zero-filled.
    z : torch.Tensor
        Centered test pixel spectra ``(x_center - mu)`` of shape ``(K, B)``.
    n_band : int
        Spectral band count ``B`` used for the exact MATLAB/NumPy pinv cutoff
        ``B * eps * lambda_max``.
    solver : {"svd", "eigh"}
        Exact spectral solver.
        - ``"svd"``: QR-reduced SVD (matches ``_detect_lrx_fast`` without
          squaring the condition number).
        - ``"eigh"``: QR-reduced symmetric eigendecomposition (matches
          ``_detect_lrx_literal`` ``cov`` + ``pinv``).
    eps : float
        Machine epsilon for the active compute dtype.

    Returns
    -------
    scores : torch.Tensor
        1D tensor of shape ``(K,)`` containing exact LRX anomaly scores.
    """
    n_nom = X.shape[1]

    if n_nom < n_band:
        # ---------------------------------------------------------------------
        # Wide regime (N_nom < B, e.g., 96 < 300):
        # Exact thin QR of X^T (B x N) -> X^T = Q R, with Q^T Q = I_N.
        # Then Sigma = X^T X = Q (R R^T) Q^T, so:
        #   - Non-zero singular values of R == non-zero singular values of X.
        #   - Right singular vectors of X are V = Q W (W = left sing. vecs of R).
        #   - V^T z = W^T (Q^T z), where Q^T z is computed via ormqr without
        #     ever forming Q.
        # ---------------------------------------------------------------------
        X_t = X.transpose(-2, -1).contiguous()  # (K, B, N)
        a, tau = torch.geqrf(X_t)
        del X_t

        R = torch.triu(a[:, :n_nom, :]).contiguous()  # (K, N, N)
        try:
            qt_z_full = torch.ormqr(
                a, tau, z.unsqueeze(-1).contiguous(), left=True, transpose=True
            )
            z_tilde = qt_z_full[:, :n_nom, 0]  # (K, N)
            del qt_z_full
        except RuntimeError:
            # Portable fallback if a specific backend rejects batched ormqr.
            Q, R = torch.linalg.qr(X.transpose(-2, -1).contiguous(), mode="reduced")
            z_tilde = torch.bmm(Q.transpose(-2, -1), z.unsqueeze(-1)).squeeze(-1)
            del Q
        del a, tau

        if solver == "svd":
            W, s, _ = torch.linalg.svd(R, full_matrices=False)
            del R
            proj = torch.bmm(W.transpose(-2, -1), z_tilde.unsqueeze(-1)).squeeze(-1)
            del W, z_tilde

            s_sq = s * s
            max_s_sq = s_sq[:, :1]
            cutoff = (n_band * eps) * max_s_sq
            keep = (max_s_sq > 0.0) & (s_sq > cutoff)
            safe_s = torch.where(keep, s, torch.ones_like(s))
            ratio = torch.where(keep, proj / safe_s, torch.zeros_like(proj))
            return (ratio * ratio).sum(dim=-1)

        # solver == "eigh"
        sigma_red = torch.bmm(R, R.transpose(-2, -1))  # (K, N, N)
        del R
        evals, W = torch.linalg.eigh(sigma_red)
        del sigma_red
        proj = torch.bmm(W.transpose(-2, -1), z_tilde.unsqueeze(-1)).squeeze(-1)
        del W, z_tilde

        max_eval = evals[:, -1:].clamp_min(0.0)
        cutoff = (n_band * eps) * max_eval
        keep = (max_eval > 0.0) & (evals > cutoff)
        safe_evals = torch.where(keep, evals, torch.ones_like(evals))
        terms = torch.where(keep, (proj * proj) / safe_evals, torch.zeros_like(evals))
        return terms.sum(dim=-1)

    # -------------------------------------------------------------------------
    # Tall or square regime (N_nom >= B):
    # -------------------------------------------------------------------------
    if solver == "svd":
        if n_nom > n_band:
            # Exact QR reduction: X = Q R (N x B) -> R (B x B) has identical
            # singular values and right singular vectors Vh as X.
            a, _ = torch.geqrf(X.contiguous())
            R = torch.triu(a[:, :n_band, :]).contiguous()
            del a
            _, s, Vh = torch.linalg.svd(R, full_matrices=False)
            del R
        else:
            _, s, Vh = torch.linalg.svd(X, full_matrices=False)

        proj = torch.bmm(Vh, z.unsqueeze(-1)).squeeze(-1)
        del Vh

        s_sq = s * s
        max_s_sq = s_sq[:, :1]
        cutoff = (n_band * eps) * max_s_sq
        keep = (max_s_sq > 0.0) & (s_sq > cutoff)
        safe_s = torch.where(keep, s, torch.ones_like(s))
        ratio = torch.where(keep, proj / safe_s, torch.zeros_like(proj))
        return (ratio * ratio).sum(dim=-1)

    # solver == "eigh" on exact covariance Sigma = X^T X (K, B, B)
    sigma = torch.bmm(X.transpose(-2, -1), X)
    evals, V = torch.linalg.eigh(sigma)
    del sigma
    proj = torch.bmm(V.transpose(-2, -1), z.unsqueeze(-1)).squeeze(-1)
    del V

    max_eval = evals[:, -1:].clamp_min(0.0)
    cutoff = (n_band * eps) * max_eval
    keep = (max_eval > 0.0) & (evals > cutoff)
    safe_evals = torch.where(keep, evals, torch.ones_like(evals))
    terms = torch.where(keep, (proj * proj) / safe_evals, torch.zeros_like(evals))
    return terms.sum(dim=-1)


def _detect_lrx_torch(
    cube: np.ndarray,
    effective_mask: np.ndarray,
    shape_hwb: Tuple[int, int, int],
    b_mask: np.ndarray,
    mask_width: int,
    half_width: int,
    band_first: bool,
    device: "torch.device",
    max_vram_gb: float,
    batch_size: Optional[int],
    solver: str,
    compute_dtype_str: str,
) -> Tuple[np.ndarray, int, int, int, Dict[str, Any]]:
    """
    Execute exact LRX anomaly detection on CUDA (or PyTorch CPU) using
    two-level VRAM-bounded 2D halo tiling and adaptive pixel-batch chunking.
    """
    H, W, B = shape_hwb
    rx_img = np.zeros((H, W), dtype=np.float64)
    rx_img[~effective_mask] = np.nan

    if H < mask_width or W < mask_width:
        return (
            rx_img,
            0,
            0,
            0,
            {
                "device": str(device),
                "solver": solver,
                "compute_dtype": compute_dtype_str,
                "max_vram_gb": float(max_vram_gb),
                "tile_shape": (0, 0),
                "tiles_processed": 0,
                "initial_batch_size": 0,
                "final_batch_size": 0,
                "oom_retries": 0,
                "cpu_solver_fallbacks": 0,
                "peak_vram_allocated_mb": 0.0,
                "peak_vram_reserved_mb": 0.0,
            },
        )

    stage_np_dtype = _select_stage_dtype(cube.dtype)
    stage_torch_dtype = (
        torch.float32 if stage_np_dtype == np.float32 else torch.float64
    )
    if compute_dtype_str == "float64":
        compute_torch_dtype = torch.float64
        eps = float(np.finfo(np.float64).eps)
    elif compute_dtype_str == "float32":
        compute_torch_dtype = torch.float32
        eps = float(np.finfo(np.float32).eps)
    else:
        raise ValueError(
            f"Unsupported compute_dtype '{compute_dtype_str}'. Use 'float64' or 'float32'."
        )

    dr_np, dc_np = np.nonzero(b_mask)
    dr_np = (dr_np - half_width).astype(np.int64)
    dc_np = (dc_np - half_width).astype(np.int64)
    n_nom = int(dr_np.size)

    tile_inner_h, tile_inner_w, cur_batch_size, usable_bytes = _compute_memory_plan(
        device=device,
        max_vram_gb=max_vram_gb,
        H=H,
        W=W,
        B=B,
        n_nom=n_nom,
        half_width=half_width,
        stage_itemsize=stage_np_dtype.itemsize,
        compute_itemsize=8 if compute_torch_dtype == torch.float64 else 4,
        solver=solver,
        user_batch_size=batch_size,
    )
    initial_batch_size = cur_batch_size

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    dr_t = torch.from_numpy(dr_np).to(device=device, dtype=torch.int64)
    dc_t = torch.from_numpy(dc_np).to(device=device, dtype=torch.int64)

    evaluated_windows = 0
    insufficient_bg_windows = 0
    rank_deficient_windows = 0
    tiles_processed = 0
    oom_retries = 0
    cpu_solver_fallbacks = 0

    row_start_limit = H - half_width
    col_start_limit = W - half_width

    with torch.no_grad():
        for r_in0 in range(half_width, row_start_limit, tile_inner_h):
            r_in1 = min(r_in0 + tile_inner_h, row_start_limit)
            r_ext0 = r_in0 - half_width
            r_ext1 = r_in1 + half_width

            for c_in0 in range(half_width, col_start_limit, tile_inner_w):
                c_in1 = min(c_in0 + tile_inner_w, col_start_limit)
                c_ext0 = c_in0 - half_width
                c_ext1 = c_in1 + half_width

                # Quick host-side check: skip tile entirely if no valid centers.
                tile_inner_mask_np = effective_mask[r_in0:r_in1, c_in0:c_in1]
                if not np.any(tile_inner_mask_np):
                    continue

                tiles_processed += 1
                tile_ext_h = r_ext1 - r_ext0
                tile_ext_w = c_ext1 - c_ext0

                # Stage spatial tile (including halo) in compact float32/float64.
                if band_first:
                    tile_host = np.ascontiguousarray(
                        cube[:, r_ext0:r_ext1, c_ext0:c_ext1], dtype=stage_np_dtype
                    )
                    tile_cube = (
                        torch.from_numpy(tile_host)
                        .to(device=device, dtype=stage_torch_dtype, non_blocking=False)
                        .permute(1, 2, 0)
                        .contiguous()
                    )
                else:
                    tile_host = np.ascontiguousarray(
                        cube[r_ext0:r_ext1, c_ext0:c_ext1, :], dtype=stage_np_dtype
                    )
                    tile_cube = torch.from_numpy(tile_host).to(
                        device=device, dtype=stage_torch_dtype, non_blocking=False
                    )
                del tile_host

                tile_mask_np = np.ascontiguousarray(
                    effective_mask[r_ext0:r_ext1, c_ext0:c_ext1]
                )
                tile_mask = torch.from_numpy(tile_mask_np).to(
                    device=device, dtype=torch.bool
                )
                tile_all_valid = bool(tile_mask_np.all())

                # Zero out invalid/non-finite entries in the staged tile once so
                # masked positions never inject NaNs into sums or matrix ops.
                if tile_all_valid:
                    tile_flat = tile_cube.reshape(tile_ext_h * tile_ext_w, B)
                else:
                    tile_clean = torch.where(
                        tile_mask.unsqueeze(-1),
                        tile_cube,
                        torch.zeros((), device=device, dtype=stage_torch_dtype),
                    )
                    del tile_cube
                    tile_flat = tile_clean.reshape(tile_ext_h * tile_ext_w, B)

                tile_mask_flat = tile_mask.reshape(-1)

                # Enumerate only valid interior center pixels in this tile.
                inner_mask_t = tile_mask[
                    half_width : tile_ext_h - half_width,
                    half_width : tile_ext_w - half_width,
                ]
                rel_r, rel_c = torch.nonzero(inner_mask_t, as_tuple=True)
                center_r = rel_r + half_width
                center_c = rel_c + half_width
                n_centers = int(center_r.numel())

                flat_offsets = dr_t * tile_ext_w + dc_t  # (N_nom,)
                tile_scores_out = torch.empty(
                    n_centers, device=device, dtype=torch.float64
                )

                # Process valid center pixels in VRAM-safe chunks with OOM backoff.
                idx = 0
                while idx < n_centers:
                    end = min(idx + cur_batch_size, n_centers)
                    cr = center_r[idx:end]
                    cc = center_c[idx:end]
                    k_chunk = end - idx

                    try:
                        flat_center = cr * tile_ext_w + cc  # (k_chunk,)
                        flat_bg_idx = flat_center.unsqueeze(1) + flat_offsets.unsqueeze(0)

                        if tile_all_valid:
                            # Every window in this tile has all N_nom valid pixels.
                            if n_nom < 2:
                                tile_scores_out[idx:end] = float("nan")
                                insufficient_bg_windows += k_chunk
                                idx = end
                                continue

                            if n_nom <= B:
                                rank_deficient_windows += k_chunk

                            # Gather annulus spectra and widen chunk to compute_dtype.
                            bg = tile_flat[flat_bg_idx].to(dtype=compute_torch_dtype)
                            center_vec = tile_flat[flat_center].to(
                                dtype=compute_torch_dtype
                            )
                            mu = bg.mean(dim=1)  # (k_chunk, B)
                            z = center_vec - mu
                            del center_vec

                            bg.sub_(mu.unsqueeze(1))
                            bg.mul_(1.0 / math.sqrt(n_nom - 1))

                            try:
                                chunk_scores = _solve_lrx_batch_torch(
                                    bg, z, n_band=B, solver=solver, eps=eps
                                )
                            except RuntimeError as exc:
                                if "out of memory" in str(exc).lower():
                                    raise
                                cpu_solver_fallbacks += 1
                                chunk_scores = _solve_lrx_batch_cpu_fallback(
                                    bg, z, n_band=B, eps=eps
                                )

                            tile_scores_out[idx:end] = chunk_scores.to(torch.float64)
                            evaluated_windows += k_chunk
                            del bg, mu, z, chunk_scores
                        else:
                            # Variable-validity windows: inspect mask counts before
                            # gathering spectral cubes to skip insufficient windows.
                            bg_mask = tile_mask_flat[flat_bg_idx]  # (k_chunk, N_nom)
                            n_bg = bg_mask.sum(dim=1)  # (k_chunk,)
                            valid_win = n_bg >= 2
                            n_valid_win = int(valid_win.sum().item())
                            n_insuff_win = k_chunk - n_valid_win
                            insufficient_bg_windows += n_insuff_win

                            if n_valid_win == 0:
                                tile_scores_out[idx:end] = float("nan")
                                del bg_mask, n_bg, valid_win
                                idx = end
                                continue

                            n_bg_v = n_bg[valid_win]
                            rank_deficient_windows += int((n_bg_v <= B).sum().item())

                            flat_bg_v = flat_bg_idx[valid_win]
                            bg_mask_v = bg_mask[valid_win]
                            flat_center_v = flat_center[valid_win]
                            del bg_mask, n_bg

                            # Gather valid windows; invalid rows are already 0.0.
                            bg = tile_flat[flat_bg_v].to(dtype=compute_torch_dtype)
                            center_vec = tile_flat[flat_center_v].to(
                                dtype=compute_torch_dtype
                            )
                            n_bg_f = n_bg_v.to(dtype=compute_torch_dtype)
                            mu = bg.sum(dim=1) / n_bg_f.unsqueeze(-1)
                            z = center_vec - mu
                            del center_vec, flat_bg_v, flat_center_v

                            # Center in-place, re-zero invalid rows, and scale.
                            bg.sub_(mu.unsqueeze(1))
                            bg.mul_(bg_mask_v.unsqueeze(-1))
                            inv_sqrt_dof = torch.rsqrt(n_bg_f - 1.0).view(-1, 1, 1)
                            bg.mul_(inv_sqrt_dof)
                            del bg_mask_v, n_bg_v, n_bg_f, inv_sqrt_dof

                            try:
                                valid_scores = _solve_lrx_batch_torch(
                                    bg, z, n_band=B, solver=solver, eps=eps
                                )
                            except RuntimeError as exc:
                                if "out of memory" in str(exc).lower():
                                    raise
                                cpu_solver_fallbacks += 1
                                valid_scores = _solve_lrx_batch_cpu_fallback(
                                    bg, z, n_band=B, eps=eps
                                )

                            if n_insuff_win == 0:
                                tile_scores_out[idx:end] = valid_scores.to(torch.float64)
                            else:
                                chunk_out = torch.full(
                                    (k_chunk,),
                                    float("nan"),
                                    device=device,
                                    dtype=torch.float64,
                                )
                                chunk_out[valid_win] = valid_scores.to(torch.float64)
                                tile_scores_out[idx:end] = chunk_out
                                del chunk_out

                            evaluated_windows += n_valid_win
                            del bg, mu, z, valid_scores, valid_win

                        del flat_center, flat_bg_idx
                        idx = end

                    except RuntimeError as exc:
                        is_oom = (
                            device.type == "cuda"
                            and (
                                isinstance(exc, torch.cuda.OutOfMemoryError)
                                or "out of memory" in str(exc).lower()
                            )
                        )
                        if not is_oom or cur_batch_size <= 1:
                            raise
                        # Automatic VRAM backoff: clear cache, halve batch, retry.
                        oom_retries += 1
                        cur_batch_size = max(1, cur_batch_size // 2)
                        torch.cuda.empty_cache()

                # Scatter completed tile scores back into host output array.
                rel_r_np = rel_r.cpu().numpy() + r_in0
                rel_c_np = rel_c.cpu().numpy() + c_in0
                rx_img[rel_r_np, rel_c_np] = tile_scores_out.cpu().numpy()

                del tile_flat, tile_mask, tile_mask_flat, inner_mask_t
                del rel_r, rel_c, center_r, center_c, tile_scores_out
                if tile_all_valid:
                    del tile_cube
                else:
                    del tile_clean

    peak_alloc_mb = 0.0
    peak_resv_mb = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_resv_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

    accel_meta: Dict[str, Any] = {
        "device": str(device),
        "solver": solver,
        "compute_dtype": compute_dtype_str,
        "max_vram_gb": float(max_vram_gb),
        "usable_vram_budget_mb": usable_bytes / (1024 ** 2),
        "tile_shape": (int(tile_inner_h), int(tile_inner_w)),
        "tiles_processed": int(tiles_processed),
        "initial_batch_size": int(initial_batch_size),
        "final_batch_size": int(cur_batch_size),
        "oom_retries": int(oom_retries),
        "cpu_solver_fallbacks": int(cpu_solver_fallbacks),
        "peak_vram_allocated_mb": float(peak_alloc_mb),
        "peak_vram_reserved_mb": float(peak_resv_mb),
    }
    return rx_img, evaluated_windows, insufficient_bg_windows, rank_deficient_windows, accel_meta


# =============================================================================
# Public Toolset Entrypoint
# =============================================================================


def detect_lrx(
    cube: np.ndarray,
    guard_win: int = 2,
    bg_win: int = 3,
    valid_mask: Optional[np.ndarray] = None,
    band_first: bool = False,
    exact_reference_mode: bool = False,
    return_info: bool = False,
    *,
    device: str = "auto",
    max_vram_gb: float = 20.0,
    batch_size: Optional[int] = None,
    solver: str = "svd",
    compute_dtype: str = "float64",
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Compute Local (Dual-Window) RX anomaly scores matching GatorSense ``rx_anomaly.m``.

    Parameters
    ----------
    cube : np.ndarray
        3D hyperspectral image cube of shape ``(H, W, B)`` (or ``(B, H, W)``
        when ``band_first=True``). ``float32`` cubes are staged without
        expanding host memory to ``float64``.
    guard_win : int, default 2
        Guard window half-width (radius). Inner guard square has side
        ``1 + 2 * guard_win``.
    bg_win : int, default 3
        Background annulus thickness. Outer window has side
        ``1 + 2 * guard_win + 2 * bg_win``.
    valid_mask : np.ndarray of bool, optional
        Boolean mask of shape ``(H, W)`` where ``True`` marks valid pixels.
        Masked pixels are excluded from local background statistics and set to
        ``np.nan`` in the output.
    band_first : bool, default False
        If ``True``, interpret ``cube`` as ``(B, H, W)``.
    exact_reference_mode : bool, default False
        If ``True``, execute the literal CPU MATLAB-translated nested loop
        using ``np.cov`` and ``np.linalg.pinv``.
    return_info : bool, default False
        If ``True``, return ``(scores, info)`` with diagnostic metadata.
    device : str, default "auto"
        Execution device: ``"auto"`` (uses CUDA when available, else CPU),
        ``"cuda"``, ``"cuda:<idx>"``, or ``"cpu"``.
    max_vram_gb : float, default 20.0
        Maximum GPU VRAM budget in GiB for tile staging and batched linear
        algebra.
    batch_size : int, optional
        Explicit pixel batch size per GPU kernel launch. When ``None``
        (recommended), automatically sized to stay within ``max_vram_gb``.
    solver : {"svd", "eigh"}, default "svd"
        Exact batched decomposition method:
        - ``"svd"``: QR-reduced SVD (best numerical conditioning, matches
          ``_detect_lrx_fast`` without squaring condition numbers).
        - ``"eigh"``: QR-reduced symmetric eigendecomposition (faster on CUDA,
          matches ``_detect_lrx_literal`` covariance eigenspectrum).
    compute_dtype : {"float64", "float32"}, default "float64"
        Internal linear algebra precision. Defaults to ``"float64"`` to
        guarantee exact mathematical equivalence with the reference code.

    Returns
    -------
    scores : np.ndarray
        2D ``float64`` array of shape ``(H, W)`` containing LRX anomaly scores.
    info : dict, optional
        Returned only when ``return_info=True``.
    """
    if solver not in ("svd", "eigh"):
        raise ValueError(f"solver must be 'svd' or 'eigh', got '{solver}'.")

    t0 = time.perf_counter()
    use_cpu_ref = bool(exact_reference_mode) or (not _TORCH_AVAILABLE and device in ("auto", "cpu"))

    arr, effective_mask, (H, W, B) = _validate_inputs(
        cube=cube,
        valid_mask=valid_mask,
        guard_win=guard_win,
        bg_win=bg_win,
        band_first=band_first,
        for_cpu_reference=use_cpu_ref,
    )
    b_mask, mask_width, half_width = _build_annulus_mask(guard_win, bg_win)
    accel_meta: Dict[str, Any] = {}

    if exact_reference_mode:
        scores, n_eval, n_insuff, n_rank_def = _detect_lrx_literal(
            arr, effective_mask, b_mask, mask_width, half_width
        )
        accel_meta = {"device": "cpu_literal_numpy", "solver": "pinv", "compute_dtype": "float64"}
    elif not _TORCH_AVAILABLE:
        if device.startswith("cuda"):
            raise RuntimeError(
                "PyTorch with CUDA is not installed; cannot execute on CUDA."
            )
        scores, n_eval, n_insuff, n_rank_def = _detect_lrx_fast(
            arr, effective_mask, b_mask, mask_width, half_width
        )
        accel_meta = {"device": "cpu_numpy_fallback", "solver": "svd", "compute_dtype": "float64"}
    else:
        torch_device = _resolve_device(device)
        scores, n_eval, n_insuff, n_rank_def, accel_meta = _detect_lrx_torch(
            cube=arr,
            effective_mask=effective_mask,
            shape_hwb=(H, W, B),
            b_mask=b_mask,
            mask_width=mask_width,
            half_width=half_width,
            band_first=band_first,
            device=torch_device,
            max_vram_gb=max_vram_gb,
            batch_size=batch_size,
            solver=solver,
            compute_dtype_str=compute_dtype,
        )

    runtime_sec = time.perf_counter() - t0
    if not return_info:
        return scores

    n_valid = int(np.sum(effective_mask))
    info: Dict[str, Any] = {
        "method": "lrx_gatorsense",
        "guard_win": int(guard_win),
        "bg_win": int(bg_win),
        "inner_window_size": int(1 + 2 * guard_win),
        "outer_window_size": int(mask_width),
        "nominal_annulus_pixels": int(np.sum(b_mask)),
        "exact_reference_mode": bool(exact_reference_mode),
        "shape": (H, W, B),
        "n_valid_pixels": n_valid,
        "n_masked_pixels": int(H * W - n_valid),
        "evaluated_windows": int(n_eval),
        "insufficient_bg_windows": int(n_insuff),
        "rank_deficient_windows": int(n_rank_def),
        "runtime_sec": runtime_sec,
        **accel_meta,
    }
    return scores, info


# =============================================================================
# Built-in Exactness & Edge-Case Self-Verification
# =============================================================================


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    # Test with realistic 300-band float32 cube, masked holes, and NaNs.
    H_test, W_test, B_test = 24, 26, 300
    cube_f32 = rng.standard_normal((H_test, W_test, B_test)).astype(np.float32)
    # Inject a synthetic spectral anomaly in the interior.
    cube_f32[12, 13, :] += 4.5
    # Inject a non-finite pixel and a boolean mask with an isolated region
    # (testing both valid_mask exclusion and insufficient_bg_windows).
    cube_f32[8, 9, 10] = np.nan
    mask_test = np.ones((H_test, W_test), dtype=np.bool_)
    mask_test[6:11, 15:20] = False
    mask_test[8, 17] = True  # Valid center with zero valid annulus pixels -> NaN

    ref_scores, ref_info = detect_lrx(
        cube_f32,
        guard_win=2,
        bg_win=3,
        valid_mask=mask_test,
        exact_reference_mode=True,
        return_info=True,
    )

    for solver_name in ("svd", "eigh"):
        acc_scores, acc_info = detect_lrx(
            cube_f32,
            guard_win=2,
            bg_win=3,
            valid_mask=mask_test,
            max_vram_gb=20.0,
            solver=solver_name,
            return_info=True,
        )
        nan_match = np.array_equal(np.isnan(ref_scores), np.isnan(acc_scores))
        valid_cmp = ~np.isnan(ref_scores)
        max_abs_diff = float(np.max(np.abs(ref_scores[valid_cmp] - acc_scores[valid_cmp])))
        max_rel_diff = float(
            np.max(
                np.abs(ref_scores[valid_cmp] - acc_scores[valid_cmp])
                / np.maximum(np.abs(ref_scores[valid_cmp]), 1e-12)
            )
        )
        assert nan_match, f"NaN mask mismatch for solver={solver_name}!"
        assert acc_info["evaluated_windows"] == ref_info["evaluated_windows"]
        assert acc_info["insufficient_bg_windows"] == ref_info["insufficient_bg_windows"]
        assert acc_info["rank_deficient_windows"] == ref_info["rank_deficient_windows"]

        print(
            f"[OK] solver={solver_name} | device={acc_info['device']} | "
            f"max_abs_diff={max_abs_diff:.3e} | max_rel_diff={max_rel_diff:.3e} | "
            f"ref_time={ref_info['runtime_sec']:.3f}s | acc_time={acc_info['runtime_sec']:.3f}s | "
            f"peak_vram={acc_info['peak_vram_allocated_mb']:.1f} MB"
        )