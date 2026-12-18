"""
CUDA-Accelerated Local Summation Unsupervised Nearest Regularized Subspace with
Outlier Removal Anomaly Detector (LSUNRSORAD) — Tan et al. (2019).

Reference:
    K. Tan, Z. Hou, F. Wu, Q. Du, and N. Chen, "Anomaly Detection for
    Hyperspectral Imagery Based on the Regularized Subspace Method and
    Collaborative Representation," Remote Sensing, vol. 11, no. 11, 1318, 2019.

Source Implementation Translated & Accelerated:
    ``fun_LSUNRS_ED_ORAD.m`` by Zephyr Hou (2018-11-10)
    (https://github.com/zephyrhours/Hyperspectral-Anomaly-Detection-LSUNRSORAD-and-LSAD-CR-IDW-).

Exact Mathematical & Performance Engineering Notes:
1. Strict ``float32`` hyperspectral cube representation throughout (up to 300+
   spectral bands). Non-Gram operations (``W @ z``, Cholesky/``eigh``, and
   norms) execute in strict IEEE-754 ``float32`` (TF32 disabled), while the
   ``z @ z^T`` Gram matrix GEMM supports selectable Tensor Core acceleration
   via ``gram_precision`` (``"tf32"``, ``"bf16"``, ``"fp16"``, or exact
   ``"fp32"``) with exact ``float32`` diagonal ``||z_k||_2^2`` preservation.
2. Streaming single-pass CPU validation & min-max scan avoids duplicating large
   hyperspectral cubes in host RAM.
3. Exact symmetric mirror boundary expansion (``np.pad(..., mode='symmetric')``)
   is realized per spatial tile via mirror index maps without allocating a
   padded copy of the full cube in RAM or VRAM.
4. Exact ORAD deduplication: because each shifted dual-window center ``(ci, cj)``
   is shared across up to ``win_in * win_in`` target pixels, ORAD masking
   (``miu +/- 2 * sigma``, sample std ``ddof=1``) is computed once per shifted
   center per tile, eliminating ``win_in^2`` redundant ORAD passes with zero
   mathematical approximation.
5. Exact batched UNRS pseudoinverse via block-diagonal Moore-Penrose invariance:
   inactive/outlier columns of ``z = H - cen_pix`` are zeroed so the Gram matrix
   ``C = z^T z + lambda_reg * diag(||z_k||_2^2)`` has exact zero rows/columns
   for excluded entries. When ``lambda_reg > 0``, the non-zero active submatrix
   is strictly symmetric positive definite (SPD), allowing exact batched
   Cholesky solves with automatic fallback to exact Hermitian eigendecomposition
   (``eigh``) pseudoinverse for any singular, ill-conditioned, or ``lambda_reg == 0``
   subwindows.
6. Two-level VRAM-bounded chunking (Spatial Tiles -> Pixel Sub-batches) keeps
   peak GPU memory strictly within ``max_vram_gb`` (default 20.0 GB) and
   automatically backs off on unexpected ``torch.cuda.OutOfMemoryError``.
"""

from __future__ import annotations

import contextlib
import math
import time
from typing import Any, Dict, Iterator, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Precision & Index Utilities
# ---------------------------------------------------------------------------


_VALID_GRAM_PRECISIONS = ("tf32", "fp32", "bf16", "fp16")


@contextlib.contextmanager
def _cuda_tf32_matmul(enabled: bool) -> Iterator[None]:
    """
    Temporarily set CUDA TF32 matmul/cuDNN flags to ``enabled`` and restore
    the prior settings on exit. Used to keep all non-Gram math in strict
    IEEE-754 ``float32`` while selectively enabling TF32 solely for the
    ``z @ z^T`` Gram GEMM when ``gram_precision="tf32"``.
    """
    if not torch.cuda.is_available():
        yield
        return

    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = enabled
        torch.backends.cudnn.allow_tf32 = enabled
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _resolve_gram_precision(gram_precision: str, device: torch.device) -> str:
    """
    Validate ``gram_precision`` and resolve the effective execution mode for
    ``device``.

    - On CPU, Tensor Core modes gracefully resolve to ``"fp32"``.
    - On pre-Ampere CUDA GPUs (compute capability < 8.0), ``"tf32"`` resolves
      to ``"fp32"`` (matching hardware behavior) and ``"bf16"`` raises a clear
      error instead of failing inside a tile loop.
    """
    if gram_precision not in _VALID_GRAM_PRECISIONS:
        raise ValueError(
            f"gram_precision must be one of {_VALID_GRAM_PRECISIONS}, "
            f"got {gram_precision!r}."
        )
    if device.type != "cuda":
        return "fp32"

    major, _ = torch.cuda.get_device_capability(device)
    if gram_precision == "bf16" and major < 8:
        raise ValueError(
            f"gram_precision='bf16' requires an Ampere or newer CUDA GPU "
            f"(compute capability >= 8.0), but {device} has compute capability "
            f"{major}.x. Use 'fp16', 'tf32', or 'fp32' instead."
        )
    if gram_precision == "tf32" and major < 8:
        return "fp32"
    return gram_precision


def _symmetric_indices(length: int, pad: int) -> np.ndarray:
    """
    Return 1D source indices matching ``np.pad(arr, pad, mode='symmetric')``
    for any ``pad <= length``.

    Example for ``length=4, pad=2``:
        ``[1, 0, 0, 1, 2, 3, 3, 2]``
    """
    left = np.arange(pad - 1, -1, -1, dtype=np.int64)
    center = np.arange(0, length, dtype=np.int64)
    right = np.arange(length - 1, length - 1 - pad, -1, dtype=np.int64)
    return np.concatenate((left, center, right))


def _resolve_device(device: Optional[Union[str, torch.device]]) -> torch.device:
    """Select CUDA if available when ``device is None``, otherwise validate."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device '{dev}', but CUDA is not available in this environment."
        )
    return dev


# ---------------------------------------------------------------------------
# Streaming Input Validation & Global Min-Max Scan
# ---------------------------------------------------------------------------


def _validate_and_scan_inputs(
    cube: np.ndarray,
    valid_mask: Optional[np.ndarray],
    win_out: int,
    win_in: int,
    lambda_reg: float,
    band_first: bool,
    max_vram_gb: float,
    solver: str,
) -> Tuple[np.ndarray, np.ndarray, float, float, int]:
    """
    Validate inputs and compute the effective validity mask and global
    ``[min_y, max_y]`` bounds in a single streaming pass over row strips so
    large hyperspectral cubes are never duplicated in host RAM.

    Returns
    -------
    arr : np.ndarray
        Float32 view/array of shape ``(H, W, B)``.
    effective_mask : np.ndarray
        Boolean array of shape ``(H, W)``.
    min_y : float
        Global minimum across all valid finite pixels.
    max_y : float
        Global maximum across all valid finite pixels.
    n_valid : int
        Total count of valid finite pixels.
    """
    arr = np.asarray(cube, dtype=np.float32)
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

    if not isinstance(win_out, (int, np.integer)) or win_out < 3 or win_out % 2 == 0:
        raise ValueError(f"win_out must be an odd integer >= 3, got {win_out}.")
    if not isinstance(win_in, (int, np.integer)) or win_in < 1 or win_in % 2 == 0:
        raise ValueError(f"win_in must be an odd integer >= 1, got {win_in}.")
    if win_out <= win_in:
        raise ValueError(
            f"win_out ({win_out}) must be strictly greater than win_in ({win_in})."
        )
    if lambda_reg < 0:
        raise ValueError(f"lambda_reg must be >= 0, got {lambda_reg}.")
    if max_vram_gb <= 0:
        raise ValueError(f"max_vram_gb must be > 0, got {max_vram_gb}.")
    if solver not in ("auto", "cholesky", "eigh"):
        raise ValueError(
            f"solver must be one of 'auto', 'cholesky', or 'eigh', got {solver!r}."
        )

    pad = (win_out // 2) + (win_in // 2)
    if pad > min(H, W):
        raise ValueError(
            f"Boundary mirror padding ({pad}) exceeds min(H, W) ({min(H, W)})."
        )

    mask_arr: Optional[np.ndarray] = None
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

    # Stream over row strips (~64 MB per strip) to compute finite_mask,
    # effective_mask, min_y, and max_y without allocating full-cube copies.
    effective_mask = np.empty((H, W), dtype=np.bool_)
    rows_per_scan = max(1, min(H, (64 * 1024 * 1024) // max(1, W * B * 4)))

    min_y = math.inf
    max_y = -math.inf
    n_valid = 0

    for r0 in range(0, H, rows_per_scan):
        r1 = min(H, r0 + rows_per_scan)
        strip = arr[r0:r1]  # view into arr
        fin_strip = np.all(np.isfinite(strip), axis=-1)
        if mask_arr is not None:
            eff_strip = mask_arr[r0:r1] & fin_strip
        else:
            eff_strip = fin_strip
        effective_mask[r0:r1] = eff_strip

        strip_valid = int(np.count_nonzero(eff_strip))
        if strip_valid > 0:
            n_valid += strip_valid
            if strip_valid == (r1 - r0) * W:
                s_min = float(np.min(strip))
                s_max = float(np.max(strip))
            else:
                vals = strip[eff_strip]
                s_min = float(np.min(vals))
                s_max = float(np.max(vals))
            if s_min < min_y:
                min_y = s_min
            if s_max > max_y:
                max_y = s_max

    if n_valid == 0:
        raise ValueError("No valid finite pixels available for LSUNRSORAD.")

    if (max_y - min_y) == 0.0:
        raise ValueError(
            "Input cube has zero dynamic range across valid pixels (max == min)."
        )

    return arr, effective_mask, min_y, max_y, n_valid


# ---------------------------------------------------------------------------
# VRAM Budget Planner (Strict <= max_vram_gb)
# ---------------------------------------------------------------------------


def _plan_tiling_and_batching(
    rows: int,
    cols: int,
    bands: int,
    win_out: int,
    win_in: int,
    device: torch.device,
    max_vram_gb: float,
    effective_gram_precision: str = "fp32",
) -> Tuple[int, int, int, int]:
    """
    Compute spatial tile dimensions ``(tile_h, tile_w)``, per-shift active
    pixel batch size ``batch_pixels``, and ORAD row-chunk size so peak GPU
    VRAM strictly stays within ``max_vram_gb`` (and available free VRAM).
    """
    t = win_out // 2
    t1 = win_in // 2
    pad = t + t1
    num_ann = win_out * win_out - win_in * win_in

    cap_bytes = int(max_vram_gb * (1024 ** 3))
    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        # Keep 15% headroom below currently free VRAM for driver/cuBLAS/cuSOLVER
        budget_bytes = min(cap_bytes, int(free_bytes * 0.85))
        budget_bytes = max(budget_bytes, 256 * 1024 * 1024)
    else:
        budget_bytes = cap_bytes

    # Reserve up to 20% of budget for the padded spatial tile + ORAD keep_map
    tile_budget = max(64 * 1024 * 1024, int(budget_bytes * 0.20))

    def _estimate_tile_bytes(th: int, tw: int) -> int:
        # Padded float32 tile + bool mask + float32 band_sum + bool keep_map
        strip_pixels = (th + 2 * pad) * (tw + 2 * pad)
        ext_pixels = (th + 2 * t1) * (tw + 2 * t1)
        return strip_pixels * (bands * 4 + 5) + ext_pixels * num_ann

    tile_h, tile_w = rows, cols
    while _estimate_tile_bytes(tile_h, tile_w) > tile_budget and (
        tile_h > 1 or tile_w > 1
    ):
        if tile_h >= tile_w and tile_h > 1:
            tile_h = max(1, (tile_h + 1) // 2)
        elif tile_w > 1:
            tile_w = max(1, (tile_w + 1) // 2)
        else:
            break

    tile_bytes = _estimate_tile_bytes(tile_h, tile_w)

    # Remaining budget for per-shift working tensors, with 0.50 factor for
    # PyTorch caching allocator fragmentation and cuBLAS/cuSOLVER workspaces.
    work_budget = max(64 * 1024 * 1024, int((budget_bytes - tile_bytes) * 0.50))

    # Peak working bytes per active pixel in a single shift:
    #   z:               4 * M * B
    #   cen_pix + res:   8 * B
    #   C + L/eigvecs + workspace (~4 matrices): 16 * M * M
    #   indices + masks + vectors:               28 * M + 64
    #   mixed-precision z_lp + C_lp (fp16/bf16): 2 * M * B + 2 * M * M
    lp_extra_bytes = (
        2 * num_ann * bands + 2 * num_ann * num_ann
        if effective_gram_precision in ("fp16", "bf16")
        else 0
    )
    bytes_per_pixel = (
        4 * num_ann * bands
        + 8 * bands
        + 16 * num_ann * num_ann
        + 28 * num_ann
        + 64
        + lp_extra_bytes
    )
    batch_pixels = max(1, work_budget // max(1, bytes_per_pixel))

    # Guard against 32-bit element-index overflow in CUDA kernels (< 2^30 elems)
    max_elems_per_pixel = max(1, num_ann * max(bands, num_ann))
    int32_safe_batch = max(1, (1 << 30) // max_elems_per_pixel)
    batch_pixels = min(batch_pixels, int32_safe_batch, tile_h * tile_w)

    # ORAD temporary chunking: keep temporary temp1 + int64 indices <= 128 MB
    ext_w = tile_w + 2 * t1
    orad_bytes_per_row = max(1, ext_w * num_ann * 16)
    orad_chunk_rows = max(1, min(tile_h + 2 * t1, (128 * 1024 * 1024) // orad_bytes_per_row))

    return tile_h, tile_w, batch_pixels, orad_chunk_rows


# ---------------------------------------------------------------------------
# Stage 4: Exact Batched UNRS Pseudoinverse Solvers & Tensor Core Gram GEMM
# ---------------------------------------------------------------------------


def _compute_gram_matrix(
    z: torch.Tensor,
    effective_gram_precision: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the batched Gram matrix ``C = z @ z^T`` (``(N, M, M)``, ``float32``)
    and exact ``float32`` diagonal squared norms ``tau_sq = ||z_k||_2^2``
    (``(N, M)``, ``float32``).

    Tensor Core precision (``"tf32"``, ``"bf16"``, or ``"fp16"``) is scoped
    strictly to the ``z @ z^T`` GEMM. For all Tensor Core modes, ``tau_sq`` is
    computed in exact ``float32`` via ``vector_norm(...).square()`` (without
    allocating an ``(N, M, B)`` intermediate) and written back into ``diag(C)``
    to prevent low-precision underflow on ``tau_sq`` and preserve exact
    Tikhonov diagonal weighting.
    """
    if effective_gram_precision == "fp32" or z.device.type != "cuda":
        C = torch.bmm(z, z.transpose(1, 2))
        tau_sq = C.diagonal(dim1=-2, dim2=-1).clone()
        return C, tau_sq

    if effective_gram_precision == "tf32":
        with _cuda_tf32_matmul(True):
            C = torch.bmm(z, z.transpose(1, 2))
    else:
        lp_dtype = (
            torch.float16 if effective_gram_precision == "fp16" else torch.bfloat16
        )
        z_lp = z.to(lp_dtype)
        C_lp = torch.bmm(z_lp, z_lp.transpose(1, 2))
        del z_lp
        C = C_lp.to(torch.float32)
        del C_lp

    tau_sq = torch.linalg.vector_norm(z, ord=2, dim=-1).square()
    C.diagonal(dim1=-2, dim2=-1).copy_(tau_sq)
    return C, tau_sq


def _solve_row_sums_eigh(
    C: torch.Tensor,
    keep: torch.Tensor,
) -> torch.Tensor:
    """
    Compute ``row_sums = sum(pinv(C), dim=-1)`` for a batch of symmetric
    positive semi-definite matrices ``C`` of shape ``(N, M, M)`` whose inactive
    rows/columns (``~keep``) are identically zero.

    Uses exact Hermitian eigendecomposition (``torch.linalg.eigh``) and avoids
    explicitly materializing ``pinv(C)`` via ``Q @ (s_inv * (Q^T @ 1_keep))``.
    """
    eigvals, eigvecs = torch.linalg.eigh(C)  # eigvals ascending: (N, M)

    max_eig = eigvals[:, -1].clamp(min=0.0)  # (N,)
    num_sam = keep.sum(dim=-1).clamp(min=1).to(C.dtype)  # (N,)
    eps = torch.finfo(C.dtype).eps
    cutoff = max_eig * (num_sam * eps)  # (N,) matching pinv(C_active) rtol

    valid_eig = (eigvals > cutoff.unsqueeze(-1)) & (max_eig.unsqueeze(-1) > 0.0)
    safe_eigs = torch.where(valid_eig, eigvals, torch.ones_like(eigvals))
    inv_eigs = torch.where(valid_eig, 1.0 / safe_eigs, torch.zeros_like(eigvals))

    keep_f = keep.to(C.dtype).unsqueeze(-1)  # (N, M, 1)
    proj = torch.bmm(eigvecs.transpose(1, 2), keep_f).squeeze(-1)  # (N, M)
    scaled = (proj * inv_eigs).unsqueeze(-1)  # (N, M, 1)
    row_sums = torch.bmm(eigvecs, scaled).squeeze(-1)  # (N, M)
    row_sums.mul_(keep)
    return row_sums


def _solve_unrs_row_sums(
    C: torch.Tensor,
    keep: torch.Tensor,
    tau_sq: torch.Tensor,
    lambda_reg: float,
    solver: str,
) -> Tuple[torch.Tensor, int]:
    """
    Compute ``row_sums = pinv(C) @ 1_active`` for each subwindow in the batch.

    When ``lambda_reg > 0`` and ``solver in ('auto', 'cholesky')``:
    - Any active column ``k`` with ``tau_sq[k] == 0`` has ``z_k == 0``, so its
      row and column in ``C`` are identically zero and its entry in ``pinv(C)``
      is strictly zero.
    - On the remaining indices ``active_nz = keep & (tau_sq > 0)``, the
      submatrix ``C_nz = z_nz^T z_nz + lambda_reg * diag(tau_sq_nz)`` is
      mathematically strictly symmetric positive definite (SPD), so
      ``pinv(C_nz) == inv(C_nz)``.
    - Placing ``1.0`` on the diagonal of ``~active_nz`` makes ``C_spd`` block
      diagonal ``[[C_nz, 0], [0, I]]``, solved via fast batched Cholesky.
    - Any matrix where Cholesky fails (``info != 0``) or produces non-finite
      entries automatically falls back to exact ``eigh`` pseudoinverse.

    Returns
    -------
    row_sums : torch.Tensor
        Shape ``(N, M)`` float32.
    n_fallback : int
        Number of subwindows that fell back from Cholesky to ``eigh``.
    """
    if solver == "eigh" or lambda_reg == 0.0:
        return _solve_row_sums_eigh(C, keep), 0

    active_nz = keep & (tau_sq > 0.0)
    inactive = ~active_nz

    # In-place pad inactive diagonal slots with 1.0 -> [[C_nz, 0], [0, I]]
    C.diagonal(dim1=-2, dim2=-1).masked_fill_(inactive, 1.0)

    L, info = torch.linalg.cholesky_ex(C)
    rhs = active_nz.to(C.dtype).unsqueeze(-1)
    row_sums = torch.cholesky_solve(rhs, L).squeeze(-1)
    row_sums.mul_(active_nz)

    bad = (info != 0) | (~torch.isfinite(row_sums).all(dim=-1))
    n_fallback = int(bad.sum().item())
    if n_fallback > 0:
        # Restore exact zero diagonal on inactive slots for failed matrices only
        C_bad = C[bad]
        C_bad.diagonal(dim1=-2, dim2=-1).masked_fill_(inactive[bad], 0.0)
        row_sums[bad] = _solve_row_sums_eigh(C_bad, keep[bad])

    return row_sums, n_fallback


# ---------------------------------------------------------------------------
# Per-Batch Shift Execution
# ---------------------------------------------------------------------------


def _process_pixel_subbatch(
    flat_data: torch.Tensor,
    keep_map: torch.Tensor,
    lr_sub: torch.Tensor,
    lc_sub: torch.Tensor,
    ann_flat_offsets: torch.Tensor,
    strip_w: int,
    pad: int,
    t1: int,
    lambda_reg: float,
    solver: str,
    effective_gram_precision: str,
) -> Tuple[torch.Tensor, torch.Tensor, int, int, int]:
    """
    Execute all ``win_in * win_in`` shifted dual-window UNRS evaluations for a
    sub-batch of valid pixels ``(lr_sub, lc_sub)`` within the current tile.

    Returns
    -------
    total_residual : torch.Tensor
        Shape ``(N,)`` float64 summed L2 residuals.
    pixel_valid : torch.Tensor
        Shape ``(N,)`` bool indicating all shifts were non-empty & non-degenerate.
    empty_subwindows : int
    degenerate_weight_subwindows : int
    eigh_fallbacks : int
    """
    n_pix = int(lr_sub.numel())
    device = flat_data.device

    # Gather target pixel spectra once for all win_in^2 shifts: (N, B) float32
    cen_flat_idx = ((lr_sub + pad) * strip_w + (lc_sub + pad)).to(torch.int32)
    cen_pix = F.embedding(cen_flat_idx, flat_data)  # (N, B)

    total_residual = torch.zeros(n_pix, dtype=torch.float64, device=device)
    pixel_valid = torch.ones(n_pix, dtype=torch.bool, device=device)

    empty_subwindows = 0
    degenerate_weight_subwindows = 0
    eigh_fallbacks = 0

    ann_off_i32 = ann_flat_offsets.to(torch.int32)

    for ki in range(-t1, t1 + 1):
        km_r = lr_sub + (t1 + ki)
        shifted_r_base = (lr_sub + (pad + ki)) * strip_w
        for kj in range(-t1, t1 + 1):
            km_c = lc_sub + (t1 + kj)
            keep = keep_map[km_r, km_c]  # (N, M) bool

            num_sam = keep.sum(dim=-1)  # (N,) int64
            is_empty = num_sam == 0
            n_empty = int(is_empty.sum().item())
            if n_empty > 0:
                empty_subwindows += n_empty
                pixel_valid &= ~is_empty

            # Fast path if every pixel in this sub-batch has an empty subwindow
            if n_empty == n_pix:
                continue

            # Gather annulus spectra H_mat: (N, M, B) float32 via coalesced embedding
            center_flat = (shifted_r_base + (lc_sub + (pad + kj))).to(torch.int32)
            ann_flat_idx = center_flat[:, None] + ann_off_i32[None, :]
            z = F.embedding(ann_flat_idx, flat_data)  # (N, M, B) float32

            # In-place z = (H - cen_pix) masked to 0 on inactive/outlier entries.
            # Because sum(W) == 1, ||cen_pix - H W||_2 == ||z W||_2 exactly,
            # saving half the peak (N, M, B) VRAM without altering mathematics.
            z.sub_(cen_pix.unsqueeze(1))
            z.mul_(keep.unsqueeze(-1))

            # Gram matrix C = z^T z + lambda_reg * diag(||z_k||_2^2)
            # Only z @ z^T uses Tensor Core precision when enabled; C, tau_sq,
            # linear solve, W @ z, and norms stay in float32.
            C, tau_sq = _compute_gram_matrix(z, effective_gram_precision)
            if lambda_reg != 0.0:
                C.diagonal(dim1=-2, dim2=-1).add_(tau_sq, alpha=lambda_reg)

            # Solve row_sums = sum(pinv(C), axis=1)
            row_sums, n_fb = _solve_unrs_row_sums(
                C, keep, tau_sq, lambda_reg, solver
            )
            eigh_fallbacks += n_fb

            denom_w = row_sums.sum(dim=-1)  # (N,) float32
            is_degen = (~is_empty) & (denom_w == 0.0)
            n_degen = int(is_degen.sum().item())
            if n_degen > 0:
                degenerate_weight_subwindows += n_degen
                pixel_valid &= ~is_degen

            sub_ok = (~is_empty) & (~is_degen)
            safe_denom = torch.where(sub_ok, denom_w, torch.ones_like(denom_w))
            W = row_sums / safe_denom.unsqueeze(-1)
            W.mul_(sub_ok.unsqueeze(-1))

            # Residual vector: res = W @ z = H @ W - cen_pix -> (N, B)
            res = torch.bmm(W.unsqueeze(1), z).squeeze(1)
            det_y = torch.linalg.vector_norm(res, ord=2, dim=-1)  # (N,) float32

            total_residual.add_(
                torch.where(sub_ok, det_y, torch.zeros_like(det_y)).to(torch.float64)
            )

    return (
        total_residual,
        pixel_valid,
        empty_subwindows,
        degenerate_weight_subwindows,
        eigh_fallbacks,
    )


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def detect_lsunrsorad(
    cube: np.ndarray,
    win_out: int = 7,
    win_in: int = 5,
    lambda_reg: float = 0.1,
    valid_mask: Optional[np.ndarray] = None,
    band_first: bool = False,
    return_info: bool = False,
    *,
    device: Optional[Union[str, torch.device]] = None,
    max_vram_gb: float = 20.0,
    solver: str = "auto",
    gram_precision: str = "tf32",
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Compute CUDA-accelerated LSUNRSORAD anomaly detection scores matching
    ``fun_LSUNRS_ED_ORAD.m``.

    Parameters
    ----------
    cube : np.ndarray
        3D hyperspectral image cube of shape ``(H, W, B)`` (or ``(B, H, W)``
        when ``band_first=True``). Processed strictly as ``float32``.
    win_out : int, default 7
        Spatial side length of the outer window (odd integer > ``win_in``).
    win_in : int, default 5
        Spatial side length of the inner window (odd integer >= 1).
    lambda_reg : float, default 0.1
        Tikhonov regularization parameter (``lambda`` in ``fun_LSUNRS_ED_ORAD.m``).
    valid_mask : np.ndarray of bool, optional
        Boolean mask of shape ``(H, W)`` where ``True`` marks valid pixels.
        Masked pixels are excluded from normalization and sub-window
        dictionaries and assigned ``np.nan`` in the output.
    band_first : bool, default False
        If ``True``, interpret ``cube`` as ``(B, H, W)`` and transpose to
        ``(H, W, B)``.
    return_info : bool, default False
        If ``True``, return ``(scores, info)`` with diagnostic metadata.
    device : str or torch.device, optional
        Compute device (e.g. ``"cuda"``, ``"cuda:0"``, ``"cpu"``). Defaults to
        ``"cuda"`` when available, otherwise ``"cpu"``.
    max_vram_gb : float, default 20.0
        Maximum GPU VRAM budget in gigabytes used to size spatial tiles and
        per-shift active pixel batches.
    solver : {"auto", "cholesky", "eigh"}, default "auto"
        Exact linear solver for ``pinv(C) @ 1``:
        - ``"auto"`` / ``"cholesky"``: uses fast batched Cholesky on the
          strictly SPD non-zero active submatrix when ``lambda_reg > 0``, with
          automatic fallback to exact ``eigh`` pseudoinverse on any singular or
          non-finite subwindow (and always ``eigh`` when ``lambda_reg == 0``).
        - ``"eigh"``: forces exact Hermitian eigendecomposition pseudoinverse
          for every subwindow.
    gram_precision : {"tf32", "fp32", "bf16", "fp16"}, default "tf32"
        Precision used solely for the ``z @ z^T`` Gram matrix GEMM on CUDA
        (``C``, Cholesky/``eigh``, ``W @ z``, and norms always remain in strict
        ``float32``, and ``diag(C) = ||z_k||_2^2`` is always computed in exact
        ``float32``):
        - ``"tf32"``: Ampere+ TF32 Tensor Core GEMM (zero extra VRAM, full
          float32 exponent range, 10-bit mantissa).
        - ``"bf16"``: Ampere+ BF16 mixed-precision Tensor Core GEMM (full
          float32 exponent range, 7-bit mantissa, upcast to ``float32``).
        - ``"fp16"``: Volta+ FP16 mixed-precision Tensor Core GEMM (10-bit
          mantissa, upcast to ``float32``; safe from overflow on ``[0, 1]``
          normalized cubes).
        - ``"fp32"``: strict IEEE-754 ``float32`` GEMM (no approximation).

    Returns
    -------
    scores : np.ndarray
        2D ``float64`` array of shape ``(H, W)`` containing summed UNRS
        reconstruction residuals (``np.nan`` on invalid pixels).
    info : dict, optional
        Returned only when ``return_info=True``.
    """
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    effective_gram_precision = _resolve_gram_precision(gram_precision, dev)

    arr, effective_mask, min_y, max_y, n_valid = _validate_and_scan_inputs(
        cube=cube,
        valid_mask=valid_mask,
        win_out=win_out,
        win_in=win_in,
        lambda_reg=lambda_reg,
        band_first=band_first,
        max_vram_gb=max_vram_gb,
        solver=solver,
    )
    rows, cols, bands = arr.shape
    denom = max_y - min_y
    inv_denom_f32 = float(1.0 / denom)

    # Window geometry matching fun_LSUNRS_ED_ORAD.m lines 30-56
    t = win_out // 2
    t1 = win_in // 2
    pad = t + t1

    annulus_mask = np.ones((win_out, win_out), dtype=np.bool_)
    annulus_mask[t - t1 : t + t1 + 1, t - t1 : t + t1 + 1] = False
    ann_dr_np, ann_dc_np = np.nonzero(annulus_mask)
    ann_dr_np = (ann_dr_np - t).astype(np.int64)
    ann_dc_np = (ann_dc_np - t).astype(np.int64)

    # Exact symmetric mirror index maps for Stage 2 boundary expansion
    sym_rows = _symmetric_indices(rows, pad)
    sym_cols = _symmetric_indices(cols, pad)

    tile_h, tile_w, batch_pixels, orad_chunk_rows = _plan_tiling_and_batching(
        rows=rows,
        cols=cols,
        bands=bands,
        win_out=win_out,
        win_in=win_in,
        device=dev,
        max_vram_gb=max_vram_gb,
        effective_gram_precision=effective_gram_precision,
    )

    rdet = np.full((rows, cols), np.nan, dtype=np.float64)
    empty_subwindows = 0
    degenerate_weight_subwindows = 0
    eigh_fallbacks = 0
    effective_batch_pixels = batch_pixels

    with torch.inference_mode(), _cuda_tf32_matmul(False):
        ann_dr_dev = torch.from_numpy(ann_dr_np).to(dev)
        ann_dc_dev = torch.from_numpy(ann_dc_np).to(dev)

        for r0 in range(0, rows, tile_h):
            r1 = min(rows, r0 + tile_h)
            th = r1 - r0

            # Precompute row mirror slice for this tile strip
            tile_row_map = sym_rows[r0 : r1 + 2 * pad]
            src_r0 = int(tile_row_map.min())
            src_r1 = int(tile_row_map.max()) + 1
            rel_row_idx = torch.from_numpy(tile_row_map - src_r0).to(dev)

            for c0 in range(0, cols, tile_w):
                c1 = min(cols, c0 + tile_w)
                tw = c1 - c0

                # Skip tile immediately if it contains no valid target pixels
                tile_target_mask = effective_mask[r0:r1, c0:c1]
                valid_lr_np, valid_lc_np = np.nonzero(tile_target_mask)
                n_tile_valid = int(valid_lr_np.size)
                if n_tile_valid == 0:
                    continue

                tile_col_map = sym_cols[c0 : c1 + 2 * pad]
                src_c0 = int(tile_col_map.min())
                src_c1 = int(tile_col_map.max()) + 1
                rel_col_idx = torch.from_numpy(tile_col_map - src_c0).to(dev)

                # Transfer minimal contiguous source bounding box to GPU (strictly float32)
                src_cube_np = np.ascontiguousarray(
                    arr[src_r0:src_r1, src_c0:src_c1, :], dtype=np.float32
                )
                src_mask_np = np.ascontiguousarray(
                    effective_mask[src_r0:src_r1, src_c0:src_c1], dtype=np.bool_
                )

                src_cube_dev = torch.from_numpy(src_cube_np).to(
                    dev, non_blocking=(dev.type == "cuda")
                )
                src_mask_dev = torch.from_numpy(src_mask_np).to(
                    dev, non_blocking=(dev.type == "cuda")
                )

                # Stage 1 (global min-max normalization in float32) on GPU:
                # Invalid pixels are zeroed so they never introduce NaNs into
                # masked matrix operations (tracked explicitly via tile_mask).
                src_cube_dev.sub_(min_y).mul_(inv_denom_f32)
                src_cube_dev.masked_fill_(~src_mask_dev.unsqueeze(-1), 0.0)

                # Stage 2 (exact symmetric mirror boundary expansion) on GPU:
                # Interior tiles already match the padded slice; border tiles
                # gather via mirror index maps.
                if (
                    src_cube_dev.shape[0] == th + 2 * pad
                    and src_cube_dev.shape[1] == tw + 2 * pad
                    and tile_row_map[0] == src_r0
                    and tile_row_map[-1] == src_r1 - 1
                    and tile_col_map[0] == src_c0
                    and tile_col_map[-1] == src_c1 - 1
                ):
                    tile_data = src_cube_dev
                    tile_mask = src_mask_dev
                else:
                    tile_data = src_cube_dev.index_select(0, rel_row_idx).index_select(
                        1, rel_col_idx
                    )
                    tile_mask = src_mask_dev.index_select(0, rel_row_idx).index_select(
                        1, rel_col_idx
                    )
                    del src_cube_dev, src_mask_dev

                strip_h, strip_w, _ = tile_data.shape
                ext_h = th + 2 * t1
                ext_w = tw + 2 * t1
                ann_flat_offsets = ann_dr_dev * strip_w + ann_dc_dev

                # Stage 3: Precompute exact ORAD keep_map once per shifted center
                keep_map = _compute_tile_orad_keep_map(
                    tile_data=tile_data,
                    tile_mask=tile_mask,
                    ann_flat_offsets=ann_flat_offsets,
                    t=t,
                    ext_h=ext_h,
                    ext_w=ext_w,
                    orad_chunk_rows=orad_chunk_rows,
                )

                flat_data = tile_data.reshape(strip_h * strip_w, bands).contiguous()
                del tile_data, tile_mask

                lr_all = torch.from_numpy(valid_lr_np.astype(np.int64)).to(dev)
                lc_all = torch.from_numpy(valid_lc_np.astype(np.int64)).to(dev)

                tile_res_out = np.full(n_tile_valid, np.nan, dtype=np.float64)

                # Stage 4: Stream valid pixels in VRAM-bounded sub-batches
                # with automatic OOM backoff for resilience.
                idx = 0
                cur_batch = effective_batch_pixels
                while idx < n_tile_valid:
                    end = min(n_tile_valid, idx + cur_batch)
                    try:
                        (
                            sub_res,
                            sub_valid,
                            n_emp,
                            n_deg,
                            n_fb,
                        ) = _process_pixel_subbatch(
                            flat_data=flat_data,
                            keep_map=keep_map,
                            lr_sub=lr_all[idx:end],
                            lc_sub=lc_all[idx:end],
                            ann_flat_offsets=ann_flat_offsets,
                            strip_w=strip_w,
                            pad=pad,
                            t1=t1,
                            lambda_reg=lambda_reg,
                            solver=solver,
                            effective_gram_precision=effective_gram_precision,
                        )
                    except torch.cuda.OutOfMemoryError:
                        if dev.type != "cuda" or cur_batch <= 1:
                            raise
                        torch.cuda.empty_cache()
                        cur_batch = max(1, cur_batch // 2)
                        effective_batch_pixels = min(effective_batch_pixels, cur_batch)
                        continue

                    empty_subwindows += n_emp
                    degenerate_weight_subwindows += n_deg
                    eigh_fallbacks += n_fb

                    sub_res_cpu = sub_res.cpu().numpy()
                    sub_valid_cpu = sub_valid.cpu().numpy()
                    tile_res_out[idx:end] = np.where(
                        sub_valid_cpu, sub_res_cpu, np.nan
                    )
                    idx = end

                rdet[r0 + valid_lr_np, c0 + valid_lc_np] = tile_res_out

                del flat_data, keep_map, lr_all, lc_all
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    runtime_sec = time.perf_counter() - t0
    if not return_info:
        return rdet

    info: Dict[str, Any] = {
        "method": "lsunrsorad_tan2019",
        "win_out": int(win_out),
        "win_in": int(win_in),
        "lambda_reg": float(lambda_reg),
        "n_subwindows_per_pixel": int(win_in * win_in),
        "norm_min": min_y,
        "norm_max": max_y,
        "shape": (rows, cols, bands),
        "n_valid_pixels": n_valid,
        "n_masked_pixels": int(rows * cols - n_valid),
        "empty_subwindows": int(empty_subwindows),
        "degenerate_weight_subwindows": int(degenerate_weight_subwindows),
        "runtime_sec": runtime_sec,
        "device": str(dev),
        "solver": solver,
        "gram_precision": gram_precision,
        "effective_gram_precision": effective_gram_precision,
        "max_vram_gb": float(max_vram_gb),
        "tile_shape": (int(tile_h), int(tile_w)),
        "batch_pixels": int(effective_batch_pixels),
        "eigh_fallback_subwindows": int(eigh_fallbacks),
    }
    return rdet, info


# ---------------------------------------------------------------------------
# Quick Self-Check (Runs only when executed directly)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    demo_cube = rng.uniform(0.1, 1.0, size=(32, 32, 64)).astype(np.float32)
    # Inject a synthetic spectral anomaly at the center
    demo_cube[16, 16, :] += 1.5
    demo_mask = np.ones((32, 32), dtype=np.bool_)
    demo_mask[0:3, 0:3] = False

    scores, meta = detect_lsunrsorad(
        demo_cube,
        win_out=7,
        win_in=5,
        lambda_reg=0.1,
        valid_mask=demo_mask,
        return_info=True,
        max_vram_gb=20.0,
        gram_precision="tf32",
    )
    print(
        f"LSUNRSORAD completed on {meta['device']} "
        f"(gram_precision={meta['effective_gram_precision']}) "
        f"in {meta['runtime_sec']:.4f}s"
    )
    print(
        f"Anomaly pixel (16,16) score: {scores[16, 16]:.6f} | "
        f"Median background score: {np.nanmedian(scores):.6f}"
    )