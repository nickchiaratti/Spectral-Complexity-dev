"""
Architecture B1-Direct (Vol_5^{3EM} + 1-px 4-Bar Annulus) Full-Strip Evaluation
===============================================================================
Full-resolution (EVAL_STRIDE = 1, 7706 x 665 @ 1 cm GSD) benchmark and analysis
of Architecture B1-Direct using the Three-Endmember Normalized Volume Metric
(Vol_{n*}^{3EM}, fixed n* = 5, no h_cutoff stopping rule) and a 1-px-thick
4-bar outer annulus against literature-sized Regularized Local RX (R_LRX_lit)
and Local PCA Reconstruction Residual (PCA_res_lit).

Workflow:
  0. Hardware benchmark (CUDA GPU vs. multi-core Numba CPU) & fail-fast
     algebraic integrity checks (vs. growing_volume_test/SpecComplex.py and
     0.3x synthetic reflectance scaling invariance).
  1. Stage 1 — Empirical inner-window ratio (rho = W_in / D_diag) and annulus
     pixel-count ratio (|Omega| / |W_in|) calibration on full-res chips.
  2. Stage 2 — Full-strip EVAL_STRIDE = 1 execution (rows 0:7706, cols 0:665)
     in memory-safe overlapping chunks with gzip HDF5 persistence.
  3. Stage 3 — Unsupervised 3-regime statistical/physical analysis, anomaly
     catalog discovery, and 4 publication-ready 300 DPI figures.
"""

from __future__ import annotations

import os
import sys
import math
import time
from pathlib import Path

# Prevent OpenMP duplicate-library abort and BLAS thread oversubscription on Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# Import PyTorch first so CUDA & bundled OpenMP initialize cleanly
import torch

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from numba import njit, prange
from scipy import ndimage
from scipy.stats import kurtosis, skew, wasserstein_distance

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
GV_DIR = REPO_ROOT / "spectral_complexity_tests" / "growing_volume_test"
for p in (SCRIPT_DIR, GV_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import SpecComplex as gv_ref  # Reference implementation from growing_volume_test/
from hyspex_band_mask import (
    BAND_MASK_TAG,
    EXCLUDED_WINDOWS_NM,
    EXPECTED_CLEAN_BANDS,
    WL_MAX_NM,
    WL_MIN_NM,
    get_hyspex_clean_band_mask,
    write_band_mask_attrs,
)


# =============================================================================
# TOP-OF-FILE CONFIGURATION & PHYSICAL CONSTANTS
# =============================================================================
H5_PATH = Path(
    r"C:\satelliteImagery\hyspex\20250910_GE18\dual\10092025_ge18_1cm_3_01_Mjolnir_float32_geo_VS620.h5"
)
OUT_DIR = SCRIPT_DIR / "archB1_3em_outputs_319b"
OUT_H5 = OUT_DIR / "archB1_3em_fullstrip_results_319b.h5"
OUT_LOG_TXT = OUT_DIR / "run_archB1_3em_fullstrip_319b_summary.txt"

GSD_CM = 1.0
N_STAR = 5                     # Fixed endmember count n* = 5 (no h_cutoff)
T_GUARD = 5                    # 5-px guard band on every side of W_in
MIN_VALID_FRAC_IN = 0.90       # >= 90% valid non-fill pixels in W_in
MIN_VALID_FRAC_OMEGA = 0.85    # >= 85% valid non-fill pixels in Omega
B1_EPS = 1e-30                 # Underflow-only guard preserving exact scale invariance
SAT_THRESH = 0.995             # Specular leaf-glint saturation flag threshold

# Spectral band hygiene: single-source-of-truth 319-band clean HySpex subset (hyspex_band_mask.py)
WATER_VAPOR_WINDOWS_NM = EXCLUDED_WINDOWS_NM

# Literature dual-window statistical baseline geometry (Reed & Yu 1990; Matteoli et al. 2010)
W_IN_LIT = 3                   # 3x3 core test average
W_GUARD_LIT = 25               # 25x25 guard clearing both 12x7 and 21x13 objects
W_OUT_LIT = 49                 # 49x49 outer window
RING_STRIDE_LIT = 2            # Stride=2 -> M = 456 > B = 319 (full-rank covariance)
K_PCA_LIT = N_STAR - 1         # 4 principal components matching n* = 5 simplex dimension

# Physical target centroids verified on central dirt patch (1 cm GSD)
PRIMARY_TARGET = {
    "name": "Primary Target (~12x7 px olive target)",
    "r": 2232,
    "c": 354,
    "h_px": 7,
    "w_px": 12,
    "d_diag": math.hypot(11.9, 6.4),  # 13.512 cm = 13.512 px
}
MEDIUM_OBJECT = {
    "name": "Medium Field Object (21x13 px green box)",
    "r": 2500,
    "c": 435,
    "h_px": 21,
    "w_px": 13,
    "d_diag": math.hypot(21.0, 13.0),  # 24.698 px
}

# Pure-brush control chips for Stage 1 volatility & Dirt-Brush parity calibration
BRUSH_CTRL_SUNLIT_ROI = (3520, 3760, 160, 460)   # South brush canopy
BRUSH_CTRL_SHADED_ROI = (620, 860, 180, 480)     # North dense shaded/mixed brush
DIRT_STAGE1_ROI = (2140, 2600, 170, 560)         # Central dirt spanning both targets

# Stage 1 sweep grids
WIN_SWEEP_LIST = [3, 5, 9, 13, 17, 21, 25, 29, 35]

# Scene regime row boundaries & transition width
DIRT_R_NORTH = 1950
DIRT_R_SOUTH = 3080
TRANSITION_HALF_PX = 30
CAL_PANEL_R_LO = 2660
CAL_PANEL_R_HI = 2815

# Full-strip chunking (CHUNK_EVAL_ROWS + 2*MAX_HALO fits easily in < 2.5 GB RAM / VRAM)
CHUNK_EVAL_ROWS = 1600


# =============================================================================
# 1. STENCIL GEOMETRY BUILDERS (DENSE W_in & 1-PX / MULTI-PX 4-BAR ANNULI)
# =============================================================================
def build_dense_square_stencil(w_in: int) -> tuple[np.ndarray, np.ndarray]:
    """Dense W_in x W_in square stencil (internal stride = 1)."""
    if w_in % 2 != 1 or w_in < 3:
        raise ValueError(f"W_in must be an odd integer >= 3, got {w_in}")
    hw = w_in // 2
    gy, gx = np.meshgrid(np.arange(-hw, hw + 1), np.arange(-hw, hw + 1), indexing="ij")
    return gy.ravel().astype(np.int64), gx.ravel().astype(np.int64)


def resolve_regime_nbar(w_in: int, regime: str) -> tuple[int, int, float]:
    """
    Resolve (n_bar, L, avg_spacing) for the three 1-px 4-bar sampling regimes:
      - 'A' (Fixed Sparse)         : n_bar = 7 (|Omega| = 28)
      - 'B' (Budget-Capped Sparse) : 4*n_bar <= 2*|W_in| strictly; for W_in in {3,5}
                                     where 4*L > 2*|W_in|, n_bar = floor(|W_in|/2);
                                     for W_in >= 7, sub-half-density n_bar = max(7, round(L / 2.5))
      - 'C' (Full Unthinned Bars)  : n_bar = L = W_in + 10 (|Omega| = 4*L)
    """
    L = w_in + 2 * T_GUARD
    area_in = w_in * w_in
    if regime == "A":
        n_bar = min(7, L)
    elif regime == "B":
        if 4 * L > 2 * area_in:
            n_bar = area_in // 2
        else:
            n_bar = max(7, int(round(L / 2.5)))
        if 4 * n_bar > 2 * area_in:
            raise AssertionError(f"Regime B violated 4*n_bar <= 2*|W_in| for W_in={w_in}")
    elif regime == "C":
        n_bar = L
    else:
        raise ValueError(f"Unknown 4-bar regime '{regime}'")
    spacing = float(L - 1) / max(n_bar - 1, 1)
    return n_bar, L, spacing


def build_4bar_stencil(w_in: int, n_bar: int, bar_thickness: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Build 4-bar annulus Omega offsets around W_in with guard thickness T_GUARD = 5:
      g = (W_in + 11) // 2, L = W_in + 10, h = (L - 1) // 2.
    Corners are omitted. If bar_thickness > 1 (for Stage 1 |Omega|/|W_in| > 1 curve),
    stacks concentric 1-px bars at g, g+1, ..., g + bar_thickness - 1.
    """
    if w_in % 2 != 1:
        raise ValueError(f"W_in must be odd, got {w_in}")
    L = w_in + 2 * T_GUARD
    h = (L - 1) // 2
    g0 = (w_in + 2 * T_GUARD + 1) // 2  # (W_in + 11) // 2
    if n_bar < 2 or n_bar > L:
        raise ValueError(f"n_bar={n_bar} outside valid [2, L={L}] for W_in={w_in}")

    pos = np.round(np.linspace(-h, h, n_bar)).astype(np.int64)
    pos = np.unique(pos)
    if pos.size != n_bar:
        raise RuntimeError(f"Duplicate bar positions generated for W_in={w_in}, n_bar={n_bar}")

    drs, dcs = [], []
    for dt in range(bar_thickness):
        g = g0 + dt
        # Top bar (-g, pos), Bottom bar (+g, pos)
        drs.append(np.full(n_bar, -g, dtype=np.int64))
        dcs.append(pos)
        drs.append(np.full(n_bar, +g, dtype=np.int64))
        dcs.append(pos)
        # Left bar (pos, -g), Right bar (pos, +g)
        drs.append(pos)
        dcs.append(np.full(n_bar, -g, dtype=np.int64))
        drs.append(pos)
        dcs.append(np.full(n_bar, +g, dtype=np.int64))

    return np.concatenate(drs), np.concatenate(dcs)


def build_square_ring_stencil(w_out: int, w_guard: int, ring_stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Square annulus stencil W_out \\ W_guard for literature R-LRX and PCA baselines."""
    ho, hg = w_out // 2, w_guard // 2
    drs, dcs = [], []
    for dr in range(-ho, ho + 1, ring_stride):
        for dc in range(-ho, ho + 1, ring_stride):
            if abs(dr) <= hg and abs(dc) <= hg:
                continue
            drs.append(dr)
            dcs.append(dc)
    return np.asarray(drs, dtype=np.int64), np.asarray(dcs, dtype=np.int64)


# =============================================================================
# 2. GPU & NUMBA CPU KERNELS FOR Vol_5^{3EM}, R_LRX_lit, AND PCA_res_lit
# =============================================================================
@njit(parallel=True, fastmath=False)
def cpu_vol3em_stencil_numba(
    cube_hwc: np.ndarray,
    valid_px: np.ndarray,
    r_idx: np.ndarray,
    c_idx: np.ndarray,
    dr: np.ndarray,
    dc: np.ndarray,
    min_valid_frac: float,
) -> np.ndarray:
    """
    Multi-core Numba CPU reference/fallback kernel for Vol_5^{3EM}(S) without h_cutoff.
    Used for the 200-row CPU-vs-GPU hardware benchmark.
    """
    n_pts = r_idx.shape[0]
    B = cube_hwc.shape[2]
    N = dr.shape[0]
    min_cnt = int(math.ceil(min_valid_frac * N - 1e-9))
    eps = math.sqrt(float(B)) * 1.1920929e-7
    out = np.full(n_pts, np.nan, dtype=np.float64)

    for p in prange(n_pts):
        r0 = r_idx[p]
        c0 = c_idx[p]
        cnt = 0
        for j in range(N):
            if valid_px[r0 + dr[j], c0 + dc[j]]:
                cnt += 1
        if cnt < min_cnt:
            continue

        X = np.empty((B, cnt), dtype=np.float32)
        col = 0
        max_sq = -1.0
        min_sq = 1e38
        idx_max = 0
        idx_min = 0
        for j in range(N):
            rr = r0 + dr[j]
            cc = c0 + dc[j]
            if not valid_px[rr, cc]:
                continue
            s = 0.0
            for b in range(B):
                v = cube_hwc[rr, cc, b]
                X[b, col] = v
                s += float(v) * float(v)
            if s > max_sq:
                max_sq = s
                idx_max = col
            if s < min_sq:
                min_sq = s
                idx_min = col
            col += 1

        if idx_max == idx_min:
            out[p] = 0.0
            continue

        R_loc = np.empty((B, cnt), dtype=np.float32)
        res_sq = np.empty(cnt, dtype=np.float32)
        for j in range(cnt):
            s = 0.0
            for b in range(B):
                dv = X[b, j] - X[b, idx_min]
                R_loc[b, j] = dv
                s += dv * dv
            res_sq[j] = s
        res_sq[idx_min] = -1e38
        res_sq[idx_max] = -1e38

        U = np.zeros((B, N_STAR - 1), dtype=np.float32)
        heights = np.zeros(N_STAR - 1, dtype=np.float64)

        h1_sq = 0.0
        for b in range(B):
            dv64 = float(R_loc[b, idx_max])
            h1_sq += dv64 * dv64
        h1 = math.sqrt(h1_sq)
        if h1 > eps:
            heights[0] = h1
            inv_h1 = np.float32(1.0 / h1)
            for b in range(B):
                U[b, 0] = R_loc[b, idx_max] * inv_h1
            for j in range(cnt):
                if res_sq[j] < -1e30:
                    continue
                dot = np.float32(0.0)
                for b in range(B):
                    dot += U[b, 0] * R_loc[b, j]
                res_sq[j] -= dot * dot

            active = True
            for i in range(2, N_STAR):
                if not active:
                    break
                best_j = 0
                best_v = np.float32(-1e38)
                for j in range(cnt):
                    if res_sq[j] > best_v:
                        best_v = res_sq[j]
                        best_j = j
                res_sq[best_j] = -1e38
                k = i - 1
                v_new = np.empty(B, dtype=np.float32)
                for b in range(B):
                    v_new[b] = R_loc[b, best_j]
                for prev_k in range(k):
                    dot = np.float32(0.0)
                    for b in range(B):
                        dot += U[b, prev_k] * R_loc[b, best_j]
                    for b in range(B):
                        v_new[b] -= dot * U[b, prev_k]
                hj_sq = 0.0
                for b in range(B):
                    vf = float(v_new[b])
                    hj_sq += vf * vf
                hj = math.sqrt(hj_sq)
                if hj > eps:
                    heights[k] = hj
                    inv_hj = np.float32(1.0 / hj)
                    for b in range(B):
                        U[b, k] = v_new[b] * inv_hj
                    if i < N_STAR - 1:
                        for j in range(cnt):
                            if res_sq[j] < -1e30:
                                continue
                            dot = np.float32(0.0)
                            for b in range(B):
                                dot += U[b, k] * R_loc[b, j]
                            res_sq[j] -= dot * dot
                else:
                    active = False

        p23 = heights[0] * heights[1]
        p234 = p23 * heights[2]
        p2345 = p234 * heights[3]
        out[p] = p23 + (p234 ** (2.0 / 3.0)) + math.sqrt(p2345)
    return out


@torch.no_grad()
def gpu_vol3em_stencil(
    cube_t: torch.Tensor,
    valid_t: torch.Tensor,
    r_idx: torch.Tensor,
    c_idx: torch.Tensor,
    dr_t: torch.Tensor,
    dc_t: torch.Tensor,
    min_valid_frac: float,
    batch_sz: int = 4096,
) -> torch.Tensor:
    """
    Batched CUDA GPU kernel for Vol_5^{3EM}(S) without h_cutoff.
    Matches growing_volume_test/SpecComplex.py to rel_err ~ 1e-7 while avoiding
    duplicate (Mb, C, N) local_data allocations via algebraic dot-product projection.
    """
    device = cube_t.device
    C = cube_t.shape[0]
    N = dr_t.shape[0]
    n_pts = r_idx.shape[0]
    min_cnt = int(math.ceil(min_valid_frac * N - 1e-9))
    out = torch.full((n_pts,), float("nan"), dtype=torch.float64, device=device)
    eps = float(math.sqrt(float(C)) * np.finfo(np.float32).eps)
    neg_inf = torch.tensor(-float("inf"), dtype=torch.float32, device=device)
    pos_inf = torch.tensor(float("inf"), dtype=torch.float32, device=device)
    exps = torch.tensor([1.0, 2.0 / 3.0, 0.5], dtype=torch.float64, device=device)

    # Adapt batch size dynamically for large stencils so VRAM stays well below 6 GB
    eff_batch = max(512, min(batch_sz, int(1_600_000 // max(N, 1))))

    for s in range(0, n_pts, eff_batch):
        e = min(s + eff_batch, n_pts)
        rb = r_idx[s:e, None] + dr_t[None, :]
        cb = c_idx[s:e, None] + dc_t[None, :]
        v_mask = valid_t[rb, cb]
        ok = v_mask.sum(dim=1) >= min_cnt
        if not ok.any():
            continue

        rb_ok = rb[ok]
        cb_ok = cb[ok]
        vm_ok = v_mask[ok]
        Mb = rb_ok.shape[0]
        b_ar = torch.arange(Mb, device=device)

        X = cube_t[:, rb_ok, cb_ok].permute(1, 0, 2).contiguous()  # (Mb, C, N)
        mag_sq = torch.sum(X * X, dim=1)                           # (Mb, N)
        idx_max = torch.argmax(torch.where(vm_ok, mag_sq, neg_inf), dim=1)
        idx_min = torch.argmin(torch.where(vm_ok, mag_sq, pos_inf), dim=1)

        origin = X[b_ar, :, idx_min]                               # (Mb, C)
        orig_sq = mag_sq[b_ar, idx_min].unsqueeze(1)
        dot_orig = torch.bmm(origin.unsqueeze(1), X).squeeze(1)
        res_sq = torch.clamp(mag_sq + orig_sq - 2.0 * dot_orig, min=0.0)
        res_sq = torch.where(vm_ok, res_sq, neg_inf)
        res_sq[b_ar, idx_min] = -float("inf")
        res_sq[b_ar, idx_max] = -float("inf")

        heights = torch.zeros((Mb, N_STAR - 1), dtype=torch.float64, device=device)
        U_basis = torch.zeros((Mb, C, N_STAR - 1), dtype=torch.float32, device=device)

        v1 = X[b_ar, :, idx_max] - origin
        h1 = torch.linalg.vector_norm(v1.to(torch.float64), dim=1)
        act = (h1 > eps) & (idx_max != idx_min)
        heights[:, 0] = torch.where(act, h1, torch.zeros_like(h1))
        safe_h1 = torch.where(act, h1.to(torch.float32), torch.ones_like(h1, dtype=torch.float32))
        u1 = torch.where(act.unsqueeze(1), v1 / safe_h1.unsqueeze(1), torch.zeros_like(v1))
        U_basis[:, :, 0] = u1
        p1 = torch.bmm(u1.unsqueeze(1), X).squeeze(1) - torch.sum(u1 * origin, dim=1, keepdim=True)
        res_sq = res_sq - p1 * p1

        for i in range(2, N_STAR):
            idx_new = torch.argmax(res_sq, dim=1)
            has_cand = res_sq[b_ar, idx_new] > -1e30
            res_sq[b_ar, idx_new] = -float("inf")

            x_new = X[b_ar, :, idx_new] - origin
            k = i - 1
            Uk = U_basis[:, :, :k]
            coeffs = torch.bmm(Uk.transpose(1, 2), x_new.unsqueeze(2))
            v_new = x_new - torch.bmm(Uk, coeffs).squeeze(2)

            hj = torch.linalg.vector_norm(v_new.to(torch.float64), dim=1)
            act = act & has_cand & (hj > eps)
            heights[:, k] = torch.where(act, hj, torch.zeros_like(hj))
            safe_hj = torch.where(act, hj.to(torch.float32), torch.ones_like(hj, dtype=torch.float32))
            uj = torch.where(act.unsqueeze(1), v_new / safe_hj.unsqueeze(1), torch.zeros_like(v_new))
            U_basis[:, :, k] = uj
            if i < N_STAR - 1:
                pj = torch.bmm(uj.unsqueeze(1), X).squeeze(1) - torch.sum(uj * origin, dim=1, keepdim=True)
                res_sq = res_sq - pj * pj

        cp = torch.cumprod(torch.clamp(heights, min=0.0), dim=1)
        vol = torch.sum(torch.pow(cp[:, 1:], exps), dim=1)
        sub = out[s:e]
        sub[ok] = vol
        out[s:e] = sub

    return out


def _lowdin_orth32(Y32: torch.Tensor) -> torch.Tensor:
    """
    Fast, unconditionally stable batched column orthonormalization in pure FP32 GEMM
    via tiny (q x q, q=9) symmetric Gram eigendecomposition (Lowdin orthogonalization).
    Eliminates both cuSOLVER qr host synchronizations and GeForce FP64 GEMM throttling,
    and remains well-defined even if columns become rank-deficient on homogeneous brush.
    """
    yn = torch.linalg.vector_norm(Y32, dim=1, keepdim=True).clamp(min=1e-12)
    Yn = Y32 / yn                                            # (Mb, B, q) FP32
    G = torch.bmm(Yn.transpose(1, 2), Yn).to(torch.float64)  # (Mb, q, q) tiny 9x9
    evals, evecs = torch.linalg.eigh(G)
    inv_s = torch.rsqrt(torch.clamp(evals, min=1e-7))        # (Mb, q)
    W = torch.bmm(evecs * inv_s.unsqueeze(1), evecs.transpose(1, 2)).to(torch.float32)
    return torch.bmm(Yn, W)


@torch.no_grad()
def gpu_rlrx_and_pca_lit(
    cube_hwc_t: torch.Tensor,
    valid_t: torch.Tensor,
    r_idx: torch.Tensor,
    c_idx: torch.Tensor,
    dr_ring: torch.Tensor,
    dc_ring: torch.Tensor,
    lam: float,
    k_pca: int = K_PCA_LIT,
    batch_sz: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batched CUDA GPU kernel for literature-sized R_LRX_lit (W_in=3, W_guard=25, W_out=49)
    and PCA_res_lit (top K_pca=4 principal components) using coalesced (H, W, B) BIP
    gathers and 5-step FP64-9x9 Cholesky-QR subspace iteration.
    """
    device = cube_hwc_t.device
    B = cube_hwc_t.shape[2]
    M = dr_ring.shape[0]
    n_pts = r_idx.shape[0]

    dr_in, dc_in = build_dense_square_stencil(W_IN_LIT)
    dr_in_t = torch.from_numpy(dr_in).to(device=device, dtype=torch.long)
    dc_in_t = torch.from_numpy(dc_in).to(device=device, dtype=torch.long)
    min_in = int(math.ceil(MIN_VALID_FRAC_IN * dr_in.size - 1e-9))
    min_M = int(math.ceil(MIN_VALID_FRAC_OMEGA * M - 1e-9))

    rx_out = torch.full((n_pts,), float("nan"), dtype=torch.float32, device=device)
    pca_out = torch.full((n_pts,), float("nan"), dtype=torch.float32, device=device)

    eye_B = torch.eye(B, dtype=torch.float32, device=device).unsqueeze(0)
    q_blk = k_pca + 5
    init_idx = torch.linspace(0, B - 1, q_blk, device=device).long()

    for s in range(0, n_pts, batch_sz):
        e = min(s + batch_sz, n_pts)
        rb_in = r_idx[s:e, None] + dr_in_t[None, :]
        cb_in = c_idx[s:e, None] + dc_in_t[None, :]
        vm_in = valid_t[rb_in, cb_in]
        cnt_in = vm_in.sum(dim=1)

        rb = r_idx[s:e, None] + dr_ring[None, :]
        cb = c_idx[s:e, None] + dc_ring[None, :]
        vm = valid_t[rb, cb]
        cnt_m = vm.sum(dim=1)

        ok = (cnt_in >= min_in) & (cnt_m >= min_M)
        if not ok.any():
            continue

        vm_in_f = vm_in[ok].to(torch.float32)
        cnt_in_f = cnt_in[ok].to(torch.float32)
        rb_ok, cb_ok = rb[ok], cb[ok]
        vm_f = vm[ok].to(torch.float32)
        cnt_f = cnt_m[ok].to(torch.float32)
        Mb = rb_ok.shape[0]

        Xin_raw = cube_hwc_t[rb_in[ok], cb_in[ok], :] * vm_in_f.unsqueeze(2)
        Xin = Xin_raw.sum(dim=1) / cnt_in_f.unsqueeze(1)                      # (Mb, B)
        del Xin_raw

        # In-place masking & centering to avoid 3x (Mb, M, B) temporary VRAM allocations
        Xbg = cube_hwc_t[rb_ok, cb_ok, :]                                     # (Mb, M, B) coalesced
        Xbg.mul_(vm_f.unsqueeze(2))
        mu = Xbg.sum(dim=1) / cnt_f.unsqueeze(1)                              # (Mb, B)
        Xbg.sub_(mu.unsqueeze(1))
        Xbg.mul_(vm_f.unsqueeze(2))
        Sigma = torch.bmm(Xbg.transpose(1, 2), Xbg) / (cnt_f - 1.0).view(-1, 1, 1)
        del Xbg
        d = Xin - mu

        # 1) R_LRX_lit
        tr_s = torch.diagonal(Sigma, dim1=1, dim2=2).sum(dim=1)
        alpha = (lam * tr_s / float(B)).view(-1, 1, 1)
        Sigma_reg = (1.0 - lam) * Sigma + alpha * eye_B
        L_c, _ = torch.linalg.cholesky_ex(Sigma_reg)
        w = torch.cholesky_solve(d.unsqueeze(2), L_c).squeeze(2)
        rx_sub = rx_out[s:e]
        rx_sub[ok] = torch.sum(d * w, dim=1)
        rx_out[s:e] = rx_sub

        # 2) PCA_res_lit via 4-step FP32 batched QR subspace iteration + Rayleigh-Ritz
        Q_b = eye_B.expand(Mb, B, B)[:, :, init_idx].contiguous()
        for _ in range(4):
            Q_b, _ = torch.linalg.qr(torch.bmm(Sigma, Q_b))
        S_small = torch.bmm(Q_b.transpose(1, 2), torch.bmm(Sigma, Q_b))
        evals64, evecs64 = torch.linalg.eigh(S_small.to(torch.float64))
        evals = evals64.to(torch.float32)
        evecs = evecs64.to(torch.float32)

        top_sv = torch.sqrt(torch.clamp(evals[:, -k_pca:], min=0.0) * (cnt_f.unsqueeze(1) - 1.0))
        s_geom = torch.exp(torch.mean(torch.log(top_sv + 1e-12), dim=1))
        U_top = torch.bmm(Q_b, evecs[:, :, -k_pca:])
        proj = torch.bmm(U_top, torch.bmm(U_top.transpose(1, 2), d.unsqueeze(2))).squeeze(2)
        res_n = torch.linalg.vector_norm(d - proj, dim=1)
        pca_sub = pca_out[s:e]
        pca_sub[ok] = res_n / (s_geom + 1e-8)
        pca_out[s:e] = pca_sub

    return rx_out, pca_out


# =============================================================================
# 3. HDF5 METADATA, BAND HYGIENE, VERIFICATION & HARDWARE BENCHMARK
# =============================================================================
def inspect_h5_metadata(h5_path: Path) -> dict:
    """Load wavelengths, GeoTransform, CRS, and derive verified 319-band clean mask."""
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 dataset not found: {h5_path}")
    with h5py.File(h5_path, "r") as f:
        sr = f["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        if sr.ndim != 4:
            raise ValueError(f"Expected 4D [T,B,H,W] reflectance cube, got {sr.shape}")
        _, n_wl, full_h, full_w = sr.shape
        wl_all = np.asarray(sr.attrs["wavelengths"], dtype=np.float32)
        fillvalue = float(sr.fillvalue)
        geotransform = np.asarray(sr.attrs["GeoTransform"]) if "GeoTransform" in sr.attrs else None
        spatial_ref = sr.attrs["spatial_ref"] if "spatial_ref" in sr.attrs else None
        probe = sr[0, :, 2400:2450, 250:350]

    probe_flat = probe.reshape(n_wl, -1)
    probe_invalid = ~(
        np.all(np.isfinite(probe_flat) & (probe_flat != fillvalue) & (probe_flat >= 0.0), axis=1)
        & (np.std(probe_flat, axis=1) > 1e-6)
    )
    keep_band = get_hyspex_clean_band_mask(
        wl_all, raw_fill_invalid_mask=probe_invalid, expected_count=EXPECTED_CLEAN_BANDS
    )

    wl_kept = wl_all[keep_band].copy()
    n_bands = int(keep_band.sum())

    return {
        "n_wl_raw": n_wl,
        "n_bands": n_bands,
        "full_h": full_h,
        "full_w": full_w,
        "fillvalue": fillvalue,
        "wl_all": wl_all,
        "wl_kept": wl_kept,
        "keep_band": keep_band,
        "raw_fill_invalid_mask": probe_invalid,
        "band_mask_name": BAND_MASK_TAG,
        "geotransform": geotransform,
        "spatial_ref": spatial_ref,
    }


def load_rows_scaled(
    h5_path: Path, r0: int, r1: int, c0: int, c1: int, meta: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load [r0:r1, c0:c1] from HDF5, prune to clean retained bands, compute valid_mask &
    saturation_mask without interpolating fill values, and return:
      - cube_scaled_zeroed : (B, H, W) float32 scaled by 1/sqrt(B), 0.0 where invalid
      - valid_px           : (H, W) bool
      - sat_px             : (H, W) bool (max unscaled reflectance >= 0.995 on valid px)
    """
    with h5py.File(h5_path, "r") as f:
        sr = f["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        raw = sr[0, :, r0:r1, c0:c1]
    cube_u = np.ascontiguousarray(raw[meta["keep_band"]], dtype=np.float32)  # (B, H, W)
    del raw
    fv = meta["fillvalue"]
    valid_px = np.all(np.isfinite(cube_u) & (cube_u != fv) & (cube_u >= 0.0), axis=0)
    max_u = np.where(valid_px, np.max(cube_u, axis=0), 0.0)
    sat_px = valid_px & (max_u >= SAT_THRESH)

    inv_sqrt_b = np.float32(1.0 / math.sqrt(float(meta["n_bands"])))
    cube_s = np.where(valid_px[None, :, :], cube_u * inv_sqrt_b, np.float32(0.0))
    return cube_s, valid_px, sat_px


def run_verifications_and_hardware_benchmark(
    h5_path: Path, meta: dict, device: torch.device
) -> tuple[dict, float]:
    """
    1. Verify exact numerical agreement (< 1e-6) against growing_volume_test/SpecComplex.py
       and confirm scaling consistency (unscaled / B == scaled).
    2. Verify exact invariance (< 1e-6) of S_B1_direct under 0.3x reflectance scaling.
    3. Verify GPU R_LRX_lit and PCA_res_lit against float64 NumPy solve/SVD.
    4. Run 200-row EVAL_STRIDE=1 GPU vs. 16-core Numba CPU throughput benchmark.
    5. Run R_LRX_lit conditioning diagnostic (M=1776 stride=1 vs M=456 stride=2;
       lam=0.01 vs lam=0.05) and return optimal lam.
    """
    print("\n--- STEP 0: Fail-Fast Integrity Verifications & 200-Row Hardware Benchmark ---")
    cube_s, valid_px, _ = load_rows_scaled(h5_path, 2200, 2540, 0, meta["full_w"], meta)
    B, H, W = cube_s.shape
    cube_t = torch.from_numpy(cube_s).to(device)
    valid_t = torch.from_numpy(valid_px).to(device)

    # A) Exact match against growing_volume_test/SpecComplex.py on 25 real 17x17 tiles
    w_chk = 17
    hw = w_chk // 2
    dr_in, dc_in = build_dense_square_stencil(w_chk)
    dr_in_t = torch.from_numpy(dr_in).to(device=device, dtype=torch.long)
    dc_in_t = torch.from_numpy(dc_in).to(device=device, dtype=torch.long)

    tr = np.linspace(40, 290, 25, dtype=np.int64)
    tc = np.linspace(210, 510, 25, dtype=np.int64)
    tr_t = torch.from_numpy(tr).to(device)
    tc_t = torch.from_numpy(tc).to(device)

    v_gpu = gpu_vol3em_stencil(cube_t, valid_t, tr_t, tc_t, dr_in_t, dc_in_t, MIN_VALID_FRAC_IN).cpu().numpy()
    cube_hwc = np.ascontiguousarray(np.transpose(cube_s, (1, 2, 0)))
    v_cpu_nb = cpu_vol3em_stencil_numba(cube_hwc, valid_px, tr, tc, dr_in, dc_in, MIN_VALID_FRAC_IN)

    v_ref_scaled = []
    v_ref_unscaled_div_B = []
    scale_back = np.float32(math.sqrt(float(B)))
    for r, c in zip(tr, tc):
        tile_s = cube_hwc[r - hw : r + hw + 1, c - hw : c + hw + 1, :]
        em_s, _ = gv_ref.maximumDistance(tile_s, N_STAR)
        h_s = gv_ref._extract_localized_heights(em_s)
        v_ref_scaled.append(gv_ref.calculate_growing_volume(h_s, B, separability_threshold=0.0))

        # Verify unscaled convention in growing_volume_test/HLST_SC_calculations.py:
        # Vol_5^3EM(unscaled) / B == Vol_5^3EM(scaled by 1/sqrt(B))
        tile_u = tile_s * scale_back
        em_u, _ = gv_ref.maximumDistance(tile_u, N_STAR)
        h_u = gv_ref._extract_localized_heights(em_u)
        v_ref_unscaled_div_B.append(
            gv_ref.calculate_growing_volume(h_u, B, separability_threshold=0.0) / float(B)
        )

    v_ref_scaled = np.asarray(v_ref_scaled, dtype=np.float64)
    v_ref_unscaled_div_B = np.asarray(v_ref_unscaled_div_B, dtype=np.float64)

    err_gpu_vs_ref = float(np.max(np.abs(v_gpu - v_ref_scaled) / np.maximum(v_ref_scaled, 1e-30)))
    err_cpu_vs_ref = float(np.max(np.abs(v_cpu_nb - v_ref_scaled) / np.maximum(v_ref_scaled, 1e-30)))
    err_scale_conv = float(np.max(np.abs(v_ref_scaled - v_ref_unscaled_div_B) / np.maximum(v_ref_scaled, 1e-30)))

    # B) Exact 0.3x reflectance scaling invariance of S_B1_direct
    dr_b, dc_b = build_4bar_stencil(w_chk, 7)
    dr_b_t = torch.from_numpy(dr_b).to(device=device, dtype=torch.long)
    dc_b_t = torch.from_numpy(dc_b).to(device=device, dtype=torch.long)

    v_om_1 = gpu_vol3em_stencil(cube_t, valid_t, tr_t, tc_t, dr_b_t, dc_b_t, MIN_VALID_FRAC_OMEGA).cpu().numpy()
    s_b1_1 = np.sqrt(v_gpu / (v_om_1 + B1_EPS))

    v_in_03 = gpu_vol3em_stencil(0.3 * cube_t, valid_t, tr_t, tc_t, dr_in_t, dc_in_t, MIN_VALID_FRAC_IN).cpu().numpy()
    v_om_03 = gpu_vol3em_stencil(0.3 * cube_t, valid_t, tr_t, tc_t, dr_b_t, dc_b_t, MIN_VALID_FRAC_OMEGA).cpu().numpy()
    s_b1_03 = np.sqrt(v_in_03 / (v_om_03 + B1_EPS))
    err_03x = float(np.max(np.abs(s_b1_03 - s_b1_1) / np.maximum(s_b1_1, 1e-30)))

    print(f"  [Verify] GPU Vol_5^3EM vs growing_volume_test/SpecComplex.py : max rel_err = {err_gpu_vs_ref:.3e}")
    print(f"  [Verify] CPU Vol_5^3EM vs growing_volume_test/SpecComplex.py : max rel_err = {err_cpu_vs_ref:.3e}")
    print(f"  [Verify] Scaling consistency Vol(X/sqrt(B)) vs Vol(X)/B      : max rel_err = {err_scale_conv:.3e}")
    print(f"  [Verify] S_B1_direct 0.3x reflectance scaling invariance     : max rel_err = {err_03x:.3e}")

    if max(err_gpu_vs_ref, err_cpu_vs_ref, err_scale_conv, err_03x) >= 1e-6:
        raise AssertionError(
            f"Verification failed (< 1e-6 required): gpu={err_gpu_vs_ref}, "
            f"cpu={err_cpu_vs_ref}, conv={err_scale_conv}, 0.3x={err_03x}"
        )

    # C) Verify GPU R_LRX_lit & PCA_res_lit (M=1776, stride=1) against float64 NumPy solve/SVD
    dr_rx1, dc_rx1 = build_square_ring_stencil(W_OUT_LIT, W_GUARD_LIT, ring_stride=1)
    dr_rx1_t = torch.from_numpy(dr_rx1).to(device=device, dtype=torch.long)
    dc_rx1_t = torch.from_numpy(dc_rx1).to(device=device, dtype=torch.long)

    cube_hwc_t = cube_t.permute(1, 2, 0).contiguous()
    chk_pts = tr[:8], tc[:8]
    rx_g, pca_g = gpu_rlrx_and_pca_lit(
        cube_hwc_t, valid_t,
        torch.from_numpy(chk_pts[0]).to(device),
        torch.from_numpy(chk_pts[1]).to(device),
        dr_rx1_t, dc_rx1_t, lam=0.01, k_pca=K_PCA_LIT, batch_sz=16
    )
    rx_g_np = rx_g.cpu().numpy()
    pca_g_np = pca_g.cpu().numpy()
    err_rx_lit, err_pca_lit = 0.0, 0.0
    for idx_i, (r, c) in enumerate(zip(chk_pts[0], chk_pts[1])):
        xin = cube_s[:, r - 1 : r + 2, c - 1 : c + 2].reshape(B, -1).astype(np.float64).mean(axis=1)
        Xbg = cube_s[:, r + dr_rx1, c + dc_rx1].astype(np.float64)
        mu = Xbg.mean(axis=1, keepdims=True)
        Xc = Xbg - mu
        Sig = (Xc @ Xc.T) / (Xbg.shape[1] - 1)
        d = xin - mu[:, 0]
        Sreg = 0.99 * Sig + 0.01 * (np.trace(Sig) / B) * np.eye(B)
        rx_ref = float(d @ np.linalg.solve(Sreg, d))
        U, S, _ = np.linalg.svd(Xc, full_matrices=False)
        Uk = U[:, :K_PCA_LIT]
        pca_ref = float(np.linalg.norm(d - Uk @ (Uk.T @ d)) / (np.exp(np.mean(np.log(S[:K_PCA_LIT] + 1e-12))) + 1e-8))
        err_rx_lit = max(err_rx_lit, abs(rx_g_np[idx_i] - rx_ref) / rx_ref)
        err_pca_lit = max(err_pca_lit, abs(pca_g_np[idx_i] - pca_ref) / pca_ref)
    print(f"  [Verify] GPU R_LRX_lit (M=1776) vs FP64 solve                : max rel_err = {err_rx_lit:.3e}")
    print(f"  [Verify] GPU PCA_res_lit (M=1776) vs FP64 SVD                : max rel_err = {err_pca_lit:.3e}")
    if err_rx_lit > 5e-4 or err_pca_lit > 5e-4:
        raise AssertionError(f"GPU R_LRX/PCA mismatch: rx={err_rx_lit}, pca={err_pca_lit}")

    # D) 200-Row EVAL_STRIDE=1 Throughput Benchmark: RTX 3090 GPU vs 16-Core Numba CPU
    rr, cc = np.meshgrid(np.arange(35, 235, dtype=np.int64), np.arange(30, W - 30, dtype=np.int64), indexing="ij")
    rf_np, cf_np = rr.ravel(), cc.ravel()
    rf_t = torch.from_numpy(rf_np).to(device)
    cf_t = torch.from_numpy(cf_np).to(device)

    # Warmup both
    _ = cpu_vol3em_stencil_numba(cube_hwc, valid_px, rf_np[:32], cf_np[:32], dr_in, dc_in, MIN_VALID_FRAC_IN)
    _ = gpu_vol3em_stencil(cube_t, valid_t, rf_t[:128], cf_t[:128], dr_in_t, dc_in_t, MIN_VALID_FRAC_IN)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    _ = gpu_vol3em_stencil(cube_t, valid_t, rf_t, cf_t, dr_in_t, dc_in_t, MIN_VALID_FRAC_IN)
    torch.cuda.synchronize()
    t_gpu_200 = time.perf_counter() - t0

    # Time Numba CPU on 25 rows and scale x8 to avoid wasting 30s in startup benchmark
    n_sub_cpu = len(rf_np) // 8
    t0 = time.perf_counter()
    _ = cpu_vol3em_stencil_numba(cube_hwc, valid_px, rf_np[:n_sub_cpu], cf_np[:n_sub_cpu], dr_in, dc_in, MIN_VALID_FRAC_IN)
    t_cpu_200_est = (time.perf_counter() - t0) * 8.0
    speedup = t_cpu_200_est / max(t_gpu_200, 1e-6)
    print(
        f"  [Bench ] 200-row EVAL_STRIDE=1 Vol_5^3EM (W_in=17): "
        f"CUDA GPU = {t_gpu_200:.3f}s | 16-core Numba CPU est = {t_cpu_200_est:.2f}s ({speedup:.1f}x GPU speedup)"
    )

    # E) R_LRX_lit Sample-Support & Shrinkage Diagnostic: M=1776 (stride=1) vs M=456 (stride=2), lam=0.01 vs 0.05
    dr_rx2, dc_rx2 = build_square_ring_stencil(W_OUT_LIT, W_GUARD_LIT, ring_stride=2)
    # Evaluate on primary target (local r=32, c=354), medium object (local r=300, c=435), plus 200 dirt & brush pixels
    cube_b_s, valid_b, sat_b = load_rows_scaled(
        h5_path, BRUSH_CTRL_SUNLIT_ROI[0], BRUSH_CTRL_SUNLIT_ROI[1], 0, meta["full_w"], meta
    )
    cb_t = torch.from_numpy(cube_b_s).to(device).permute(1, 2, 0).contiguous()
    vb_t = torch.from_numpy(valid_b).to(device)
    rb_g, cb_g = np.meshgrid(np.arange(30, 210, 2, dtype=np.int64), np.arange(180, 460, 2, dtype=np.int64), indexing="ij")
    keep_ns = ~sat_b[rb_g.ravel(), cb_g.ravel()]
    rb_eval = torch.from_numpy(rb_g.ravel()[keep_ns]).to(device)
    cb_eval = torch.from_numpy(cb_g.ravel()[keep_ns]).to(device)

    rd_g, cd_g = np.meshgrid(np.arange(65, 250, 3, dtype=np.int64), np.arange(210, 500, 3, dtype=np.int64), indexing="ij")
    t_pts_r = torch.tensor([32, 300], dtype=torch.long, device=device)
    t_pts_c = torch.tensor([354, 435], dtype=torch.long, device=device)
    rd_eval = torch.cat([t_pts_r, torch.from_numpy(rd_g.ravel()).to(device)])
    cd_eval = torch.cat([t_pts_c, torch.from_numpy(cd_g.ravel()).to(device)])

    rx_diag_rows = []
    for st, dr_r, dc_r in [(1, dr_rx1, dc_rx1), (2, dr_rx2, dc_rx2)]:
        drr_t = torch.from_numpy(dr_r).to(device=device, dtype=torch.long)
        dcr_t = torch.from_numpy(dc_r).to(device=device, dtype=torch.long)
        # Measure median raw & regularized condition number on 20 sample pixels
        conds_raw = []
        conds_01 = []
        conds_05 = []
        for rs, cs in zip(np.linspace(60, 250, 10, dtype=int), np.linspace(220, 480, 10, dtype=int)):
            Xbg = cube_s[:, rs + dr_r, cs + dc_r].astype(np.float64)
            Xc = Xbg - Xbg.mean(axis=1, keepdims=True)
            Sig = (Xc @ Xc.T) / (Xbg.shape[1] - 1)
            tr_v = np.trace(Sig) / B
            conds_raw.append(np.linalg.cond(Sig))
            conds_01.append(np.linalg.cond(0.99 * Sig + 0.01 * tr_v * np.eye(B)))
            conds_05.append(np.linalg.cond(0.95 * Sig + 0.05 * tr_v * np.eye(B)))

        for lam_cand, c_list in [(0.01, conds_01), (0.05, conds_05)]:
            rx_d, _ = gpu_rlrx_and_pca_lit(cube_hwc_t, valid_t, rd_eval, cd_eval, drr_t, dcr_t, lam=lam_cand)
            rx_b, _ = gpu_rlrx_and_pca_lit(cb_t, vb_t, rb_eval, cb_eval, drr_t, dcr_t, lam=lam_cand)
            rx_d_np = rx_d.cpu().numpy()
            rx_b_np = rx_b.cpu().numpy()
            rx_b_np = rx_b_np[np.isfinite(rx_b_np)]
            bg_d = rx_d_np[2:]
            bg_d = bg_d[np.isfinite(bg_d)]
            d_med = float(np.median(bg_d))
            d_iqr = max(float(np.percentile(bg_d, 75) - np.percentile(bg_d, 25)), 1e-12)
            z_t1 = float((rx_d_np[0] - d_med) / d_iqr)
            z_t2 = float((rx_d_np[1] - d_med) / d_iqr)
            b_vol = float(np.percentile(rx_b_np, 99.5) / max(np.median(rx_b_np), 1e-12))
            rx_diag_rows.append({
                "stride": st,
                "M": int(dr_r.size),
                "lam": lam_cand,
                "cond_raw_med": float(np.median(conds_raw)),
                "cond_reg_med": float(np.median(c_list)),
                "z_prim": z_t1,
                "z_med": z_t2,
                "brush_vol": b_vol,
            })

    print("\n  [R_LRX_lit Sample-Support & Shrinkage Diagnostic]")
    for row in rx_diag_rows:
        print(
            f"    stride={row['stride']} (M={row['M']:4d}) lam={row['lam']:.2f} | "
            f"cond_raw={row['cond_raw_med']:.2e} -> cond_reg={row['cond_reg_med']:.2e} | "
            f"Z_prim={row['z_prim']:6.1f}, Z_med={row['z_med']:6.1f} | Brush P99.5/Med={row['brush_vol']:5.2f}"
        )

    s_rows = [r for r in rx_diag_rows if r["stride"] == RING_STRIDE_LIT]
    best_rx = max(s_rows, key=lambda r: (r["z_prim"] / max(r["brush_vol"], 1.0)))
    lam_opt = float(best_rx["lam"])
    print(
        f"  -> Selected literature R_LRX_lit config: RING_STRIDE={RING_STRIDE_LIT} "
        f"(M={best_rx['M']} > B={B}, full-rank, identical cond_reg={best_rx['cond_reg_med']:.2e}), lam={lam_opt:.2f}"
    )

    verif_info = {
        "err_gpu_vs_ref": err_gpu_vs_ref,
        "err_cpu_vs_ref": err_cpu_vs_ref,
        "err_scale_conv": err_scale_conv,
        "err_03x": err_03x,
        "err_rx_lit": err_rx_lit,
        "err_pca_lit": err_pca_lit,
        "t_gpu_200": t_gpu_200,
        "t_cpu_200_est": t_cpu_200_est,
        "gpu_speedup": speedup,
        "rx_diag": rx_diag_rows,
        "lam_opt": lam_opt,
    }
    return verif_info, lam_opt


# =============================================================================
# 4. STAGE 1: EMPIRICAL RHO & ANNULUS-RATIO CALIBRATION (EVAL_STRIDE = 1)
# =============================================================================
def run_stage1_calibration(
    h5_path: Path, meta: dict, device: torch.device
) -> tuple[list[dict], list[dict], int, int, str, dict]:
    """
    Stage 1 full-res (EVAL_STRIDE=1) calibration on diagnostic chips:
      1. Sweep W_in in [3, 5, 9, 13, 17, 21, 25, 29, 35] across Regimes A, B, C
         measuring Centroid Z, Peak/Centroid ratio, and pure-brush tail volatility.
      2. Select optimal primary-target W_in_opt and medium-object W_in_med + best sparse regime.
      3. Sweep annulus pixel-count ratio |Omega| / |W_in| at W_in_opt across
         n_bar in [4, 7, 10, 14, 20, L] plus 2-px, 3-px, 4-px unthinned bars.
      4. Cache zoomed full-res chips at W_in=3, W_in_opt, W_in_med for Figure 1(b).
    """
    print("\n--- STAGE 1: Empirical Window-Ratio (rho) & Annulus-Density Calibration ---")
    # Load dirt chip (padded by 50 px on all sides so W_in=35 + 4-px bar has full support)
    pad = 45
    dr0, dr1, dc0, dc1 = DIRT_STAGE1_ROI
    ld_r0 = max(0, dr0 - pad)
    ld_r1 = min(meta["full_h"], dr1 + pad)
    ld_c0 = max(0, dc0 - pad)
    ld_c1 = min(meta["full_w"], dc1 + pad)

    dirt_s, dirt_v, dirt_sat = load_rows_scaled(h5_path, ld_r0, ld_r1, ld_c0, ld_c1, meta)
    dirt_t = torch.from_numpy(dirt_s).to(device)
    dirt_vt = torch.from_numpy(dirt_v).to(device)

    # Load sunlit & shaded pure-brush control chips (with pad)
    bsun_r0, bsun_r1, bsun_c0, bsun_c1 = BRUSH_CTRL_SUNLIT_ROI
    bsun_s, bsun_v, bsun_sat = load_rows_scaled(
        h5_path, bsun_r0 - pad, bsun_r1 + pad, max(0, bsun_c0 - pad), min(meta["full_w"], bsun_c1 + pad), meta
    )
    bsun_t = torch.from_numpy(bsun_s).to(device)
    bsun_vt = torch.from_numpy(bsun_v).to(device)

    bshd_r0, bshd_r1, bshd_c0, bshd_c1 = BRUSH_CTRL_SHADED_ROI
    bshd_s, bshd_v, bshd_sat = load_rows_scaled(
        h5_path, bshd_r0 - pad, bshd_r1 + pad, max(0, bshd_c0 - pad), min(meta["full_w"], bshd_c1 + pad), meta
    )
    bshd_t = torch.from_numpy(bshd_s).to(device)
    bshd_vt = torch.from_numpy(bshd_v).to(device)

    # Build clean pure-dirt background pixel coordinates (excluding known emplaced targets by >= 32 px)
    known_targets_global = [
        (2232, 354), (2234, 540), (2390, 541), (2220, 299), (2256, 525),
        (2394, 364), (2502, 280), (2504, 358), (2500, 435), (2497, 489), (2503, 568),
    ]
    rg_dirt, cg_dirt = np.meshgrid(
        np.arange(dr0, dr1, 2, dtype=np.int64),
        np.arange(dc0, dc1, 2, dtype=np.int64),
        indexing="ij",
    )
    clean_dirt_keep = np.ones(rg_dirt.shape, dtype=bool)
    for tr_k, tc_k in known_targets_global:
        clean_dirt_keep &= (np.abs(rg_dirt - tr_k) > 34) | (np.abs(cg_dirt - tc_k) > 34)
    rl_dirt_bg = rg_dirt[clean_dirt_keep] - ld_r0
    cl_dirt_bg = cg_dirt[clean_dirt_keep] - ld_c0
    ok_dbg = dirt_v[rl_dirt_bg, cl_dirt_bg] & (~dirt_sat[rl_dirt_bg, cl_dirt_bg])
    rl_dirt_bg_t = torch.from_numpy(rl_dirt_bg[ok_dbg]).to(device)
    cl_dirt_bg_t = torch.from_numpy(cl_dirt_bg[ok_dbg]).to(device)

    # Dense 51x51 evaluation patches around Primary Target & Medium Object (for exact Peak/Centroid & Fig 1b)
    chip_hw = 28  # 57x57 px full-res patch around each object
    prim_rc_l = (PRIMARY_TARGET["r"] - ld_r0, PRIMARY_TARGET["c"] - ld_c0)
    med_rc_l = (MEDIUM_OBJECT["r"] - ld_r0, MEDIUM_OBJECT["c"] - ld_c0)

    def _patch_coords(rc_local: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        pr, pc = np.meshgrid(
            np.arange(rc_local[0] - chip_hw, rc_local[0] + chip_hw + 1, dtype=np.int64),
            np.arange(rc_local[1] - chip_hw, rc_local[1] + chip_hw + 1, dtype=np.int64),
            indexing="ij",
        )
        return torch.from_numpy(pr.ravel()).to(device), torch.from_numpy(pc.ravel()).to(device)

    prim_pr_t, prim_pc_t = _patch_coords(prim_rc_l)
    med_pr_t, med_pc_t = _patch_coords(med_rc_l)
    side_p = 2 * chip_hw + 1

    # Pure-brush control grid coordinates (EVAL_STRIDE=1 interior, non-saturated)
    def _brush_ctrl_coords(
        r_lo: int, r_hi: int, c_lo: int, c_hi: int, c0_actual: int, v_arr: np.ndarray, sat_arr: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rr, cc = np.meshgrid(
            np.arange(pad, pad + (r_hi - r_lo), 2, dtype=np.int64),
            np.arange(c_lo - c0_actual, c_hi - c0_actual, 2, dtype=np.int64),
            indexing="ij",
        )
        rf, cf = rr.ravel(), cc.ravel()
        keep = v_arr[rf, cf] & (~sat_arr[rf, cf])
        return torch.from_numpy(rf[keep]).to(device), torch.from_numpy(cf[keep]).to(device)

    bsun_r_t, bsun_c_t = _brush_ctrl_coords(
        bsun_r0, bsun_r1, bsun_c0, bsun_c1, max(0, bsun_c0 - pad), bsun_v, bsun_sat
    )
    bshd_r_t, bshd_c_t = _brush_ctrl_coords(
        bshd_r0, bshd_r1, bshd_c0, bshd_c1, max(0, bshd_c0 - pad), bshd_v, bshd_sat
    )

    # 1) Sweep W_in across Regimes A, B, C
    rho_records: list[dict] = []
    cached_patches: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}

    # Footprint masks inside 57x57 patch for peak measurement
    py_grid, px_grid = np.meshgrid(np.arange(-chip_hw, chip_hw + 1), np.arange(-chip_hw, chip_hw + 1), indexing="ij")
    prim_fp = (np.abs(py_grid) <= PRIMARY_TARGET["h_px"] // 2 + 2) & (np.abs(px_grid) <= PRIMARY_TARGET["w_px"] // 2 + 2)
    med_fp = (np.abs(py_grid) <= MEDIUM_OBJECT["h_px"] // 2 + 2) & (np.abs(px_grid) <= MEDIUM_OBJECT["w_px"] // 2 + 2)

    for w_in in WIN_SWEEP_LIST:
        dr_in, dc_in = build_dense_square_stencil(w_in)
        dr_in_t = torch.from_numpy(dr_in).to(device=device, dtype=torch.long)
        dc_in_t = torch.from_numpy(dc_in).to(device=device, dtype=torch.long)

        # Compute V_in once per W_in across dirt bg, primary patch, medium patch, and brush controls
        vin_dbg = gpu_vol3em_stencil(dirt_t, dirt_vt, rl_dirt_bg_t, cl_dirt_bg_t, dr_in_t, dc_in_t, MIN_VALID_FRAC_IN)
        vin_prim = gpu_vol3em_stencil(dirt_t, dirt_vt, prim_pr_t, prim_pc_t, dr_in_t, dc_in_t, MIN_VALID_FRAC_IN)
        vin_med = gpu_vol3em_stencil(dirt_t, dirt_vt, med_pr_t, med_pc_t, dr_in_t, dc_in_t, MIN_VALID_FRAC_IN)
        vin_bsun = gpu_vol3em_stencil(bsun_t, bsun_vt, bsun_r_t, bsun_c_t, dr_in_t, dc_in_t, MIN_VALID_FRAC_IN)
        vin_bshd = gpu_vol3em_stencil(bshd_t, bshd_vt, bshd_r_t, bshd_c_t, dr_in_t, dc_in_t, MIN_VALID_FRAC_IN)

        for reg in ("A", "B", "C"):
            n_bar, L, spacing = resolve_regime_nbar(w_in, reg)
            dr_om, dc_om = build_4bar_stencil(w_in, n_bar, bar_thickness=1)
            dr_om_t = torch.from_numpy(dr_om).to(device=device, dtype=torch.long)
            dc_om_t = torch.from_numpy(dc_om).to(device=device, dtype=torch.long)

            vom_dbg = gpu_vol3em_stencil(dirt_t, dirt_vt, rl_dirt_bg_t, cl_dirt_bg_t, dr_om_t, dc_om_t, MIN_VALID_FRAC_OMEGA)
            vom_prim = gpu_vol3em_stencil(dirt_t, dirt_vt, prim_pr_t, prim_pc_t, dr_om_t, dc_om_t, MIN_VALID_FRAC_OMEGA)
            vom_med = gpu_vol3em_stencil(dirt_t, dirt_vt, med_pr_t, med_pc_t, dr_om_t, dc_om_t, MIN_VALID_FRAC_OMEGA)
            vom_bsun = gpu_vol3em_stencil(bsun_t, bsun_vt, bsun_r_t, bsun_c_t, dr_om_t, dc_om_t, MIN_VALID_FRAC_OMEGA)
            vom_bshd = gpu_vol3em_stencil(bshd_t, bshd_vt, bshd_r_t, bshd_c_t, dr_om_t, dc_om_t, MIN_VALID_FRAC_OMEGA)

            s_dbg = torch.sqrt(vin_dbg / (vom_dbg + B1_EPS)).cpu().numpy()
            s_dbg = s_dbg[np.isfinite(s_dbg)]
            d_med = float(np.median(s_dbg))
            d_iqr = max(float(np.percentile(s_dbg, 75) - np.percentile(s_dbg, 25)), 1e-12)

            s_prim_2d = torch.sqrt(vin_prim / (vom_prim + B1_EPS)).cpu().numpy().reshape(side_p, side_p)
            s_med_2d = torch.sqrt(vin_med / (vom_med + B1_EPS)).cpu().numpy().reshape(side_p, side_p)
            cached_patches[(w_in, reg)] = (s_prim_2d, s_med_2d)

            c_prim = float(s_prim_2d[chip_hw, chip_hw])
            pk_prim = float(np.nanmax(s_prim_2d[prim_fp]))
            z_prim = (c_prim - d_med) / d_iqr
            pk_ratio_prim = pk_prim / max(c_prim, 1e-12)

            c_med = float(s_med_2d[chip_hw, chip_hw])
            pk_med = float(np.nanmax(s_med_2d[med_fp]))
            z_med = (c_med - d_med) / d_iqr
            pk_ratio_med = pk_med / max(c_med, 1e-12)

            s_brush = np.concatenate([
                torch.sqrt(vin_bsun / (vom_bsun + B1_EPS)).cpu().numpy(),
                torch.sqrt(vin_bshd / (vom_bshd + B1_EPS)).cpu().numpy(),
            ])
            s_brush = s_brush[np.isfinite(s_brush)]
            b_vol = float(np.percentile(s_brush, 99.5) / max(np.median(s_brush), 1e-12))

            rho_records.append({
                "W_in": w_in,
                "area_in": w_in * w_in,
                "regime": reg,
                "n_bar": n_bar,
                "L": L,
                "omega_cnt": int(dr_om.size),
                "spacing": spacing,
                "omega_to_win": float(dr_om.size) / float(w_in * w_in),
                "rho_prim": w_in / PRIMARY_TARGET["d_diag"],
                "z_prim": z_prim,
                "pk_c_prim": pk_ratio_prim,
                "rho_med": w_in / MEDIUM_OBJECT["d_diag"],
                "z_med": z_med,
                "pk_c_med": pk_ratio_med,
                "brush_vol": b_vol,
            })

    # Print Regime B geometry log and pick optimal W_in_opt & W_in_med objectively
    print("  [Stage 1 Window-Ratio Sweep — Regime B (Budget-Capped Sparse) Summary]")
    for r in [x for x in rho_records if x["regime"] == "B"]:
        print(
            f"    W_in={r['W_in']:2d} (|W_in|={r['area_in']:4d}) | n_bar={r['n_bar']:2d} | "
            f"|Omega|={r['omega_cnt']:3d} (space={r['spacing']:4.2f}px, |Om|/|W|={r['omega_to_win']:.2f}) | "
            f"Prim(rho={r['rho_prim']:.2f}): Z={r['z_prim']:6.2f}, Pk/C={r['pk_c_prim']:.2f} | "
            f"Med(rho={r['rho_med']:.2f}): Z={r['z_med']:6.2f}, Pk/C={r['pk_c_med']:.2f} | "
            f"Brush P99.5/Med={r['brush_vol']:.2f}"
        )

    # Select W_in_opt for primary target: require rho > 1.0 & no interior collapse (Pk/C <= 1.25),
    # maximize Z_prim / brush_vol across Regime B
    regB_rows = [x for x in rho_records if x["regime"] == "B"]
    prim_cands = [x for x in regB_rows if x["rho_prim"] >= 1.0 and x["pk_c_prim"] <= 1.25]
    if not prim_cands:
        prim_cands = [x for x in regB_rows if x["W_in"] in (17, 21)]
    w_in_opt = int(max(prim_cands, key=lambda x: x["z_prim"] / max(x["brush_vol"], 1.0))["W_in"])

    med_cands = [x for x in regB_rows if x["rho_med"] >= 1.0 and x["pk_c_med"] <= 1.25]
    if not med_cands:
        med_cands = [x for x in regB_rows if x["W_in"] in (25, 29, 35)]
    w_in_med = int(max(med_cands, key=lambda x: x["z_med"] / max(x["brush_vol"], 1.0))["W_in"])

    # Pick best sparse regime ('A' vs 'B') at W_in_med
    med_ab = [x for x in rho_records if x["W_in"] == w_in_med and x["regime"] in ("A", "B")]
    best_med_reg = str(max(med_ab, key=lambda x: x["z_med"] / max(x["brush_vol"], 1.0))["regime"])
    print(
        f"  -> Empirically selected primary scale W_in_opt = {w_in_opt} "
        f"(rho_prim = {w_in_opt / PRIMARY_TARGET['d_diag']:.2f}) | "
        f"medium-object scale W_in_med = {w_in_med} (rho_med = {w_in_med / MEDIUM_OBJECT['d_diag']:.2f}, Regime {best_med_reg})"
    )

    # 2) Annulus Pixel-Count Ratio (|Omega| / |W_in|) Curve at W_in_opt
    L_opt = w_in_opt + 2 * T_GUARD
    dr_in_opt, dc_in_opt = build_dense_square_stencil(w_in_opt)
    dr_in_opt_t = torch.from_numpy(dr_in_opt).to(device=device, dtype=torch.long)
    dc_in_opt_t = torch.from_numpy(dc_in_opt).to(device=device, dtype=torch.long)

    vin_dbg = gpu_vol3em_stencil(dirt_t, dirt_vt, rl_dirt_bg_t, cl_dirt_bg_t, dr_in_opt_t, dc_in_opt_t, MIN_VALID_FRAC_IN)
    vin_prim_c = gpu_vol3em_stencil(
        dirt_t, dirt_vt,
        torch.tensor([prim_rc_l[0]], dtype=torch.long, device=device),
        torch.tensor([prim_rc_l[1]], dtype=torch.long, device=device),
        dr_in_opt_t, dc_in_opt_t, MIN_VALID_FRAC_IN,
    )
    vin_bsun = gpu_vol3em_stencil(bsun_t, bsun_vt, bsun_r_t, bsun_c_t, dr_in_opt_t, dc_in_opt_t, MIN_VALID_FRAC_IN)
    vin_bshd = gpu_vol3em_stencil(bshd_t, bshd_vt, bshd_r_t, bshd_c_t, dr_in_opt_t, dc_in_opt_t, MIN_VALID_FRAC_IN)

    ann_configs = []
    for nb in sorted(set([4, 7, 10, resolve_regime_nbar(w_in_opt, "B")[0], 14, 20, L_opt])):
        if nb <= L_opt:
            ann_configs.append((f"1px n={nb}", nb, 1))
    for thick in (2, 3, 4):
        ann_configs.append((f"{thick}px full", L_opt, thick))

    ann_records: list[dict] = []
    for label_a, nb, thick in ann_configs:
        dr_om, dc_om = build_4bar_stencil(w_in_opt, nb, bar_thickness=thick)
        dr_om_t = torch.from_numpy(dr_om).to(device=device, dtype=torch.long)
        dc_om_t = torch.from_numpy(dc_om).to(device=device, dtype=torch.long)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        vom_dbg = gpu_vol3em_stencil(dirt_t, dirt_vt, rl_dirt_bg_t, cl_dirt_bg_t, dr_om_t, dc_om_t, MIN_VALID_FRAC_OMEGA)
        vom_prim_c = gpu_vol3em_stencil(
            dirt_t, dirt_vt,
            torch.tensor([prim_rc_l[0]], dtype=torch.long, device=device),
            torch.tensor([prim_rc_l[1]], dtype=torch.long, device=device),
            dr_om_t, dc_om_t, MIN_VALID_FRAC_OMEGA,
        )
        vom_bsun = gpu_vol3em_stencil(bsun_t, bsun_vt, bsun_r_t, bsun_c_t, dr_om_t, dc_om_t, MIN_VALID_FRAC_OMEGA)
        vom_bshd = gpu_vol3em_stencil(bshd_t, bshd_vt, bshd_r_t, bshd_c_t, dr_om_t, dc_om_t, MIN_VALID_FRAC_OMEGA)
        torch.cuda.synchronize()
        dt_ann = time.perf_counter() - t0

        s_dbg = torch.sqrt(vin_dbg / (vom_dbg + B1_EPS)).cpu().numpy()
        s_dbg = s_dbg[np.isfinite(s_dbg)]
        s_prim_val = float(torch.sqrt(vin_prim_c / (vom_prim_c + B1_EPS)).cpu().item())
        s_brush = np.concatenate([
            torch.sqrt(vin_bsun / (vom_bsun + B1_EPS)).cpu().numpy(),
            torch.sqrt(vin_bshd / (vom_bshd + B1_EPS)).cpu().numpy(),
        ])
        s_brush = s_brush[np.isfinite(s_brush)]

        d_med = float(np.median(s_dbg))
        d_iqr = max(float(np.percentile(s_dbg, 75) - np.percentile(s_dbg, 25)), 1e-12)
        z_prim = (s_prim_val - d_med) / d_iqr
        b_vol = float(np.percentile(s_brush, 99.5) / max(np.median(s_brush), 1e-12))

        both = np.concatenate([s_dbg, s_brush])
        c_med = float(np.median(both))
        c_iqr = max(float(np.percentile(both, 75) - np.percentile(both, 25)), 1e-12)
        wass = float(wasserstein_distance((s_dbg - c_med) / c_iqr, (s_brush - c_med) / c_iqr))

        ann_records.append({
            "label": label_a,
            "n_bar": nb,
            "thickness": thick,
            "omega_cnt": int(dr_om.size),
            "omega_to_win": float(dr_om.size) / float(w_in_opt * w_in_opt),
            "z_prim": z_prim,
            "brush_vol": b_vol,
            "wass_db": wass,
            "time_ms_per_10k": (dt_ann / max(rl_dirt_bg_t.numel() + bsun_r_t.numel() + bshd_r_t.numel(), 1)) * 1e7,
        })

    # Prepare RGB chips for Fig 1(b)
    scale_back = np.float32(math.sqrt(float(meta["n_bands"])))
    wl = meta["wl_kept"]
    br = int(np.argmin(np.abs(wl - 660.0)))
    bg_i = int(np.argmin(np.abs(wl - 550.0)))
    bb = int(np.argmin(np.abs(wl - 470.0)))

    def _extract_rgb_patch(rc_l: tuple[int, int]) -> np.ndarray:
        r_c, c_c = rc_l
        sub = np.stack([
            dirt_s[br, r_c - chip_hw : r_c + chip_hw + 1, c_c - chip_hw : c_c + chip_hw + 1],
            dirt_s[bg_i, r_c - chip_hw : r_c + chip_hw + 1, c_c - chip_hw : c_c + chip_hw + 1],
            dirt_s[bb, r_c - chip_hw : r_c + chip_hw + 1, c_c - chip_hw : c_c + chip_hw + 1],
        ], axis=2) * scale_back
        out = np.zeros_like(sub)
        for ch in range(3):
            lo, hi = np.percentile(sub[:, :, ch], [1.0, 99.0])
            out[:, :, ch] = np.clip((sub[:, :, ch] - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
        return out

    stage1_vis = {
        "chip_hw": chip_hw,
        "rgb_prim": _extract_rgb_patch(prim_rc_l),
        "rgb_med": _extract_rgb_patch(med_rc_l),
        "patches": {
            "W3": cached_patches[(3, "B")],
            "Wopt": cached_patches[(w_in_opt, "B")],
            "Wmed": cached_patches[(w_in_med, best_med_reg)],
        },
    }
    return rho_records, ann_records, w_in_opt, w_in_med, best_med_reg, stage1_vis


# =============================================================================
# 5. STAGE 2: FULL-STRIP EVAL_STRIDE = 1 EXECUTION & HDF5 PERSISTENCE
# =============================================================================
def run_stage2_fullstrip(
    h5_path: Path,
    out_h5: Path,
    meta: dict,
    device: torch.device,
    w_in_opt: int,
    w_in_med: int,
    med_regime: str,
    lam_rx: float,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, float]]:
    """
    Evaluate the entire 7706 x 665 strip at EVAL_STRIDE = 1 in overlapping chunks
    and persist all maps + raw Vol_5^{3EM} terms + auxiliary masks to compressed HDF5.
    """
    print("\n--- STAGE 2: Full-Strip EVAL_STRIDE = 1 Execution (7706 x 665) ---")
    full_h, full_w = meta["full_h"], meta["full_w"]

    # Stencils for W_in_opt (Regimes A, B, C), W_in_med, and Literature RX/PCA (M=1776)
    dr_in_opt, dc_in_opt = build_dense_square_stencil(w_in_opt)
    nb_A, _, _ = resolve_regime_nbar(w_in_opt, "A")
    nb_B, _, _ = resolve_regime_nbar(w_in_opt, "B")
    nb_C, _, _ = resolve_regime_nbar(w_in_opt, "C")
    dr_omA, dc_omA = build_4bar_stencil(w_in_opt, nb_A)
    dr_omB, dc_omB = build_4bar_stencil(w_in_opt, nb_B)
    dr_omC, dc_omC = build_4bar_stencil(w_in_opt, nb_C)

    dr_in_med, dc_in_med = build_dense_square_stencil(w_in_med)
    nb_med, _, _ = resolve_regime_nbar(w_in_med, med_regime)
    dr_om_med, dc_om_med = build_4bar_stencil(w_in_med, nb_med)

    dr_rx, dc_rx = build_square_ring_stencil(W_OUT_LIT, W_GUARD_LIT, ring_stride=RING_STRIDE_LIT)

    max_halo = max(
        (w_in_opt + 12) // 2,
        (w_in_med + 12) // 2,
        W_OUT_LIT // 2,
    ) + 2

    # Allocate full-strip float32 & uint8 output buffers on CPU (~220 MB total for 12 maps!)
    f32_names = [
        "V_raw_3em_opt",
        "Vol_omega_nbar7",
        "Vol_omega_budget",
        "Vol_omega_fullbar",
        "B1_direct_nbar7",
        "B1_direct_budget",
        "B1_direct_fullbar",
        "V_raw_3em_medobj",
        "Vol_omega_medobj",
        "B1_direct_medobj",
        "R_LRX_lit",
        "PCA_res_lit",
    ]
    maps: dict[str, np.ndarray] = {
        k: np.full((full_h, full_w), np.nan, dtype=np.float32) for k in f32_names
    }
    valid_mask = np.zeros((full_h, full_w), dtype=np.uint8)
    sat_mask = np.zeros((full_h, full_w), dtype=np.uint8)
    ndvi_full = np.full((full_h, full_w), np.nan, dtype=np.float32)
    alb5_full = np.full((full_h, full_w), np.nan, dtype=np.float32)
    vis_alb_full = np.full((full_h, full_w), np.nan, dtype=np.float32)
    rgb_raw = np.zeros((full_h, full_w, 3), dtype=np.float32)

    wl = meta["wl_kept"]
    b_idx5 = [int(np.argmin(np.abs(wl - t))) for t in (470.0, 550.0, 660.0, 800.0, 1650.0)]
    scale_back = np.float32(math.sqrt(float(meta["n_bands"])))

    # Move stencils to GPU once
    def _to_gpu_pair(dr: np.ndarray, dc: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(dr).to(device=device, dtype=torch.long),
            torch.from_numpy(dc).to(device=device, dtype=torch.long),
        )

    st_in_opt = _to_gpu_pair(dr_in_opt, dc_in_opt)
    st_omA = _to_gpu_pair(dr_omA, dc_omA)
    st_omB = _to_gpu_pair(dr_omB, dc_omB)
    st_omC = _to_gpu_pair(dr_omC, dc_omC)
    st_in_med = _to_gpu_pair(dr_in_med, dc_in_med)
    st_om_med = _to_gpu_pair(dr_om_med, dc_om_med)
    st_rx = _to_gpu_pair(dr_rx, dc_rx)

    runtimes = {
        "load_h5": 0.0,
        "V_raw_3em_opt": 0.0,
        "B1_direct_nbar7": 0.0,
        "B1_direct_budget": 0.0,
        "B1_direct_fullbar": 0.0,
        "B1_direct_medobj": 0.0,
        "R_LRX_and_PCA_lit": 0.0,
        "save_h5": 0.0,
    }

    chunks = []
    for ev_r0 in range(0, full_h, CHUNK_EVAL_ROWS):
        ev_r1 = min(full_h, ev_r0 + CHUNK_EVAL_ROWS)
        ld_r0 = max(0, ev_r0 - max_halo)
        ld_r1 = min(full_h, ev_r1 + max_halo)
        chunks.append((ld_r0, ld_r1, ev_r0, ev_r1))

    t_sweep_start = time.perf_counter()
    for ci, (ld_r0, ld_r1, ev_r0, ev_r1) in enumerate(chunks, start=1):
        t_c0 = time.perf_counter()
        cube_s, v_px, s_px = load_rows_scaled(h5_path, ld_r0, ld_r1, 0, full_w, meta)
        runtimes["load_h5"] += time.perf_counter() - t_c0

        # Populate pixel-level masks & quick-look bands for [ev_r0:ev_r1]
        sl_l0 = ev_r0 - ld_r0
        sl_l1 = ev_r1 - ld_r0
        v_ev = v_px[sl_l0:sl_l1]
        valid_mask[ev_r0:ev_r1] = v_ev.astype(np.uint8)
        sat_mask[ev_r0:ev_r1] = s_px[sl_l0:sl_l1].astype(np.uint8)

        q5 = cube_s[b_idx5, sl_l0:sl_l1, :] * scale_back  # [B, G, R, NIR, SWIR]
        blu, grn, red, nir, _ = q5
        ndvi_full[ev_r0:ev_r1] = np.where(v_ev, (nir - red) / np.where(v_ev, nir + red + 1e-8, 1.0), np.nan)
        alb5_full[ev_r0:ev_r1] = np.where(v_ev, q5.mean(axis=0), np.nan)
        vis_alb_full[ev_r0:ev_r1] = np.where(v_ev, (red + grn + blu) / 3.0, np.nan)
        rgb_raw[ev_r0:ev_r1, :, 0] = red
        rgb_raw[ev_r0:ev_r1, :, 1] = grn
        rgb_raw[ev_r0:ev_r1, :, 2] = blu

        # Pad chunk by max_halo on top/bottom/left/right with 0 (valid=False) so GPU stencil
        # indexing is 100% in-bounds for every pixel right up to image borders when >=85%/90% valid!
        cube_pad = np.pad(
            cube_s,
            ((0, 0), (max_halo, max_halo), (max_halo, max_halo)),
            mode="constant",
            constant_values=0.0,
        )
        valid_pad = np.pad(
            v_px,
            ((max_halo, max_halo), (max_halo, max_halo)),
            mode="constant",
            constant_values=False,
        )
        del cube_s
        cube_t = torch.from_numpy(cube_pad).to(device)
        valid_t = torch.from_numpy(valid_pad).to(device)

        # Evaluate ALL valid pixels in [ev_r0:ev_r1, 0:full_w] at EVAL_STRIDE = 1
        ev_rr, ev_cc = np.where(v_ev)
        r_pad_t = torch.from_numpy(ev_rr + sl_l0 + max_halo).to(device=device, dtype=torch.long)
        c_pad_t = torch.from_numpy(ev_cc + max_halo).to(device=device, dtype=torch.long)
        gr_idx = ev_rr + ev_r0
        gc_idx = ev_cc

        # 1) Shared W_in_opt volume
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        vin_opt = gpu_vol3em_stencil(cube_t, valid_t, r_pad_t, c_pad_t, st_in_opt[0], st_in_opt[1], MIN_VALID_FRAC_IN)
        torch.cuda.synchronize()
        dt_vin = time.perf_counter() - t0
        runtimes["V_raw_3em_opt"] += dt_vin

        # 2) Regime A (n_bar = 7)
        t0 = time.perf_counter()
        vom_A = gpu_vol3em_stencil(cube_t, valid_t, r_pad_t, c_pad_t, st_omA[0], st_omA[1], MIN_VALID_FRAC_OMEGA)
        b1_A = torch.sqrt(vin_opt / (vom_A + B1_EPS))
        torch.cuda.synchronize()
        runtimes["B1_direct_nbar7"] += time.perf_counter() - t0

        # 3) Regime B (Budget-Capped Sparse)
        t0 = time.perf_counter()
        vom_B = gpu_vol3em_stencil(cube_t, valid_t, r_pad_t, c_pad_t, st_omB[0], st_omB[1], MIN_VALID_FRAC_OMEGA)
        b1_B = torch.sqrt(vin_opt / (vom_B + B1_EPS))
        torch.cuda.synchronize()
        runtimes["B1_direct_budget"] += time.perf_counter() - t0

        # 4) Regime C (Full Unthinned Bars)
        t0 = time.perf_counter()
        vom_C = gpu_vol3em_stencil(cube_t, valid_t, r_pad_t, c_pad_t, st_omC[0], st_omC[1], MIN_VALID_FRAC_OMEGA)
        b1_C = torch.sqrt(vin_opt / (vom_C + B1_EPS))
        torch.cuda.synchronize()
        runtimes["B1_direct_fullbar"] += time.perf_counter() - t0

        # 5) Medium-object scale B1_direct_medobj
        t0 = time.perf_counter()
        vin_m = gpu_vol3em_stencil(cube_t, valid_t, r_pad_t, c_pad_t, st_in_med[0], st_in_med[1], MIN_VALID_FRAC_IN)
        vom_m = gpu_vol3em_stencil(cube_t, valid_t, r_pad_t, c_pad_t, st_om_med[0], st_om_med[1], MIN_VALID_FRAC_OMEGA)
        b1_m = torch.sqrt(vin_m / (vom_m + B1_EPS))
        torch.cuda.synchronize()
        runtimes["B1_direct_medobj"] += time.perf_counter() - t0

        # Copy B1-Direct chunk outputs to CPU & free cube_t BEFORE allocating cube_hwc_t
        maps["V_raw_3em_opt"][gr_idx, gc_idx] = vin_opt.to(torch.float32).cpu().numpy()
        maps["Vol_omega_nbar7"][gr_idx, gc_idx] = vom_A.to(torch.float32).cpu().numpy()
        maps["Vol_omega_budget"][gr_idx, gc_idx] = vom_B.to(torch.float32).cpu().numpy()
        maps["Vol_omega_fullbar"][gr_idx, gc_idx] = vom_C.to(torch.float32).cpu().numpy()
        maps["B1_direct_nbar7"][gr_idx, gc_idx] = b1_A.to(torch.float32).cpu().numpy()
        maps["B1_direct_budget"][gr_idx, gc_idx] = b1_B.to(torch.float32).cpu().numpy()
        maps["B1_direct_fullbar"][gr_idx, gc_idx] = b1_C.to(torch.float32).cpu().numpy()
        maps["V_raw_3em_medobj"][gr_idx, gc_idx] = vin_m.to(torch.float32).cpu().numpy()
        maps["Vol_omega_medobj"][gr_idx, gc_idx] = vom_m.to(torch.float32).cpu().numpy()
        maps["B1_direct_medobj"][gr_idx, gc_idx] = b1_m.to(torch.float32).cpu().numpy()
        del vin_opt, vom_A, b1_A, vom_B, b1_B, vom_C, b1_C, vin_m, vom_m, b1_m, cube_t
        torch.cuda.empty_cache()

        # 6) Literature R_LRX_lit + PCA_res_lit (EVAL_STRIDE = 1, M = 456 > B = 416)
        t0 = time.perf_counter()
        cube_hwc_pad = np.ascontiguousarray(np.transpose(cube_pad, (1, 2, 0)))
        del cube_pad
        cube_hwc_t = torch.from_numpy(cube_hwc_pad).to(device)
        del cube_hwc_pad
        rx_v, pca_v = gpu_rlrx_and_pca_lit(
            cube_hwc_t, valid_t, r_pad_t, c_pad_t, st_rx[0], st_rx[1], lam=lam_rx, k_pca=K_PCA_LIT, batch_sz=512
        )
        torch.cuda.synchronize()
        runtimes["R_LRX_and_PCA_lit"] += time.perf_counter() - t0

        maps["R_LRX_lit"][gr_idx, gc_idx] = rx_v.cpu().numpy()
        maps["PCA_res_lit"][gr_idx, gc_idx] = pca_v.cpu().numpy()

        del rx_v, pca_v, cube_hwc_t, valid_t, valid_pad
        torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t_sweep_start
        frac_done = ev_r1 / float(full_h)
        eta = elapsed * (1.0 - frac_done) / max(frac_done, 1e-6)
        print(
            f"  [Chunk {ci}/{len(chunks)}] rows {ev_r0:4d}:{ev_r1:4d} ({len(ev_rr):6d} valid px) | "
            f"elapsed={elapsed:5.1f}s | ETA={eta:5.1f}s"
        )

    # Build 3-regime + transition + calibration-panel uint8 classification mask across full strip
    # Codes: 0=Valid-Unclassified/Mixed, 1=Bare Dirt, 2=Sunlit Brush, 3=Shaded Brush,
    #        4=Dirt-Brush Transition (±30 px), 5=Calibration Panel Zone, 255=Invalid/Nodata
    regime_mask = np.full((full_h, full_w), 255, dtype=np.uint8)
    v_bool = valid_mask == 1
    regime_mask[v_bool] = 0

    rows_vec = np.arange(full_h)[:, None]
    in_trans = (np.abs(rows_vec - DIRT_R_NORTH) <= TRANSITION_HALF_PX) | (
        np.abs(rows_vec - DIRT_R_SOUTH) <= TRANSITION_HALF_PX
    )
    in_cal = (rows_vec >= CAL_PANEL_R_LO) & (rows_vec <= CAL_PANEL_R_HI)
    in_dirt_zone = (rows_vec > DIRT_R_NORTH + TRANSITION_HALF_PX) & (rows_vec < DIRT_R_SOUTH - TRANSITION_HALF_PX)
    in_brush_zone = (rows_vec < DIRT_R_NORTH - TRANSITION_HALF_PX) | (rows_vec > DIRT_R_SOUTH + TRANSITION_HALF_PX)

    bare_dirt = v_bool & in_dirt_zone & (~in_cal) & (ndvi_full < 0.18) & (vis_alb_full > 0.08) & (vis_alb_full < 0.35)
    sunlit_brush = v_bool & in_brush_zone & (ndvi_full >= 0.28) & (alb5_full >= 0.20)
    shaded_brush = v_bool & in_brush_zone & (ndvi_full >= 0.25) & (alb5_full < 0.14)

    regime_mask[bare_dirt] = 1
    regime_mask[sunlit_brush] = 2
    regime_mask[shaded_brush] = 3
    regime_mask[v_bool & in_trans] = 4
    regime_mask[v_bool & in_cal] = 5

    # Build stretched full-strip True-Color RGB uint8
    rgb_u8 = np.zeros((full_h, full_w, 3), dtype=np.uint8)
    for ch in range(3):
        vals = rgb_raw[:, :, ch][v_bool]
        lo, hi = np.percentile(vals, [2.0, 98.0])
        stretched = np.clip((rgb_raw[:, :, ch] - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
        rgb_u8[:, :, ch] = np.where(v_bool, np.round(stretched * 255.0), 0).astype(np.uint8)
    del rgb_raw

    # Persist compressed HDF5 output container
    t_h5 = time.perf_counter()
    with h5py.File(out_h5, "w") as hf:
        hf.attrs["source_hdf5"] = str(h5_path)
        hf.attrs["eval_stride"] = 1
        write_band_mask_attrs(hf, meta["wl_all"], raw_fill_invalid_mask=meta.get("raw_fill_invalid_mask"))
        hf.attrs["n_star"] = N_STAR
        hf.attrs["t_guard_px"] = T_GUARD
        hf.attrs["W_in_opt"] = w_in_opt
        hf.attrs["W_in_med"] = w_in_med
        hf.attrs["medobj_regime"] = med_regime
        hf.attrs["R_LRX_lit_window"] = (
            f"W_in={W_IN_LIT}, W_guard={W_GUARD_LIT}, W_out={W_OUT_LIT}, "
            f"stride={RING_STRIDE_LIT}, M={int(dr_rx.size)}"
        )
        hf.attrs["R_LRX_lit_lambda"] = lam_rx
        hf.attrs["PCA_res_lit_k_pca"] = K_PCA_LIT
        if meta["geotransform"] is not None:
            hf.attrs["GeoTransform"] = meta["geotransform"]
        if meta["spatial_ref"] is not None:
            hf.attrs["spatial_ref"] = meta["spatial_ref"]
        for rk, rv in runtimes.items():
            hf.attrs[f"runtime_{rk}_sec"] = float(rv)

        grp = hf.create_group("maps")
        chk_2d = (min(512, full_h), full_w)
        for name, arr in maps.items():
            ds = grp.create_dataset(
                name, data=arr, dtype="float32", chunks=chk_2d, compression="gzip", compression_opts=4
            )
            if meta["geotransform"] is not None:
                ds.attrs["GeoTransform"] = meta["geotransform"]

        mgrp = hf.create_group("masks")
        mgrp.create_dataset("valid_mask", data=valid_mask, dtype="uint8", chunks=chk_2d, compression="gzip", compression_opts=4)
        mgrp.create_dataset("saturation_mask", data=sat_mask, dtype="uint8", chunks=chk_2d, compression="gzip", compression_opts=4)
        ds_reg = mgrp.create_dataset("regime_mask", data=regime_mask, dtype="uint8", chunks=chk_2d, compression="gzip", compression_opts=4)
        ds_reg.attrs["legend"] = (
            "0=Valid_Mixed, 1=Bare_Dirt, 2=Sunlit_Brush, 3=Shaded_Brush, "
            "4=Dirt_Brush_Transition_pm30px, 5=Calibration_Panel_Zone, 255=Invalid_Nodata"
        )
        mgrp.create_dataset("truecolor_rgb", data=rgb_u8, dtype="uint8", chunks=(512, full_w, 3), compression="gzip", compression_opts=4)
        mgrp.create_dataset("ndvi", data=ndvi_full, dtype="float32", chunks=chk_2d, compression="gzip", compression_opts=4)

    runtimes["save_h5"] = time.perf_counter() - t_h5
    print(f"  Saved HDF5    : {out_h5} ({out_h5.stat().st_size / (1024**2):.1f} MB) in {runtimes['save_h5']:.1f}s")

    maps_out = dict(maps)
    maps_out["valid_mask"] = valid_mask
    maps_out["saturation_mask"] = sat_mask
    maps_out["regime_mask"] = regime_mask
    maps_out["ndvi"] = ndvi_full
    maps_out["vis_alb"] = vis_alb_full
    return maps_out, rgb_u8, runtimes


# =============================================================================
# 6. STAGE 3: FULL-STRIP METRICS, ANOMALY CATALOG & 300 DPI FIGURES
# =============================================================================
def compute_fullstrip_metrics_and_catalog(
    h5_path: Path,
    meta: dict,
    maps: dict[str, np.ndarray],
    w_in_opt: int,
) -> tuple[dict[str, dict], list[dict]]:
    """
    Compute 3-regime parity, skewness/kurtosis, saturation share in top-0.2% brush
    detections, boundary P99.5 Z, dirt target contrast (excluding calibration panels),
    and curate the top 8 non-saturated spatial anomaly clusters across the full 77.1 m strip.
    """
    reg = maps["regime_mask"]
    sat = maps["saturation_mask"] == 1
    val = maps["valid_mask"] == 1

    m_dirt = reg == 1
    m_sun = reg == 2
    m_shd = reg == 3
    m_bnd = reg == 4
    m_cal = reg == 5

    rows_vec = np.arange(meta["full_h"])[:, None]
    in_dirt_interior = (
        val
        & (rows_vec > DIRT_R_NORTH + TRANSITION_HALF_PX)
        & (rows_vec < DIRT_R_SOUTH - TRANSITION_HALF_PX)
        & (~m_cal)
    )
    in_brush_interior = val & (
        (rows_vec < DIRT_R_NORTH - TRANSITION_HALF_PX)
        | (rows_vec > DIRT_R_SOUTH + TRANSITION_HALF_PX)
    )

    eval_methods = [
        "log10_V_raw",
        "B1_direct_nbar7",
        "B1_direct_budget",
        "B1_direct_fullbar",
        "B1_direct_medobj",
        "R_LRX_lit",
        "PCA_res_lit",
    ]
    raw_v = maps["V_raw_3em_opt"]
    log_vraw = np.where(np.isfinite(raw_v) & (raw_v > 0.0), np.log10(np.maximum(raw_v, 1e-30)), np.nan)
    maps["log10_V_raw"] = log_vraw.astype(np.float32)

    stats_table: dict[str, dict] = {}
    for k in eval_methods:
        arr = maps[k].astype(np.float64)
        fin = np.isfinite(arr)

        vd = arr[m_dirt & fin]
        vs = arr[m_sun & fin]
        vh = arr[m_shd & fin]

        def _pw(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
            both = np.concatenate([a, b])
            med = float(np.median(both))
            iqr = max(float(np.percentile(both, 75) - np.percentile(both, 25)), 1e-12)
            # Subsample evenly to 50k points for fast exact 1D Wasserstein
            a_s = a[:: max(1, len(a) // 50000)]
            b_s = b[:: max(1, len(b) // 50000)]
            return abs(float(np.median(a)) - float(np.median(b))) / iqr, float(
                wasserstein_distance((a_s - med) / iqr, (b_s - med) / iqr)
            )

        ds_sh, ds_w = _pw(vd, vs)
        sh_sh, sh_w = _pw(vs, vh)

        bg_all = np.concatenate([vd, vs, vh])
        bg_med = float(np.median(bg_all))
        bg_iqr = max(float(np.percentile(bg_all, 75) - np.percentile(bg_all, 25)), 1e-12)

        bnd_v = arr[m_bnd & fin]
        bnd_p995 = (float(np.percentile(bnd_v, 99.5)) - bg_med) / bg_iqr
        bnd_p99 = (float(np.percentile(bnd_v, 99.0)) - bg_med) / bg_iqr

        dt_v = arr[in_dirt_interior & fin & (~sat)]
        dt_p995 = (float(np.percentile(dt_v, 99.5)) - bg_med) / bg_iqr
        dt_p999 = (float(np.percentile(dt_v, 99.9)) - bg_med) / bg_iqr

        br_all = arr[in_brush_interior & fin]
        br_clean = arr[in_brush_interior & fin & (~sat)]
        br_vol = float(np.percentile(br_clean, 99.5) / max(abs(float(np.median(br_clean))), 1e-12))

        thr_02 = float(np.percentile(br_all, 99.8))
        top02 = in_brush_interior & fin & (arr >= thr_02)
        sat_share = 100.0 * float((top02 & sat).sum()) / max(int(top02.sum()), 1)

        # Non-Gaussianity on clean background regimes (clip extreme 0.05% tail only for stable moment est)
        def _moments(x: np.ndarray) -> tuple[float, float]:
            hi_c = np.percentile(x, 99.95)
            xc = x[x <= hi_c]
            return float(skew(xc, bias=False)), float(kurtosis(xc, fisher=True, bias=False))

        sk_d, ku_d = _moments(vd)
        sk_b, ku_b = _moments(br_clean)

        stats_table[k] = {
            "d_sun_shift": ds_sh,
            "d_sun_wass": ds_w,
            "sun_shd_shift": sh_sh,
            "sun_shd_wass": sh_w,
            "bnd_p99": bnd_p99,
            "bnd_p995": bnd_p995,
            "dirt_p995": dt_p995,
            "dirt_p999": dt_p999,
            "brush_vol": br_vol,
            "sat_top02": sat_share,
            "skew_dirt": sk_d,
            "kurt_dirt": ku_d,
            "skew_brush": sk_b,
            "kurt_brush": ku_b,
        }

    # -------------------------------------------------------------------------
    # Curate Top 8 Non-Saturated Spatial Anomaly Clusters Across Full 77.1 m Strip
    # -------------------------------------------------------------------------
    # Erode valid swath mask by 16 px so swath-border orthorectification glitches don't dominate
    swath_interior = ndimage.binary_erosion(val, structure=np.ones((3, 3)), iterations=16)
    clean_cand_mask = swath_interior & (~sat) & (~m_cal) & (~m_bnd)

    # Regime-aware standardized Z maps (standardized on combined clean Dirt + Sunlit + Shaded bg)
    z_maps: dict[str, np.ndarray] = {}
    for k in ("B1_direct_budget", "B1_direct_nbar7", "B1_direct_fullbar", "B1_direct_medobj", "R_LRX_lit", "PCA_res_lit"):
        arr = maps[k].astype(np.float64)
        fin = np.isfinite(arr)
        bg = arr[(m_dirt | m_sun | m_shd) & fin & (~sat)]
        med = float(np.median(bg))
        iqr = max(float(np.percentile(bg, 75) - np.percentile(bg, 25)), 1e-12)
        z_maps[k] = (arr - med) / iqr

    def _find_clusters(z_key: str, zone_mask: np.ndarray, pct: float = 99.75, min_area: int = 25) -> list[dict]:
        z_arr = z_maps[z_key]
        valid_z = clean_cand_mask & zone_mask & np.isfinite(z_arr)
        vals = z_arr[valid_z]
        if vals.size < 500:
            return []
        thr = float(np.percentile(vals, pct))
        hot = valid_z & (z_arr >= thr)
        lbl, n_l = ndimage.label(hot, structure=np.ones((3, 3), dtype=int))
        if n_l == 0:
            return []
        objs = ndimage.find_objects(lbl)
        out = []
        for lab_id, sl in enumerate(objs, start=1):
            if sl is None:
                continue
            sub_m = lbl[sl] == lab_id
            area = int(sub_m.sum())
            if area < min_area:
                continue
            sub_z = np.where(sub_m, z_arr[sl], -np.inf)
            lr, lc = np.unravel_index(int(np.argmax(sub_z)), sub_z.shape)
            rg = int(sl[0].start + lr)
            cg = int(sl[1].start + lc)
            if rg < DIRT_R_NORTH:
                zone_name = "North Brush"
            elif rg <= DIRT_R_SOUTH:
                zone_name = "Central Dirt"
            else:
                zone_name = "South Brush"
            out.append({
                "r": rg,
                "c": cg,
                "zone": zone_name,
                "area_px": area,
                "z_b1_bud": float(z_maps["B1_direct_budget"][rg, cg]),
                "z_b1_nb7": float(z_maps["B1_direct_nbar7"][rg, cg]),
                "z_b1_full": float(z_maps["B1_direct_fullbar"][rg, cg]),
                "z_b1_med": float(z_maps["B1_direct_medobj"][rg, cg]),
                "z_rx": float(z_maps["R_LRX_lit"][rg, cg]),
                "z_pca": float(z_maps["PCA_res_lit"][rg, cg]),
                "ndvi": float(maps["ndvi"][rg, cg]),
                "vis_alb": float(maps["vis_alb"][rg, cg]),
            })
        return out

    north_m = rows_vec < DIRT_R_NORTH - TRANSITION_HALF_PX
    dirt_m = (rows_vec > DIRT_R_NORTH + TRANSITION_HALF_PX) & (rows_vec < DIRT_R_SOUTH - TRANSITION_HALF_PX)
    south_m = rows_vec > DIRT_R_SOUTH + TRANSITION_HALF_PX

    cl_dirt_b1 = _find_clusters("B1_direct_budget", dirt_m, pct=99.4, min_area=20)
    cl_dirt_med = _find_clusters("B1_direct_medobj", dirt_m, pct=99.4, min_area=25)
    cl_north_b1 = _find_clusters("B1_direct_budget", north_m, pct=99.75, min_area=25)
    cl_north_rx = _find_clusters("R_LRX_lit", north_m, pct=99.8, min_area=20)
    cl_south_b1 = _find_clusters("B1_direct_budget", south_m, pct=99.75, min_area=25)
    cl_south_rx = _find_clusters("R_LRX_lit", south_m, pct=99.8, min_area=20)

    catalog: list[dict] = []

    def _add_unique(pool: list[dict], role: str, max_take: int, min_sep: float = 95.0) -> None:
        taken = 0
        for c in pool:
            if taken >= max_take:
                break
            if any(math.hypot(c["r"] - x["r"], c["c"] - x["c"]) < min_sep for x in catalog):
                continue
            item = dict(c)
            item["role"] = role
            catalog.append(item)
            taken += 1

    # 1) Central Dirt emplaced targets (3 slots: primary + medium/emplaced Consensus & B1 hits)
    dirt_all = sorted(cl_dirt_b1 + cl_dirt_med, key=lambda x: max(x["z_b1_bud"], x["z_b1_med"]), reverse=True)
    _add_unique(dirt_all, "Dirt Target (Consensus)", 3, min_sep=60.0)

    # 2) North Brush: 1 Consensus + 1 B1-Advantage
    nb_cons = sorted([c for c in cl_north_b1 if c["z_rx"] >= 10.0], key=lambda x: min(x["z_b1_bud"], x["z_rx"]), reverse=True)
    _add_unique(nb_cons, "North Brush (Consensus)", 1)
    nb_adv = sorted(cl_north_b1, key=lambda x: x["z_b1_bud"] - 0.6 * max(x["z_rx"], x["z_pca"]), reverse=True)
    _add_unique(nb_adv, "North Brush (B1-Adv)", 1)

    # 3) South Brush: 1 Consensus + 1 B1-Advantage + 1 RX-Only Disagreement
    sb_cons = sorted([c for c in cl_south_b1 if c["z_rx"] >= 10.0], key=lambda x: min(x["z_b1_bud"], x["z_rx"]), reverse=True)
    _add_unique(sb_cons, "South Brush (Consensus)", 1)
    sb_adv = sorted(cl_south_b1, key=lambda x: x["z_b1_bud"] - 0.6 * max(x["z_rx"], x["z_pca"]), reverse=True)
    _add_unique(sb_adv, "South Brush (B1-Adv)", 1)
    rx_only = sorted(cl_north_rx + cl_south_rx, key=lambda x: x["z_rx"] - 3.0 * x["z_b1_bud"], reverse=True)
    _add_unique(rx_only, "Brush (RX-Only Clutter)", 8 - len(catalog))

    # Top up to 8 if needed from remaining highest B1 clusters across strip
    if len(catalog) < 8:
        rem = sorted(cl_north_b1 + cl_south_b1 + cl_dirt_b1, key=lambda x: x["z_b1_bud"], reverse=True)
        _add_unique(rem, "High-B1 Cluster", 8 - len(catalog))

    catalog.sort(key=lambda x: x["r"])
    nb_B, _, _ = resolve_regime_nbar(w_in_opt, "B")
    dr_omB, dc_omB = build_4bar_stencil(w_in_opt, nb_B)

    # Extract exact 1D unscaled reflectance spectrum & local 4-bar Max-D endmembers for each A1..A8
    with h5py.File(h5_path, "r") as f:
        sr = f["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        for idx, item in enumerate(catalog, start=1):
            item["id"] = f"A{idx}"
            rg, cg = item["r"], item["c"]
            hw_read = (w_in_opt + 12) // 2 + 2
            r0 = max(0, rg - hw_read)
            r1 = min(meta["full_h"], rg + hw_read + 1)
            c0 = max(0, cg - hw_read)
            c1 = min(meta["full_w"], cg + hw_read + 1)
            sub_raw = sr[0, :, r0:r1, c0:c1][meta["keep_band"]].astype(np.float32)
            sub_v = np.all(np.isfinite(sub_raw) & (sub_raw != meta["fillvalue"]) & (sub_raw >= 0.0), axis=0)

            rl, cl = rg - r0, cg - c0
            core = sub_raw[:, max(0, rl - 1) : rl + 2, max(0, cl - 1) : cl + 2]
            core_v = sub_v[max(0, rl - 1) : rl + 2, max(0, cl - 1) : cl + 2]
            x_in_u = core[:, core_v].mean(axis=1)

            rr_om = np.clip(rl + dr_omB, 0, sub_raw.shape[1] - 1)
            cc_om = np.clip(cl + dc_omB, 0, sub_raw.shape[2] - 1)
            om_v = sub_v[rr_om, cc_om]
            X_om = sub_raw[:, rr_om[om_v], cc_om[om_v]]
            em_u, _ = gv_ref.maximumDistance(X_om.T[:, None, :], min(N_STAR, X_om.shape[1]))
            item["x_in_u"] = x_in_u
            item["E_om_u"] = em_u
            item["max_refl"] = float(np.max(x_in_u))
            swir_idx = int(np.argmin(np.abs(meta["wl_kept"] - 1650.0)))
            item["swir1650"] = float(x_in_u[swir_idx])

    return stats_table, catalog


# =============================================================================
# 7. PUBLICATION-READY 300 DPI FIGURES (FIGS 1 - 4)
# =============================================================================
def plot_fig1_stage1(
    rho_records: list[dict],
    ann_records: list[dict],
    w_in_opt: int,
    w_in_med: int,
    stage1_vis: dict,
    out_path: Path,
) -> None:
    """Fig 1: Stage 1 rho calibration, interior crater vs filled peak chips/profiles, and |Omega|/|W_in| curve."""
    fig = plt.figure(figsize=(18.5, 11.8), constrained_layout=True)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.15, 0.95], hspace=0.25)

    # --- Row 0: (a) Centroid Z and Peak/Centroid vs rho for Primary Target & Medium Object ---
    gs_a = gs[0].subgridspec(1, 4, wspace=0.22)
    reg_styles = {
        "A": ("#2980B9", "o", "Regime A (n_bar=7)"),
        "B": ("#27AE60", "s", "Regime B (Budget Sparse)"),
        "C": ("#D35400", "^", "Regime C (Full 4-Bar)"),
    }

    ax_p_z = fig.add_subplot(gs_a[0])
    ax_p_pk = fig.add_subplot(gs_a[1])
    ax_m_z = fig.add_subplot(gs_a[2])
    ax_m_pk = fig.add_subplot(gs_a[3])

    for reg, (col, mk, lbl) in reg_styles.items():
        sub = [r for r in rho_records if r["regime"] == reg]
        rh_p = [r["rho_prim"] for r in sub]
        rh_m = [r["rho_med"] for r in sub]
        ax_p_z.plot(rh_p, [r["z_prim"] for r in sub], color=col, marker=mk, lw=1.7, ms=5, label=lbl)
        ax_p_pk.plot(rh_p, [r["pk_c_prim"] for r in sub], color=col, marker=mk, lw=1.7, ms=5)
        ax_m_z.plot(rh_m, [r["z_med"] for r in sub], color=col, marker=mk, lw=1.7, ms=5)
        ax_m_pk.plot(rh_m, [r["pk_c_med"] for r in sub], color=col, marker=mk, lw=1.7, ms=5)

    for ax, r_opt in [
        (ax_p_z, w_in_opt / PRIMARY_TARGET["d_diag"]),
        (ax_p_pk, w_in_opt / PRIMARY_TARGET["d_diag"]),
        (ax_m_z, w_in_med / MEDIUM_OBJECT["d_diag"]),
        (ax_m_pk, w_in_med / MEDIUM_OBJECT["d_diag"]),
    ]:
        ax.axvline(1.0, color="gray", lw=1.1, ls="--")
        ax.axvline(r_opt, color="#C0392B", lw=1.3, ls=":")
        ax.grid(True, alpha=0.28)
        ax.tick_params(labelsize=8)

    ax_p_pk.axhline(1.0, color="black", lw=0.9, ls="-", alpha=0.5)
    ax_m_pk.axhline(1.0, color="black", lw=0.9, ls="-", alpha=0.5)
    ax_p_pk.set_yscale("log")
    ax_m_pk.set_yscale("log")

    ax_p_z.set_title(f"(a1) Primary Target (~12×7 px) Centroid Z\nSelected W_in_opt={w_in_opt}", fontsize=9.5, fontweight="bold")
    ax_p_z.set_xlabel("ρ = W_in / D_diag", fontsize=8.5)
    ax_p_z.set_ylabel("Dirt-Standardized Z", fontsize=8.5)
    ax_p_z.legend(fontsize=7.3, loc="best")

    ax_p_pk.set_title("(a2) Primary Target Peak / Centroid\n(>>1: Crater | ~1: Solid Peak)", fontsize=9.5, fontweight="bold")
    ax_p_pk.set_xlabel("ρ = W_in / D_diag", fontsize=8.5)
    ax_p_pk.set_ylabel("Peak / Centroid (log)", fontsize=8.5)

    ax_m_z.set_title(f"(a3) Medium Object (21×13 px) Centroid Z\nSelected W_in_med={w_in_med}", fontsize=9.5, fontweight="bold")
    ax_m_z.set_xlabel("ρ = W_in / D_diag", fontsize=8.5)
    ax_m_z.set_ylabel("Dirt-Standardized Z", fontsize=8.5)

    ax_m_pk.set_title("(a4) Medium Object Peak / Centroid\n(>>1: Crater | ~1: Solid Peak)", fontsize=9.5, fontweight="bold")
    ax_m_pk.set_xlabel("ρ = W_in / D_diag", fontsize=8.5)
    ax_m_pk.set_ylabel("Peak / Centroid (log)", fontsize=8.5)

    # --- Row 1: (b) Full-Res Zoomed Chips & 1D Center-Line Profiles ---
    gs_b = gs[1].subgridspec(1, 6, width_ratios=[1.0, 1.0, 1.35, 1.0, 1.0, 1.35], wspace=0.22)
    hw = stage1_vis["chip_hw"]
    ext_p = [-hw, hw, hw, -hw]
    x_cm = np.arange(-hw, hw + 1)

    p_w3_prim, p_w3_med = stage1_vis["patches"]["W3"]
    p_wo_prim, p_wo_med = stage1_vis["patches"]["Wopt"]
    p_wm_prim, p_wm_med = stage1_vis["patches"]["Wmed"]

    # Primary target panels
    ax_b0 = fig.add_subplot(gs_b[0])
    ax_b0.imshow(stage1_vis["rgb_prim"], extent=ext_p)
    ax_b0.axhline(0, color="cyan", lw=0.8, ls="--")
    ax_b0.set_title("(b1) Primary RGB\n(2232, 354)", fontsize=9.2, fontweight="bold")
    ax_b0.set_xlabel("cm", fontsize=8)
    ax_b0.set_ylabel("cm", fontsize=8)

    ax_b1 = fig.add_subplot(gs_b[1])
    ax_b1.imshow(p_wo_prim, cmap="inferno", extent=ext_p)
    ax_b1.axhline(0, color="cyan", lw=0.8, ls="--")
    ax_b1.set_title(f"(b2) B1-Direct\n(W_in={w_in_opt}, Solid Peak)", fontsize=9.2, fontweight="bold")
    ax_b1.set_xlabel("cm", fontsize=8)

    ax_b2 = fig.add_subplot(gs_b[2])
    for arr_2d, lbl, col, ls in [
        (p_w3_prim, "W_in=3 (Crater)", "#E74C3C", "--"),
        (p_wo_prim, f"W_in={w_in_opt} (Opt)", "#27AE60", "-"),
        (p_wm_prim, f"W_in={w_in_med} (Med)", "#2980B9", "-."),
    ]:
        prof = arr_2d[hw, :]
        p_norm = prof / max(float(np.nanmax(prof)), 1e-12)
        ax_b2.plot(x_cm, p_norm, label=lbl, color=col, lw=1.7, ls=ls)
    ax_b2.axvspan(-6, 6, color="gray", alpha=0.18)
    ax_b2.set_title("(b3) Primary 1D Profile (Peak-Normalized)", fontsize=9.2, fontweight="bold")
    ax_b2.set_xlabel("Cross-target offset (cm)", fontsize=8)
    ax_b2.set_ylabel("Normalized S_B1", fontsize=8)
    ax_b2.legend(fontsize=7.3, loc="upper right")
    ax_b2.grid(True, alpha=0.25)

    # Medium object panels
    ax_b3 = fig.add_subplot(gs_b[3])
    ax_b3.imshow(stage1_vis["rgb_med"], extent=ext_p)
    ax_b3.axvline(0, color="cyan", lw=0.8, ls="--")
    ax_b3.set_title("(b4) Medium Obj RGB\n(2500, 435)", fontsize=9.2, fontweight="bold")
    ax_b3.set_xlabel("cm", fontsize=8)

    ax_b4 = fig.add_subplot(gs_b[4])
    ax_b4.imshow(p_wm_med, cmap="inferno", extent=ext_p)
    ax_b4.axvline(0, color="cyan", lw=0.8, ls="--")
    ax_b4.set_title(f"(b5) B1-Direct\n(W_in={w_in_med}, Solid Peak)", fontsize=9.2, fontweight="bold")
    ax_b4.set_xlabel("cm", fontsize=8)

    ax_b5 = fig.add_subplot(gs_b[5])
    for arr_2d, lbl, col, ls in [
        (p_w3_med, "W_in=3 (Crater)", "#E74C3C", "--"),
        (p_wo_med, f"W_in={w_in_opt}", "#27AE60", ":"),
        (p_wm_med, f"W_in={w_in_med} (Med Opt)", "#2980B9", "-"),
    ]:
        prof = arr_2d[:, hw]  # vertical slice across 21-px length
        p_norm = prof / max(float(np.nanmax(prof)), 1e-12)
        ax_b5.plot(x_cm, p_norm, label=lbl, color=col, lw=1.7, ls=ls)
    ax_b5.axvspan(-10.5, 10.5, color="gray", alpha=0.18)
    ax_b5.set_title("(b6) Medium Obj 1D Profile (Along 21 cm Axis)", fontsize=9.2, fontweight="bold")
    ax_b5.set_xlabel("Along-object offset (cm)", fontsize=8)
    ax_b5.set_ylabel("Normalized S_B1", fontsize=8)
    ax_b5.legend(fontsize=7.3, loc="upper right")
    ax_b5.grid(True, alpha=0.25)

    # --- Row 2: (c) Annulus Pixel-Count Ratio |Omega| / |W_in| Curve ---
    gs_c = gs[2].subgridspec(1, 4, wspace=0.22)
    ratios = [r["omega_to_win"] for r in ann_records]
    c_specs = [
        ("z_prim", "Dirt Target Centroid Z (↑)", "#27AE60"),
        ("brush_vol", "Brush Volatility P99.5/Med (↓)", "#E67E22"),
        ("wass_db", "Dirt–Brush Wasserstein (↓)", "#2980B9"),
        ("time_ms_per_10k", "GPU Time (ms / 10k px, ↓)", "#8E44AD"),
    ]
    for idx_c, (ckey, ctitle, col) in enumerate(c_specs):
        ax = fig.add_subplot(gs_c[idx_c])
        vals = [r[ckey] for r in ann_records]
        ax.plot(ratios, vals, color=col, marker="o", lw=1.8, ms=5.5)
        ax.axvline(1.0, color="gray", lw=1.0, ls="--", label="|Ω|/|W_in|=1")
        for rec in ann_records:
            if rec["n_bar"] in (7, resolve_regime_nbar(w_in_opt, "B")[0]) and rec["thickness"] == 1:
                ax.annotate(
                    rec["label"],
                    (rec["omega_to_win"], rec[ckey]),
                    xytext=(4, 5),
                    textcoords="offset points",
                    fontsize=7.2,
                    fontweight="bold",
                )
        ax.set_title(f"(c{idx_c+1}) {ctitle}", fontsize=9.3, fontweight="bold")
        ax.set_xlabel(f"Annulus-to-Tile Ratio |Ω| / |W_in| (W_in={w_in_opt})", fontsize=8.3)
        ax.grid(True, alpha=0.28)
        ax.tick_params(labelsize=8)

    fig.suptitle(
        "Stage 1 Calibration: Inner-Window Ratio (ρ = W_in / D_diag), Interior Collapse Elimination, and Annulus Pixel-Count Ratio",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_fullstrip_overview(
    rgb_u8: np.ndarray,
    maps: dict[str, np.ndarray],
    catalog: list[dict],
    w_in_opt: int,
    out_path: Path,
) -> None:
    """
    Fig 2: Full 77.1 m flight strip (EVAL_STRIDE=1) displayed cleanly in 2 side-by-side
    half-strips (North+Dirt: 0 - 38.5 m | South Brush: 38.5 - 77.1 m) across 7 rows.
    """
    H, W, _ = rgb_u8.shape
    mid_r = H // 2  # 3853 (~38.53 m)

    channels = [
        ("True-Color RGB + Catalog (A1–A8)", None, None),
        (f"log10(V_raw_3em) [W_in={w_in_opt}]", maps["log10_V_raw"], "log10(Vol)"),
        (f"B1_direct_nbar7 [Regime A, |Ω|=28]", maps["B1_direct_nbar7"], "S_B1"),
        (f"B1_direct_budget [Regime B, W_in={w_in_opt}]", maps["B1_direct_budget"], "S_B1"),
        (f"B1_direct_fullbar [Regime C, Unthinned]", maps["B1_direct_fullbar"], "S_B1"),
        ("R_LRX_lit [3×3 / 25×25 / 49×49, M=456]", maps["R_LRX_lit"], "Mahal²"),
        ("PCA_res_lit [3×3 / 25×25 / 49×49, K=4]", maps["PCA_res_lit"], "PCA_res"),
    ]

    fig, axes = plt.subplots(7, 2, figsize=(19.2, 15.8), constrained_layout=True)
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#141414")

    # Compute consistent global [2, 98] percentile color bounds across the entire 77.1 m strip
    vbounds = {}
    for _, arr, _ in channels:
        if arr is not None:
            fin = arr[np.isfinite(arr)]
            vbounds[id(arr)] = tuple(np.percentile(fin, [2.0, 98.0]))

    segments = [
        (0, mid_r, "North Brush + Central Dirt + Near South (0.0 – 38.5 m)"),
        (mid_r, H, "Mid & Deep South Brush Extension (38.5 – 77.1 m)"),
    ]

    for col_j, (r0, r1, seg_title) in enumerate(segments):
        ext = [r0 * 0.01, r1 * 0.01, W * 0.01, 0.0]
        for row_i, (ch_title, arr, clbl) in enumerate(channels):
            ax = axes[row_i, col_j]
            if arr is None:
                ax.imshow(np.transpose(rgb_u8[r0:r1], (1, 0, 2)), extent=ext, aspect="auto")
            else:
                vmin, vmax = vbounds[id(arr)]
                im = ax.imshow(
                    arr[r0:r1].T, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext, aspect="auto", interpolation="nearest"
                )
                if col_j == 1:
                    cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.01)
                    cbar.set_label(clbl, fontsize=7.8)
                    cbar.ax.tick_params(labelsize=7)

            # Mark dirt-brush transitions in left column
            if col_j == 0:
                ax.axvline(DIRT_R_NORTH * 0.01, color="cyan", lw=1.0, ls="--", alpha=0.8)
                ax.axvline(DIRT_R_SOUTH * 0.01, color="cyan", lw=1.0, ls="--", alpha=0.8)

            # Overlay catalog markers A1-A8 on RGB (0) and B1_direct_budget (3)
            if row_i in (0, 3):
                for item in catalog:
                    if r0 <= item["r"] < r1:
                        xm, ym = item["r"] * 0.01, item["c"] * 0.01
                        ax.scatter([xm], [ym], s=58, facecolors="none", edgecolors="#00E5FF", linewidths=1.6, zorder=6)
                        ax.text(
                            xm + 0.28, max(0.55, ym - 0.15), item["id"],
                            color="#00E5FF", fontsize=8, fontweight="bold",
                            bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=1.0), zorder=7,
                        )

            ttl = f"{ch_title} — {seg_title}" if row_i == 0 else ch_title
            ax.set_title(ttl, fontsize=9.0, fontweight="bold", loc="left")
            if col_j == 0:
                ax.set_ylabel("Cross (m)", fontsize=7.8)
            ax.tick_params(labelsize=7.5)
            if row_i == 6:
                ax.set_xlabel("Along-track distance (m)", fontsize=9.0)

    fig.suptitle(
        "Full-Strip 1 cm GSD (EVAL_STRIDE = 1, 7706 × 665) Panoramic Comparison: Raw 3EM Volume, 4-Bar B1-Direct, R_LRX_lit, & PCA_res_lit",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig3_parity_and_nongaussian(
    maps: dict[str, np.ndarray],
    stats_table: dict[str, dict],
    out_path: Path,
) -> None:
    """Fig 3: Full-strip 3-regime histograms, skewness/kurtosis, saturation share, and transition behavior."""
    fig = plt.figure(figsize=(18.2, 11.2), constrained_layout=True)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.14)

    left_gs = outer[0].subgridspec(3, 2, hspace=0.32, wspace=0.20)
    hist_specs = [
        ("log10_V_raw", "Baseline: log10(Vol_5^3EM)"),
        ("B1_direct_nbar7", "B1-Direct Regime A (n_bar=7)"),
        ("B1_direct_budget", "B1-Direct Regime B (Budget Sparse)"),
        ("B1_direct_fullbar", "B1-Direct Regime C (Full 4-Bar)"),
        ("R_LRX_lit", "Literature Baseline: R_LRX_lit (M=456)"),
        ("PCA_res_lit", "Literature Baseline: PCA_res_lit (K=4)"),
    ]

    reg = maps["regime_mask"]
    reg_defs = [
        ("Bare Dirt", reg == 1, "#D35400"),
        ("Sunlit Brush", reg == 2, "#27AE60"),
        ("Shaded Brush", reg == 3, "#2980B9"),
    ]

    for idx, (mkey, title) in enumerate(hist_specs):
        ax = fig.add_subplot(left_gs[idx // 2, idx % 2])
        arr = maps[mkey]
        fin = np.isfinite(arr)
        samples = [arr[m & fin] for _, m, _ in reg_defs]
        all_v = np.concatenate(samples)
        lo, hi = np.percentile(all_v, [0.5, 98.5])
        bins = np.linspace(lo, hi, 58)
        for (rname, _, col), sv in zip(reg_defs, samples):
            ax.hist(sv, bins=bins, density=True, alpha=0.46, color=col, label=rname, edgecolor="none")
            ax.axvline(np.median(sv), color=col, lw=1.35, ls="--")

        st = stats_table[mkey]
        ax.text(
            0.97, 0.95,
            f"D–Sun: Δ={st['d_sun_shift']:.2f}, W={st['d_sun_wass']:.2f}\n"
            f"Sun–Shd: Δ={st['sun_shd_shift']:.2f}, W={st['sun_shd_wass']:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="#999999", boxstyle="round,pad=0.22"),
        )
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Density", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.grid(True, alpha=0.22)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=7.6, frameon=True)

    # Right diagnostics: 3 stacked panels (Non-Gaussianity, Specular Saturation Share, Transition Edge Z)
    right_gs = outer[1].subgridspec(3, 1, hspace=0.34)
    m_order = [
        ("log10_V_raw", "log10\nV_raw"),
        ("B1_direct_nbar7", "B1\nnbar7"),
        ("B1_direct_budget", "B1\nbudget"),
        ("B1_direct_fullbar", "B1\nfullbar"),
        ("B1_direct_medobj", "B1\nmedobj"),
        ("R_LRX_lit", "R_LRX\nlit"),
        ("PCA_res_lit", "PCA_res\nlit"),
    ]
    x_pos = np.arange(len(m_order))

    # Panel R1: Excess kurtosis & skewness across Dirt & Brush
    ax_ng = fig.add_subplot(right_gs[0])
    ku_b = [max(0.1, stats_table[k]["kurt_brush"]) for k, _ in m_order]
    sk_b = [max(0.1, abs(stats_table[k]["skew_brush"])) for k, _ in m_order]
    w_b = 0.34
    ax_ng.bar(x_pos - w_b / 2, ku_b, width=w_b, color="#8E44AD", alpha=0.85, label="Brush Excess Kurtosis")
    ax_ng.bar(x_pos + w_b / 2, sk_b, width=w_b, color="#2980B9", alpha=0.85, label="Brush |Skewness|")
    ax_ng.set_yscale("log")
    ax_ng.set_xticks(x_pos)
    ax_ng.set_xticklabels([l for _, l in m_order], fontsize=8)
    ax_ng.set_ylabel("Moment (log scale)", fontsize=8.5)
    ax_ng.set_title("Full-Strip Non-Gaussianity of Clean Brush Background", fontsize=9.8, fontweight="bold")
    ax_ng.legend(fontsize=7.8, loc="upper left")
    ax_ng.grid(True, axis="y", alpha=0.28)

    # Panel R2: % Saturated in Top-0.2% Brush Triggers
    ax_sat = fig.add_subplot(right_gs[1])
    sat_v = [stats_table[k]["sat_top02"] for k, _ in m_order]
    ax_sat.bar(x_pos, sat_v, width=0.55, color="#E91E63", alpha=0.85)
    for xi, sv in enumerate(sat_v):
        ax_sat.text(xi, min(96.0, sv + 2.2), f"{sv:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_sat.set_xticks(x_pos)
    ax_sat.set_xticklabels([l for _, l in m_order], fontsize=8)
    ax_sat.set_ylim(0, 108)
    ax_sat.set_ylabel("% Saturated (≥0.995)", fontsize=8.5)
    ax_sat.set_title("NIR Specular Glint Share in Top-0.2% Full-Strip Brush Triggers", fontsize=9.8, fontweight="bold")
    ax_sat.grid(True, axis="y", alpha=0.28)

    # Panel R3: Dirt-Brush Transition (±30 px) P99 & P99.5 Z vs Dirt Target P99.5 Contrast
    ax_tr = fig.add_subplot(right_gs[2])
    bnd995 = [stats_table[k]["bnd_p995"] for k, _ in m_order]
    dt995 = [stats_table[k]["dirt_p995"] for k, _ in m_order]
    ax_tr.bar(x_pos - w_b / 2, dt995, width=w_b, color="#27AE60", alpha=0.88, label="Dirt Target P99.5 Z (↑)")
    ax_tr.bar(x_pos + w_b / 2, bnd995, width=w_b, color="#D35400", alpha=0.85, label="Transition ±30px P99.5 Z (↓)")
    ax_tr.set_xticks(x_pos)
    ax_tr.set_xticklabels([l for _, l in m_order], fontsize=8)
    ax_tr.set_ylabel("Standardized Z", fontsize=8.5)
    ax_tr.set_title("Dirt Target P99.5 Contrast vs. Dirt–Brush Transition (±30 px) Ridge", fontsize=9.8, fontweight="bold")
    ax_tr.legend(fontsize=7.8, loc="upper left")
    ax_tr.grid(True, axis="y", alpha=0.28)

    fig.suptitle(
        "Full-Strip Three-Regime Normalization, Non-Gaussian Tail Volatility, Saturation Sensitivity, and Transition Behavior",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig4_anomaly_catalog(
    rgb_u8: np.ndarray,
    maps: dict[str, np.ndarray],
    catalog: list[dict],
    wl_kept: np.ndarray,
    out_path: Path,
) -> None:
    """Fig 4: Top 8 non-saturated full-strip anomaly clusters (1.5 m x 1.5 m chips + 1D spectra)."""
    n_rows = len(catalog)
    fig, axes = plt.subplots(
        n_rows, 5, figsize=(19.0, 2.75 * n_rows),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0, 1.65]},
        constrained_layout=True,
    )
    if n_rows == 1:
        axes = axes[None, :]

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#151515")

    gaps = np.where(np.diff(wl_kept) > 15.0)[0]
    wl_p = wl_kept.astype(np.float64)

    def _breaks(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        prev = 0
        for g in gaps:
            xs.append(wl_p[prev : g + 1])
            ys.append(y[prev : g + 1])
            xs.append(np.array([np.nan]))
            ys.append(np.array([np.nan]))
            prev = g + 1
        xs.append(wl_p[prev:])
        ys.append(y[prev:])
        return np.concatenate(xs), np.concatenate(ys)

    col_titles = [
        "(i) Full-Res RGB (1.5×1.5 m)",
        "(ii) B1_direct_budget",
        "(iii) R_LRX_lit (M=456)",
        "(iv) PCA_res_lit (K=4)",
        "(v) 1D VNIR+SWIR Spectrum vs. 4-Bar E_bg",
    ]
    H, W, _ = rgb_u8.shape
    half_c = 75  # 150x150 px = 1.5 m x 1.5 m

    for row_i, item in enumerate(catalog):
        rg, cg = item["r"], item["c"]
        r0 = max(0, rg - half_c)
        r1 = min(H, rg + half_c)
        c0 = max(0, cg - half_c)
        c1 = min(W, cg + half_c)
        ext = [0.0, (c1 - c0) * 0.01, (r1 - r0) * 0.01, 0.0]
        cx_m, cy_m = (cg - c0) * 0.01, (rg - r0) * 0.01

        # (i) Locally contrast-enhanced RGB chip
        ax = axes[row_i, 0]
        sub_rgb = rgb_u8[r0:r1, c0:c1].astype(np.float32) / 255.0
        ax.imshow(sub_rgb, extent=ext)
        ax.scatter([cx_m], [cy_m], s=60, facecolors="none", edgecolors="cyan", lw=1.5)
        ax.set_ylabel(
            f"{item['id']} [{item['zone']}]\n{item['role']}\n(r={rg}, c={cg})",
            fontsize=7.8,
            fontweight="bold",
        )
        ax.tick_params(labelsize=6.8)

        # (ii)-(iv) Detector chips
        for col_j, mkey in enumerate(("B1_direct_budget", "R_LRX_lit", "PCA_res_lit"), start=1):
            ax = axes[row_i, col_j]
            sub_m = maps[mkey][r0:r1, c0:c1]
            fin = sub_m[np.isfinite(sub_m)]
            vmin, vmax = np.percentile(fin, [2.0, 99.2]) if fin.size > 10 else (0.0, 1.0)
            im = ax.imshow(sub_m, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext, interpolation="nearest")
            ax.scatter([cx_m], [cy_m], s=60, facecolors="none", edgecolors="cyan", lw=1.4)
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            cbar.ax.tick_params(labelsize=6.2)
            ax.tick_params(labelsize=6.8)

        # (v) 1D Spectrum
        ax = axes[row_i, 4]
        E_u = item["E_om_u"]
        x_u = item["x_in_u"]
        for k in range(E_u.shape[1]):
            wx, wy = _breaks(E_u[:, k])
            lbl = "4-Bar Annulus E_bg (n*=5)" if (k == 0 and row_i == 0) else None
            ax.plot(wx, wy, color="#2E8B57", alpha=0.48, lw=0.95, label=lbl)
        wx, wy = _breaks(x_u)
        ax.plot(wx, wy, color="#C0392B", lw=1.8, label="Cluster Peak 3×3 x_in" if row_i == 0 else None)
        for lo, hi in WATER_VAPOR_WINDOWS_NM:
            ax.axvspan(lo, hi, color="#CCCCCC", alpha=0.35)
        ax.axvline(970.0, color="#34495E", lw=0.9, ls=":")

        ax.text(
            0.98, 0.94,
            f"Area={item['area_px']} px | max={item['max_refl']:.2f} | NDVI={item['ndvi']:.2f}\n"
            f"Z_B1(bud/med)={item['z_b1_bud']:.1f} / {item['z_b1_med']:.1f}\n"
            f"Z_RX={item['z_rx']:.1f} | Z_PCA={item['z_pca']:.1f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.1,
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="#999999", boxstyle="round,pad=0.2"),
        )
        ax.set_xlim(WL_MIN_NM, WL_MAX_NM)
        ax.set_ylim(0.0, max(0.45, min(1.05, float(np.nanmax(x_u)) * 1.15), float(np.nanmax(E_u)) * 1.08))
        ax.set_ylabel("Refl", fontsize=7.5)
        ax.tick_params(labelsize=7.0)
        ax.grid(True, alpha=0.22)
        if row_i == 0:
            ax.legend(loc="upper left", fontsize=7.2, frameon=True)
            for j, ct in enumerate(col_titles):
                axes[0, j].set_title(ct, fontsize=9.5, fontweight="bold")
        if row_i == n_rows - 1:
            ax.set_xlabel("Wavelength (nm)", fontsize=8.2)
            for j in range(4):
                axes[row_i, j].set_xlabel("Distance (m)", fontsize=7.8)

    fig.suptitle(
        "Full-Strip Non-Saturated Anomaly Catalog (A1–A8, 1 cm GSD EVAL_STRIDE=1 Chips & 4-Bar Endmember Spectra)",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# =============================================================================
# 8. MAIN ENTRY POINT & ADVISOR-READY CONSOLE REPORT
# =============================================================================
class _TeeLogger:
    """Mirror stdout to both terminal and persistent UTF-8 summary log."""

    def __init__(self, log_path: Path):
        self._terminal = sys.stdout
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(log_path, "w", encoding="utf-8")

    def write(self, msg: str) -> int:
        self._terminal.write(msg)
        self._file.write(msg)
        return len(msg)

    def flush(self) -> None:
        self._terminal.flush()
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tee = _TeeLogger(OUT_LOG_TXT)
    sys.stdout = tee
    try:
        _run_main()
    finally:
        sys.stdout = tee._terminal
        tee.close()


def _run_main() -> None:
    t_wall0 = time.perf_counter()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for full-strip EVAL_STRIDE=1 execution.")
    device = torch.device("cuda:0")
    gpu_props = torch.cuda.get_device_properties(device)

    print("=" * 112)
    print("Architecture B1-Direct (Vol_5^{3EM} + 1-px 4-Bar Annulus) Full-Strip EVAL_STRIDE=1 Benchmark")
    print("=" * 112)
    print(
        f"Hardware      : {gpu_props.name} ({gpu_props.total_memory / (1024**3):.2f} GB VRAM, "
        f"{gpu_props.multi_processor_count} SMs) + {os.cpu_count()}-thread CPU"
    )

    meta = inspect_h5_metadata(H5_PATH)
    print(
        f"Dataset       : {meta['full_h']} x {meta['full_w']} @ 1 cm GSD | "
        f"retained N_bands = {meta['n_bands']} / {meta['n_wl_raw']}"
    )

    # Step 0: Verifications + 200-row benchmark + R_LRX_lit shrinkage diagnostic
    verif, lam_rx = run_verifications_and_hardware_benchmark(H5_PATH, meta, device)

    # Stage 1: Window-ratio (rho) & Annulus-density (|Omega|/|W_in|) calibration
    rho_records, ann_records, w_in_opt, w_in_med, best_med_reg, stage1_vis = run_stage1_calibration(
        H5_PATH, meta, device
    )

    # Stage 2: Full-strip EVAL_STRIDE=1 execution & compressed HDF5 persistence
    maps, rgb_u8, runtimes = run_stage2_fullstrip(
        H5_PATH, OUT_H5, meta, device, w_in_opt, w_in_med, best_med_reg, lam_rx
    )

    # Stage 3: Full-strip statistical analysis, anomaly catalog, & 4x 300 DPI figures
    print("\n--- STAGE 3: Full-Strip Analysis, Anomaly Catalog & 300 DPI Figures ---")
    stats_table, catalog = compute_fullstrip_metrics_and_catalog(H5_PATH, meta, maps, w_in_opt)

    f1 = OUT_DIR / "fig1_stage1_rho_and_annulus_ratio.png"
    f2 = OUT_DIR / "fig2_fullstrip_maps_overview.png"
    f3 = OUT_DIR / "fig3_three_regime_parity_and_nongaussian.png"
    f4 = OUT_DIR / "fig4_fullstrip_anomaly_catalog_chips.png"

    plot_fig1_stage1(rho_records, ann_records, w_in_opt, w_in_med, stage1_vis, f1)
    plot_fig2_fullstrip_overview(rgb_u8, maps, catalog, w_in_opt, f2)
    plot_fig3_parity_and_nongaussian(maps, stats_table, f3)
    plot_fig4_anomaly_catalog(rgb_u8, maps, catalog, meta["wl_kept"], f4)

    for fp in (f1, f2, f3, f4, OUT_H5):
        print(f"  Generated   : {fp} ({fp.stat().st_size / (1024**2):.2f} MB)")

    # -------------------------------------------------------------------------
    # COMPREHENSIVE SUMMARY TABLES
    # -------------------------------------------------------------------------
    print("\n" + "=" * 116)
    print("SUMMARY 1 — HARDWARE, ALGEBRAIC VERIFICATION, & FULL-STRIP (EVAL_STRIDE=1) RUNTIMES")
    print("=" * 116)
    print(f"  GPU vs growing_volume_test/SpecComplex.py rel_err : {verif['err_gpu_vs_ref']:.3e}")
    print(f"  CPU vs growing_volume_test/SpecComplex.py rel_err : {verif['err_cpu_vs_ref']:.3e}")
    print(f"  Scaling Vol(X/sqrt({meta['n_bands']})) vs Vol(X)/{meta['n_bands']} rel_err    : {verif['err_scale_conv']:.3e}")
    print(f"  S_B1_direct 0.3x reflectance scaling rel_err      : {verif['err_03x']:.3e}")
    print(f"  GPU R_LRX_lit / PCA_res_lit vs FP64 rel_err       : {verif['err_rx_lit']:.3e} / {verif['err_pca_lit']:.3e}")
    print(f"  200-row benchmark (W_in=17)                       : GPU={verif['t_gpu_200']:.3f}s vs CPU={verif['t_cpu_200_est']:.2f}s ({verif['gpu_speedup']:.1f}x)")
    for rk, rv in runtimes.items():
        print(f"  Full-strip runtime [{rk:<20s}]         : {rv:6.2f}s")
    print(f"  Total end-to-end wall time                        : {time.perf_counter() - t_wall0:6.2f}s")

    print("\n" + "=" * 116)
    print("SUMMARY 2A — STAGE 1 WINDOW-RATIO (rho = W_in / D_diag) TABLE [Regime B Budget-Capped Sparse]")
    print("=" * 116)
    print(
        f"{'W_in':>4s} | {'|W_in|':>6s} | {'n_bar':>5s} | {'|Om|':>4s} | {'|Om|/|W|':>8s} | "
        f"{'rho_prim':>8s} | {'Z_prim':>7s} | {'Pk/C_p':>7s} | "
        f"{'rho_med':>7s} | {'Z_med':>7s} | {'Pk/C_m':>7s} | {'Brush P99.5/Med':>15s}"
    )
    print("-" * 116)
    for r in [x for x in rho_records if x["regime"] == "B"]:
        print(
            f"{r['W_in']:4d} | {r['area_in']:6d} | {r['n_bar']:5d} | {r['omega_cnt']:4d} | {r['omega_to_win']:8.3f} | "
            f"{r['rho_prim']:8.2f} | {r['z_prim']:7.2f} | {r['pk_c_prim']:7.2f} | "
            f"{r['rho_med']:7.2f} | {r['z_med']:7.2f} | {r['pk_c_med']:7.2f} | {r['brush_vol']:15.3f}"
        )

    print("\n" + "=" * 104)
    print(f"SUMMARY 2B — STAGE 1 ANNULUS PIXEL-COUNT RATIO (|Omega| / |W_in|) TABLE [Fixed W_in_opt = {w_in_opt}]")
    print("=" * 104)
    print(
        f"{'Config':<12s} | {'n_bar':>5s} | {'Thick':>5s} | {'|Omega|':>7s} | {'|Om|/|W_in|':>11s} | "
        f"{'Z_prim':>8s} | {'Brush Vol':>9s} | {'Dirt-Brush W':>12s} | {'ms/10k px':>9s}"
    )
    print("-" * 104)
    for r in ann_records:
        print(
            f"{r['label']:<12s} | {r['n_bar']:5d} | {r['thickness']:5d} | {r['omega_cnt']:7d} | {r['omega_to_win']:11.3f} | "
            f"{r['z_prim']:8.2f} | {r['brush_vol']:9.3f} | {r['wass_db']:12.3f} | {r['time_ms_per_10k']:9.2f}"
        )

    print("\n" + "=" * 126)
    print("SUMMARY 3 — FULL-STRIP (7706 x 665, EVAL_STRIDE=1) 3-REGIME PARITY, NON-GAUSSIANITY, & TARGET CONTRAST TABLE")
    print("=" * 126)
    print(
        f"{'Method':<18s} | {'D-Sun |Δ|':>9s} | {'D-Sun W':>7s} | {'Sun-Shd |Δ|':>11s} | {'Sun-Shd W':>9s} | "
        f"{'Bnd P99.5':>9s} | {'Br P99.5/M':>10s} | {'%Sat0.2%':>8s} | {'Dirt P99.5':>10s} | {'Dirt P99.9':>10s}"
    )
    print("-" * 126)
    for k, st in stats_table.items():
        print(
            f"{k:<18s} | {st['d_sun_shift']:9.3f} | {st['d_sun_wass']:7.3f} | {st['sun_shd_shift']:11.3f} | {st['sun_shd_wass']:9.3f} | "
            f"{st['bnd_p995']:9.2f} | {st['brush_vol']:10.2f} | {st['sat_top02']:7.1f}% | {st['dirt_p995']:10.2f} | {st['dirt_p999']:10.2f}"
        )

    print("\n" + "=" * 126)
    print("SUMMARY 4 — FULL-STRIP NON-SATURATED ANOMALY CATALOG (A1–A8, EVAL_STRIDE=1)")
    print("=" * 126)
    print(
        f"{'ID':<3s} | {'Global (r,c)':<13s} | {'Zone':<12s} | {'Role':<23s} | {'Area':>5s} | "
        f"{'Z_B1bud':>7s} | {'Z_B1med':>7s} | {'Z_RX':>7s} | {'Z_PCA':>6s} | {'Vis/NDVI/SWIR':<16s} | {'MaxR':>5s}"
    )
    print("-" * 126)
    for item in catalog:
        vns = f"{item['vis_alb']:.2f}/{item['ndvi']:.2f}/{item['swir1650']:.2f}"
        print(
            f"{item['id']:<3s} | ({item['r']:4d}, {item['c']:3d})  | {item['zone']:<12s} | {item['role']:<23s} | {item['area_px']:5d} | "
            f"{item['z_b1_bud']:7.2f} | {item['z_b1_med']:7.2f} | {item['z_rx']:7.2f} | {item['z_pca']:6.2f} | {vns:<16s} | {item['max_refl']:5.2f}"
        )
    print("=" * 126)


if __name__ == "__main__":
    main()
