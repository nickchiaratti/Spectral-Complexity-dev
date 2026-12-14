"""
Standalone Panoramic Overview Generator: Fig 2 (W_in=13 + Unreliable GPS Reference)
===================================================================================
Regenerates the 7-row x 2-column full-strip panoramic comparison figure
(`fig2_fullstrip_maps_overview_w13_gps.png` and `.jpg` at 300 DPI) using:
  - W_in = 13 for `log10(V_raw_3em)` and all three 4-bar B1-Direct regimes
    (Regime A n_bar=7 |Omega|=28, Regime B budget |Omega|=36, Regime C fullbar |Omega|=92),
  - Existing full-strip RGB, `R_LRX_lit`, and `PCA_res_lit` from
    `archB1_3em_fullstrip_results.h5`,
  - Unreliable GPS reference targets from `GPS_GE18_Landmine_UXO_locations.xlsx`
    (projected via the exact HDF5 GeoTransform + stepC R4 alignment shift) overlaid
    across ALL 14 subplots, replacing all manual A1-A8 overlays.

If `B1_direct_nbar7` (W_in=13, Regime A, |Omega|=28) is not yet cached, computes
`Vol_omega_w13_nbar7` on the CUDA GPU using the exact verified 416-band mask stored
in `archB1_w13_fullstrip.h5`, reuses `maps/V_raw_3em_w13` as numerator, and caches
the result in a companion HDF5 file (`archB1_w13_nbar7_cache.h5`) without mutating
any existing `.h5` files.
"""

from __future__ import annotations

import math
import os
import re
import sys
import time
from pathlib import Path

# Prevent OpenMP duplicate-library abort and BLAS oversubscription on Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# Import PyTorch before h5py/matplotlib so CUDA & OpenMP initialize cleanly
import torch

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


# =============================================================================
# TOP-OF-FILE CONFIGURATION & TOGGLES
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "archB1_3em_outputs"

RAW_HYSPEX_H5 = Path(
    r"C:\satelliteImagery\hyspex\20250910_GE18\dual\HySpex_Ortho_Stack_10092025_ge18_1cm_3_01.h5"
)
FULLSTRIP_REF_H5 = OUT_DIR / "archB1_3em_fullstrip_results.h5"
W13_FULLSTRIP_H5 = OUT_DIR / "archB1_w13_fullstrip.h5"
W13_NBAR7_CACHE_H5 = OUT_DIR / "archB1_w13_nbar7_cache.h5"
GPS_XLSX_PATH = Path(r"C:\satelliteImagery\ground_truth\GPS_GE18_Landmine_UXO_locations.xlsx")

OUT_PNG = OUT_DIR / "fig2_fullstrip_maps_overview_w13_gps.png"
OUT_JPG = OUT_DIR / "fig2_fullstrip_maps_overview_w13_gps.jpg"

# User-configurable overlay toggles
INCLUDE_REGION_CORNERS = False   # Exclude Region_Corner markers by default
LABEL_ALL_ROWS = False           # Place compact labels on Row 1 (RGB) only by default

# Physical / algorithmic constants matching archB1_w13_fullstrip.h5
W_IN_13 = 13
T_GUARD = 5
N_STAR = 5
N_BAR_REGIME_A = 7
MIN_VALID_FRAC_OMEGA = 0.85
B1_EPS = 1e-30
CHUNK_EVAL_ROWS = 1600
MAX_HALO_W13 = ((W_IN_13 + 2 * T_GUARD + 2) + 1) // 2 + 2  # 15 px (> max bar offset g=12)

# Dirt-brush transition boundaries (1 cm GSD -> meters = row * 0.01)
DIRT_R_NORTH = 1950
DIRT_R_SOUTH = 3080

# Exact stepC R4 median alignment shift (dr = gps_r - ver_r, dc = gps_c - ver_c)
# Applied as: H5_r_shifted = H5_r_unshifted - R4_SHIFT_DR, H5_c_shifted = H5_c_unshifted - R4_SHIFT_DC
R4_SHIFT_DR = -3.60
R4_SHIFT_DC = -0.60

# Distinct hollow marker styles per GPS category (edge color, marker shape, legend label)
CATEGORY_ORDER = (
    "PFM1_Green",
    "PFM1_Brown",
    "R4_Large_UXO",
    "False_Alarm_Object",
    "Cal_Panel",
    "Region_Corner",
)
CATEGORY_STYLE: dict[str, tuple[str, str, str]] = {
    "PFM1_Green": ("#00FF66", "o", "PFM1 Green"),
    "PFM1_Brown": ("#FF9100", "^", "PFM1 Brown"),
    "R4_Large_UXO": ("#00E5FF", "s", "R4 Large UXO"),
    "False_Alarm_Object": ("#FF2A6D", "p", "False Alarm Object"),
    "Cal_Panel": ("#FFFFFF", "D", "Cal Panel"),
    "Region_Corner": ("#CFD8DC", "v", "Region Corner"),
}

R4_LARGE_UXO_LABELS = frozenset({
    "R4_Green_mine",
    "R4_PMN",
    "R4_MON-50",
    "R4_Projectile_Head",
    "R4_Black_Tube",
})


# =============================================================================
# 1. VERIFIED W_in=13 4-BAR STENCIL & CUDA GPU Vol_5^{3EM} KERNEL
# =============================================================================
def build_4bar_stencil(w_in: int, n_bar: int, t_guard: int = T_GUARD) -> tuple[np.ndarray, np.ndarray]:
    """Build 1-px-thick 4-bar annulus Omega offsets around W_in with guard t_guard."""
    if w_in % 2 != 1:
        raise ValueError(f"W_in must be odd, got {w_in}")
    L = w_in + 2 * t_guard
    h = (L - 1) // 2
    g = (w_in + 2 * t_guard + 1) // 2  # 12 for W_in=13, t_guard=5
    if n_bar < 2 or n_bar > L:
        raise ValueError(f"n_bar={n_bar} outside valid [2, L={L}] for W_in={w_in}")

    pos = np.unique(np.round(np.linspace(-h, h, n_bar)).astype(np.int64))
    if pos.size != n_bar:
        raise RuntimeError(f"Duplicate bar positions generated for W_in={w_in}, n_bar={n_bar}")

    drs = np.concatenate([
        np.full(n_bar, -g, dtype=np.int64),
        np.full(n_bar, +g, dtype=np.int64),
        pos,
        pos,
    ])
    dcs = np.concatenate([
        pos,
        pos,
        np.full(n_bar, -g, dtype=np.int64),
        np.full(n_bar, +g, dtype=np.int64),
    ])
    return drs, dcs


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
    Verified batched CUDA GPU kernel for Vol_5^{3EM}(S) without h_cutoff
    (exact match to run_archB1_3em_fullstrip.py / stepA_fullstrip_w13_and_target_audit.py).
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


def compute_or_load_w13_nbar7(
    v_raw_w13: np.ndarray,
    ref_valid_u8: np.ndarray,
    keep_band: np.ndarray,
    geotransform: np.ndarray,
) -> np.ndarray:
    """
    Load `maps/B1_w13_nbar7` from companion cache `archB1_w13_nbar7_cache.h5` if present
    and verified; otherwise compute `Vol_omega_w13_nbar7` (W_in=13, t_guard=5, n_bar=7,
    |Omega|=28, EVAL_STRIDE=1) on CUDA GPU using the exact retained band mask from
    `archB1_w13_fullstrip.h5`, divide `V_raw_3em_w13` by `(Vol_omega + B1_EPS)`, and
    persist to the companion cache file without mutating existing HDF5 files.
    """
    full_h, full_w = v_raw_w13.shape
    n_bands = int(keep_band.sum())

    if W13_NBAR7_CACHE_H5.exists():
        with h5py.File(W13_NBAR7_CACHE_H5, "r") as hf:
            if (
                "maps/B1_w13_nbar7" in hf
                and hf["maps/B1_w13_nbar7"].shape == (full_h, full_w)
                and int(hf.attrs.get("n_bands_retained", -1)) == n_bands
                and int(hf.attrs.get("W_in", -1)) == W_IN_13
                and int(hf.attrs.get("n_bar", -1)) == N_BAR_REGIME_A
            ):
                print(f"[Cache Hit] Loading B1_w13_nbar7 from {W13_NBAR7_CACHE_H5}")
                return hf["maps/B1_w13_nbar7"][:].astype(np.float32, copy=False)

    if not RAW_HYSPEX_H5.exists():
        raise FileNotFoundError(f"Raw HySpex HDF5 required to compute B1_w13_nbar7 not found: {RAW_HYSPEX_H5}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to compute full-strip B1_w13_nbar7 (EVAL_STRIDE=1).")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_properties(device).name
    print(f"[GPU Compute] Computing B1_w13_nbar7 (W_in={W_IN_13}, t_guard={T_GUARD}, n_bar={N_BAR_REGIME_A}, |Omega|=28, {n_bands} bands) on {gpu_name}")

    dr_om, dc_om = build_4bar_stencil(W_IN_13, N_BAR_REGIME_A, t_guard=T_GUARD)
    if int(dr_om.size) != 28:
        raise AssertionError(f"Expected |Omega|=28 for n_bar=7, got {dr_om.size}")
    dr_t = torch.from_numpy(dr_om).to(device=device, dtype=torch.long)
    dc_t = torch.from_numpy(dc_om).to(device=device, dtype=torch.long)

    with h5py.File(RAW_HYSPEX_H5, "r") as hf_raw:
        sr = hf_raw["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        if sr.shape[2:] != (full_h, full_w) or sr.shape[1] != keep_band.size:
            raise ValueError(
                f"Raw cube shape {sr.shape} incompatible with ({keep_band.size}, {full_h}, {full_w})"
            )
        fillvalue = float(sr.fillvalue)

    inv_sqrt_b = np.float32(1.0 / math.sqrt(float(n_bands)))
    vol_omega_nbar7 = np.full((full_h, full_w), np.nan, dtype=np.float32)
    valid_check = np.zeros((full_h, full_w), dtype=np.uint8)

    chunks = []
    for ev_r0 in range(0, full_h, CHUNK_EVAL_ROWS):
        ev_r1 = min(full_h, ev_r0 + CHUNK_EVAL_ROWS)
        ld_r0 = max(0, ev_r0 - MAX_HALO_W13)
        ld_r1 = min(full_h, ev_r1 + MAX_HALO_W13)
        chunks.append((ld_r0, ld_r1, ev_r0, ev_r1))

    t_load = 0.0
    t_gpu = 0.0
    t_sweep0 = time.perf_counter()

    for ci, (ld_r0, ld_r1, ev_r0, ev_r1) in enumerate(chunks, start=1):
        t0 = time.perf_counter()
        with h5py.File(RAW_HYSPEX_H5, "r") as hf_raw:
            raw = hf_raw["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"][0, :, ld_r0:ld_r1, 0:full_w]
        cube_u = np.ascontiguousarray(raw[keep_band], dtype=np.float32)
        del raw
        v_px = np.all(np.isfinite(cube_u) & (cube_u != fillvalue) & (cube_u >= 0.0), axis=0)
        cube_s = np.where(v_px[None, :, :], cube_u * inv_sqrt_b, np.float32(0.0))
        del cube_u
        t_load += time.perf_counter() - t0

        sl_l0 = ev_r0 - ld_r0
        sl_l1 = ev_r1 - ld_r0
        v_ev = v_px[sl_l0:sl_l1]
        valid_check[ev_r0:ev_r1] = v_ev.astype(np.uint8)

        cube_pad = np.pad(
            cube_s,
            ((0, 0), (MAX_HALO_W13, MAX_HALO_W13), (MAX_HALO_W13, MAX_HALO_W13)),
            mode="constant",
            constant_values=0.0,
        )
        valid_pad = np.pad(
            v_px,
            ((MAX_HALO_W13, MAX_HALO_W13), (MAX_HALO_W13, MAX_HALO_W13)),
            mode="constant",
            constant_values=False,
        )
        del cube_s

        cube_t = torch.from_numpy(cube_pad).to(device)
        valid_t = torch.from_numpy(valid_pad).to(device)
        del cube_pad, valid_pad

        ev_rr, ev_cc = np.where(v_ev)
        r_pad_t = torch.from_numpy(ev_rr + sl_l0 + MAX_HALO_W13).to(device=device, dtype=torch.long)
        c_pad_t = torch.from_numpy(ev_cc + MAX_HALO_W13).to(device=device, dtype=torch.long)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        vom = gpu_vol3em_stencil(cube_t, valid_t, r_pad_t, c_pad_t, dr_t, dc_t, MIN_VALID_FRAC_OMEGA)
        torch.cuda.synchronize()
        t_gpu += time.perf_counter() - t0

        vol_omega_nbar7[ev_rr + ev_r0, ev_cc] = vom.to(torch.float32).cpu().numpy()
        del vom, cube_t, valid_t
        torch.cuda.empty_cache()

        print(
            f"  [Chunk {ci}/{len(chunks)}] rows {ev_r0:4d}:{ev_r1:4d} "
            f"({len(ev_rr):6d} valid px) | elapsed={time.perf_counter() - t_sweep0:5.1f}s"
        )

    if not np.array_equal(valid_check, ref_valid_u8):
        diff_cnt = int(np.sum(valid_check != ref_valid_u8))
        raise RuntimeError(f"Valid mask mismatch vs reference HDF5: {diff_cnt} differing pixels.")

    # Compute S_B1_direct = sqrt(V_raw_3em_w13 / (Vol_omega_w13_nbar7 + B1_EPS))
    vin64 = v_raw_w13.astype(np.float64)
    vom64 = vol_omega_nbar7.astype(np.float64)
    valid_both = np.isfinite(vin64) & np.isfinite(vom64) & (vin64 >= 0.0) & (vom64 >= 0.0)
    b1_nbar7 = np.full((full_h, full_w), np.nan, dtype=np.float32)
    b1_nbar7[valid_both] = np.sqrt(vin64[valid_both] / (vom64[valid_both] + B1_EPS)).astype(np.float32)

    # Persist to companion cache file (strictly separate from existing .h5 files)
    W13_NBAR7_CACHE_H5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(W13_NBAR7_CACHE_H5, "w") as hf:
        hf.attrs["source_hdf5"] = str(RAW_HYSPEX_H5)
        hf.attrs["numerator_hdf5"] = str(W13_FULLSTRIP_H5)
        hf.attrs["W_in"] = int(W_IN_13)
        hf.attrs["t_guard_px"] = int(T_GUARD)
        hf.attrs["n_star"] = int(N_STAR)
        hf.attrs["n_bar"] = int(N_BAR_REGIME_A)
        hf.attrs["omega_cnt"] = int(dr_om.size)
        hf.attrs["eval_stride"] = 1
        hf.attrs["n_bands_retained"] = int(n_bands)
        hf.attrs["retained_band_mask"] = keep_band.astype(np.uint8)
        hf.attrs["b1_eps"] = float(B1_EPS)
        hf.attrs["GeoTransform"] = geotransform
        hf.attrs["runtime_load_h5_sec"] = float(t_load)
        hf.attrs["runtime_gpu_nbar7_sec"] = float(t_gpu)

        grp = hf.create_group("maps")
        chk_2d = (min(512, full_h), full_w)
        for name, arr in (("Vol_omega_w13_nbar7", vol_omega_nbar7), ("B1_w13_nbar7", b1_nbar7)):
            ds = grp.create_dataset(
                name, data=arr, dtype="float32", chunks=chk_2d, compression="gzip", compression_opts=4
            )
            ds.attrs["GeoTransform"] = geotransform

    print(
        f"[Cache Saved] {W13_NBAR7_CACHE_H5} ({W13_NBAR7_CACHE_H5.stat().st_size / (1024**2):.1f} MB) | "
        f"load={t_load:.1f}s, gpu={t_gpu:.1f}s"
    )
    return b1_nbar7


# =============================================================================
# 2. GPS EXCEL PARSING, PROJECTION, CLASSIFICATION & ORIENTATION CHECK
# =============================================================================
def utm_to_h5_rc(
    utm_northing: np.ndarray,
    utm_easting: np.ndarray,
    gt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact inverse GDAL GeoTransform (pixel-center convention, matching stepC)."""
    mat = np.array([[gt[1], gt[2]], [gt[4], gt[5]]], dtype=np.float64)
    if abs(float(np.linalg.det(mat))) < 1e-18:
        raise ValueError(f"Singular GeoTransform matrix: {gt}")
    inv_m = np.linalg.inv(mat)
    de = np.asarray(utm_easting, dtype=np.float64) - gt[0]
    dn = np.asarray(utm_northing, dtype=np.float64) - gt[3]
    col = inv_m[0, 0] * de + inv_m[0, 1] * dn - 0.5
    row = inv_m[1, 0] * de + inv_m[1, 1] * dn - 0.5
    return row, col


def classify_gps_label(label: str) -> str:
    """
    Unambiguous GPS label classification (fixing the stepC bug):
      1. Region_Corner      : contains '_corner_'
      2. Cal_Panel          : contains 'Ref_cal_panel'
      3. False_Alarm_Object : contains '_FP'
      4. R4_Large_UXO       : exact match in R4_LARGE_UXO_LABELS
      5. PFM1_Green         : matches r'_G\\d+'
      6. PFM1_Brown         : matches r'_B\\d+' (including grouped 'R3_B1;R3_B2;R3_B3')
    Raises ValueError if any labeled row does not match.
    """
    s = label.strip()
    sl = s.lower()
    if "_corner_" in sl:
        return "Region_Corner"
    if "ref_cal_panel" in sl:
        return "Cal_Panel"
    if "_fp" in sl:
        return "False_Alarm_Object"
    if s in R4_LARGE_UXO_LABELS:
        return "R4_Large_UXO"
    if re.search(r"_G\d+", s):
        return "PFM1_Green"
    if re.search(r"_B\d+", s):
        return "PFM1_Brown"
    raise ValueError(f"Unclassified GPS label encountered: {s!r}")


def shorten_gps_label(label: str) -> str:
    """Compact label text for clean non-overlapping Row 1 annotations."""
    s = label.strip()
    short_map = {
        "R4_Ref_cal_panel_80%_reflectance": "Cal80%",
        "R4_Ref_cal_panel_50%_reflectance": "Cal50%",
        "R4_Ref_cal_panel_20%_reflectance": "Cal20%",
        "R4_Green_mine": "GrnMine",
        "R4_PMN": "PMN",
        "R4_MON-50": "MON50",
        "R4_Projectile_Head": "ProjHd",
        "R4_Black_Tube": "BlkTube",
        "R3_B1;R3_B2;R3_B3": "R3_B1-3",
        "R3_FP_11_ROCX_Water_Bottle": "R3_FP11",
        "R1_corner_road_side": "R1_crn",
    }
    return short_map.get(s, s)


def load_and_filter_gps_targets(
    xlsx_path: Path,
    gt: np.ndarray,
    swath_w13: np.ndarray,
    include_region_corners: bool = INCLUDE_REGION_CORNERS,
) -> pd.DataFrame:
    """
    Read GPS_GE18_Landmine_UXO_locations.xlsx (header=None, 167 rows), drop blank/NaN
    labels (28 repeat shots), classify categories, project to shifted H5 (r, c), filter
    to in-swath (`swath_eroded_w13`, unshifted OR shifted matching stepC), and verify
    coordinate orientation against known R4 reference targets.
    """
    if not xlsx_path.exists():
        raise FileNotFoundError(f"GPS Excel file not found: {xlsx_path}")

    df_raw = pd.read_excel(xlsx_path, sheet_name="Sheet1", header=None)
    if df_raw.shape[1] < 11:
        raise ValueError(f"Expected >= 11 columns in Sheet1, got {df_raw.shape}")

    df = pd.DataFrame({
        "pt_id": df_raw.iloc[:, 0],
        "UTM_Northing": df_raw.iloc[:, 1],
        "UTM_Easting": df_raw.iloc[:, 2],
        "label": df_raw.iloc[:, 9],
        "notes": df_raw.iloc[:, 10],
    })
    n_total = len(df)
    df = df[df["label"].notna()].copy()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[df["label"] != ""].copy().reset_index(drop=True)
    n_dropped = n_total - len(df)
    print(f"[GPS] Loaded {n_total} rows, dropped {n_dropped} blank/NaN repeat shots -> {len(df)} labeled rows.")

    df["UTM_Northing"] = pd.to_numeric(df["UTM_Northing"], errors="raise").astype(np.float64)
    df["UTM_Easting"] = pd.to_numeric(df["UTM_Easting"], errors="raise").astype(np.float64)
    df["category"] = [classify_gps_label(s) for s in df["label"]]
    df["short_label"] = [shorten_gps_label(s) for s in df["label"]]

    h5_r, h5_c = utm_to_h5_rc(df["UTM_Northing"].to_numpy(), df["UTM_Easting"].to_numpy(), gt)
    df["H5_r_unshifted"] = h5_r
    df["H5_c_unshifted"] = h5_c
    df["H5_r_shifted"] = h5_r - R4_SHIFT_DR
    df["H5_c_shifted"] = h5_c - R4_SHIFT_DC
    df["x_m"] = df["H5_r_shifted"] / 100.0
    df["y_m"] = df["H5_c_shifted"] / 100.0  # Cross-track meters, 0 at top, 6.65 at bottom (NOT User_y)

    H, W = swath_w13.shape
    in_unsh = np.zeros(len(df), dtype=bool)
    in_sh = np.zeros(len(df), dtype=bool)
    for i, row in df.iterrows():
        ur_i, uc_i = int(round(row["H5_r_unshifted"])), int(round(row["H5_c_unshifted"]))
        sr_i, sc_i = int(round(row["H5_r_shifted"])), int(round(row["H5_c_shifted"]))
        in_unsh[i] = (0 <= ur_i < H) and (0 <= uc_i < W) and bool(swath_w13[ur_i, uc_i])
        in_sh[i] = (0 <= sr_i < H) and (0 <= sc_i < W) and bool(swath_w13[sr_i, sc_i])

    df["in_swath"] = in_unsh | in_sh
    in_df = df[df["in_swath"]].copy().reset_index(drop=True)

    # Orientation verification assertions (prevent any y-axis inversion)
    checks = [
        ("R4_Ref_cal_panel_80%_reflectance", 26.87, 2.04),
        ("R4_G8", 22.28, 5.41),
    ]
    print("[GPS Orientation Check] Verifying (x_m = H5_r_shifted/100, y_m = H5_c_shifted/100):")
    for ref_lbl, exp_x, exp_y in checks:
        sub = in_df[in_df["label"] == ref_lbl]
        if len(sub) != 1:
            raise AssertionError(f"Expected exactly 1 in-swath row for {ref_lbl!r}, found {len(sub)}")
        got_x = float(sub["x_m"].iloc[0])
        got_y = float(sub["y_m"].iloc[0])
        print(f"  {ref_lbl:<35s} -> ({got_x:.2f} m, {got_y:.2f} m) [expected ({exp_x:.2f} m, {exp_y:.2f} m)]")
        if abs(got_x - exp_x) > 0.05 or abs(got_y - exp_y) > 0.05:
            raise AssertionError(
                f"Coordinate orientation check FAILED for {ref_lbl}: "
                f"got ({got_x:.2f}, {got_y:.2f}), expected ({exp_x:.2f}, {exp_y:.2f})"
            )

    print("[GPS In-Swath Counts (All Categories)]:", in_df["category"].value_counts().to_dict())
    if not include_region_corners:
        n_crn = int((in_df["category"] == "Region_Corner").sum())
        in_df = in_df[in_df["category"] != "Region_Corner"].copy().reset_index(drop=True)
        print(f"[GPS] Excluded {n_crn} Region_Corner point(s) (INCLUDE_REGION_CORNERS=False) -> {len(in_df)} targets overlaid.")
    else:
        print(f"[GPS] Including Region_Corner points (INCLUDE_REGION_CORNERS=True) -> {len(in_df)} targets overlaid.")

    return in_df


# =============================================================================
# 3. COMPACT NON-OVERLAPPING LABEL PLACEMENT HELPER
# =============================================================================
def _compute_label_offsets(seg_df: pd.DataFrame, x_lo: float, x_hi: float, y_max: float) -> list[tuple[float, float, str, str]]:
    """
    Deterministic lightweight greedy offset assignment in data coordinates (m) so
    compact labels on Row 1 (RGB) stay readable even in dense R4 / R3 clusters.
    Returns list of (tx, ty, ha, va) aligned with seg_df row order.
    """
    # Candidate (dx_m, dy_m, ha, va) offsets around each marker
    candidates = [
        (0.32, -0.30, "left", "bottom"),
        (0.32, +0.34, "left", "top"),
        (-0.32, -0.30, "right", "bottom"),
        (-0.32, +0.34, "right", "top"),
        (0.00, -0.48, "center", "bottom"),
        (0.00, +0.52, "center", "top"),
        (0.65, -0.58, "left", "bottom"),
        (-0.65, -0.58, "right", "bottom"),
        (0.65, +0.62, "left", "top"),
        (-0.65, +0.62, "right", "top"),
    ]
    placed_boxes: list[tuple[float, float, float, float]] = []
    # Keep track of marker positions so text avoids sitting on top of another marker
    pts = list(zip(seg_df["x_m"].to_numpy(), seg_df["y_m"].to_numpy()))
    out: list[tuple[float, float, str, str]] = []

    for idx_i, (_, row) in enumerate(seg_df.iterrows()):
        xm, ym = float(row["x_m"]), float(row["y_m"])
        lbl = str(row["short_label"])
        box_w = max(0.95, 0.24 * len(lbl))
        box_h = 0.50

        best_choice = None
        best_pen = float("inf")
        for dx, dy, ha, va in candidates:
            tx = xm + dx
            ty = ym + dy
            if ha == "left":
                bx0, bx1 = tx, tx + box_w
            elif ha == "right":
                bx0, bx1 = tx - box_w, tx
            else:
                bx0, bx1 = tx - 0.5 * box_w, tx + 0.5 * box_w

            if va == "bottom":
                by0, by1 = ty - box_h, ty
            else:
                by0, by1 = ty, ty + box_h

            # Penalty for leaving axes bounds
            pen = 0.0
            if bx0 < x_lo + 0.15 or bx1 > x_hi - 0.15:
                pen += 100.0
            if by0 < 0.12 or by1 > y_max - 0.12:
                pen += 100.0

            # Penalty for overlapping previously placed label boxes
            for px0, px1, py0, py1 in placed_boxes:
                ox = max(0.0, min(bx1, px1) - max(bx0, px0))
                oy = max(0.0, min(by1, py1) - max(by0, py0))
                if ox > 0.0 and oy > 0.0:
                    pen += 25.0 + 40.0 * (ox * oy)

            # Penalty for covering any other marker
            for j, (ox_m, oy_m) in enumerate(pts):
                if j == idx_i:
                    continue
                if (bx0 - 0.18) <= ox_m <= (bx1 + 0.18) and (by0 - 0.18) <= oy_m <= (by1 + 0.18):
                    pen += 15.0

            # Slight preference for closer candidates
            pen += 0.3 * math.hypot(dx, dy)

            if pen < best_pen:
                best_pen = pen
                best_choice = (tx, ty, ha, va, (bx0, bx1, by0, by1))

        tx, ty, ha, va, box = best_choice
        placed_boxes.append(box)
        out.append((tx, ty, ha, va))

    return out


# =============================================================================
# 4. MAIN 7x2 PANORAMIC FIGURE PLOTTING
# =============================================================================
def plot_fig2_w13_gps_overview(
    rgb_u8: np.ndarray,
    maps: dict[str, np.ndarray],
    gps_df: pd.DataFrame,
    out_png: Path,
    out_jpg: Path,
) -> None:
    """
    Generate the 7-row x 2-column panoramic comparison figure matching
    `fig2_fullstrip_maps_overview.jpg` layout, with W_in=13 maps and
    unreliable GPS reference markers overlaid across ALL 14 subplots.
    """
    H, W, _ = rgb_u8.shape
    mid_r = H // 2  # 3853 (~38.53 m)
    y_max_m = W * 0.01

    channels = [
        ("True-Color RGB + Ground Truth Overlay", None, None),
        ("log10(V_raw_3em) [W_in=13]", maps["log10_V_raw_w13"], "log10(Vol)"),
        ("B1_direct_nbar7 [Regime A, W_in=13, |Ω|=28]", maps["B1_w13_nbar7"], "S_B1"),
        ("B1_direct_budget [Regime B, W_in=13, |Ω|=36]", maps["B1_w13_budget"], "S_B1"),
        ("Spectral Complexity Annular Normalized [W_in=13, |Ω|=92]", maps["B1_w13_fullbar"], "S_B1"),
        ("Recursive Local Reed-Xiaoli [3×3 / 25×25 / 49×49, M=456]", maps["R_LRX_lit"], "Mahal²"),
        ("Local-PCA [3×3 / 25×25 / 49×49, K=4]", maps["PCA_res_lit"], "PCA_res"),
    ]

    fig, axes = plt.subplots(7, 2, figsize=(19.2, 16.4), constrained_layout=True)
    # Reserve top margin cleanly for suptitle + single shared horizontal legend above Row 1
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.935))

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#141414")

    # Global [2, 98] percentile color bounds across the entire 77.1 m strip
    vbounds: dict[int, tuple[float, float]] = {}
    for _, arr, _ in channels:
        if arr is not None:
            fin = arr[np.isfinite(arr)]
            vbounds[id(arr)] = tuple(np.percentile(fin, [2.0, 98.0]))

    segments = [
        (0, mid_r, "North Brush + Central Dirt + Near South (0.0 – 38.5 m)"),
        (mid_r, H, "Mid & Deep South Brush Extension (38.5 – 77.1 m)"),
    ]

    # Precompute segment subsets & non-overlapping label positions once per column
    seg_gps: list[pd.DataFrame] = []
    seg_lbl_pos: list[list[tuple[float, float, str, str]]] = []
    for r0, r1, _ in segments:
        x_lo, x_hi = r0 * 0.01, r1 * 0.01
        sub = gps_df[(gps_df["x_m"] >= x_lo) & (gps_df["x_m"] < x_hi)].copy().reset_index(drop=True)
        seg_gps.append(sub)
        seg_lbl_pos.append(_compute_label_offsets(sub, x_lo, x_hi, y_max_m))

    marker_outline = [pe.withStroke(linewidth=2.5, foreground="black", alpha=0.88)]
    text_outline = [pe.withStroke(linewidth=1.6, foreground="black", alpha=0.90)]

    for col_j, (r0, r1, seg_title) in enumerate(segments):
        ext = [r0 * 0.01, r1 * 0.01, y_max_m, 0.0]
        sub_gps = seg_gps[col_j]
        lbl_pos = seg_lbl_pos[col_j]

        for row_i, (ch_title, arr, clbl) in enumerate(channels):
            ax = axes[row_i, col_j]
            if arr is None:
                ax.imshow(np.transpose(rgb_u8[r0:r1], (1, 0, 2)), extent=ext, aspect="auto")
            else:
                vmin, vmax = vbounds[id(arr)]
                im = ax.imshow(
                    arr[r0:r1].T,
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    extent=ext,
                    aspect="auto",
                    interpolation="nearest",
                )
                if col_j == 1:
                    cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.01)
                    cbar.set_label(clbl, fontsize=7.8)
                    cbar.ax.tick_params(labelsize=7.0)

            # Dirt-zone vertical cyan dashed boundary lines in left column
            if col_j == 0:
                ax.axvline(DIRT_R_NORTH * 0.01, color="cyan", lw=1.0, ls="--", alpha=0.8)
                ax.axvline(DIRT_R_SOUTH * 0.01, color="cyan", lw=1.0, ls="--", alpha=0.8)

            # Overlay ALL in-swath GPS targets on ALL 14 subplots (hollow markers + thin dark stroke)
            for cat in CATEGORY_ORDER:
                cat_sub = sub_gps[sub_gps["category"] == cat]
                if len(cat_sub) == 0:
                    continue
                edge_clr, mk, _ = CATEGORY_STYLE[cat]
                sc = ax.scatter(
                    cat_sub["x_m"].to_numpy(),
                    cat_sub["y_m"].to_numpy(),
                    s=54 if row_i == 0 else 44,
                    marker=mk,
                    facecolors="none",
                    edgecolors=edge_clr,
                    linewidths=1.45 if row_i == 0 else 1.25,
                    zorder=6,
                )
                sc.set_path_effects(marker_outline)

            # Compact non-overlapping short labels on Row 1 (or all rows if LABEL_ALL_ROWS=True)
            if row_i == 0 or LABEL_ALL_ROWS:
                for idx_pt, (_, grow) in enumerate(sub_gps.iterrows()):
                    edge_clr, _, _ = CATEGORY_STYLE[grow["category"]]
                    tx, ty, ha, va = lbl_pos[idx_pt]
                    ax.text(
                        tx,
                        ty,
                        grow["short_label"],
                        color=edge_clr,
                        fontsize=6.4,
                        fontweight="bold",
                        ha=ha,
                        va=va,
                        path_effects=text_outline,
                        zorder=7,
                    )

            ttl = f"{ch_title} — {seg_title}" if row_i == 0 else ch_title
            ax.set_title(ttl, fontsize=9.0, fontweight="bold", loc="left")
            if col_j == 0:
                ax.set_ylabel("Cross (m)", fontsize=7.8)
            ax.tick_params(labelsize=7.5)
            if row_i == 6:
                ax.set_xlabel("Along-track distance (m)", fontsize=9.0)

    # Single shared horizontal legend cleanly above Row 1 (below suptitle)
    cat_counts = gps_df["category"].value_counts().to_dict()
    legend_handles: list[Line2D] = []
    for cat in CATEGORY_ORDER:
        cnt = int(cat_counts.get(cat, 0))
        if cnt == 0:
            continue
        edge_clr, mk, pretty = CATEGORY_STYLE[cat]
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker=mk,
                color="none",
                markerfacecolor="none",
                markeredgecolor=edge_clr,
                markeredgewidth=1.6,
                markersize=7.2,
                label=f"{pretty} (n={cnt})",
            )
        )

    leg = fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.968),
        ncol=len(legend_handles),
        frameon=True,
        facecolor="white",
        edgecolor="#555555",
        labelcolor="black",
        fontsize=8.3,
        title_fontsize=8.4,
    )
    leg.get_title().set_color("#FFD54F")
    leg.get_title().set_fontweight("bold")

    fig.suptitle(
        "Full-Strip 1 cm GSD (EVAL_STRIDE = 1, 7706 × 665) Panoramic Comparison: "
        "Raw 3EM Volume & 4-Bar B1-Direct (W_in=13), R_LRX_lit, & PCA_res_lit — Unreliable GPS Reference Overlay",
        fontsize=12.4,
        fontweight="bold",
        y=0.994,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0)
    #fig.savefig(out_jpg, dpi=300, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"[Saved] {out_png} ({out_png.stat().st_size / (1024**2):.2f} MB)")
    #print(f"[Saved] {out_jpg} ({out_jpg.stat().st_size / (1024**2):.2f} MB)")


# =============================================================================
# 5. MAIN ENTRY POINT
# =============================================================================
def main() -> None:
    t0 = time.perf_counter()
    for req in (FULLSTRIP_REF_H5, W13_FULLSTRIP_H5, GPS_XLSX_PATH):
        if not req.exists():
            raise FileNotFoundError(f"Required read-only input not found: {req}")

    print("=" * 104)
    print("Fig 2 Full-Strip Panoramic Overview (W_in=13 + Ground truth Overlay)")
    print("=" * 104)

    # 1. Load precomputed maps strictly read-only
    with h5py.File(FULLSTRIP_REF_H5, "r") as hf_ref:
        rgb_u8 = hf_ref["masks/truecolor_rgb"][:]
        ref_valid_u8 = hf_ref["masks/valid_mask"][:]
        r_lrx_lit = hf_ref["maps/R_LRX_lit"][:]
        pca_res_lit = hf_ref["maps/PCA_res_lit"][:]

    with h5py.File(W13_FULLSTRIP_H5, "r") as hf13:
        v_raw_w13 = hf13["maps/V_raw_3em_w13"][:]
        b1_w13_budget = hf13["maps/B1_w13_budget"][:]
        b1_w13_fullbar = hf13["maps/B1_w13_fullbar"][:]
        swath_w13 = hf13["masks/swath_eroded_w13"][:] == 1
        keep_band = np.asarray(hf13.attrs["retained_band_mask"], dtype=bool)
        geotransform = np.asarray(hf13.attrs["GeoTransform"], dtype=np.float64).ravel()

    # Transform linear V_raw_3em_w13 -> log10(V_raw_3em) matching run_archB1_3em_fullstrip.py
    log10_v_raw_w13 = np.where(
        np.isfinite(v_raw_w13) & (v_raw_w13 > 0.0),
        np.log10(np.maximum(v_raw_w13, 1e-30)),
        np.nan,
    ).astype(np.float32)

    # 2. Compute or load B1_direct_nbar7 at W_in=13 (Regime A, |Omega|=28)
    b1_w13_nbar7 = compute_or_load_w13_nbar7(v_raw_w13, ref_valid_u8, keep_band, geotransform)

    # 3. Parse, classify, project, filter, and orientation-check GPS reference points
    gps_df = load_and_filter_gps_targets(
        GPS_XLSX_PATH, geotransform, swath_w13, include_region_corners=INCLUDE_REGION_CORNERS
    )

    # 4. Render 7x2 panoramic overview figure (300 DPI PNG + JPG)
    maps = {
        "log10_V_raw_w13": log10_v_raw_w13,
        "B1_w13_nbar7": b1_w13_nbar7,
        "B1_w13_budget": b1_w13_budget,
        "B1_w13_fullbar": b1_w13_fullbar,
        "R_LRX_lit": r_lrx_lit,
        "PCA_res_lit": pca_res_lit,
    }
    plot_fig2_w13_gps_overview(rgb_u8, maps, gps_df, OUT_PNG, OUT_JPG)
    print(f"[Done] Total elapsed time: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
