"""
Full-Strip Architecture C Per-Pixel ROC & Cluster FROC Benchmark (319-Band HySpex)
==================================================================================
GPU-accelerated (EVAL_STRIDE = 1, 7,706 x 665 @ 1 cm GSD) full-strip evaluation of
the two winning half-step-offset staggered Architecture C designs:
  1. `ArchC_g7_dD24_n8` : C2_stag (g=7, T=8, L=12, W_out=49, |Omega|=224, |U|=233, n*=8)
  2. `ArchC_g8_dD14_n5` : C2_stag (g=8, T=9, L=7,  W_out=39, |Omega|=100, |U|=109, n*=5)
  (Optional `--include-c0` flag appends `C0_sq1px` |Omega|=104, n*=5; off by default.)

Benchmarked apples-to-apples against precomputed 319-band read-only baselines
(`R_LRX_lit`, `PCA_res_lit`, `B1_w13_raw`) on the exact common valid H0 intersection
using exact raw upper-tail exceedance P_FA(tau) = mean(H0 >= tau) (immune to bg_IQR=0
floor collapse), 8-connected + 15 px NMS cluster FROC (FA/m^2), floor-safe 3-regime
parity, and vegetation-glint audit.

Outputs saved under:
    spectral_complexity_tests/annular_volume/archC_methodology/fullstrip_roc/
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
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
from scipy.stats import wasserstein_distance

ARCHC_DIR = Path(__file__).resolve().parent
ANNULAR_DIR = ARCHC_DIR.parent
for _p in (ARCHC_DIR, ANNULAR_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hyspex_band_mask import write_band_mask_attrs
from standard_baselines_319b import (
    DEFAULT_OUT_H5 as STANDARD_BASELINES_H5,
    load_standard_baselines,
)
from run_archB1_3em_fullstrip import (
    B1_EPS,
    CHUNK_EVAL_ROWS,
    DIRT_R_NORTH,
    DIRT_R_SOUTH,
    H5_PATH as VERIFIED_RAW_H5_PATH,
    build_dense_square_stencil,
    inspect_h5_metadata,
    load_rows_scaled,
)
from stepA_fullstrip_w13_and_target_audit import (
    EXISTING_FULLSTRIP_H5,
    OUT_W13_H5,
    TeeLogger,
    build_object_registry,
)
from stepB_fullstrip_roc_and_test_lead_package import (
    MIN_AREA_RAW_PX,
    NMS_RADIUS_PX,
    P12_EXCL_HALF_PX,
    P3_H5_BOX,
    VEG_GLINT_NDVI_THRESH,
    build_cohorts_and_masks,
    compute_exact_pauc,
    extract_unknown_clusters_at_threshold,
)
from eval_archC_c2_2d_sparsity_depth_sweep import (
    _assert_8fold_symmetry,
    build_archc_offsets,
    build_c2_staggered_stencil,
    gpu_vol3em_stencil_multi_nstar,
)


# =============================================================================
# TOP-OF-FILE CONFIGURATION, PATHS & ARCHITECTURE C WINNING DESIGNS
# =============================================================================
RAW_H5_PATH: Path = VERIFIED_RAW_H5_PATH
REF_FULLSTRIP_H5: Path = EXISTING_FULLSTRIP_H5
REF_W13_H5: Path = OUT_W13_H5

OUT_DIR: Path = ARCHC_DIR / "fullstrip_roc"
CACHE_H5: Path = OUT_DIR / "archC_fullstrip_319b.h5"
OUT_LOG_TXT: Path = OUT_DIR / "archC_fullstrip_roc_summary.txt"

W_IN: int = 3
W_GUARD: int = 25
R_GUARD: int = (W_GUARD - 1) // 2                # 12
MIN_OMEGA_VALID_FRAC: float = 0.75               # >= 75% valid Omega pixels (and >= n*)
ARCHC_EPS: float = B1_EPS                        # 1e-30 underflow-only guard
ACTIVE_BG_THRESH: float = 1.001
PX_AREA_M2: float = 1e-4                         # 1 cm GSD = 0.01 m x 0.01 m

# Two selected winning staggered Architecture C designs (excluding rapid-cueing comp8)
ARCHC_DESIGNS: dict[str, dict] = {
    "ArchC_g7_dD24_n8": {
        "label": "ArchC g7 ΔD24 n*=8",
        "kind": "C2_stag",
        "gap": 7,
        "n_layers": 12,
        "n_star": 8,
        "expected_omega": 224,
        "expected_w_out": 49,
    },
    "ArchC_g8_dD14_n5": {
        "label": "ArchC g8 ΔD14 n*=5",
        "kind": "C2_stag",
        "gap": 8,
        "n_layers": 7,
        "n_star": 5,
        "expected_omega": 100,
        "expected_w_out": 39,
    },
}
C0_OPTIONAL_DESIGN: dict = {
    "label": "ArchC C0 sq1px n*=5",
    "kind": "C0_sq1px",
    "gap": 0,
    "n_layers": 1,
    "n_star": 5,
    "expected_omega": 104,
    "expected_w_out": 27,
}

DET_STYLES: dict[str, dict] = {
    "ArchC_g7_dD24_n8": {"color": "#1D4E89", "ls": "-", "lw": 2.1, "label": "ArchC g7 ΔD24 n*=8"},
    "ArchC_g8_dD14_n5": {"color": "#008080", "ls": "-", "lw": 2.0, "label": "ArchC g8 ΔD14 n*=5"},
    "ArchC_C0_sq1px_n5": {"color": "#6B46C1", "ls": "-.", "lw": 1.7, "label": "ArchC C0 sq1px n*=5"},
    "LRX_std": {"color": "#D63B3B", "ls": "-", "lw": 1.9, "label": "LRX_std (319b)"},
    "PCA_res_std": {"color": "#2D3748", "ls": "-", "lw": 1.8, "label": "PCA_res_std (319b)"},
    "B1_w13_raw": {"color": "#63B3ED", "ls": "--", "lw": 1.6, "label": "B1_w13_raw (tile ref)"},
}


# =============================================================================
# 1. STENCIL VERIFICATION & FULL-STRIP GPU INFERENCE (ROW-CHUNKED STREAMING)
# =============================================================================
def build_and_verify_designs(include_c0: bool = False) -> dict[str, dict]:
    """Build and fail-fast verify exact offsets, 8-fold symmetry, and counts for selected designs."""
    dr_in, dc_in = build_dense_square_stencil(W_IN)
    in_set = set(zip(dr_in.tolist(), dc_in.tolist()))
    if len(in_set) != 9:
        raise AssertionError("W_in = 3x3 must contain exactly 9 pixels.")

    spec_list = dict(ARCHC_DESIGNS)
    if include_c0:
        spec_list["ArchC_C0_sq1px_n5"] = C0_OPTIONAL_DESIGN

    verified: dict[str, dict] = {}
    for name, cfg in spec_list.items():
        if cfg["kind"] == "C2_stag":
            dr_om, dc_om = build_c2_staggered_stencil(cfg["gap"], cfg["n_layers"])
        elif cfg["kind"] == "C0_sq1px":
            dr_om, dc_om, _ = build_archc_offsets("C0", W_GUARD)
        else:
            raise ValueError(f"Unsupported design kind '{cfg['kind']}'")

        om_set = set(zip(dr_om.tolist(), dc_om.tolist()))
        _assert_8fold_symmetry(om_set, name)
        if not in_set.isdisjoint(om_set):
            raise AssertionError(f"{name}: Omega overlaps W_in.")
        if not np.all(np.maximum(np.abs(dr_om), np.abs(dc_om)) > R_GUARD):
            raise AssertionError(f"{name}: Omega intrudes into W_guard={W_GUARD}.")
        if len(om_set) != cfg["expected_omega"]:
            raise AssertionError(f"{name}: expected |Omega|={cfg['expected_omega']}, got {len(om_set)}.")
        max_off = int(max(np.max(np.abs(dr_om)), np.max(np.abs(dc_om))))
        w_out = 2 * max_off + 1
        if w_out != cfg["expected_w_out"]:
            raise AssertionError(f"{name}: expected W_out={cfg['expected_w_out']}, got {w_out}.")

        dr_u = np.concatenate([dr_in, dr_om])
        dc_u = np.concatenate([dc_in, dc_om])
        verified[name] = {
            **cfg,
            "name": name,
            "n_omega": int(dr_om.size),
            "n_union": int(dr_u.size),
            "max_off": max_off,
            "w_out": w_out,
            "dr_in": dr_in,
            "dc_in": dc_in,
            "dr_om": dr_om,
            "dc_om": dc_om,
            "dr_u": dr_u,
            "dc_u": dc_u,
        }
    return verified


def compute_fullstrip_ndvi(h5_raw_path: Path, meta: dict) -> np.ndarray:
    """Compute full-strip NDVI from clean 660 nm (Red) and 800 nm (NIR) bands only (< 0.5 s)."""
    wl = meta["wl_kept"]
    keep_idx = np.flatnonzero(meta["keep_band"])
    b_red_raw = int(keep_idx[int(np.argmin(np.abs(wl - 660.0)))])
    b_nir_raw = int(keep_idx[int(np.argmin(np.abs(wl - 800.0)))])
    fv = float(meta["fillvalue"])

    with h5py.File(h5_raw_path, "r") as hf:
        sr = hf["HDFEOS/GRIDS/HYSPEX/Data Fields/surface_reflectance"]
        red = np.asarray(sr[0, b_red_raw, :, :], dtype=np.float32)
        nir = np.asarray(sr[0, b_nir_raw, :, :], dtype=np.float32)

    ok = np.isfinite(red) & np.isfinite(nir) & (red != fv) & (nir != fv) & (red >= 0.0) & (nir >= 0.0)
    ndvi = np.full(red.shape, np.nan, dtype=np.float32)
    denom = nir[ok] + red[ok]
    ndvi[ok] = np.where(denom > 1e-6, (nir[ok] - red[ok]) / np.maximum(denom, 1e-6), np.nan)
    return ndvi


def compute_or_load_archc_fullstrip(
    h5_raw_path: Path,
    meta: dict,
    designs: dict[str, dict],
    recompute: bool = False,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, float]]:
    """
    Load cached full-strip Architecture C maps & NDVI from `CACHE_H5` if all requested
    designs are present (unless `recompute=True`), otherwise execute row-chunked GPU
    streaming (EVAL_STRIDE = 1, r_max = 24 halo) and persist compressed HDF5.
    """
    full_h, full_w = int(meta["full_h"]), int(meta["full_w"])
    req_names = list(designs.keys())

    if CACHE_H5.exists() and not recompute:
        with h5py.File(CACHE_H5, "r") as hf:
            has_all = (
                "masks/ndvi" in hf
                and all(f"maps/{nm}_raw" in hf for nm in req_names)
                and hf["masks/ndvi"].shape == (full_h, full_w)
            )
            if has_all:
                maps_out = {nm: hf[f"maps/{nm}_raw"][:] for nm in req_names}
                ndvi = hf["masks/ndvi"][:]
                runtimes = {nm: float(hf.attrs.get(f"runtime_{nm}_sec", float("nan"))) for nm in req_names}
                print(f"Loaded cached full-strip Arch C maps from: {CACHE_H5}")
                for nm in req_names:
                    print(f"  {nm:20s}: cached runtime = {runtimes[nm]:.2f}s")
                return maps_out, ndvi, runtimes
        print("Cache HDF5 missing one or more requested designs; recomputing full strip ...")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for full-strip Architecture C inference.")
    device = torch.device("cuda:0")
    print(f"GPU Device         : {torch.cuda.get_device_name(device)}")

    max_halo = max(d["max_off"] for d in designs.values()) + 2  # 26 px (> r_max = 24)
    maps_raw = {nm: np.full((full_h, full_w), np.nan, dtype=np.float32) for nm in req_names}
    maps_vom = {nm: np.full((full_h, full_w), np.nan, dtype=np.float32) for nm in req_names}
    runtimes = {nm: 0.0 for nm in req_names}

    # Upload stencils to GPU once
    gpu_st: dict[str, tuple[torch.Tensor, ...]] = {}
    for nm, d in designs.items():
        gpu_st[nm] = (
            torch.from_numpy(d["dr_in"]).to(device=device, dtype=torch.long),
            torch.from_numpy(d["dc_in"]).to(device=device, dtype=torch.long),
            torch.from_numpy(d["dr_om"]).to(device=device, dtype=torch.long),
            torch.from_numpy(d["dc_om"]).to(device=device, dtype=torch.long),
            torch.from_numpy(d["dr_u"]).to(device=device, dtype=torch.long),
            torch.from_numpy(d["dc_u"]).to(device=device, dtype=torch.long),
        )

    chunks: list[tuple[int, int, int, int]] = []
    for ev_r0 in range(0, full_h, CHUNK_EVAL_ROWS):
        ev_r1 = min(full_h, ev_r0 + CHUNK_EVAL_ROWS)
        chunks.append((max(0, ev_r0 - max_halo), min(full_h, ev_r1 + max_halo), ev_r0, ev_r1))

    print(f"\n--- PART 1: Full-Strip GPU Inference ({full_h} x {full_w}, EVAL_STRIDE=1, {len(chunks)} chunks, halo={max_halo} px) ---")
    t_all = time.perf_counter()
    for ci, (ld_r0, ld_r1, ev_r0, ev_r1) in enumerate(chunks, start=1):
        cube_s, v_px, _ = load_rows_scaled(h5_raw_path, ld_r0, ld_r1, 0, full_w, meta)
        sl_l0, sl_l1 = ev_r0 - ld_r0, ev_r1 - ld_r0
        v_ev = v_px[sl_l0:sl_l1]

        cube_pad = np.pad(cube_s, ((0, 0), (max_halo, max_halo), (max_halo, max_halo)), mode="constant", constant_values=0.0)
        valid_pad = np.pad(v_px, ((max_halo, max_halo), (max_halo, max_halo)), mode="constant", constant_values=False)
        del cube_s
        cube_t = torch.from_numpy(cube_pad).to(device)
        valid_t = torch.from_numpy(valid_pad).to(device)
        del cube_pad, valid_pad

        ev_rr, ev_cc = np.where(v_ev)
        r_pad_t = torch.from_numpy(ev_rr + sl_l0 + max_halo).to(device=device, dtype=torch.long)
        c_pad_t = torch.from_numpy(ev_cc + max_halo).to(device=device, dtype=torch.long)
        gr_idx = ev_rr + ev_r0
        gc_idx = ev_cc

        for nm in req_names:
            d = designs[nm]
            dr_in_t, dc_in_t, dr_om_t, dc_om_t, dr_u_t, dc_u_t = gpu_st[nm]
            n_star = int(d["n_star"])
            n_om = int(d["n_omega"])
            n_u = int(d["n_union"])
            min_om_cnt = max(n_star, int(math.ceil(MIN_OMEGA_VALID_FRAC * n_om - 1e-9)))
            safe_batch = max(256, min(4096, int(400_000 // max(n_u, 1))))

            torch.cuda.synchronize()
            t_d = time.perf_counter()

            # Check strict 9/9 valid W_in and >= max(n*, ceil(0.75*|Omega|)) valid Omega in chunked slices
            n_pts = int(r_pad_t.shape[0])
            s_chunk = torch.full((n_pts,), float("nan"), dtype=torch.float32, device=device)
            v_chunk = torch.full((n_pts,), float("nan"), dtype=torch.float32, device=device)

            # Evaluate in VRAM-safe pixel slabs
            slab_step = 65536
            for s0 in range(0, n_pts, slab_step):
                s1 = min(s0 + slab_step, n_pts)
                rs, cs = r_pad_t[s0:s1], c_pad_t[s0:s1]
                in_ok = valid_t[rs[:, None] + dr_in_t[None, :], cs[:, None] + dc_in_t[None, :]].sum(dim=1) == 9
                om_ok = valid_t[rs[:, None] + dr_om_t[None, :], cs[:, None] + dc_om_t[None, :]].sum(dim=1) >= min_om_cnt
                both_ok = in_ok & om_ok
                if not both_ok.any():
                    continue
                r_ok, c_ok = rs[both_ok], cs[both_ok]
                vol_om = gpu_vol3em_stencil_multi_nstar(
                    cube_t, valid_t, r_ok, c_ok, dr_om_t, dc_om_t,
                    n_star_levels=(n_star,), min_valid_cnt=min_om_cnt, batch_sz=safe_batch,
                )[:, 0]
                vol_u = gpu_vol3em_stencil_multi_nstar(
                    cube_t, valid_t, r_ok, c_ok, dr_u_t, dc_u_t,
                    n_star_levels=(n_star,), min_valid_cnt=9 + min_om_cnt, batch_sz=safe_batch,
                )[:, 0]
                s_ok = torch.sqrt(torch.clamp(vol_u, min=0.0) / (torch.clamp(vol_om, min=0.0) + ARCHC_EPS))
                s_ok = torch.where(torch.isfinite(vol_om) & torch.isfinite(vol_u), s_ok, torch.full_like(s_ok, float("nan")))

                sub_s = s_chunk[s0:s1]
                sub_s[both_ok] = s_ok.to(torch.float32)
                s_chunk[s0:s1] = sub_s

                sub_v = v_chunk[s0:s1]
                sub_v[both_ok] = vol_om.to(torch.float32)
                v_chunk[s0:s1] = sub_v

            torch.cuda.synchronize()
            runtimes[nm] += time.perf_counter() - t_d
            maps_raw[nm][gr_idx, gc_idx] = s_chunk.cpu().numpy()
            maps_vom[nm][gr_idx, gc_idx] = v_chunk.cpu().numpy()

        del cube_t, valid_t
        torch.cuda.empty_cache()
        print(f"  [Chunk {ci}/{len(chunks)}] rows {ev_r0:4d}:{ev_r1:4d} ({len(ev_rr):6d} valid px) | elapsed={time.perf_counter() - t_all:5.1f}s")

    ndvi = compute_fullstrip_ndvi(h5_raw_path, meta)

    # Persist compressed full-strip HDF5 cache
    CACHE_H5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(CACHE_H5, "w") as hf:
        hf.attrs["source_hdf5"] = str(h5_raw_path)
        hf.attrs["eval_stride"] = 1
        hf.attrs["W_in"] = int(W_IN)
        hf.attrs["W_guard"] = int(W_GUARD)
        hf.attrs["min_omega_valid_frac"] = float(MIN_OMEGA_VALID_FRAC)
        write_band_mask_attrs(hf, meta["wl_all"], raw_fill_invalid_mask=meta.get("raw_fill_invalid_mask"))
        if meta.get("geotransform") is not None:
            hf.attrs["GeoTransform"] = meta["geotransform"]
        if meta.get("spatial_ref") is not None:
            hf.attrs["spatial_ref"] = meta["spatial_ref"]

        mgrp = hf.create_group("maps")
        chk = (min(512, full_h), full_w)
        for nm in req_names:
            d = designs[nm]
            ds_r = mgrp.create_dataset(f"{nm}_raw", data=maps_raw[nm], dtype="float32", chunks=chk, compression="gzip", compression_opts=4)
            ds_v = mgrp.create_dataset(f"{nm}_VolOmega", data=maps_vom[nm], dtype="float32", chunks=chk, compression="gzip", compression_opts=4)
            for ds in (ds_r, ds_v):
                ds.attrs["n_star"] = int(d["n_star"])
                ds.attrs["n_omega"] = int(d["n_omega"])
                ds.attrs["w_out"] = int(d["w_out"])
                ds.attrs["gap"] = int(d["gap"])
                ds.attrs["n_layers"] = int(d["n_layers"])
            hf.attrs[f"runtime_{nm}_sec"] = float(runtimes[nm])

        kgrp = hf.create_group("masks")
        kgrp.create_dataset("ndvi", data=ndvi, dtype="float32", chunks=chk, compression="gzip", compression_opts=4)

    print(f"Saved Full-Strip Cache HDF5: {CACHE_H5} ({CACHE_H5.stat().st_size / (1024**2):.1f} MB)")
    for nm in req_names:
        print(f"  {nm:20s}: GPU runtime = {runtimes[nm]:.2f}s")
    return maps_raw, ndvi, runtimes


# =============================================================================
# 2. EXACT RAW UPPER-TAIL ROC, PHYSICAL TARGET PEAKS & CLUSTER FROC
# =============================================================================
def get_physical_match_radius(rec: dict) -> int:
    """Verified physical match radii: 10 px (T1-T9, BU1-BU4), 14 px (L1-L5), 16 px (BC1 25 cm)."""
    if rec["id"] == "BC1":
        return 16
    if rec["group"] == "larger_dirt":
        return 14
    return 10


def extract_target_peaks_physical(
    raw_map: np.ndarray,
    valid_swath: np.ndarray,
    targets: list[dict],
) -> dict[str, tuple[float, int, int, float]]:
    """
    Extract (peak_raw, peak_r, peak_c, offset_cm) within each target's physical match radius.
    """
    H, W = raw_map.shape
    out: dict[str, tuple[float, int, int, float]] = {}
    for rec in targets:
        oid = rec["id"]
        hr, hc = rec["h5_rc"]
        mrad = get_physical_match_radius(rec)
        r0, r1 = max(0, hr - mrad), min(H, hr + mrad + 1)
        c0, c1 = max(0, hc - mrad), min(W, hc + mrad + 1)
        yy, xx = np.ogrid[r0 - hr : r1 - hr, c0 - hc : c1 - hc]
        circ = (yy * yy + xx * xx) <= (mrad * mrad)
        patch = raw_map[r0:r1, c0:c1]
        ok = circ & valid_swath[r0:r1, c0:c1] & np.isfinite(patch)
        if not np.any(ok):
            raise RuntimeError(f"Target '{oid}' at ({hr},{hc}) has zero finite pixels inside match radius {mrad} px.")
        masked = np.where(ok, patch, -np.inf)
        flat_i = int(np.argmax(masked))
        dr, dc = divmod(flat_i, patch.shape[1])
        pr, pc = r0 + dr, c0 + dc
        out[oid] = (float(masked[dr, dc]), pr, pc, float(math.hypot(pr - hr, pc - hc)))
    return out


def compute_raw_roc_exact(
    h0_sorted: np.ndarray,
    cohort_peaks: list[float],
    pfa_grid: np.ndarray,
) -> dict:
    """
    Exact raw upper-tail exceedance P_FA(tau) = mean(H0_raw >= tau) using side='left'
    (strictly conservative on floor ties at S = 1.000, immune to bg_IQR = 0).
    """
    n_h0 = int(h0_sorted.size)
    peaks = np.asarray(cohort_peaks, dtype=np.float64)
    idx_lo = np.searchsorted(h0_sorted, peaks, side="left")
    tgt_pfas = (n_h0 - idx_lo).astype(np.float64) / float(n_h0)
    pd_grid = np.mean(tgt_pfas[:, None] <= pfa_grid[None, :], axis=0)
    return {
        "pfa_grid": pfa_grid,
        "pd_grid": pd_grid,
        "tgt_pfas": tgt_pfas,
        "pauc_0p1": compute_exact_pauc(tgt_pfas, 0.001),
        "pauc_1p0": compute_exact_pauc(tgt_pfas, 0.01),
        "pauc_5p0": compute_exact_pauc(tgt_pfas, 0.05),
    }


def compute_target_operating_froc(
    raw_map: np.ndarray,
    h0_common: np.ndarray,
    sat_bool: np.ndarray,
    ndvi: np.ndarray,
    cohort_peaks_dict: dict[str, tuple[float, int, int, float]],
    cohort_recs: list[dict],
    swath_area_m2: float,
) -> list[dict]:
    """
    Evaluate 8-connected + 15 px NMS cluster FROC strictly at the exact raw threshold
    corresponding to each target's detection (k = 1..N, sorted descending by raw peak).
    """
    ordered = sorted(
        [(rec["id"], cohort_peaks_dict[rec["id"]][0]) for rec in cohort_recs],
        key=lambda kv: kv[1],
        reverse=True,
    )
    n_tot = len(ordered)
    rows: list[dict] = []
    for k, (tid, tau) in enumerate(ordered, start=1):
        cands = extract_unknown_clusters_at_threshold(
            raw_map, h0_common, sat_bool, ndvi, tau,
            min_area=MIN_AREA_RAW_PX, nms_radius=NMS_RADIUS_PX,
        )
        n_all = len(cands)
        n_ng = sum(1 for c in cands if not c["veg_glint"])
        rows.append({
            "k_det": k,
            "n_tot": n_tot,
            "pd": k / float(n_tot),
            "trigger_target": tid,
            "tau_raw": tau,
            "n_clusters_all": n_all,
            "n_clusters_nonglint": n_ng,
            "fa_per_m2_all": n_all / swath_area_m2,
            "fa_per_m2_nonglint": n_ng / swath_area_m2,
        })
    return rows


def compute_floor_safe_regime_parity(
    det_maps: dict[str, np.ndarray],
    h0_common: np.ndarray,
    regime_u8: np.ndarray,
    veg_glint_px: np.ndarray,
) -> list[dict]:
    """
    Compute floor-safe null percentiles (Active_BG%, P50, P95, P99, P99.5, P99.9),
    tail-normalized Wasserstein distances ((S - P50)/(P99 - P50) so IQR=0 never blows up),
    and top-0.2% brush vegetation-glint share across all detectors.
    """
    def _tail_wass(a: np.ndarray, b: np.ndarray) -> float:
        both = np.concatenate([a, b])
        p50 = float(np.median(both))
        p99 = float(np.percentile(both, 99.0))
        scale = max(p99 - p50, 1e-12)
        a_s = a[:: max(1, a.size // 50_000)]
        b_s = b[:: max(1, b.size // 50_000)]
        return float(wasserstein_distance((a_s - p50) / scale, (b_s - p50) / scale))

    rows: list[dict] = []
    for dn, arr in det_maps.items():
        fin = h0_common & np.isfinite(arr)
        v_dirt = arr[fin & (regime_u8 == 1)].astype(np.float64)
        v_sun = arr[fin & (regime_u8 == 2)].astype(np.float64)
        v_shd = arr[fin & (regime_u8 == 3)].astype(np.float64)
        v_br = arr[fin & ((regime_u8 == 2) | (regime_u8 == 3))].astype(np.float64)
        g_br = veg_glint_px[fin & ((regime_u8 == 2) | (regime_u8 == 3))]

        d_sun_w = _tail_wass(v_dirt, v_sun)
        sun_shd_w = _tail_wass(v_sun, v_shd)

        thr_02 = float(np.percentile(v_br, 99.8))
        top02 = v_br >= thr_02
        glint_pct_top02 = 100.0 * float(np.sum(g_br & top02)) / max(int(np.sum(top02)), 1)

        is_archc = dn.startswith("ArchC_")
        for rname, vec in (("Central_Dirt", v_dirt), ("Sunlit_Brush", v_sun), ("Shaded_Brush", v_shd)):
            p50, p95, p99, p995, p999 = np.percentile(vec, [50.0, 95.0, 99.0, 99.5, 99.9])
            rows.append({
                "detector": dn,
                "regime": rname,
                "n_px": int(vec.size),
                "active_bg_pct": 100.0 * float(np.mean(vec > ACTIVE_BG_THRESH)) if is_archc else float("nan"),
                "P50": float(p50),
                "P95": float(p95),
                "P99": float(p99),
                "P99_5": float(p995),
                "P99_9": float(p999),
                "dirt_sunlit_wass": d_sun_w,
                "sunlit_shaded_wass": sun_shd_w,
                "top02_brush_glint_pct": glint_pct_top02,
            })
    return rows


# =============================================================================
# 3. PUBLICATION-GRADE 300 DPI FIGURES (R1, R2, R3, R4)
# =============================================================================
def plot_figR1_per_pixel_roc(
    roc_results: dict,
    det_order: list[str],
    out_path: Path,
) -> None:
    """2x2 Per-Pixel ROC grid mirroring figC1 (solid = N=15 Confirmed, dashed = N=19 All)."""
    panels = [
        ("Full_Unfiltered", "(a) Full-Strip Unfiltered $H_0$", ("N15_Confirmed", "N19_All_Identified")),
        ("Non_Veg_Glint", "(b) Non-Veg-Glint $H_0$", ("N15_Confirmed", "N19_All_Identified")),
        ("Dirt_Only", "(c) Pure Dirt-Only $H_0$ ($N=14$)", ("N14_Dirt",)),
        ("Brush_Only", "(d) Brush-Only $H_0$ ($N=5$)", ("N5_Brush",)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.4), constrained_layout=True)

    for idx, (rkey, title, ckeys) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]
        for dn in det_order:
            st = DET_STYLES[dn]
            for ci, ckey in enumerate(ckeys):
                res = roc_results[rkey][dn][ckey]
                ls = "--" if ci == 1 else st["ls"]
                alpha = 0.72 if ci == 1 else 0.95
                lbl = (
                    f"{st['label']} (1%: {res['pauc_1p0']:.3f} | 0.1%: {res['pauc_0p1']:.3f})"
                    if ci == 0 else None
                )
                ax.step(res["pfa_grid"], res["pd_grid"], where="post", color=st["color"], ls=ls, lw=st["lw"], alpha=alpha, label=lbl)
        ax.set_xscale("log")
        ax.set_xlim(1e-6, 1e-1)
        ax.set_ylim(-0.02, 1.04)
        ax.grid(True, which="both", color="#E2E8F0", lw=0.55)
        ax.set_title(title, fontsize=10.4, fontweight="bold")
        ax.set_xlabel("Exact Raw Upper-Tail Exceedance $P_{\\mathrm{FA,upper}}$", fontsize=9.2)
        ax.set_ylabel("Detection Probability $P_D$", fontsize=9.2)
        ax.legend(fontsize=7.6, loc="lower right", frameon=True)

    fig.suptitle(
        "Full-Strip Per-Pixel ROC (319-Band HySpex, Common Valid $H_0$; Solid = $N=15$ Confirmed, Dashed = $N=19$ All)",
        fontsize=12.0, fontweight="bold",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figR2_cluster_froc(
    froc_n15: dict[str, list[dict]],
    froc_n19: dict[str, list[dict]],
    roc_results: dict,
    det_runtimes: dict[str, float],
    det_order: list[str],
    out_path: Path,
) -> None:
    """1x3 Cluster-Level FROC (All & Non-Glint FA/m^2) + Accuracy vs Runtime Frontier."""
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8), constrained_layout=True)

    for ax_i, (fa_key, title) in enumerate((
        ("fa_per_m2_all", "(a) Full-Strip Cluster FROC (All Unknown Clusters / m²)"),
        ("fa_per_m2_nonglint", "(b) Non-Glint Cluster FROC (Non-Glint Clusters / m²)"),
    )):
        ax = axes[ax_i]
        for dn in det_order:
            st = DET_STYLES[dn]
            r15 = froc_n15[dn]
            r19 = froc_n19[dn]
            x15 = np.maximum([r[fa_key] for r in r15], 1e-3)
            y15 = [r["pd"] for r in r15]
            x19 = np.maximum([r[fa_key] for r in r19], 1e-3)
            y19 = [r["pd"] for r in r19]
            ax.step(x15, y15, where="post", color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
            ax.step(x19, y19, where="post", color=st["color"], ls=":", lw=1.3, alpha=0.72)
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.04)
        ax.grid(True, which="both", color="#E2E8F0", lw=0.55)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Unknown Clusters / m² (8-conn, 15 px NMS, log)", fontsize=8.8)
        ax.set_ylabel("$P_D$ (solid = N=15, dotted = N=19)", fontsize=8.8)
        ax.legend(fontsize=7.6, loc="lower right")

    # (c) Accuracy vs Compute Summary
    ax_c = axes[2]
    for dn in det_order:
        rt = det_runtimes.get(dn, float("nan"))
        pauc = roc_results["Non_Veg_Glint"][dn]["N15_Confirmed"]["pauc_1p0"]
        if np.isfinite(rt):
            st = DET_STYLES[dn]
            ax_c.scatter([rt], [pauc], s=120, color=st["color"], edgecolor="black", lw=0.7, zorder=6, label=st["label"])
            fa14 = froc_n15[dn][13]["fa_per_m2_nonglint"]
            ax_c.annotate(f"{st['label']}\n(14/15: {fa14:.2f}/m²)", (rt, pauc), xytext=(6, -4), textcoords="offset points", fontsize=7.4)
    ax_c.set_title("(c) Non-Glint pAUC (≤1%) vs. Full-Strip GPU Runtime", fontsize=9.8, fontweight="bold")
    ax_c.set_xlabel("RTX 3090 Full-Strip Runtime (s)", fontsize=8.8)
    ax_c.set_ylabel("Non-Glint pAUC (≤1%, N=15)", fontsize=8.8)
    ax_c.grid(True, color="#E2E8F0", lw=0.6)

    fig.suptitle("Full-Strip Operational Cluster FROC & Compute Efficiency Frontier (319-Band HySpex)", fontsize=11.8, fontweight="bold")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figR3_waterfall_and_parity(
    per_target_rows: list[dict],
    parity_rows: list[dict],
    det_maps: dict[str, np.ndarray],
    h0_common: np.ndarray,
    regime_u8: np.ndarray,
    det_order: list[str],
    target_ids: list[str],
    out_path: Path,
) -> None:
    """2x2: (a) Per-target P_FA waterfall, (b) H0 survival curves, (c) Parity & Glint bars, (d) ArchC pair scatter."""
    fig, axes = plt.subplots(2, 2, figsize=(17.0, 11.4), constrained_layout=True)

    # (a) Per-target log10 P_FA,upper across all 19 targets (Non-Veg-Glint)
    ax_a = axes[0, 0]
    lut = {(r["detector"], r["target_id"]): r for r in per_target_rows}
    xs = np.arange(len(target_ids))
    for dn in det_order:
        st = DET_STYLES[dn]
        ys = [max(lut[(dn, tid)]["pfa_nonglint"], 1e-6) for tid in target_ids]
        ax_a.plot(xs, ys, marker="o", ms=4.2, color=st["color"], ls=st["ls"], lw=1.6, label=st["label"])
    ax_a.set_yscale("log")
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(target_ids, rotation=45, fontsize=8.0)
    ax_a.set_ylabel("Non-Glint $P_{\\mathrm{FA,upper}}$ (lower = better)", fontsize=8.8)
    ax_a.set_title("(a) Per-Target Non-Glint $P_{\\mathrm{FA,upper}}$ Across All 19 Objects", fontsize=10.0, fontweight="bold")
    ax_a.grid(True, which="both", color="#E2E8F0", lw=0.55)
    ax_a.legend(fontsize=7.5, loc="upper left")

    # (b) Upper-tail H0 survival curves across Dirt, Sunlit Brush, Shaded Brush for ArchC_g7_dD24_n8
    ax_b = axes[0, 1]
    dn_top = "ArchC_g7_dD24_n8"
    arr = det_maps[dn_top]
    fin = h0_common & np.isfinite(arr)
    for r_val, r_lbl, r_clr in ((1, "Central Dirt", "#D69E2E"), (2, "Sunlit Brush", "#2E8B57"), (3, "Shaded Brush", "#1D4E89")):
        vec = np.sort(arr[fin & (regime_u8 == r_val)].astype(np.float64))
        qs = np.geomspace(1e-5, 0.25, 250)
        idx = np.clip(((1.0 - qs) * (vec.size - 1)).astype(int), 0, vec.size - 1)
        ax_b.plot(vec[idx], qs, lw=1.9, color=r_clr, label=r_lbl)
    ax_b.set_yscale("log")
    ax_b.set_xlabel(f"Raw Score $S$ ({DET_STYLES[dn_top]['label']})", fontsize=8.8)
    ax_b.set_ylabel("Upper-Tail Survival $P(S \\geq \\tau)$", fontsize=8.8)
    ax_b.set_title("(b) Cross-Regime Upper-Tail $H_0$ Survival Parity (No IQR Division)", fontsize=10.0, fontweight="bold")
    ax_b.grid(True, which="both", color="#E2E8F0", lw=0.55)
    ax_b.legend(fontsize=8.2)

    # (c) Regime Parity & Glint-Share Bar Comparison
    ax_c = axes[1, 0]
    p_lut = {r["detector"]: r for r in parity_rows if r["regime"] == "Central_Dirt"}
    bx = np.arange(len(det_order))
    w = 0.26
    ax_c.bar(bx - w, [p_lut[d]["dirt_sunlit_wass"] for d in det_order], width=w, color="#2B6CB0", label="Dirt–Sunlit Wass")
    ax_c.bar(bx, [p_lut[d]["sunlit_shaded_wass"] for d in det_order], width=w, color="#2E8B57", label="Sunlit–Shaded Wass")
    ax_c_r = ax_c.twinx()
    ax_c_r.bar(bx + w, [p_lut[d]["top02_brush_glint_pct"] for d in det_order], width=w, color="#E67E22", alpha=0.8, label="Top-0.2% Brush Glint%")
    ax_c.set_xticks(bx)
    ax_c.set_xticklabels([DET_STYLES[d]["label"] for d in det_order], rotation=18, fontsize=7.6)
    ax_c.set_ylabel("Tail-Normalized Wasserstein Dist.", fontsize=8.6)
    ax_c_r.set_ylabel("Top-0.2% Brush Glint (%)", fontsize=8.6, color="#C05621")
    ax_c.set_title("(c) 3-Regime Tail Parity & Vegetation-Glint Contamination", fontsize=10.0, fontweight="bold")
    ax_c.grid(True, axis="y", color="#E2E8F0", lw=0.55)
    ax_c.legend(fontsize=7.6, loc="upper left")

    # (d) Direct ArchC_g7_dD24_n8 vs ArchC_g8_dD14_n5 per-target P_FA scatter
    ax_d = axes[1, 1]
    x_g7 = [max(lut[("ArchC_g7_dD24_n8", tid)]["pfa_nonglint"], 1e-6) for tid in target_ids]
    y_g8 = [max(lut[("ArchC_g8_dD14_n5", tid)]["pfa_nonglint"], 1e-6) for tid in target_ids]
    ax_d.plot([1e-6, 1e-1], [1e-6, 1e-1], "--", color="#718096", lw=1.0)
    ax_d.scatter(x_g7, y_g8, s=55, color="#1D4E89", edgecolor="black", lw=0.6, zorder=5)
    for tid, xv, yv in zip(target_ids, x_g7, y_g8):
        if xv > 2e-4 or yv > 2e-4 or tid in ("T8", "L5", "BC1", "BU1", "BU4"):
            ax_d.annotate(tid, (xv, yv), xytext=(4, 3), textcoords="offset points", fontsize=7.6, fontweight="bold")
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlim(8e-7, 1e-1)
    ax_d.set_ylim(8e-7, 1e-1)
    ax_d.set_xlabel("ArchC_g7_dD24_n8 Non-Glint $P_{\\mathrm{FA,upper}}$", fontsize=8.8)
    ax_d.set_ylabel("ArchC_g8_dD14_n5 Non-Glint $P_{\\mathrm{FA,upper}}$", fontsize=8.8)
    ax_d.set_title("(d) Speedup Trade-Off: g7 ΔD24 n*=8 vs. g8 ΔD14 n*=5", fontsize=10.0, fontweight="bold")
    ax_d.grid(True, which="both", color="#E2E8F0", lw=0.55)

    fig.suptitle("Per-Target Exceedance Waterfall, Regime Parity & Architecture C Speedup Trade-Off", fontsize=12.0, fontweight="bold")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figR4_panoramic_heatmaps(
    archc_maps: dict[str, np.ndarray],
    registry: dict[str, dict],
    out_path: Path,
) -> None:
    """Two-strip (North 0-38.53m + South 38.53-77.06m) panoramic raw heatmaps for the 2 Arch C winners."""
    names = ("ArchC_g7_dD24_n8", "ArchC_g8_dD14_n5")
    H, W = archc_maps[names[0]].shape
    mid_r = H // 2  # 3853

    fig, axes = plt.subplots(4, 1, figsize=(18.5, 11.2), constrained_layout=True)
    row_idx = 0
    for nm in names:
        arr = archc_maps[nm]
        fin = arr[np.isfinite(arr)]
        vmax = float(np.percentile(fin, 99.9)) if fin.size else 2.5
        for half_lbl, r0, r1 in (("North Half (0–38.53 m)", 0, mid_r), ("South Half (38.53–77.06 m)", mid_r, H)):
            ax = axes[row_idx]
            sub = arr[r0:r1, :].T  # (W, half_H) horizontal strip
            ax.imshow(sub, cmap="inferno", vmin=1.0, vmax=max(vmax, 1.2), aspect="auto", origin="upper", extent=(r0 * 0.01, r1 * 0.01, W * 0.01, 0.0))
            # Overlay verified targets & hatched P1-P3 panels
            for oid, rec in registry.items():
                hr, hc = rec["h5_rc"]
                if r0 <= hr < r1:
                    if rec["group"] == "cal_panel":
                        ax.add_patch(Rectangle(((hr - P12_EXCL_HALF_PX) * 0.01, (hc - P12_EXCL_HALF_PX) * 0.01),
                                               2 * P12_EXCL_HALF_PX * 0.01, 2 * P12_EXCL_HALF_PX * 0.01,
                                               fill=False, edgecolor="white", hatch="///", lw=0.8, alpha=0.8))
                    else:
                        ax.scatter([hr * 0.01], [hc * 0.01], s=26, facecolor="none", edgecolor="cyan", lw=1.0)
            p3_r0, p3_r1, p3_c0, p3_c1 = P3_H5_BOX
            if r0 <= p3_r0 < r1:
                ax.add_patch(Rectangle((p3_r0 * 0.01, p3_c0 * 0.01), (p3_r1 - p3_r0) * 0.01, (p3_c1 - p3_c0) * 0.01,
                                       fill=False, edgecolor="white", hatch="///", lw=0.8, alpha=0.8))
            ax.set_title(f"{DET_STYLES[nm]['label']} — {half_lbl} [scale: 1.0 to P99.9={vmax:.2f}]", fontsize=9.4, fontweight="bold")
            ax.set_ylabel("Cross (m)", fontsize=8.0)
            if row_idx == 3:
                ax.set_xlabel("Along-Track Distance (m)", fontsize=8.8)
            row_idx += 1

    fig.suptitle("Full-Strip Panoramic Raw Heatmaps (77.06 × 6.65 m, 1 cm GSD; Cyan = 19 Targets, Hatched = P1–P3 Panels)", fontsize=11.8, fontweight="bold")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# 4. MAIN BENCHMARK PIPELINE
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full-Strip Architecture C Per-Pixel ROC & Cluster FROC Benchmark (319-band HySpex)."
    )
    parser.add_argument("--h5", type=Path, default=RAW_H5_PATH, help="Raw 487-band HySpex HDF5 path.")
    parser.add_argument("--recompute", action="store_true", help="Force fresh GPU full-strip inference even if cache exists.")
    parser.add_argument("--include-c0", action="store_true", help="Optionally include C0_sq1px (104 px, n*=5) alongside the two winners.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tee = TeeLogger(OUT_LOG_TXT)
    sys.stdout = tee

    try:
        print("=" * 108)
        print("Full-Strip Architecture C Per-Pixel ROC & Cluster FROC Benchmark (319-Band HySpex, EVAL_STRIDE=1)")
        print("=" * 108)
        print(f"Output Directory : {OUT_DIR}")
        print(f"Cache HDF5       : {CACHE_H5} (recompute={args.recompute})")
        print(f"Include C0       : {args.include_c0}")

        meta = inspect_h5_metadata(args.h5)
        designs = build_and_verify_designs(include_c0=args.include_c0)
        print("\n--- Verified Architecture C Stencils ---")
        for nm, d in designs.items():
            print(f"  {nm:20s}: g={d['gap']}, L={d['n_layers']:2d}, W_out={d['w_out']:2d}, |Omega|={d['n_omega']:3d}, |U|={d['n_union']:3d}, n*={d['n_star']}")

        # Part 1: Full-Strip GPU Inference (or cache load)
        archc_maps, ndvi, archc_runtimes = compute_or_load_archc_fullstrip(args.h5, meta, designs, recompute=args.recompute)

        # Load read-only 319b frozen textbook baselines & scene masks
        if not REF_FULLSTRIP_H5.exists() or not REF_W13_H5.exists():
            raise FileNotFoundError(f"Missing read-only 319b reference HDF5s: {REF_FULLSTRIP_H5} / {REF_W13_H5}")

        det_runtimes: dict[str, float] = dict(archc_runtimes)
        std_bl = load_standard_baselines(STANDARD_BASELINES_H5, include_lw=False)
        lrx_std = std_bl["LRX_std"]
        pca_res_std = std_bl["PCA_res_std"]
        det_runtimes["LRX_std"] = float(std_bl["attrs"].get("runtime_LRX_std_sec", float("nan")))
        det_runtimes["PCA_res_std"] = float(std_bl["attrs"].get("runtime_PCA_res_std_sec", float("nan")))

        with h5py.File(REF_FULLSTRIP_H5, "r") as hf:
            sat_bool = hf["masks/saturation_mask"][:] == 1
            regime_u8 = hf["masks/regime_mask"][:]

        with h5py.File(REF_W13_H5, "r") as hf:
            b1_w13_raw = hf["maps/B1_w13_fullbar"][:]
            swath_w13 = hf["masks/swath_eroded_w13"][:] == 1
            det_runtimes["B1_w13_raw"] = float(hf.attrs.get("runtime_B1_w13_fullbar_sec", float("nan")))

        det_maps: dict[str, np.ndarray] = {
            **archc_maps,
            "LRX_std": lrx_std,
            "PCA_res_std": pca_res_std,
            "B1_w13_raw": b1_w13_raw,
        }
        det_order = list(designs.keys()) + ["LRX_std", "PCA_res_std", "B1_w13_raw"]

        # Part 2: Common Valid H0 Mask & Cohorts
        registry = build_object_registry(int(meta["full_w"]))
        cohorts, _, _, h0_base = build_cohorts_and_masks(registry, swath_w13)
        common_fin = np.ones_like(h0_base, dtype=bool)
        for dn in det_order:
            common_fin &= np.isfinite(det_maps[dn])
        h0_common = h0_base & common_fin
        veg_glint_px = sat_bool & np.isfinite(ndvi) & (ndvi > VEG_GLINT_NDVI_THRESH)
        h0_nonglint = h0_common & (~veg_glint_px)

        rows_vec = np.arange(h0_common.shape[0])[:, None]
        dirt_band = (rows_vec >= DIRT_R_NORTH) & (rows_vec <= DIRT_R_SOUTH)
        h0_dirt = h0_common & (regime_u8 == 1) & dirt_band
        h0_brush = h0_common & ((regime_u8 == 2) | (regime_u8 == 3))
        swath_area_m2 = float(h0_common.sum()) * PX_AREA_M2
        print(
            f"\nCommon Valid H0    : {int(h0_common.sum()):,} px ({swath_area_m2:.2f} m²) | "
            f"Non-Glint={int(h0_nonglint.sum()):,} | Dirt={int(h0_dirt.sum()):,} | Brush={int(h0_brush.sum()):,}"
        )

        # Target Peaks (physical match radii: 10 / 14 / 16 px)
        known_19 = cohorts["N19_All_Identified"]
        target_ids = [r["id"] for r in known_19]
        dirt_14 = [r for r in cohorts["N15_Confirmed"] if r["group"] in ("primary_dirt", "larger_dirt")]
        brush_5 = [r for r in known_19 if r["group"] in ("confirmed_brush", "unconfirmed_brush")]
        peaks_all = {dn: extract_target_peaks_physical(det_maps[dn], swath_w13, known_19) for dn in det_order}

        # Exact Raw Upper-Tail ROC across 4 Regimes
        pfa_grid = np.geomspace(1e-6, 1e-1, 450)
        regime_defs = {
            "Full_Unfiltered": (h0_common, {"N15_Confirmed": cohorts["N15_Confirmed"], "N19_All_Identified": known_19}),
            "Non_Veg_Glint": (h0_nonglint, {"N15_Confirmed": cohorts["N15_Confirmed"], "N19_All_Identified": known_19}),
            "Dirt_Only": (h0_dirt, {"N14_Dirt": dirt_14}),
            "Brush_Only": (h0_brush, {"N5_Brush": brush_5}),
        }
        roc_results: dict = {}
        roc_csv_rows: list[dict] = []
        h0_sorted_cache: dict[tuple[str, str], np.ndarray] = {}

        for rname, (h0_m, cdict) in regime_defs.items():
            roc_results[rname] = {}
            for dn in det_order:
                h0_s = np.sort(det_maps[dn][h0_m].astype(np.float64))
                h0_sorted_cache[(rname, dn)] = h0_s
                roc_results[rname][dn] = {}
                for ckey, clist in cdict.items():
                    c_pks = [peaks_all[dn][r["id"]][0] for r in clist]
                    res = compute_raw_roc_exact(h0_s, c_pks, pfa_grid)
                    roc_results[rname][dn][ckey] = res
                    roc_csv_rows.append({
                        "regime": rname, "detector": dn, "cohort": ckey, "n_targets": len(clist),
                        "pauc_0p1": res["pauc_0p1"], "pauc_1p0": res["pauc_1p0"], "pauc_5p0": res["pauc_5p0"],
                    })

        # Per-target P_FA audit table
        per_target_rows: list[dict] = []
        for dn in det_order:
            h0_f = h0_sorted_cache[("Full_Unfiltered", dn)]
            h0_ng = h0_sorted_cache[("Non_Veg_Glint", dn)]
            for rec in known_19:
                tid = rec["id"]
                pk, pr, pc, off_cm = peaks_all[dn][tid]
                pfa_f = float(h0_f.size - np.searchsorted(h0_f, pk, side="left")) / float(h0_f.size)
                pfa_ng = float(h0_ng.size - np.searchsorted(h0_ng, pk, side="left")) / float(h0_ng.size)
                per_target_rows.append({
                    "detector": dn, "target_id": tid, "group": rec["group"],
                    "match_radius_px": get_physical_match_radius(rec),
                    "peak_raw": pk, "peak_r": pr, "peak_c": pc, "offset_cm": off_cm,
                    "pfa_full": pfa_f, "pfa_nonglint": pfa_ng,
                })

        # Cluster-Level FROC at exact target operating thresholds
        print("\n--- PART 2B: Cluster-Level FROC (8-Connected, 15 px NMS, All & Non-Glint FA/m²) ---")
        froc_n15: dict[str, list[dict]] = {}
        froc_n19: dict[str, list[dict]] = {}
        froc_csv_rows: list[dict] = []
        for dn in det_order:
            froc_n15[dn] = compute_target_operating_froc(det_maps[dn], h0_common, sat_bool, ndvi, peaks_all[dn], cohorts["N15_Confirmed"], swath_area_m2)
            froc_n19[dn] = compute_target_operating_froc(det_maps[dn], h0_common, sat_bool, ndvi, peaks_all[dn], known_19, swath_area_m2)
            for cname, flist in (("N15_Confirmed", froc_n15[dn]), ("N19_All_Identified", froc_n19[dn])):
                for r in flist:
                    froc_csv_rows.append({"detector": dn, "cohort": cname, **r})
            print(
                f"  {dn:20s}: 14/15 NG={froc_n15[dn][13]['fa_per_m2_nonglint']:6.2f}/m² | "
                f"15/15 NG={froc_n15[dn][14]['fa_per_m2_nonglint']:6.2f}/m² | "
                f"18/19 NG={froc_n19[dn][17]['fa_per_m2_nonglint']:6.2f}/m² | "
                f"19/19 NG={froc_n19[dn][18]['fa_per_m2_nonglint']:6.2f}/m²"
            )

        # Floor-Safe 3-Regime Parity & Vegetation-Glint Audit
        parity_rows = compute_floor_safe_regime_parity(det_maps, h0_common, regime_u8, veg_glint_px)

        # Save 4 CSV tables
        for cp, rows in (
            (OUT_DIR / "archC_roc_pauc_table.csv", roc_csv_rows),
            (OUT_DIR / "archC_per_target_pfa_audit.csv", per_target_rows),
            (OUT_DIR / "archC_cluster_froc_table.csv", froc_csv_rows),
            (OUT_DIR / "archC_regime_parity_table.csv", parity_rows),
        ):
            with open(cp, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"Saved CSV : {cp}")

        # Render 4 publication-grade 300 DPI figures
        t_fig = time.perf_counter()
        f1 = OUT_DIR / "figR1_fullstrip_per_pixel_roc.png"
        f2 = OUT_DIR / "figR2_cluster_froc_and_efficiency.png"
        f3 = OUT_DIR / "figR3_per_target_pfa_waterfall_and_regime_parity.png"
        f4 = OUT_DIR / "figR4_panoramic_heatmaps_archC_pair.png"
        plot_figR1_per_pixel_roc(roc_results, det_order, f1)
        plot_figR2_cluster_froc(froc_n15, froc_n19, roc_results, det_runtimes, det_order, f2)
        plot_figR3_waterfall_and_parity(per_target_rows, parity_rows, det_maps, h0_common, regime_u8, det_order, target_ids, f3)
        plot_figR4_panoramic_heatmaps(archc_maps, registry, f4)
        for fp in (f1, f2, f3, f4):
            print(f"Saved Fig : {fp}")

        print(f"Figure rendering time : {time.perf_counter() - t_fig:.2f}s")
        print(f"\nTotal wall-clock time : {time.perf_counter() - t0:.2f}s")
        print(f"Saved runtime summary : {OUT_LOG_TXT}")
    finally:
        sys.stdout = tee._terminal
        tee.close()


if __name__ == "__main__":
    main()
