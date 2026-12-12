"""
common_phase1.py
================
Shared GPU-accelerated operators for Phase 1 localized, cross-track pushbroom,
and anisotropic line-kernel spectral complexity experiments.

Reuses `maximumDistance_cholesky_torch`, `calculate_3d_equivalent_volume`, and
`calculate_growing_volume` from the repository `SpecComplexTorch` modules
without inventing synthetic fill values on invalid/masked pixels.
"""

import math
import os
import struct
import sys
from pathlib import Path

import h5py
import numpy as np
import spectral
import torch
from pyproj import Transformer

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

REPO_DEV = Path(__file__).resolve().parents[2]
REPO_PUBLIC = REPO_DEV.parent / "spectral-complexity-public"

if str(REPO_DEV) not in sys.path:
    sys.path.insert(0, str(REPO_DEV))

import importlib.util

def _load_module_from_path(mod_name, file_path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

sc_dev = _load_module_from_path("sc_dev", REPO_DEV / "SpecComplexTorch.py")
sc_public = _load_module_from_path("sc_public", REPO_PUBLIC / "SpecComplexTorch.py")


def get_device(device=None):
    """Selects CUDA GPU if available unless a specific device is requested."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_rect_heights(
    cube_hwc,
    kernel_h,
    kernel_w,
    stride=1,
    num_endmembers=None,
    unit_normalize=False,
    device=None,
    chunk_size=25000,
):
    """
    Runs GPU-batched sliding-window MaxD-OSP Cholesky decomposition over an
    arbitrary rectangular spatial kernel (kernel_h x kernel_w), supporting square
    windows (w x w), cross-track lines (1 x L), and along-track lines (L x 1).

    Outputs are placed back onto the full (H, W) coordinate grid at the window
    center pixel `(kernel_h // 2, kernel_w // 2)`, leaving borders as NaN.
    Strict validity: any window containing a non-finite value is left NaN.
    """
    if cube_hwc.ndim != 3:
        raise ValueError(f"Expected (H, W, C) cube, got shape {cube_hwc.shape}")

    H, W, C = cube_hwc.shape
    n_pix = kernel_h * kernel_w
    if num_endmembers is None:
        num_endmembers = min(15, n_pix)
    num_endmembers = min(num_endmembers, n_pix, C)

    target_device = get_device(device)
    t_chw = torch.from_numpy(np.ascontiguousarray(cube_hwc)).permute(2, 0, 1)
    t_chw = t_chw.to(device=target_device, dtype=torch.float32)

    out_h = (H - kernel_h) // stride + 1
    out_w = (W - kernel_w) // stride + 1
    L = out_h * out_w

    # Process in row strips so unfold memory stays bounded on large flightlines
    heights_grid = np.full((H, W, num_endmembers), np.nan, dtype=np.float32)
    volumes_grid = np.full((H, W, num_endmembers), np.nan, dtype=np.float32)
    mean_norm_grid = np.full((H, W), np.nan, dtype=np.float32)
    median_norm_grid = np.full((H, W), np.nan, dtype=np.float32)

    # Dynamic row chunking & OSP batch size bounded by free GPU VRAM
    if target_device.type == "cuda":
        free_vram, _ = torch.cuda.mem_get_info(target_device)
        budget = free_vram * 0.35
        # maximumDistance_volumes uses FP32 local_data (C*N*4) + U_basis (C*k*4) + residuals (N*4)
        bytes_per_osp_win = max(1, ((C * n_pix * 4) + (C * num_endmembers * 4) + (n_pix * 4)) * 4)
        dyn_chunk = max(512, min(chunk_size, int(budget // bytes_per_osp_win)))
        bytes_per_unfold_win = max(1, C * n_pix * 4 * 3)
        max_wins = max(out_w, int((budget * 0.5) // bytes_per_unfold_win))
        chunk_rows = max(1, min(out_h, max_wins // max(1, out_w), 64))
    else:
        dyn_chunk = min(chunk_size, 4096)
        chunk_rows = min(out_h, 32)

    cy_off = kernel_h // 2
    cx_off = kernel_w // 2

    with torch.no_grad():
        for y0 in range(0, out_h, chunk_rows):
            y1 = min(y0 + chunk_rows, out_h)
            r0 = y0 * stride
            r1 = (y1 - 1) * stride + kernel_h
            strip = t_chw[:, r0:r1, :].unsqueeze(0)  # (1, C, h_strip, W)

            patches = torch.nn.functional.unfold(
                strip, kernel_size=(kernel_h, kernel_w), stride=stride
            )  # (1, C * n_pix, (y1-y0) * out_w)
            L_strip = patches.shape[2]
            win = patches.view(C, n_pix, L_strip).permute(2, 0, 1).contiguous()

            valid_mask = torch.isfinite(win).reshape(L_strip, -1).all(dim=1)
            if not valid_mask.any():
                continue

            h_out = torch.full((L_strip, num_endmembers), float("nan"), dtype=torch.float32, device=target_device)
            v_out = torch.full((L_strip, num_endmembers), float("nan"), dtype=torch.float32, device=target_device)
            mu_out = torch.full((L_strip,), float("nan"), dtype=torch.float32, device=target_device)
            med_out = torch.full((L_strip,), float("nan"), dtype=torch.float32, device=target_device)

            valid_win = win[valid_mask]
            pix_norms = torch.linalg.vector_norm(valid_win, dim=1)  # (N_val, n_pix)
            mu_out[valid_mask] = torch.linalg.vector_norm(valid_win.mean(dim=2), dim=1)
            med_out[valid_mask] = torch.median(pix_norms, dim=1)[0]

            if unit_normalize:
                zero_norm = (pix_norms <= 1e-12).any(dim=1)
                safe_win = valid_win / torch.clamp(pix_norms.unsqueeze(1), min=1e-12)
            else:
                zero_norm = torch.zeros(valid_win.shape[0], dtype=torch.bool, device=target_device)
                safe_win = valid_win

            n_val = safe_win.shape[0]
            h_buf = torch.empty((n_val, num_endmembers), dtype=torch.float32, device=target_device)
            v_buf = torch.empty((n_val, num_endmembers), dtype=torch.float32, device=target_device)

            for s in range(0, n_val, dyn_chunk):
                e = min(s + dyn_chunk, n_val)
                _, v_c, h_c = sc_dev.maximumDistance_volumes(
                    safe_win[s:e], num_endmembers, return_heights=True
                )
                h_buf[s:e] = h_c
                v_buf[s:e] = v_c

            if zero_norm.any():
                h_buf[zero_norm] = float("nan")
                v_buf[zero_norm] = float("nan")

            h_out[valid_mask] = h_buf
            v_out[valid_mask] = v_buf

            sh = y1 - y0
            heights_grid[cy_off + y0 : cy_off + y1, cx_off : cx_off + out_w, :] = (
                h_out.view(sh, out_w, num_endmembers).cpu().numpy()
            )
            volumes_grid[cy_off + y0 : cy_off + y1, cx_off : cx_off + out_w, :] = (
                v_out.view(sh, out_w, num_endmembers).cpu().numpy()
            )
            mean_norm_grid[cy_off + y0 : cy_off + y1, cx_off : cx_off + out_w] = (
                mu_out.view(sh, out_w).cpu().numpy()
            )
            median_norm_grid[cy_off + y0 : cy_off + y1, cx_off : cx_off + out_w] = (
                med_out.view(sh, out_w).cpu().numpy()
            )

    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "heights": heights_grid,
        "volumes": volumes_grid,
        "mean_norm": mean_norm_grid,
        "median_norm": median_norm_grid,
    }


def compute_radiometric_metrics(
    heights,
    volumes,
    mean_norm,
    median_norm,
    bands,
    sphere_heights=None,
    sphere_volumes=None,
    tau_3em=0.005,
    tau_3d=0.010,
    noise_tau=None,
):
    """
    Computes baseline and Concept 1A localized radiometric normalizations from
    extracted orthogonal heights. Preserves NaNs without synthetic fill values.
    """
    h = np.asarray(heights, dtype=np.float64)
    v = np.asarray(volumes, dtype=np.float64)
    mu = np.asarray(mean_norm, dtype=np.float64)
    med = np.asarray(median_norm, dtype=np.float64)
    K = h.shape[-1]

    h1 = h[..., 1]
    h1_safe = np.where(h1 > 1e-15, h1, np.nan)
    mu_safe = np.where(mu > 1e-15, mu, np.nan)
    med_safe = np.where(med > 1e-15, med, np.nan)

    lat_full = h[..., 2:] if K > 2 else h[..., :0]
    all_nz = h[..., 1:]

    # Pass strictly non-origin heights h[..., 1:] to volume functions so border NaNs
    # never trip the `torch.all(h[..., 0] == 0)` check inside SpecComplexTorch.
    h_nz_32 = h[..., 1:].astype(np.float32)

    out = {}
    # Legacy and truncated-volume baselines
    out["maxVol"] = np.max(v[..., 2:], axis=-1) if K > 2 else np.full(h.shape[:-1], np.nan)
    out["V_3D"] = sc_dev.calculate_3d_equivalent_volume(
        h_nz_32, bands=bands, separability_threshold=tau_3d
    ).astype(np.float64)
    out["Vol_3EM"] = sc_public.calculate_growing_volume(
        h_nz_32, bands=bands, separability_threshold=tau_3em
    ).astype(np.float64)

    # Concept 1A-1: Brightness-normalized growing volumes & lateral norms
    # Scale heights by local neighborhood norm prior to stopping rule so shadow
    # attenuation cancels cleanly in the threshold comparison.
    h_bn_mean = (h[..., 1:] / mu_safe[..., None]).astype(np.float32)
    h_bn_med = (h[..., 1:] / med_safe[..., None]).astype(np.float32)
    out["BN_Vol3EM_mean"] = sc_public.calculate_growing_volume(
        h_bn_mean, bands=bands, separability_threshold=tau_3em
    ).astype(np.float64)
    out["BN_Vol3EM_med"] = sc_public.calculate_growing_volume(
        h_bn_med, bands=bands, separability_threshold=tau_3em
    ).astype(np.float64)

    # Restore exact NaN mask where inputs were NaN (calculate_growing_volume uses 0 on degenerate tiles)
    invalid_tile = ~np.isfinite(h1) | ~np.isfinite(mu_safe)
    for key in ("V_3D", "Vol_3EM", "BN_Vol3EM_mean", "BN_Vol3EM_med"):
        out[key] = np.where(invalid_tile, np.nan, out[key])

    out["BN_Lat_L1"] = np.sum(lat_full, axis=-1) / mu_safe
    out["BN_Total_L2"] = np.sqrt(np.sum(np.square(all_nz), axis=-1)) / mu_safe
    out["BN_Med_Total_L2"] = np.sqrt(np.sum(np.square(all_nz), axis=-1)) / med_safe
    if K > 3:
        out["BN_V3_cbrt"] = np.power(np.maximum(v[..., 3], 0.0), 1.0 / 3.0) / mu_safe
    else:
        out["BN_V3_cbrt"] = np.full(h.shape[:-1], np.nan)

    # Concept 1A-2: Spine-normalized ratios (SCR & DRR) and adaptive log-volume
    out["SCR_lat_j2"] = np.sum(lat_full, axis=-1) / h1_safe
    if noise_tau is not None and noise_tau > 0:
        out["SCR_reg"] = np.sum(lat_full, axis=-1) / np.sqrt(h1 ** 2 + float(noise_tau) ** 2)
    if K > 3:
        tail3_mean = np.mean(h[..., 3:], axis=-1)
        lead2 = np.sqrt(h1 ** 2 + h[..., 2] ** 2)
        out["DRR_2_mean"] = lead2 / np.where(tail3_mean > 1e-15, tail3_mean, np.nan)
        v3 = np.where(v[..., 3] > 1e-30, v[..., 3], np.nan)
        out["lnV_adaptive"] = np.log(v3) + np.sum(
            np.log1p(h[..., 4:] / h1_safe[..., None]), axis=-1
        )

    # Concept 1A-3: Unit-hypersphere projective MaxD-OSP
    if sphere_heights is not None and sphere_volumes is not None:
        sh = np.asarray(sphere_heights, dtype=np.float64)
        sv = np.asarray(sphere_volumes, dtype=np.float64)
        out["Sphere_Total_L2"] = np.sqrt(np.sum(np.square(sh[..., 1:]), axis=-1))
        out["Sphere_Vol3EM"] = sc_public.calculate_growing_volume(
            sh[..., 1:].astype(np.float32), bands=bands, separability_threshold=tau_3em
        ).astype(np.float64)
        out["Sphere_Vol3EM"] = np.where(~np.isfinite(sh[..., 1]), np.nan, out["Sphere_Vol3EM"])
        if K > 3:
            out["Sphere_V3_cbrt"] = np.power(np.maximum(sv[..., 3], 0.0), 1.0 / 3.0)

    return out


def _robust_z_1d(arr_2d, axis, min_valid=16):
    """Computes outlier-resistant median / MAD Z-score along a chosen axis."""
    valid = np.isfinite(arr_2d)
    counts = np.sum(valid, axis=axis, keepdims=True)
    med = np.nanmedian(arr_2d, axis=axis, keepdims=True)
    mad = np.nanmedian(np.abs(arr_2d - med), axis=axis, keepdims=True)
    scale = 1.4826 * mad
    z = np.where((counts >= min_valid) & (scale > 1e-12) & valid, (arr_2d - med) / scale, np.nan)
    return z


def _rolling_strip_robust_z_gpu(arr_2d, half_h, device):
    """Vectorized rolling [r-half_h : r+half_h+1, :] cross-track median/MAD Z-score."""
    H, W = arr_2d.shape
    t = torch.from_numpy(arr_2d.astype(np.float32)).to(device)
    win_h = 2 * half_h + 1
    pad_t = torch.nn.functional.pad(
        t.unsqueeze(0).unsqueeze(0), (0, 0, half_h, half_h), mode="constant", value=float("nan")
    )  # (1, 1, H + 2*half_h, W)
    # Extract sliding row strips of shape (H, win_h * W)
    strips = pad_t.squeeze(0).squeeze(0).unfold(0, win_h, 1).reshape(H, win_h * W)
    med = torch.nanmedian(strips, dim=1)[0]
    mad = torch.nanmedian(torch.abs(strips - med.unsqueeze(1)), dim=1)[0]
    scale = 1.4826 * mad
    cnt = torch.isfinite(strips).sum(dim=1)
    ok = (cnt >= 32) & (scale > 1e-6)
    med_b = med.unsqueeze(1)
    scale_b = torch.where(ok, scale, torch.ones_like(scale)).unsqueeze(1)
    z = torch.where(ok.unsqueeze(1) & torch.isfinite(t), (t - med_b) / scale_b, torch.tensor(float("nan"), device=device))
    return z.cpu().numpy().astype(np.float64)


def apply_swath_normalizations(score_map_hw, strip_half_height=5, ring_in=5, ring_out=17, device=None):
    """
    Applies Concept 1B (pushbroom cross-track / detector-column) and Concept 1D
    (local annular ring) normalizations in native sensor geometry (H_lines, W_crosstrack).

    Operates in log-space on positive finite values and preserves NaNs strictly.
    """
    m = np.asarray(score_map_hw, dtype=np.float64)
    H, W = m.shape
    log_m = np.where(np.isfinite(m) & (m > 1e-15), np.log(m), np.nan)
    target_device = get_device(device)

    out = {"raw_log": log_m}

    # 1B-1: Pure single-scanline cross-track MAD Z-score (per row across all 320 samples)
    out["xt_line"] = _robust_z_1d(log_m, axis=1, min_valid=16)

    # 1B-1b: Rolling along-track strip cross-track MAD Z-score [r-m : r+m+1, :]
    with torch.no_grad():
        out[f"xt_strip_{2 * strip_half_height + 1}"] = _rolling_strip_robust_z_gpu(
            log_m, strip_half_height, target_device
        )

    # 1B-2: Along-track detector-column MAD Z-score (per focal-plane element c=0..319)
    out["col_detrend"] = _robust_z_1d(log_m, axis=0, min_valid=32)

    # 1B-3: Two-stage separable pushbroom normalization
    # Stage 1 removes per-column FPA / cross-track BRDF bias; Stage 2 normalizes across rolling swath
    with torch.no_grad():
        out["col_then_xt"] = _rolling_strip_robust_z_gpu(
            out["col_detrend"], strip_half_height, target_device
        )

    # 1D: Local annular (hollow-ring) MAD Z-score on GPU
    k_size = 2 * ring_out + 1
    yy, xx = np.mgrid[-ring_out : ring_out + 1, -ring_out : ring_out + 1]
    ring_mask = (np.maximum(np.abs(yy), np.abs(xx)) > ring_in).ravel()
    ring_idx = torch.from_numpy(np.where(ring_mask)[0]).to(target_device)

    t_map = torch.from_numpy(log_m.astype(np.float32)).to(target_device)
    pad_t = torch.nn.functional.pad(
        t_map.unsqueeze(0).unsqueeze(0),
        (ring_out, ring_out, ring_out, ring_out),
        mode="constant",
        value=float("nan"),
    )
    local_ring = np.full((H, W), np.nan, dtype=np.float64)
    row_chunk = 64
    with torch.no_grad():
        for r0 in range(0, H, row_chunk):
            r1 = min(H, r0 + row_chunk)
            strip_p = pad_t[:, :, r0 : r1 + 2 * ring_out, :]
            patches = torch.nn.functional.unfold(strip_p, kernel_size=k_size)  # (1, k^2, sh*W)
            ring_vals = patches[0, ring_idx, :].T  # (sh*W, n_ring)
            med_r = torch.nanmedian(ring_vals, dim=1)[0]
            mad_r = torch.nanmedian(torch.abs(ring_vals - med_r.unsqueeze(1)), dim=1)[0]
            scale_r = 1.4826 * mad_r
            valid_cnt = torch.isfinite(ring_vals).sum(dim=1)
            center_vals = t_map[r0:r1, :].reshape(-1)
            ok = (valid_cnt >= 32) & (scale_r > 1e-6) & torch.isfinite(center_vals)
            z_r = torch.where(ok, (center_vals - med_r) / scale_r, torch.tensor(float("nan"), device=target_device))
            local_ring[r0:r1, :] = z_r.view(r1 - r0, W).cpu().numpy().astype(np.float64)
    out["local_ring"] = local_ring
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    return out


def read_point_shapefile(shp_path):
    """Reads an ESRI point shapefile + DBF attributes without external GIS binaries."""
    shp_path = str(shp_path)
    dbf_path = shp_path[:-4] + ".dbf"
    with open(shp_path, "rb") as f:
        raw_shp = f.read()
    with open(dbf_path, "rb") as f:
        raw_dbf = f.read()

    num_rec, len_hdr, len_rec = struct.unpack("<IHH", raw_dbf[4:12])
    fields = []
    pos = 32
    while raw_dbf[pos] != 0x0D:
        name = raw_dbf[pos : pos + 11].split(b"\x00")[0].decode("latin1")
        flen = raw_dbf[pos + 16]
        fields.append((name, flen))
        pos += 32

    rows = []
    offset = len_hdr
    for _ in range(num_rec):
        p = offset + 1
        row = {}
        for name, flen in fields:
            row[name] = raw_dbf[p : p + flen].decode("latin1", errors="replace").strip()
            p += flen
        rows.append(row)
        offset += len_rec

    pts = []
    pos = 100
    rec_i = 0
    while pos < len(raw_shp) and rec_i < len(rows):
        _, content_len = struct.unpack(">II", raw_shp[pos : pos + 8])
        rec_bytes = raw_shp[pos + 8 : pos + 8 + content_len * 2]
        stype = struct.unpack("<I", rec_bytes[:4])[0]
        if stype in (1, 11, 21):
            x, y = struct.unpack("<dd", rec_bytes[4:20])
            pts.append((x, y, rows[rec_i]))
        pos += 8 + content_len * 2
        rec_i += 1
    return pts


def load_spectir_run(
    run_id,
    hdr_path,
    dat_path,
    igm_hdr_path,
    igm_dat_path,
    prune_bad_bands=True,
    h5_fallback_path=None,
):
    """
    Loads a SpecTIR flightline in native sensor geometry (H_lines, 320, B_bands)
    scaled to unit reflectance [0, 1], with exact bad-band mask from ENVI header
    and UTM coordinates from the corresponding IGM file.
    """
    envi_img = spectral.envi.open(hdr_path)
    bnames = envi_img.metadata.get("band names", [])
    good_mask = np.array([not b.strip().lower().startswith("band*") for b in bnames], dtype=bool)
    wavelengths = np.array([float(w) for w in envi_img.metadata["wavelength"]], dtype=np.float32) * 1000.0

    fill_val = 0
    if "data ignore value" in envi_img.metadata:
        fill_val = int(float(envi_img.metadata["data ignore value"]))
    scale_val = 10000.0
    if "reflectance scale factor" in envi_img.metadata:
        sv = envi_img.metadata["reflectance scale factor"]
        scale_val = float(sv[0]) if isinstance(sv, list) else float(sv)

    if h5_fallback_path is not None and os.path.exists(h5_fallback_path):
        with h5py.File(h5_fallback_path, "r") as f:
            grp = f["HDFEOS/GRIDS/SPECTIR/Data Fields"]
            raw = grp["surface_reflectance"][0]  # (B, H, W) int16
            cube_bhw = raw.astype(np.float32)
            # Mark exact fill_val pixels as NaN without substituting synthetic values
            cube_bhw[raw == fill_val] = np.nan
            cube_bhw /= scale_val
            cube_hwc = np.transpose(cube_bhw, (1, 2, 0))
    else:
        data_img = spectral.envi.open(hdr_path, dat_path)
        raw = np.asarray(data_img.load())  # (H, W, B)
        cube_hwc = raw.astype(np.float32)
        cube_hwc[raw == fill_val] = np.nan
        cube_hwc /= scale_val

    if prune_bad_bands:
        cube_hwc = cube_hwc[:, :, good_mask]
        wavelengths = wavelengths[good_mask]

    # Mask any non-physical out-of-range reflectance values to NaN
    bad_px = np.any((cube_hwc < -0.5) | (cube_hwc > 1.5), axis=2)
    if np.any(bad_px):
        cube_hwc[bad_px, :] = np.nan

    igm = np.asarray(spectral.envi.open(igm_hdr_path, igm_dat_path).load(), dtype=np.float64)
    return {
        "run_id": run_id,
        "cube_hwc": cube_hwc,
        "wavelengths": wavelengths,
        "good_mask": good_mask,
        "igm": igm,
    }


def project_share2012_targets_to_sensor(igm_hw2, max_dist_m=4.0, is_pm=False):
    """
    Projects official SHARE 2012 WGS-84 target shapefiles into sensor (row, col)
    coordinates via the flightline's IGM UTM Easting/Northing grid.
    Excludes non-target grass controls ('empty at 4D', 'kagas0_f', 'kagrs0_f').
    """
    gt_dir = Path(r"C:\satelliteImagery\share2012\ground_truth")
    shp_dir = gt_dir / "SPECTRAL_MEASUREMENTS_SHAPEFILES"
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True)

    east = igm_hw2[:, :, 0]
    north = igm_hw2[:, :, 1]

    afrl_shp = shp_dir / ("AFRL_PM.shp" if is_pm else "AFRL_AM.shp")
    afrl_lbl = "AFRL_PM" if is_pm else "AFRL_AM"
    sources = [
        ("Emmett_Illum", shp_dir / "IentilucciEmmettIllumination.shp", 2.0),
        (afrl_lbl, afrl_shp, 1.5),
        ("Kerekes_Targets", shp_dir / "KerekesJohn_Targets.shp", 2.0),
        ("Canham_Targets", shp_dir / "CanhamTargets.shp", 2.0),
        ("Canham_GrayCal", shp_dir / "CanhamGrayCal.shp", 2.0),
    ]

    bg_controls = {"empty at 4d", "kagas0_f", "kagrs0_f"}
    targets = []
    for group, path, radius_m in sources:
        if not path.exists():
            continue
        for lon, lat, attr in read_point_shapefile(path):
            nm = (attr.get("Comment") or attr.get("PopupInfo") or attr.get("Name") or "").strip()
            if nm.lower() in bg_controls:
                continue
            e, n = transformer.transform(lon, lat)
            d2 = (east - e) ** 2 + (north - n) ** 2
            idx = int(np.argmin(d2))
            dist = float(np.sqrt(d2.flat[idx]))
            if dist <= max_dist_m:
                r, c = np.unravel_index(idx, east.shape)
                targets.append({
                    "group": group,
                    "name": nm,
                    "row": int(r),
                    "col": int(c),
                    "utm_e": float(e),
                    "utm_n": float(n),
                    "igm_dist_m": dist,
                    "radius_px": float(radius_m),
                    "data_ref": attr.get("DATA", ""),
                })
    return targets
