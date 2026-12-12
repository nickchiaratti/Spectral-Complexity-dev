"""
Cross-Sensor Spectral Complexity Volume Calibration & Correlation Analysis
=========================================================================

Refactored from the Z-score correlation script to operate directly on raw
`/HDFEOS/GRIDS/HARMONIZED/Data Fields/{RAW_METRIC}` in natural log space
(ln V_t) across the Landsat-8/9 (HLSL30), Sentinel-2A/B/C (HLSS30), and
Tanager-1 virtual constellation.

Methodology:
  1. Pools near-coincident clear acquisition pairs (<= 1.0 d for HLS pairs;
     <= 3.0 d for Tanager-1 pairs; <= 10.0 d / <= 30.0 d for intra-sensor pairs).
  2. Runs GPU-accelerated reflectance-space Iteratively Reweighted Multivariate
     Alteration Detection (IR-MAD) on paired surface reflectances strictly to
     obtain pixel invariance weights w_p(x, y) in [0, 1], rejecting cloud-mask
     leakage, water boundaries, and sub-daily moisture/phenology shifts.
  3. Fits static per-spacecraft calibration constants (alpha_s, beta_s) via
     PIF-weighted Reduced Major Axis (RMA) regression anchored to HLSL30
     (alpha = 1.0, beta = 0.0):
         ln V_cal(x, y) = alpha_s * ln V_t(x, y) + beta_s
  4. Generates joint hexbin distributions with IR-MAD regression lines,
     post-calibration verification plots, and full-archive aligned PDFs.
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import json
import h5py
import numpy as np
import torch
from scipy import linalg, stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.style as mstyle

if not hasattr(mstyle, "core"):
    mstyle.core = mstyle
import scienceplots

try:
    plt.style.use(["science", "ieee"])
    # Verify LaTeX availability once up front
    _fig_test, _ax_test = plt.subplots()
    _ax_test.set_xlabel(r"$\ln V$")
    _fig_test.canvas.draw()
    plt.close(_fig_test)
except Exception:
    plt.style.use(["science", "ieee", "no-latex"])

RAW_METRIC = "sliding_volume_map"

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
FILEPATH = r"C:\satelliteImagery\HLST30\HLST_Rochesterv2.h5"

HLS_MATCH_TOLERANCE_DAYS = 1.0
TANAGER_MATCH_TOLERANCE_DAYS = 3.0
SELF_HLS_TOLERANCE_DAYS = 5.0
SELF_TANAGER_TOLERANCE_DAYS = 30.0
MINIMUM_COMMONALITY = 0.5

LANDSAT_SPACECRAFT = ["LANDSAT_8", "LANDSAT-8", "LANDSAT_9", "LANDSAT-9"]
SENTINEL2_SPACECRAFT = [
    "Sentinel-2A",
    "SENTINEL-2A",
    "Sentinel-2B",
    "SENTINEL-2B",
    "Sentinel-2C",
    "SENTINEL-2C",
]
TANAGER_SPACECRAFT = ["Tanager-1", "TANAGER-1"]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MEDIA_DIR = os.path.join(SCRIPT_DIR, "irmad_volume_calibration")


# ==============================================================================
# ATTRIBUTE & DATA INTEGRITY HELPERS
# ==============================================================================
def _decode_str_array(arr):
    """Decodes an HDF5 byte/string attribute array into Python strings."""
    return [g.decode("utf-8") if isinstance(g, bytes) else str(g) for g in arr]


def _get_required_attr(primary_ds, fallback_ds, attr_name):
    """Retrieves a required metadata attribute from primary or fallback dataset."""
    if attr_name in primary_ds.attrs:
        return primary_ds.attrs[attr_name]
    if attr_name in fallback_ds.attrs:
        return fallback_ds.attrs[attr_name]
    raise KeyError(
        f"Missing required attribute '{attr_name}' on both "
        f"'{primary_ds.name}' and '{fallback_ds.name}'."
    )


def _extract_nodata(ds):
    """Extracts nodata sentinel from dataset attributes or HDF5 fillvalue."""
    for key in ("_FillValue", "fillvalue", "fill_value"):
        if key in ds.attrs:
            return ds.attrs[key]
    if getattr(ds, "fillvalue", None) is not None and ds.fillvalue != 0:
        return ds.fillvalue
    return None


def compute_persistent_land_mask(h5_file, ds_mask):
    """
    Computes the persistent land mask (excluding open water where Fmask water
    bit 32 occurs in >= 33% of sampled HLS acquisitions).
    """
    if "/HDFEOS/GRIDS/HLSL30/Data Fields/Fmask" in h5_file and "/HDFEOS/GRIDS/HLSS30/Data Fields/Fmask" in h5_file:
        fmask_l = h5_file["/HDFEOS/GRIDS/HLSL30/Data Fields/Fmask"]
        fmask_s = h5_file["/HDFEOS/GRIDS/HLSS30/Data Fields/Fmask"]
        shape = fmask_l.shape[1:]
        water_sum = np.zeros(shape, dtype=np.int32)
        valid_sum = np.zeros(shape, dtype=np.int32)
        for fmask in (fmask_l, fmask_s):
            for i in range(0, fmask.shape[0], 10):
                fm = fmask[i, :, :]
                val = fm != 255
                water = ((fm & 32) > 0) & val
                water_sum[val] += water[val]
                valid_sum[val] += 1
        water_ratio = np.zeros(shape, dtype=np.float32)
        nz = valid_sum > 0
        water_ratio[nz] = water_sum[nz] / valid_sum[nz]
        return ~(water_ratio >= 0.33)

    land_mask = np.zeros(ds_mask.shape[1:], dtype=bool)
    for i in range(0, ds_mask.shape[0], 10):
        land_mask |= ds_mask[i] == 0
    return land_mask


def precompute_subsampled_valid_masks(h5_file, land_mask):
    """
    Computes subsampled (::8, ::8) valid clear land masks and pixel counts across
    all frames in a single HDF5 pass for fast candidate pair screening.
    """
    harm = h5_file["/HDFEOS/GRIDS/HARMONIZED/Data Fields"]
    ds_mask = harm["common_mask"]
    ds_vol = harm[RAW_METRIC]
    lm_sub = land_mask[::8, ::8]

    val_sub = {}
    cnt_sub = {}
    for idx in range(ds_mask.shape[0]):
        m_s = ds_mask[idx, ::8, ::8]
        v_s = ds_vol[idx, ::8, ::8]
        vm = (m_s == 0) & lm_sub & (~np.isnan(v_s)) & (v_s > 0)
        val_sub[idx] = vm
        cnt_sub[idx] = int(vm.sum())
    return val_sub, cnt_sub


# ==============================================================================
# GPU-ACCELERATED IR-MAD (REFLECTANCE-SPACE PIF WEIGHTING)
# ==============================================================================
def compute_irmad_pif_weights(
    sr_1,
    sr_2,
    max_iter=20,
    tol=1e-4,
    hsi_var_explained=0.9995,
    device=None,
):
    """
    Computes Iteratively Reweighted Multivariate Alteration Detection (IR-MAD)
    Pseudo-Invariant Feature (PIF) probabilities w_p(x, y) in [0, 1] from
    paired multi-band surface reflectances using PyTorch on GPU (when available).

    For hyperspectral inputs (B > 20, e.g. Tanager-1), whitening retains leading
    principal components explaining `hsi_var_explained` variance (clamped to
    [10, 20] modes) so narrowband collinearity does not inflate chi-square DOF.
    """
    if sr_1.shape[0] != sr_2.shape[0]:
        raise ValueError(f"Mismatched pixel counts in IR-MAD: {sr_1.shape[0]} vs {sr_2.shape[0]}")
    if sr_1.shape[0] < 32:
        raise ValueError(f"Insufficient pixels ({sr_1.shape[0]}) for IR-MAD.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    X_all = torch.as_tensor(sr_1, dtype=torch.float64, device=device)
    Y_all = torch.as_tensor(sr_2, dtype=torch.float64, device=device)
    n_pix = X_all.shape[0]
    if n_pix > 60000:
        fit_idx = torch.linspace(0, n_pix - 1, 60000, device=device).long()
        X = X_all[fit_idx]
        Y = Y_all[fit_idx]
    else:
        X = X_all
        Y = Y_all

    w = torch.ones(X.shape[0], dtype=torch.float64, device=device)
    prev_s = None

    def _whiten(cov_mat, is_hsi):
        cov_np = cov_mat.detach().cpu().numpy()
        cov_np = 0.5 * (cov_np + cov_np.T)
        if not np.isfinite(cov_np).all():
            return None
        tr = float(np.trace(cov_np))
        if not np.isfinite(tr) or tr <= 0.0:
            return None
        cov_np = cov_np + (1e-10 * tr / cov_np.shape[0]) * np.eye(cov_np.shape[0])
        evals, evecs = linalg.eigh(cov_np, driver="evr")
        evals = evals[::-1]
        evecs = evecs[:, ::-1]
        pos = evals > (1e-8 * evals[0])
        evals = evals[pos]
        evecs = evecs[:, pos]
        if len(evals) == 0:
            return None
        if is_hsi and len(evals) > 12:
            cumvar = np.cumsum(evals) / np.sum(evals)
            n_keep = int(np.searchsorted(cumvar, hsi_var_explained)) + 1
            n_keep = max(min(n_keep, 20), min(10, len(evals)))
            evals = evals[:n_keep]
            evecs = evecs[:, :n_keep]
        W_np = evecs * (1.0 / np.sqrt(evals))[None, :]
        return torch.as_tensor(W_np, dtype=torch.float64, device=cov_mat.device)

    is_hsi_1 = X.shape[1] > 20
    is_hsi_2 = Y.shape[1] > 20

    s = torch.zeros(1, dtype=torch.float64, device=device)
    mx = torch.zeros(X.shape[1], dtype=torch.float64, device=device)
    my = torch.zeros(Y.shape[1], dtype=torch.float64, device=device)
    proj_x = None
    proj_y = None
    for _ in range(max_iter):
        w_sum = torch.sum(w)
        w_sq_sum = torch.sum(w * w)
        if (not torch.isfinite(w_sum)) or w_sum.item() <= 1e-12 or w_sq_sum.item() <= 1e-24:
            break
        n_eff = (w_sum * w_sum / w_sq_sum).item()
        if n_eff < 64.0:
            break
        ws = w / w_sum

        mx_new = torch.sum(ws[:, None] * X, dim=0)
        my_new = torch.sum(ws[:, None] * Y, dim=0)
        Xc = X - mx_new
        Yc = Y - my_new

        Sxx = (Xc.T * ws) @ Xc
        Syy = (Yc.T * ws) @ Yc
        Sxy = (Xc.T * ws) @ Yc

        Wx = _whiten(Sxx, is_hsi_1)
        Wy = _whiten(Syy, is_hsi_2)
        if Wx is None or Wy is None:
            break

        M_np = (Wx.T @ Sxy @ Wy).detach().cpu().numpy()
        if not np.isfinite(M_np).all():
            break
        U_svd, s_raw, Vt_svd = linalg.svd(M_np, full_matrices=False, lapack_driver="gesvd")
        s_np = np.clip(s_raw, 0.0, 1.0 - 1e-6)
        s = torch.as_tensor(s_np, dtype=torch.float64, device=device)
        k = len(s)

        mx = mx_new
        my = my_new
        proj_x = Wx @ torch.as_tensor(U_svd, dtype=torch.float64, device=device)
        proj_y = Wy @ torch.as_tensor(Vt_svd.T, dtype=torch.float64, device=device)
        U = Xc @ proj_x
        V = Yc @ proj_y
        mad = U - V
        var_mad = 2.0 * (1.0 - s)
        z = torch.sum((mad ** 2) / torch.clamp(var_mad, min=1e-9), dim=1)
        df_half = torch.tensor(0.5 * k, dtype=torch.float64, device=device)
        w_new = torch.special.gammaincc(df_half, 0.5 * z)
        if not torch.isfinite(w_new).all():
            break
        w = w_new

        if prev_s is not None and len(prev_s) == k and torch.max(torch.abs(s - prev_s)).item() < tol:
            break
        prev_s = s

    if proj_x is not None and proj_y is not None:
        if n_pix > 60000:
            w_out = torch.empty(n_pix, dtype=torch.float64, device=device)
            var_mad = 2.0 * (1.0 - s)
            df_half = torch.tensor(0.5 * len(s), dtype=torch.float64, device=device)
            for start in range(0, n_pix, 200000):
                end = min(start + 200000, n_pix)
                U_c = (X_all[start:end] - mx) @ proj_x
                V_c = (Y_all[start:end] - my) @ proj_y
                z_c = torch.sum(((U_c - V_c) ** 2) / torch.clamp(var_mad, min=1e-9), dim=1)
                w_out[start:end] = torch.special.gammaincc(df_half, 0.5 * z_c)
        else:
            w_out = w
    else:
        w_out = torch.ones(n_pix, dtype=torch.float64, device=device)

    return w_out.detach().cpu().numpy(), s.detach().cpu().numpy()


# ==============================================================================
# POOLED PIF-WEIGHTED CALIBRATION
# ==============================================================================
def fit_pif_weighted_calibration(ln_vol_1, ln_vol_2, pif_weights):
    """
    Fits symmetric IR-MAD PIF-weighted Reduced Major Axis (RMA) calibration
    mapping Sensor 2 onto Sensor 1:
        ln_vol_2_cal = alpha_2to1 * ln_vol_2 + beta_2to1

    Also returns the equivalent plot-axis line (y = slope_plot * x + intercept_plot
    with x = ln_vol_1 and y = ln_vol_2), unweighted r_raw, and PIF-weighted r_pif.
    """
    x = np.asarray(ln_vol_1, dtype=np.float64)
    y = np.asarray(ln_vol_2, dtype=np.float64)
    w = np.asarray(pif_weights, dtype=np.float64)

    w_sum = np.sum(w)
    if w_sum <= 0:
        raise ValueError("Sum of IR-MAD PIF weights must be strictly positive.")
    ws = w / w_sum

    mu_1 = float(np.sum(ws * x))
    mu_2 = float(np.sum(ws * y))
    dx = x - mu_1
    dy = y - mu_2
    sd_1 = float(np.sqrt(np.sum(ws * (dx ** 2))))
    sd_2 = float(np.sqrt(np.sum(ws * (dy ** 2))))
    if sd_1 <= 0 or sd_2 <= 0:
        raise ValueError("Zero weighted standard deviation encountered in calibration fit.")

    r_pif = float(np.sum(ws * dx * dy) / (sd_1 * sd_2))
    r_raw = float(stats.pearsonr(x, y)[0])

    sign_r = 1.0 if r_pif >= 0.0 else -1.0
    alpha_2to1 = sign_r * (sd_1 / sd_2)
    beta_2to1 = mu_1 - alpha_2to1 * mu_2

    # y = (1/alpha_2to1)*x - beta_2to1/alpha_2to1 for plotting (x=S1, y=S2)
    slope_plot = 1.0 / alpha_2to1
    intercept_plot = -beta_2to1 / alpha_2to1

    return {
        "n_pixels": int(len(x)),
        "eff_pif_count": float(np.sum(w)),
        "pif_frac_gt05": float(np.mean(w > 0.5)),
        "r_raw": r_raw,
        "r_pif": r_pif,
        "mu_1_pif": mu_1,
        "mu_2_pif": mu_2,
        "sd_1_pif": sd_1,
        "sd_2_pif": sd_2,
        "alpha_2to1": float(alpha_2to1),
        "beta_2to1": float(beta_2to1),
        "slope_plot": float(slope_plot),
        "intercept_plot": float(intercept_plot),
    }


# ==============================================================================
# DATA EXTRACTION ENGINE
# ==============================================================================
class HLST_Statistical_Extractor:
    """
    Extracts spatially aligned, quality-masked log-volume pairs from
    `/HDFEOS/GRIDS/HARMONIZED/Data Fields/{RAW_METRIC}` along with
    per-pixel IR-MAD PIF weights derived from paired surface reflectances.
    """

    def __init__(
        self,
        filepath,
        pair_name,
        sensor1_list,
        sensor2_list,
        match_tolerance_days=1.0,
        min_commonality=None,
        min_swath=None,
        land_mask=None,
        max_pairs=None,
        sub_cache=None,
    ):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"HDF5 file not found: {filepath}")

        self.filepath = filepath
        self.h5 = h5py.File(filepath, "r")
        self.pair_name = pair_name
        self.sensor1_list = sensor1_list
        self.sensor2_list = sensor2_list
        self.match_tolerance_days = match_tolerance_days
        self.min_commonality = min_commonality
        self.min_swath = min_swath
        self.max_pairs = max_pairs
        self.sub_cache = sub_cache

        harm_path = "/HDFEOS/GRIDS/HARMONIZED/Data Fields"
        if harm_path not in self.h5:
            raise KeyError(f"Required HDF5 group missing: {harm_path}")

        self.harm_grp = self.h5[harm_path]
        for req_ds in (RAW_METRIC, "common_mask"):
            if req_ds not in self.harm_grp:
                raise KeyError(f"Required dataset '{req_ds}' missing in {harm_path}")

        self.ds_vol = self.harm_grp[RAW_METRIC]
        self.ds_mask = self.harm_grp["common_mask"]

        self.times = np.asarray(
            _get_required_attr(self.ds_mask, self.ds_vol, "acquisition_time"),
            dtype=np.float64,
        )
        self.spacecrafts = _decode_str_array(
            _get_required_attr(self.ds_mask, self.ds_vol, "source_spacecraft")
        )
        self.grids = _decode_str_array(
            _get_required_attr(self.ds_mask, self.ds_vol, "source_grid")
        )
        self.source_frame_index = np.asarray(
            _get_required_attr(self.ds_mask, self.ds_vol, "source_frame_index"),
            dtype=np.int64,
        )
        self.num_frames = len(self.times)
        self.land_mask = land_mask

        self.ln_vol_1_global = np.array([], dtype=np.float64)
        self.ln_vol_2_global = np.array([], dtype=np.float64)
        self.pif_weights_global = np.array([], dtype=np.float64)
        self.sp_1_global = np.array([], dtype=object)
        self.sp_2_global = np.array([], dtype=object)
        self.accepted_pairs = 0

    def _get_land_mask(self):
        if self.land_mask is None:
            self.land_mask = compute_persistent_land_mask(self.h5, self.ds_mask)
        return self.land_mask

    def _load_reflectance_at_mask(self, h_idx, joint_mask):
        """
        Loads surface reflectance spectra exclusively at True locations of
        `joint_mask` using tight spatial bounding-box chunk slicing.
        Fails explicitly if integer scaling or fill-value attributes are absent.
        """
        grid_name = self.grids[h_idx]
        local_idx = int(self.source_frame_index[h_idx])
        sr_path = f"/HDFEOS/GRIDS/{grid_name}/Data Fields/surface_reflectance"
        if sr_path not in self.h5:
            raise KeyError(f"Required reflectance dataset missing: {sr_path}")

        ds = self.h5[sr_path]
        rs, cs = np.where(joint_mask)
        r0, r1 = int(rs.min()), int(rs.max()) + 1
        c0, c1 = int(cs.min()), int(cs.max()) + 1
        sub_mask = joint_mask[r0:r1, c0:c1]

        raw = ds[local_idx, :, r0:r1, c0:c1]
        if "all_good_wavelengths" in ds.attrs:
            gw_mask = np.asarray(ds.attrs["all_good_wavelengths"][local_idx], dtype=bool)
            raw = raw[gw_mask]

        pix = raw[:, sub_mask].T  # (N, B)
        nodata = _extract_nodata(ds)

        if np.issubdtype(pix.dtype, np.integer):
            if nodata is None:
                raise KeyError(
                    f"Integer dataset '{ds.name}' lacks '_FillValue'/'fillvalue' metadata."
                )
            if "scale_to_float" in ds.attrs:
                scale = float(ds.attrs["scale_to_float"])
            elif "scale_factor" in ds.attrs:
                sf = float(ds.attrs["scale_factor"])
                scale = (1.0 / sf) if sf > 1.0 else sf
            else:
                raise KeyError(
                    f"Integer dataset '{ds.name}' lacks 'scale_to_float' or 'scale_factor'."
                )

            valid_sr = ~(pix == nodata).any(axis=1)
            out = np.full(pix.shape, np.nan, dtype=np.float32)
            out[valid_sr] = pix[valid_sr].astype(np.float32) * scale
            return out, valid_sr

        valid_sr = np.isfinite(pix).all(axis=1)
        if nodata is not None and not np.isnan(nodata):
            valid_sr &= ~np.isclose(pix, nodata, equal_nan=True).any(axis=1)
        out = pix.astype(np.float32, copy=True)
        out[~valid_sr] = np.nan
        return out, valid_sr

    def _find_matched_pairs(self):
        """
        Matches clear acquisition pairs within `match_tolerance_days`, filtering
        candidate commonality/overlap before greedy selection so cloudy frames do
        not block clear coincident neighbors.
        """
        land_mask = self._get_land_mask()
        lm_sub = land_mask[::8, ::8]

        is_tan_1 = any("TANAGER" in s.upper() for s in self.sensor1_list)
        is_tan_2 = any("TANAGER" in s.upper() for s in self.sensor2_list)
        is_tanager_cross = is_tan_1 ^ is_tan_2
        is_self = set(self.sensor1_list) == set(self.sensor2_list)

        s1_meta = [
            (t, self.times[t])
            for t in range(self.num_frames)
            if self.spacecrafts[t] in self.sensor1_list
        ]
        s2_meta = [
            (t, self.times[t])
            for t in range(self.num_frames)
            if self.spacecrafts[t] in self.sensor2_list
        ]

        # Use shared subsampled valid land masks when provided, else compute for candidate indices
        if self.sub_cache is not None:
            val_sub, cnt_sub = self.sub_cache
        else:
            cand_indices = sorted({t for t, _ in s1_meta} | {t for t, _ in s2_meta})
            val_sub = {}
            cnt_sub = {}
            for idx in cand_indices:
                m_s = self.ds_mask[idx, ::8, ::8]
                v_s = self.ds_vol[idx, ::8, ::8]
                vm = (m_s == 0) & lm_sub & (~np.isnan(v_s)) & (v_s > 0)
                val_sub[idx] = vm
                cnt_sub[idx] = int(vm.sum())

        max_dt_sec = (
            self.match_tolerance_days * 86400.0
            if self.match_tolerance_days is not None
            else float("inf")
        )
        matched_pairs = []

        if is_tanager_cross:
            tan_meta = s1_meta if is_tan_1 else s2_meta
            hls_meta = s2_meta if is_tan_1 else s1_meta
            used_hls = set()

            for idx_tan, time_tan in tan_meta:
                vol_tan = self.ds_vol[idx_tan, :, :]
                mask_tan = self.ds_mask[idx_tan, :, :]
                swath_tan = (~np.isnan(vol_tan)) & (vol_tan > 0)
                land_swath = swath_tan & land_mask
                n_land_swath = int(np.sum(land_swath))
                if n_land_swath == 0:
                    continue
                n_valid_tan = int(np.sum((mask_tan == 0) & land_swath))
                swath_valid_ratio = n_valid_tan / n_land_swath
                if self.min_swath is not None and swath_valid_ratio < self.min_swath:
                    continue

                best_hls = None
                min_diff = float("inf")
                for idx_hls, time_hls in hls_meta:
                    if idx_hls in used_hls:
                        continue
                    diff = abs(time_tan - time_hls)
                    if diff > max_dt_sec or diff >= min_diff:
                        continue
                    # Require >= 50% clear overlap over Tanager's clear swath (screened fast, then exact)
                    if cnt_sub[idx_tan] > 0:
                        inter_sub = int((val_sub[idx_tan] & val_sub[idx_hls]).sum())
                        if inter_sub / cnt_sub[idx_tan] < 0.35:
                            continue
                    mask_hls = self.ds_mask[idx_hls, :, :]
                    vol_hls = self.ds_vol[idx_hls, :, :]
                    inter_exact = int(
                        np.sum(
                            (mask_tan == 0)
                            & (mask_hls == 0)
                            & land_mask
                            & (~np.isnan(vol_hls))
                            & (vol_hls > 0)
                            & swath_tan
                        )
                    )
                    if inter_exact / max(n_valid_tan, 1) >= 0.5:
                        min_diff = diff
                        best_hls = idx_hls

                if best_hls is not None:
                    used_hls.add(best_hls)
                    if is_tan_1:
                        matched_pairs.append({"idx_1": idx_tan, "idx_2": best_hls})
                    else:
                        matched_pairs.append({"idx_1": best_hls, "idx_2": idx_tan})

        elif is_self:
            meta = sorted(s1_meta, key=lambda x: x[1])
            for i in range(len(meta) - 1):
                idx_1, time_1 = meta[i]
                idx_2, time_2 = meta[i + 1]
                if (time_2 - time_1) <= max_dt_sec:
                    if self.min_commonality is not None:
                        n1, n2 = cnt_sub[idx_1], cnt_sub[idx_2]
                        if n1 == 0 or n2 == 0:
                            continue
                        inter_s = int((val_sub[idx_1] & val_sub[idx_2]).sum())
                        if min(inter_s / n1, inter_s / n2) < (self.min_commonality * 0.85):
                            continue
                    matched_pairs.append({"idx_1": idx_1, "idx_2": idx_2})

        else:
            used_s2 = set()
            for idx_1, time_1 in s1_meta:
                if cnt_sub[idx_1] == 0:
                    continue
                best_s2 = None
                min_diff = float("inf")
                for idx_2, time_2 in s2_meta:
                    if idx_1 == idx_2 or idx_2 in used_s2 or cnt_sub[idx_2] == 0:
                        continue
                    diff = abs(time_1 - time_2)
                    if diff > max_dt_sec or diff >= min_diff:
                        continue
                    if self.min_commonality is not None:
                        inter_s = int((val_sub[idx_1] & val_sub[idx_2]).sum())
                        comm_s = min(inter_s / cnt_sub[idx_1], inter_s / cnt_sub[idx_2])
                        if comm_s < (self.min_commonality * 0.90):
                            continue
                    min_diff = diff
                    best_s2 = idx_2

                if best_s2 is not None:
                    used_s2.add(best_s2)
                    matched_pairs.append({"idx_1": idx_1, "idx_2": best_s2})

        if self.max_pairs is not None and len(matched_pairs) > self.max_pairs:
            sel = np.linspace(0, len(matched_pairs) - 1, self.max_pairs, dtype=int)
            matched_pairs = [matched_pairs[i] for i in sel]

        return matched_pairs

    def extract_matched_distributions(self):
        """
        Extracts paired ln({RAW_METRIC}) arrays and per-pixel IR-MAD PIF
        weights across all accepted coincident pairs.
        """
        try:
            land_mask = self._get_land_mask()
            matched_pairs = self._find_matched_pairs()

            ln_v1_list, ln_v2_list, w_list = [], [], []
            sp1_list, sp2_list = [], []
            accepted = 0

            for pair in matched_pairs:
                idx_1, idx_2 = pair["idx_1"], pair["idx_2"]
                mask_1 = self.ds_mask[idx_1, :, :]
                mask_2 = self.ds_mask[idx_2, :, :]
                vol_1 = self.ds_vol[idx_1, :, :]
                vol_2 = self.ds_vol[idx_2, :, :]

                if self.min_commonality is not None:
                    valid_1 = (mask_1 == 0) & land_mask & (~np.isnan(vol_1)) & (vol_1 > 0)
                    valid_2 = (mask_2 == 0) & land_mask & (~np.isnan(vol_2)) & (vol_2 > 0)
                    n1 = int(np.sum(valid_1))
                    n2 = int(np.sum(valid_2))
                    if n1 == 0 or n2 == 0:
                        continue
                    inter = int(np.sum(valid_1 & valid_2))
                    if min(inter / n1, inter / n2) < self.min_commonality:
                        continue

                joint_mask = (
                    (mask_1 == 0)
                    & (mask_2 == 0)
                    & land_mask
                    & (~np.isnan(vol_1))
                    & (~np.isnan(vol_2))
                    & (vol_1 > 0)
                    & (vol_2 > 0)
                )
                if int(np.sum(joint_mask)) < 32:
                    continue

                sr_1, ok_1 = self._load_reflectance_at_mask(idx_1, joint_mask)
                sr_2, ok_2 = self._load_reflectance_at_mask(idx_2, joint_mask)
                ok = ok_1 & ok_2
                n_ok = int(np.sum(ok))
                if n_ok < 32:
                    continue

                w_pair, _ = compute_irmad_pif_weights(sr_1[ok], sr_2[ok])

                lv1 = np.log(vol_1[joint_mask][ok].astype(np.float64))
                lv2 = np.log(vol_2[joint_mask][ok].astype(np.float64))

                ln_v1_list.append(lv1)
                ln_v2_list.append(lv2)
                w_list.append(w_pair)
                sp1_list.append(np.full(n_ok, self.spacecrafts[idx_1], dtype=object))
                sp2_list.append(np.full(n_ok, self.spacecrafts[idx_2], dtype=object))
                accepted += 1

            self.accepted_pairs = accepted
            self.ln_vol_1_global = np.concatenate(ln_v1_list) if ln_v1_list else np.array([], dtype=np.float64)
            self.ln_vol_2_global = np.concatenate(ln_v2_list) if ln_v2_list else np.array([], dtype=np.float64)
            self.pif_weights_global = np.concatenate(w_list) if w_list else np.array([], dtype=np.float64)
            self.sp_1_global = np.concatenate(sp1_list) if sp1_list else np.array([], dtype=object)
            self.sp_2_global = np.concatenate(sp2_list) if sp2_list else np.array([], dtype=object)

            print(
                f"[{self.pair_name}] tol={self.match_tolerance_days}d: "
                f"{self.accepted_pairs} pairs accepted, {len(self.ln_vol_1_global):,} pixels",
                flush=True,
            )
            return len(self.ln_vol_1_global) > 0
        finally:
            self.h5.close()


# ==============================================================================
# PLOTTING ROUTINES
# ==============================================================================
def _save_dual_format(fig, base_name):
    """Saves high-resolution PNG and PDF figures into MEDIA_DIR."""
    os.makedirs(MEDIA_DIR, exist_ok=True)
    png_path = os.path.join(MEDIA_DIR, f"{base_name}_{RAW_METRIC}.png")
    fig.savefig(png_path, dpi=5400, pad_inches=0, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path}", flush=True)


def create_figure(
    filepath,
    comparisons,
    output_stem,
    land_mask=None,
    show_identity=False,
    sub_cache=None,
):
    """
    Extracts matched log-volume pairs + IR-MAD PIF weights for three comparisons,
    plots 1x3 joint hexbin distributions with the IR-MAD regression line overlaid,
    and returns extracted records for downstream spacecraft calibration.
    """
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.65), layout="constrained")
    hb_list = []
    first_clim = None
    extracted_results = {}

    for ax, comp in zip(axes, comparisons):
        extractor = HLST_Statistical_Extractor(
            filepath,
            comp["name"],
            comp["s1"],
            comp["s2"],
            match_tolerance_days=comp.get("tolerance", 1.0),
            min_commonality=comp.get("min_commonality", None),
            min_swath=comp.get("min_swath", None),
            land_mask=land_mask,
            max_pairs=comp.get("max_pairs", None),
            sub_cache=sub_cache,
        )
        if not extractor.extract_matched_distributions():
            ax.text(0.5, 0.5, "No Matched Pairs", transform=ax.transAxes, ha="center", va="center")
            continue

        data_1 = extractor.ln_vol_1_global
        data_2 = extractor.ln_vol_2_global
        weights = extractor.pif_weights_global
        fit = fit_pif_weighted_calibration(data_1, data_2, weights)

        extracted_results[comp["name"]] = {
            "ln_v1": data_1,
            "ln_v2": data_2,
            "weights": weights,
            "sp_1": extractor.sp_1_global,
            "sp_2": extractor.sp_2_global,
            "n_pairs": extractor.accepted_pairs,
            "fit": fit,
            "comp": comp,
        }

        if first_clim is None:
            hb = ax.hexbin(data_1, data_2, gridsize=55, cmap="cividis", bins="log", mincnt=1)
            first_clim = hb.get_clim()
        else:
            hb = ax.hexbin(
                data_1,
                data_2,
                gridsize=55,
                cmap="cividis",
                bins="log",
                mincnt=1,
                vmin=first_clim[0],
                vmax=first_clim[1],
            )
        hb_list.append(hb)

        xlim = ax.get_xlim()
        ylim = ax.get_ylim()

        x_line = np.linspace(float(np.percentile(data_1, 0.1)), float(np.percentile(data_1, 99.9)), 200)
        y_line = fit["intercept_plot"] + fit["slope_plot"] * x_line
        ax.plot(x_line, y_line, color="#D55E00", linestyle="--", lw=1.4, label="IR-MAD PIF RMA", zorder=4)

        if show_identity:
            lo = max(xlim[0], ylim[0])
            hi = min(xlim[1], ylim[1])
            ax.plot([lo, hi], [lo, hi], color="#111111", linestyle=":", lw=1.1, alpha=0.85, label="1:1", zorder=3)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

        sign_b = "+" if fit["beta_2to1"] >= 0 else "-"
        eq_text = (
            f"Pairs: {extractor.accepted_pairs}, $N$: {fit['n_pixels']:.1e}\n"
            f"$r_{{\\mathrm{{PIF}}}}$: {fit['r_pif']:.3f} ($r$: {fit['r_raw']:.3f})\n"
            f"$\\widetilde{{\\ln V}} = {fit['alpha_2to1']:.2f}\\ln V {sign_b} {abs(fit['beta_2to1']):.2f}$"
        )

        ax.set_title(comp["name"], fontsize=8.5, fontweight="bold")
        ax.set_xlabel(comp["s1_label"], fontsize=7.5)
        ax.set_ylabel(comp["s2_label"], fontsize=7.5)
        ax.tick_params(labelsize=6.5)
        ax.grid(True, linestyle="--", alpha=0.45)

        ax.text(
            0.04,
            0.96,
            eq_text,
            transform=ax.transAxes,
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="gray", pad=2.5),
            color="black",
            fontsize=5.8,
            linespacing=1.42,
            va="top",
        )

    if hb_list:
        cb = fig.colorbar(hb_list[0], ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
        cb.set_label("Pixel Pair Count", size=7)
        cb.ax.tick_params(labelsize=6)

    _save_dual_format(fig, output_stem)
    return extracted_results


def build_spacecraft_calibration_table(cross_results):
    """
    Constructs static per-spacecraft (alpha_s, beta_s) constants anchored to
    HLSL30 (alpha=1.0, beta=0.0) using pooled coincident IR-MAD PIF fits.
    """
    cal_table = {
        "LANDSAT-8": {"alpha": 1.0, "beta": 0.0, "reference": "HLSL30 (anchored)"},
        "LANDSAT-9": {"alpha": 1.0, "beta": 0.0, "reference": "HLSL30 (anchored)"},
    }

    ls_res = cross_results["Landsat vs Sentinel-2"]
    for sp in ("Sentinel-2A", "Sentinel-2B", "Sentinel-2C"):
        mask_sp = ls_res["sp_2"] == sp
        if not np.any(mask_sp):
            raise ValueError(f"Zero accepted coincident Landsat vs {sp} pixels for calibration.")
        fit_sp = fit_pif_weighted_calibration(
            ls_res["ln_v1"][mask_sp],
            ls_res["ln_v2"][mask_sp],
            ls_res["weights"][mask_sp],
        )
        cal_table[sp] = {
            "alpha": fit_sp["alpha_2to1"],
            "beta": fit_sp["beta_2to1"],
            "r_raw": fit_sp["r_raw"],
            "r_pif": fit_sp["r_pif"],
            "n_pixels": fit_sp["n_pixels"],
            "reference": "HLSL30",
        }

    lt_res = cross_results["Landsat vs Tanager"]
    fit_tan = lt_res["fit"]
    cal_table["Tanager-1"] = {
        "alpha": fit_tan["alpha_2to1"],
        "beta": fit_tan["beta_2to1"],
        "r_raw": fit_tan["r_raw"],
        "r_pif": fit_tan["r_pif"],
        "n_pixels": fit_tan["n_pixels"],
        "reference": "HLSL30",
    }

    return cal_table


def _apply_spacecraft_cal(ln_v, sp_arr, cal_table):
    """Applies static per-spacecraft affine calibration alpha_s * ln_V + beta_s."""
    out = np.empty_like(ln_v, dtype=np.float64)
    for sp in np.unique(sp_arr):
        if sp not in cal_table:
            raise KeyError(f"Spacecraft '{sp}' missing from calibration table.")
        m = sp_arr == sp
        out[m] = cal_table[sp]["alpha"] * ln_v[m] + cal_table[sp]["beta"]
    return out


def plot_calibrated_verification(cross_results, cal_table):
    """
    Verifies post-calibration alignment across all three cross-sensor pairs
    after applying the static HLSL30-anchored per-spacecraft constants.
    """
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.65), layout="constrained")
    hb_list = []
    first_clim = None

    order = ["Landsat vs Sentinel-2", "Landsat vs Tanager", "Sentinel-2 vs Tanager"]
    for ax, name in zip(axes, order):
        res = cross_results[name]
        comp = res["comp"]
        cal_1 = _apply_spacecraft_cal(res["ln_v1"], res["sp_1"], cal_table)
        cal_2 = _apply_spacecraft_cal(res["ln_v2"], res["sp_2"], cal_table)
        fit_post = fit_pif_weighted_calibration(cal_1, cal_2, res["weights"])

        if first_clim is None:
            hb = ax.hexbin(cal_1, cal_2, gridsize=55, cmap="cividis", bins="log", mincnt=1)
            first_clim = hb.get_clim()
        else:
            hb = ax.hexbin(
                cal_1,
                cal_2,
                gridsize=55,
                cmap="cividis",
                bins="log",
                mincnt=1,
                vmin=first_clim[0],
                vmax=first_clim[1],
            )
        hb_list.append(hb)

        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        lo = max(xlim[0], ylim[0])
        hi = min(xlim[1], ylim[1])
        ax.plot([lo, hi], [lo, hi], color="#111111", linestyle=":", lw=1.1, alpha=0.85, label="1:1", zorder=3)

        x_line = np.linspace(float(np.percentile(cal_1, 0.1)), float(np.percentile(cal_1, 99.9)), 200)
        y_line = fit_post["intercept_plot"] + fit_post["slope_plot"] * x_line
        ax.plot(x_line, y_line, color="#D55E00", linestyle="--", lw=1.4, label="Post-Cal IR-MAD", zorder=4)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

        sign_i = "+" if fit_post["intercept_plot"] >= 0 else "-"
        eq_text = (
            f"Calibrated $r_{{\\mathrm{{PIF}}}}$: {fit_post['r_pif']:.3f}\n"
            f"$y = {fit_post['slope_plot']:.2f}x {sign_i} {abs(fit_post['intercept_plot']):.2f}$"
        )
        ax.set_title(f"{name} (Calibrated)", fontsize=8.5, fontweight="bold")
        ax.set_xlabel(comp["s1_label"].replace(r"$\ln V$", r"$\widetilde{\ln V}$"), fontsize=7.5)
        ax.set_ylabel(comp["s2_label"].replace(r"$\ln V$", r"$\widetilde{\ln V}$"), fontsize=7.5)
        ax.tick_params(labelsize=6.5)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.text(
            0.04,
            0.96,
            eq_text,
            transform=ax.transAxes,
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="gray", pad=2.5),
            color="black",
            fontsize=5.8,
            linespacing=1.42,
            va="top",
        )

    if hb_list:
        cb = fig.colorbar(hb_list[0], ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
        cb.set_label("Pixel Pair Count", size=7)
        cb.ax.tick_params(labelsize=6)

    _save_dual_format(fig, "cross_sensor_calibrated_verification")


def plot_archive_distributions(filepath, cal_table, land_mask):
    """
    Streams all 844 frames of RAW_METRIC over valid clear land pixels
    and compares uncalibrated ln(V) vs. static IR-MAD calibrated ln(V)_cal PDFs
    across Landsat, Sentinel-2, and Tanager-1.
    """
    bins = np.linspace(-11.0, 2.0, 201)
    centers = 0.5 * (bins[:-1] + bins[1:])
    bin_w = bins[1] - bins[0]

    sensors = ("Landsat", "Sentinel-2", "Tanager-1")
    raw_hist = {s: np.zeros(len(centers), dtype=np.float64) for s in sensors}
    cal_hist = {s: np.zeros(len(centers), dtype=np.float64) for s in sensors}

    with h5py.File(filepath, "r") as h5:
        harm = h5["/HDFEOS/GRIDS/HARMONIZED/Data Fields"]
        ds_vol = harm[RAW_METRIC]
        ds_mask = harm["common_mask"]
        spacecrafts = _decode_str_array(_get_required_attr(ds_mask, ds_vol, "source_spacecraft"))
        grids = _decode_str_array(_get_required_attr(ds_mask, ds_vol, "source_grid"))

        for idx in range(ds_vol.shape[0]):
            sp = spacecrafts[idx]
            g = grids[idx].upper()
            if "HLSL30" in g:
                group_name = "Landsat"
            elif "HLSS30" in g:
                group_name = "Sentinel-2"
            else:
                group_name = "Tanager-1"

            if sp not in cal_table:
                raise KeyError(f"Spacecraft '{sp}' missing from calibration table.")

            mask = ds_mask[idx, :, :]
            vol = ds_vol[idx, :, :]
            valid = (mask == 0) & land_mask & (~np.isnan(vol)) & (vol > 0)
            if not np.any(valid):
                continue

            ln_v = np.log(vol[valid].astype(np.float64))
            ln_v_cal = cal_table[sp]["alpha"] * ln_v + cal_table[sp]["beta"]

            raw_counts, _ = np.histogram(ln_v, bins=bins)
            cal_counts, _ = np.histogram(ln_v_cal, bins=bins)
            raw_hist[group_name] += raw_counts
            cal_hist[group_name] += cal_counts

    colors = {"Landsat": "#E69F00", "Sentinel-2": "#009E73", "Tanager-1": "#D55E00"}
    fig, (ax_raw, ax_cal) = plt.subplots(1, 2, figsize=(7.16, 2.5), layout="constrained", sharey=True)

    for s in sensors:
        tot_r = np.sum(raw_hist[s]) * bin_w
        tot_c = np.sum(cal_hist[s]) * bin_w
        if tot_r > 0:
            ax_raw.plot(centers, raw_hist[s] / tot_r, color=colors[s], lw=1.4, label=s)
        if tot_c > 0:
            ax_cal.plot(centers, cal_hist[s] / tot_c, color=colors[s], lw=1.4, label=s)

    ax_raw.set_title(r"Uncalibrated $\ln V$ (\texttt{sliding\_volume\_map})", fontsize=8.5, fontweight="bold")
    ax_raw.set_xlabel(r"Native Log-Volume ($\ln V$)", fontsize=7.5)
    ax_raw.set_ylabel("Probability Density", fontsize=7.5)
    ax_raw.grid(True, linestyle="--", alpha=0.45)
    ax_raw.legend(loc="upper left", fontsize=6.5, frameon=True)
    ax_raw.tick_params(labelsize=6.5)

    ax_cal.set_title(r"IR-MAD PIF Calibrated $\widetilde{\ln V} = \alpha_s \ln V + \beta_s$", fontsize=8.5, fontweight="bold")
    ax_cal.set_xlabel(r"Calibrated Log-Volume ($\widetilde{\ln V}$, HLSL30 Scale)", fontsize=7.5)
    ax_cal.grid(True, linestyle="--", alpha=0.45)
    ax_cal.legend(loc="upper left", fontsize=6.5, frameon=True)
    ax_cal.tick_params(labelsize=6.5)

    _save_dual_format(fig, "sliding_volume_irmad_distributions_aligned")


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================
def plot_cross_sensor_correlations(filepath=FILEPATH):
    """Runs full IR-MAD cross-sensor calibration, plotting, and JSON export."""
    with h5py.File(filepath, "r") as h5:
        land_mask = compute_persistent_land_mask(
            h5, h5["/HDFEOS/GRIDS/HARMONIZED/Data Fields/common_mask"]
        )
        sub_cache = precompute_subsampled_valid_masks(h5, land_mask)

    cross_comparisons = [
        {
            "name": "Landsat vs Sentinel-2",
            "s1_label": r"Landsat $\ln V$",
            "s2_label": r"Sentinel-2 $\ln V$",
            "s1": LANDSAT_SPACECRAFT,
            "s2": SENTINEL2_SPACECRAFT,
            "tolerance": HLS_MATCH_TOLERANCE_DAYS,
            "min_commonality": MINIMUM_COMMONALITY,
        },
        {
            "name": "Landsat vs Tanager",
            "s1_label": r"Landsat $\ln V$",
            "s2_label": r"Tanager-1 $\ln V$",
            "s1": LANDSAT_SPACECRAFT,
            "s2": TANAGER_SPACECRAFT,
            "tolerance": TANAGER_MATCH_TOLERANCE_DAYS,
            "min_swath": MINIMUM_COMMONALITY,
        },
        {
            "name": "Sentinel-2 vs Tanager",
            "s1_label": r"Sentinel-2 $\ln V$",
            "s2_label": r"Tanager-1 $\ln V$",
            "s1": SENTINEL2_SPACECRAFT,
            "s2": TANAGER_SPACECRAFT,
            "tolerance": TANAGER_MATCH_TOLERANCE_DAYS,
            "min_swath": MINIMUM_COMMONALITY,
        },
    ]

    self_comparisons = [
        {
            "name": "Landsat vs Landsat",
            "s1_label": r"Landsat $\ln V(t_1)$",
            "s2_label": r"Landsat $\ln V(t_2)$",
            "s1": LANDSAT_SPACECRAFT,
            "s2": LANDSAT_SPACECRAFT,
            "tolerance": SELF_HLS_TOLERANCE_DAYS,
            "min_commonality": MINIMUM_COMMONALITY,
            "max_pairs": 35,
        },
        {
            "name": "Sentinel-2 vs Sentinel-2",
            "s1_label": r"Sentinel-2 $\ln V(t_1)$",
            "s2_label": r"Sentinel-2 $\ln V(t_2)$",
            "s1": SENTINEL2_SPACECRAFT,
            "s2": SENTINEL2_SPACECRAFT,
            "tolerance": SELF_HLS_TOLERANCE_DAYS,
            "min_commonality": MINIMUM_COMMONALITY,
            "max_pairs": 35,
        },
        {
            "name": "Tanager vs Tanager",
            "s1_label": r"Tanager-1 $\ln V(t_1)$",
            "s2_label": r"Tanager-1 $\ln V(t_2)$",
            "s1": TANAGER_SPACECRAFT,
            "s2": TANAGER_SPACECRAFT,
            "tolerance": SELF_TANAGER_TOLERANCE_DAYS,
        },
    ]

    cross_results = create_figure(
        filepath,
        cross_comparisons,
        "cross_sensor_sliding_volume_irmad",
        land_mask=land_mask,
        show_identity=False,
        sub_cache=sub_cache,
    )
    create_figure(
        filepath,
        self_comparisons,
        "self_sensor_sliding_volume_irmad",
        land_mask=land_mask,
        show_identity=True,
        sub_cache=sub_cache,
    )

    cal_table = build_spacecraft_calibration_table(cross_results)
    os.makedirs(MEDIA_DIR, exist_ok=True)
    json_path = os.path.join(MEDIA_DIR, "irmad_spacecraft_calibration.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(cal_table, f, indent=2)
    print(f"\nSaved static spacecraft calibration table to: {json_path}")
    for sp, vals in cal_table.items():
        print(
            f"  {sp:12s} | alpha={vals['alpha']:.4f}, beta={vals['beta']:+.4f}"
            + (f", r_pif={vals['r_pif']:.3f} (N={vals['n_pixels']:,})" if "r_pif" in vals else "")
        )

    plot_calibrated_verification(cross_results, cal_table)
    plot_archive_distributions(filepath, cal_table, land_mask)


if __name__ == "__main__":
    plot_cross_sensor_correlations()
