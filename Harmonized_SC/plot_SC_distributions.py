import os
import glob
import argparse
import h5py
import numpy as np
import matplotlib.pyplot as plt
import importlib.util
from scipy import stats

try:
    import scienceplots
    plt.style.use(['science', 'ieee', 'no-latex'])
except AttributeError:
    # Matplotlib >= 3.11 removed matplotlib.style.core.read_style_directory used by scienceplots 2.2.1
    _sp_spec = importlib.util.find_spec('scienceplots')
    if _sp_spec is not None and _sp_spec.origin is not None:
        _styles_dir = os.path.join(os.path.dirname(_sp_spec.origin), 'styles')
        plt.style.use([
            os.path.join(_styles_dir, 'science.mplstyle'),
            os.path.join(_styles_dir, 'journals', 'ieee.mplstyle'),
            os.path.join(_styles_dir, 'misc', 'no-latex.mplstyle'),
        ])
MEDIA_DIR = "./media"
out_dir = r"C:\satelliteImagery\HLST30"
#SOURCE_DATA = r"F:\Resilio\IMGS 890 Research\JSTARS-Spectral-Complexity\source_data\HLST_Rochesterv2_Harmonized_SC_EM-7_Norm-None.h5"
SOURCE_DATA = r"C:\satelliteImagery\HLST30\HLST_Rochesterv2.h5"

NORMALIZED_METRIC = "growing_volume_z_score"
BASE_METRIC = "growing_volume_map"

def get_file_path(location):
    return SOURCE_DATA

def generate_publication_plots(target_location='Tait', h5_path=None):
    if h5_path is None:
        h5_path = get_file_path(target_location)

    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"Critical Data Integrity Error: Target HDF5 file not found at {h5_path}")

    with h5py.File(h5_path, 'r') as h5_file:
        dset_path = f'/HDFEOS/GRIDS/HARMONIZED/Data Fields/{NORMALIZED_METRIC}'
        if dset_path not in h5_file:
            raise KeyError(f"Critical Data Integrity Error: {dset_path} not found in HDF5 file.")
        
        dset = h5_file[dset_path]
        mask_dset_path = '/HDFEOS/GRIDS/HARMONIZED/Data Fields/common_mask'
        mask_dset = h5_file[mask_dset_path] if mask_dset_path in h5_file else None
        grids = dset.attrs['source_grid']
        
        grids_str = [g if isinstance(g, str) else g.decode('utf-8') for g in grids]
        sensors = {'Landsat': [], 'Sentinel': [], 'Tanager': []}
        for i, g in enumerate(grids_str):
            gu = g.upper()
            if 'HLSL30' in gu:
                sensors['Landsat'].append(i)
            elif 'HLSS30' in gu:
                sensors['Sentinel'].append(i)
            else:
                sensors['Tanager'].append(i)

        sensor_z_samples = {}
        for s_name, s_idx in sensors.items():
            if not s_idx: continue
            sampled_frames = s_idx
            arr = dset[sampled_frames]
            if mask_dset is not None:
                mask_arr = mask_dset[sampled_frames]
                valid_z = arr[(mask_arr == 0) & ~np.isnan(arr)]
            else:
                valid_z = arr[~np.isnan(arr)]
            if len(valid_z) > 0:
                sensor_z_samples[s_name] = valid_z

        raw_dset_path = f'/HDFEOS/GRIDS/HARMONIZED/Data Fields/{BASE_METRIC}'
        sensor_raw_samples = {}
        all_raw_list = []
        if raw_dset_path in h5_file and mask_dset is not None:
            raw_dset = h5_file[raw_dset_path]
            for s_name, s_idx in sensors.items():
                if not s_idx: continue
                sampled_frames = s_idx
                raw_arr = raw_dset[sampled_frames]
                mask_arr = mask_dset[sampled_frames]
                valid_raw = raw_arr[(mask_arr == 0) & ~np.isnan(raw_arr) & (raw_arr > 0)]
                if len(valid_raw) > 0:
                    sensor_raw_samples[s_name] = valid_raw
                    all_raw_list.append(valid_raw)
        raw_samples = np.concatenate(all_raw_list) if all_raw_list else np.array([])

    colors = {
        'Landsat': '#E69F00',
        'Sentinel': '#009E73',
        'Tanager': '#D55E00'
    }

    
    os.makedirs(out_dir, exist_ok=True)

    # ---------------------------------------------------------
    # 1. Z-Score Density Plot (All 3 Sensors)
    # ---------------------------------------------------------
    fig_z, ax_z = plt.subplots(figsize=(3.5, 2.1))
    z_grid = np.linspace(-4, 4, 200)
    norm_pdf = (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * z_grid**2)
    ax_z.plot(z_grid, norm_pdf, 'k--', linewidth=1.5, label=r"$\mathcal{N}(0, 1)$", zorder=4)

    for s_name, s_vals in sensor_z_samples.items():
        if len(s_vals) == 0: continue
        counts_hist, bins = np.histogram(s_vals, bins=200, range=(-4, 4), density=True)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        ax_z.plot(bin_centers, counts_hist, '-', color=colors[s_name], linewidth=1.5, label=s_name, alpha=0.85)

    ax_z.set_xlabel(r"Standardized Score ($Z$)", fontsize=9)
    ax_z.set_ylabel("Probability Density", fontsize=9)
    ax_z.legend(loc='upper right', frameon=True, fontsize=8)
    ax_z.grid(True, linestyle='--', alpha=0.4)
    ax_z.set_xlim(-4, 4)
    
    out_z_path = os.path.join(out_dir, f"zscore_distributions_aligned_{NORMALIZED_METRIC}.png")
    fig_z.savefig(out_z_path, dpi=600, bbox_inches='tight')

    plt.close(fig_z)
    print(f"Saved {out_z_path}")

    # ---------------------------------------------------------
    # 2. Raw Log Density Plots (Vertically Stacked)
    # ---------------------------------------------------------
    sensor_names_order = ['Landsat', 'Sentinel', 'Tanager']
    fig_raw, axes_raw = plt.subplots(3, 1, figsize=(3.5, 4.0), sharex=True)
    
    if len(raw_samples) > 0:
        log10_samples = np.log10(raw_samples)
        x_min_log, x_max_log = np.percentile(log10_samples, 0.1), np.percentile(log10_samples, 99.999)
    else:
        x_min_log, x_max_log = -6, -2

    for idx, s_name in enumerate(sensor_names_order):
        ax = axes_raw[idx]
        if s_name in sensor_raw_samples and len(sensor_raw_samples[s_name]) > 0:
            s_vals = sensor_raw_samples[s_name]
            log10_vals = np.log10(s_vals)
            
            mu_raw = np.mean(s_vals)
            std_raw = np.std(s_vals)
            mu_log = np.mean(log10_vals)
            std_log = np.std(log10_vals)
            skew_log = stats.skew(log10_vals)
            kurt_log = stats.kurtosis(log10_vals)
            n_pixels = len(log10_vals)

            counts, bins = np.histogram(log10_vals, bins=200, range=(x_min_log, x_max_log), density=False)
            bin_width = bins[1] - bins[0]
            
            ax.stairs(counts, 10**bins, fill=True, color=colors[s_name], alpha=0.85, label=r"Empirical")

            grid_log = np.linspace(x_min_log, x_max_log, 200)
            pdf_log = stats.norm.pdf(grid_log, mu_log, std_log)
            scaled_pdf = pdf_log * n_pixels * bin_width
            ax.plot(10**grid_log, scaled_pdf, 'k-', linewidth=1.2, label=r"Log-Normal PDF", alpha=0.8)

            text_str = (
                f"{s_name}\n"
                f"Pixels: {n_pixels:.1e}\n"
                f"Mean: {mu_raw:.1e}\n"
                f"Std: {std_raw:.1e}\n"
                #f"Log-Mean: {mu_log:.2f}\n"
                #f"Log-StdDev: {std_log:.2f}\n"
                f"Skewness: {skew_log:.2f}\n"
                f"Kurtosis: {kurt_log:.2f}"
            )
            
            if idx < 2:
                text_x, text_y = 0.98, 0.95
                ha, va = 'right', 'top'
            else:
                text_x, text_y = 0.02, 0.95
                ha, va = 'left', 'top'
                
            ax.text(text_x, text_y, text_str, transform=ax.transAxes, fontsize=6.5, 
                    verticalalignment=va, horizontalalignment=ha, 
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9, edgecolor='gray'))
        else:
            ax.text(0.5, 0.5, f"No Data", transform=ax.transAxes, ha='center', va='center', fontsize=9, color='gray')
            
        ax.set_ylabel("Frequency", fontsize=8)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.set_xscale('log')
        ax.set_xlim(10**x_min_log, 10**x_max_log)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
        
        if idx == 0:
            ax.legend(loc='lower right', frameon=True, fontsize=7)
            
        if idx == 2:
            ax.set_xlabel(r"Spectral Complexity (Log Scale)", fontsize=9)

    fig_raw.tight_layout()
    # Adjust to make sure xlabel is visible
    fig_raw.subplots_adjust(hspace=0.15)
    
    out_raw_path = os.path.join(out_dir, f"raw_log_distributions_stacked_{BASE_METRIC}.png")
    fig_raw.savefig(out_raw_path, dpi=600, pad_inches=0, bbox_inches='tight')
    plt.close(fig_raw)
    print(f"Saved {out_raw_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate publication distributions")
    parser.add_argument('--location', '-l', type=str, default='Rochesterv2', help="Target location name")
    args = parser.parse_args()
    generate_publication_plots(target_location=args.location)
