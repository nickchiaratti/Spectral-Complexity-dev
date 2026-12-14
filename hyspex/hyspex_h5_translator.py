import os
import sys
import numpy as np
import h5py
from pathlib import Path
from PIL import Image

# Add parent folder & annular_volume to sys.path to find SpecComplex and hyspex_band_mask
script_dir = Path(__file__).resolve().parent
annular_dir = script_dir.parent / "spectral_complexity_tests" / "annular_volume"
for _p in (script_dir.parent, annular_dir):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import SpecComplex as sc
from hyspex_band_mask import (
    BAND_MASK_TAG,
    EXCLUDED_WINDOWS_NM,
    WL_MAX_NM,
    WL_MIN_NM,
    get_hyspex_clean_band_mask,
    write_band_mask_attrs,
)
import spectral
from scipy.signal import savgol_filter

OUTPUT_ROOT = Path("C:/satelliteImagery/hyspex")
CALIBRATION_FILE = "C:/satelliteImagery/hyspex/calibration_targets/elm_calibration_GE18_55m_01.npz"

# Ordered (input_hdr, output_dir, output_prefix) conversion jobs sharing CALIBRATION_FILE
CONVERSION_JOBS: list[tuple[str, str, str]] = [
    #(
    #    "F:/GlobusData/hyspex/20250910_GE18/dual/10092025_ge18_1cm_3_02_Mjolnir_float32_geo_VS620.hdr",
    #    str(OUTPUT_ROOT / "20250910_GE18" / "dual"),
    #    "",
    #),
    #(
    #    "F:/GlobusData/hyspex/20250910_GE18/dual/10092025_ge18_1cm_3_01_Mjolnir_float32_geo_VS620.hdr",
    #    str(OUTPUT_ROOT / "20250910_GE18" / "dual"),
    #    "",
    #),
    (
        "F:/GlobusData/hyspex/20250918_GE18/dual/GE18_55m_02_Mjolnir_float32_geo_VS620.hdr",
        str(OUTPUT_ROOT / "20250918_GE18" / "dual"),
        "18092025_",
    ),
    (
        "F:/GlobusData/hyspex/20250918_GE18/dual/GE18_55m_01_Mjolnir_float32_geo_VS620.hdr",
        str(OUTPUT_ROOT / "20250918_GE18" / "dual"),
        "18092025_",
    ),
]

SG_WAVELENGTH_GAP_NM = 15.0  # Split Savitzky-Golay filter across excluded atmospheric/splice gaps


def process_hyspex_to_h5(input_hdr, output_dir, calibration_file=CALIBRATION_FILE, output_prefix=""):
    if not os.path.exists(input_hdr):
        raise FileNotFoundError(f"Input HDR file not found: {input_hdr}")

    os.makedirs(output_dir, exist_ok=True)
    hdr_path = Path(input_hdr)
    run_id = f"{output_prefix}{hdr_path.stem}"
    output_h5 = os.path.join(output_dir, f"{run_id}.h5")
    print(f"\n--- Processing HySpex Orthorectified Data: {run_id} ---")
    print(f"Output HDF5: {output_h5}")
    
    # Determine expected image file based on header file name
    base_name = os.path.splitext(input_hdr)[0]
    expected_img = base_name + ".bsq" # Common for HySpex/PARGE
    
    if not os.path.exists(expected_img):
        # Fallback to other common extensions if .bsq is not there
        for ext in ['', '.img', '.dat', '.raw']:
            if os.path.exists(base_name + ext):
                expected_img = base_name + ext
                break
                
    if not os.path.exists(expected_img):
        raise FileNotFoundError(f"Missing ENVI data file for header '{input_hdr}'. Expected a file like '{base_name}.bsq'. This missing data problem must be corrected before proceeding.")

    # Load Image
    img = spectral.envi.open(input_hdr, image=expected_img)
    lines, samples, bands = img.shape
    print(f"Image Shape: {lines}L x {samples}S x {bands}B (dtype: {img.dtype})")
    
    # Verify file size to catch incomplete data problems
    expected_bytes = lines * samples * bands * np.dtype(img.dtype).itemsize
    header_offset = int(img.metadata.get('header offset', 0))
    expected_bytes += header_offset
    
    actual_bytes = os.path.getsize(expected_img)
    if actual_bytes < expected_bytes:
        raise ValueError(f"Data integrity problem: ENVI data file '{expected_img}' is incomplete. "
                         f"Expected at least {expected_bytes} bytes based on header dimensions, "
                         f"but found only {actual_bytes} bytes. Please correct this missing data problem before proceeding.")
    
    
    # Parse GeoTransform and CRS
    map_info = img.metadata.get('map info', [])
    gdal_transform = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    crs_wkt = img.metadata.get('coordinate system string', "")
    
    if len(map_info) >= 11:
        x_tie = float(map_info[3])
        y_tie = float(map_info[4])
        pixel_x = float(map_info[5])
        pixel_y = float(map_info[6])
        gdal_transform = [x_tie - pixel_x/2.0, pixel_x, 0.0, y_tie + pixel_y/2.0, 0.0, -pixel_y]

    # Wavelengths & single-source-of-truth clean band reduction (hyspex_band_mask.py)
    if 'wavelength' not in img.metadata:
        raise ValueError(f"Missing 'wavelength' metadata in ENVI header: {input_hdr}")
    wavelengths_native = np.array([float(w) for w in img.metadata['wavelength']], dtype='float32')
    native_bands = len(wavelengths_native)

    valid_bands_mask = get_hyspex_clean_band_mask(wavelengths_native, expected_count=None)
    valid_bands_idx = np.where(valid_bands_mask)[0]
    bands = len(valid_bands_idx)
    wavelengths = wavelengths_native[valid_bands_idx]
    print(
        f"Applying '{BAND_MASK_TAG}' band mask ({WL_MIN_NM:.0f}-{WL_MAX_NM:.0f} nm, "
        f"excluding {len(EXCLUDED_WINDOWS_NM)} atmospheric/splice windows): "
        f"retaining {bands}/{native_bands} bands."
    )
        
    # Fill value
    fill_value = -1.0
    if 'data ignore value' in img.metadata:
        fill_value = float(img.metadata['data ignore value'])
    print(f"Using Fill Value: {fill_value}")
    
    # Optional scaling factor if present
    scale_val = 1.0

    # Use Memory Map instead of loading the entire array
    print("Opening orthorectified image via memmap...")
    img_mm = img.open_memmap()
    
    scaled_fill_val = fill_value / scale_val
    
    # Auto-crop the bounding box of valid data to remove large nodata regions
    print("Determining valid data bounds for auto-cropping...")
    band_data = img_mm[:, :, valid_bands_idx[bands // 2]]
    
    # Create mask where pixel is NOT fill_value (check on raw data to avoid scaling precision errors)
    valid_mask_2d = (band_data != fill_value)
    
    valid_y, valid_x = np.nonzero(valid_mask_2d)
    if len(valid_y) == 0:
        raise ValueError(f"No valid data found in image (all pixels match fill value).")
        
    min_y, max_y = np.min(valid_y), np.max(valid_y)
    min_x, max_x = np.min(valid_x), np.max(valid_x)
    
    cropped_lines = max_y - min_y + 1
    cropped_samples = max_x - min_x + 1
    
    print(f"Original Grid: {lines}L x {samples}S")
    print(f"Cropped Grid:  {cropped_lines}L x {cropped_samples}S (min_y={min_y}, max_y={max_y}, min_x={min_x}, max_x={max_x})")
    
    # Update GeoTransform for the new cropped origin
    gdal_transform[0] = gdal_transform[0] + min_x * gdal_transform[1]
    gdal_transform[3] = gdal_transform[3] + min_y * gdal_transform[5]
    
    # --- Empirical Line Calibration (ELM) ---
    elm_gain = None
    elm_offset = None
    
    if calibration_file and os.path.exists(calibration_file):
        print(f"\n--- Loading existing ELM Calibration from {calibration_file} ---")
        cal_data = np.load(calibration_file)
        elm_gain = cal_data['gain']
        elm_offset = cal_data['offset']
        if elm_gain.shape[0] != native_bands or elm_offset.shape[0] != native_bands:
            raise ValueError(
                f"ELM calibration band count ({elm_gain.shape[0]}) does not match "
                f"native image band count ({native_bands})."
            )
        elm_gain = elm_gain[valid_bands_idx]
        elm_offset = elm_offset[valid_bands_idx]
    elif calibration_file:
        raise FileNotFoundError(f"Specified CALIBRATION_FILE not found: {calibration_file}")
    else:
        print("\n--- No ELM Calibration provided. Proceeding without reflectance conversion ---")
    # --- End ELM ---
    
    # Create HDF5
    print(f"Creating HDF5 Output at {output_h5}...")
    with h5py.File(output_h5, 'w') as out_h5:
        grp = out_h5.create_group("HDFEOS/GRIDS/HYSPEX/Data Fields")
        
        print("Initializing HDF5 Datasets...")
        chunks_dim = (1, bands, min(cropped_lines, 256), min(cropped_samples, 256))
        ds_ref = grp.create_dataset(
            "surface_reflectance", 
            shape=(1, bands, cropped_lines, cropped_samples),
            dtype=np.float32, 
            compression="gzip", 
            compression_opts=6, 
            shuffle=True, 
            fillvalue=fill_value, 
            chunks=chunks_dim
        )
        
        ds_ref.attrs['Scale_Factor'] = np.array([scale_val], dtype='float32')
        acq_time = img.metadata.get('acquisition time', 'Unknown')
        dt_str = h5py.string_dtype(encoding='ascii')
        ds_ref.attrs.create('acquisition_time', data=np.array([acq_time], dtype=dt_str))
        ds_ref.attrs.create('spacecraft_id', data=np.array(['HySpex'], dtype=dt_str))
        ds_ref.attrs['wavelengths'] = wavelengths
        write_band_mask_attrs(ds_ref, wavelengths_native, expected_count=None)
        
        # Parse and save description telemetry
        desc = img.metadata.get('description', '')
        if desc:
            ds_ref.attrs.create('sensor_description', data=np.array([desc], dtype=dt_str))
            
            import re
            matches = re.finditer(r'([A-Za-z0-9_ ]+?)\s*=\s*([A-Za-z0-9_.-]+)', desc)
            for match in matches:
                key = str(match.group(1)).strip().replace(' ', '_').lower()
                if not key:
                    continue
                val_str = match.group(2).strip()
                try:
                    if '.' in val_str:
                        val = float(val_str)
                        ds_ref.attrs[key] = np.array([val], dtype='float32')
                    else:
                        val = int(val_str)
                        ds_ref.attrs[key] = np.array([val], dtype='int32')
                except ValueError:
                    ds_ref.attrs.create(key, data=np.array([val_str], dtype=dt_str))

        if crs_wkt:
            ds_ref.attrs.create('spatial_ref', data=np.array([crs_wkt], dtype=dt_str))
        ds_ref.attrs['GeoTransform'] = np.array(gdal_transform, dtype='float64')
        
        # Initialize RGB Preview Dataset
        ds_vis = grp.create_dataset(
            "ortho_vis", 
            shape=(1, 4, cropped_lines, cropped_samples),
            dtype='uint8', 
            compression="gzip", 
            shuffle=True, 
            fillvalue=0,
            compression_opts=6
        )
        if crs_wkt:
            ds_vis.attrs.create('spatial_ref', data=np.array([crs_wkt], dtype=dt_str))
        ds_vis.attrs['GeoTransform'] = np.array(gdal_transform, dtype='float64')
        
        # Precompute contiguous clean-band segments for Savitzky-Golay filtering so smoothing
        # NEVER bleeds across dropped atmospheric/splice wavelength gaps (> SG_WAVELENGTH_GAP_NM).
        sg_split_pts = np.where(np.diff(wavelengths) > SG_WAVELENGTH_GAP_NM)[0] + 1
        sg_segments = [
            seq for seq in np.split(np.arange(bands), sg_split_pts) if len(seq) > 5
        ]
        print(
            f"Savitzky-Golay contiguous clean segments ({len(sg_segments)}): "
            + ", ".join(
                f"{wavelengths[s[0]]:.1f}-{wavelengths[s[-1]]:.1f}nm ({len(s)}b)" for s in sg_segments
            )
        )
        
        # Chunked Processing to populate HDF5 datasets
        print("Processing surface reflectance and RGBA chunks...")
        vis_bands = np.where(wavelengths < 1000.0)[0]
        vis_wavelengths = wavelengths[vis_bands]
        
        chunk_size = 256
        for y in range(min_y, max_y + 1, chunk_size):
            y_end = min(y + chunk_size, max_y + 1)
            y_out = y - min_y
            y_out_end = y_end - min_y
            
            for x in range(min_x, max_x + 1, chunk_size):
                x_end = min(x + chunk_size, max_x + 1)
                x_out = x - min_x
                x_out_end = x_end - min_x
                
                # Load spatial chunk via memmap and subset wavelengths
                chunk = img_mm[y:y_end, x:x_end, valid_bands_idx]
                chunk_float = chunk.astype(np.float32) / scale_val
                
                # Check for fill_value on raw data to avoid scaling precision errors
                valid_mask_chunk = (chunk != fill_value)
                
                if elm_gain is not None:
                    # Apply ELM using vectorized NumPy broadcasting
                    chunk_float = chunk_float * elm_gain + elm_offset
                    
                    # Apply Savitzky-Golay filter independently on each contiguous clean wavelength segment
                    for seq in sg_segments:
                        window = min(7, len(seq) if len(seq) % 2 != 0 else len(seq) - 1)
                        if window >= 3:
                            chunk_float[:, :, seq] = savgol_filter(
                                chunk_float[:, :, seq], window_length=window, polyorder=2, axis=2
                            )
                    
                    # Clamp to standard reflectance bounds (0-1) safely on valid pixels
                    chunk_float[valid_mask_chunk] = np.clip(chunk_float[valid_mask_chunk], 0.0, 1.0)
                
                # Enforce exact HDF5 fill_value to fix nodata leakage from scales
                chunk_float[~valid_mask_chunk] = fill_value
                
                # Convert to (bands, lines, samples)
                chunk_float_t = np.transpose(chunk_float, (2, 0, 1))
                
                # Write to surface_reflectance
                ds_ref[0, :, y_out:y_out_end, x_out:x_out_end] = chunk_float_t
                
                # Generate RGBA on <1000nm subset
                chunk_vis = chunk_float_t[vis_bands, :, :]
                rgba_chunk = sc.generate_rgba_from_hsi(frame_data=chunk_vis, wavelengths=vis_wavelengths, nodata=scaled_fill_val)
                rgba_chunk_t = np.transpose(rgba_chunk, (2, 0, 1))
                ds_vis[0, :, y_out:y_out_end, x_out:x_out_end] = rgba_chunk_t

        print("Exporting high-resolution ortho_vis preview (600 DPI)...")
        # Load the assembled RGBA dataset back for PNG export (it is lightweight 8-bit)
        rgba_img_raw_t = ds_vis[0, :, :, :]
        rgba_img_raw = np.transpose(rgba_img_raw_t, (1, 2, 0))
        png_path = os.path.join(output_dir, f"{run_id}_ortho_vis_preview.png")
        img_pil = Image.fromarray(rgba_img_raw, 'RGBA')
        img_pil.save(png_path, dpi=(600, 600))
        print(f"Saved: {png_path}")

    print(f"Synthesis Complete. Stack Stored at: {output_h5}")

if __name__ == "__main__":
    print(f"Starting batch HySpex -> HDF5 translation ({len(CONVERSION_JOBS)} collections, mask='{BAND_MASK_TAG}')...")
    for job_idx, (hdr_file, out_dir, out_prefix) in enumerate(CONVERSION_JOBS, start=1):
        print(f"\n================ [{job_idx}/{len(CONVERSION_JOBS)}] ================")
        process_hyspex_to_h5(hdr_file, out_dir, calibration_file=CALIBRATION_FILE, output_prefix=out_prefix)
