import os
import math
import warnings
from warnings import simplefilter
import numpy as np
from scipy import ndimage
from scipy.ndimage import uniform_filter


def maximumDistance(data, num_endmembers, chunk_size=50000):
    '''
    Memory-optimized MaxD geometric simplex extraction.
    Utilizes strict float32 typing and chunked vector broadcasting to 
    prevent ArrayMemoryErrors on hyperspectral (300+ band) datasets.
    
    Returns:
        endmembers [bands, num_endmembers]
        endmembers_index [1, num_endmembers]
    '''      
    image2D = np.reshape(data, (data.shape[0] * data.shape[1], data.shape[2]), order="F")

    if np.min(image2D) < 0:
        warnings.warn('Data contains negative values')
        image2D = np.clip(image2D, 0, 2)
    if np.max(image2D) > 1:
        warnings.warn('Data contains values greater than 1')
        image2D = np.clip(image2D, 0, 1)

    valid_mask = ~np.isnan(image2D).any(axis=1)
    
    # Strict NaN Enforcement: Reject entirely if ANY pixels are missing
    if not valid_mask.all():
        return np.full((image2D.shape[1], num_endmembers), np.nan), np.full((1, num_endmembers), np.nan)
        
    if np.sum(valid_mask) < num_endmembers:
        return np.full((image2D.shape[1], num_endmembers), np.nan), np.full((1, num_endmembers), np.nan)

    valid_data = image2D[valid_mask].astype(np.float32)
    valid_indices = np.where(valid_mask)[0]

    data_t = np.transpose(valid_data)
    num_bands, num_pix = data_t.shape

    magnitude = np.linalg.norm(data_t, axis=0)
    idx1 = np.argmax(magnitude)
    idx2 = np.argmin(magnitude)

    endmembers = np.zeros([num_bands, num_endmembers], dtype=np.float32)
    endmembers_index = np.zeros([1, num_endmembers], dtype=int)   

    endmembers[:, 0] = data_t[:, idx1]
    endmembers[:, 1] = data_t[:, idx2]
    
    endmembers_index[0, 0] = valid_indices[idx1]
    endmembers_index[0, 1] = valid_indices[idx2]

    # Pre-allocate strictly as float32 to prevent memory doubling
    data_proj = data_t.copy()
    identity_matrix = np.identity(num_bands, dtype=np.float32)

    for i in range(2, num_endmembers):
        diff = data_proj[:, idx2:idx2+1] - data_proj[:, idx1:idx1+1]
        
        # Enforce float32 on the pseudoinverse to prevent float64 upcasting during matmul
        pseudo = np.linalg.pinv(diff).astype(np.float32)
        proj_operator = (identity_matrix - np.matmul(diff, pseudo)).astype(np.float32)

        # EVIDENCE-BASED FIX: Chunked In-Place Projection
        # Applies the projection matrix in memory-safe chunks rather than generating 
        # a new massive array across the entire image space simultaneously.
        for c in range(0, num_pix, chunk_size):
            c_end = min(c + chunk_size, num_pix)
            data_proj[:, c:c_end] = np.matmul(proj_operator, data_proj[:, c:c_end])

        idx1 = idx2
        vec = data_proj[:, idx2:idx2+1] 
            
        # EVIDENCE-BASED FIX: Chunked Distance Calculation
        # Prevents NumPy from allocating a massive intermediate array for np.square()
        diff_new = np.zeros(num_pix, dtype=np.float32)
        for c in range(0, num_pix, chunk_size):
            c_end = min(c + chunk_size, num_pix)
            chunk = data_proj[:, c:c_end]
            diff_new[c:c_end] = np.sum(np.square(vec - chunk), axis=0)
            
        idx2 = np.argmax(diff_new)

        endmembers[:, i] = data_t[:, idx2]
        endmembers_index[0, i] = valid_indices[idx2]

    return endmembers, endmembers_index

def calcGramLocalVolumes(endmembers, localization_vector):
    """
    Calculates the Local Gram matrix.
    1. Subtracts the localization vector from all other endmembers (centering the simplex on x).
    2. Calculates the Gram matrix of these centered vectors.
    3. Calculates the parallelotope volume estimate for 1 through N endmembers
    4. Returns volume values in an array of length N
    """
    # Reduce to current number of endmembers
    # Shape: (Bands, N)
    localized_vectors = endmembers - localization_vector[:, np.newaxis]

    # Calculate Gram Matrix
    # G = V^T * V (Shape: N x N)
    gram = np.matmul(localized_vectors.T, localized_vectors)
    
    # Initialize array to store the volume sequence
    N = gram.shape[0]
    volumes = np.zeros(N)
    
    # Calculate the parallelotope volume estimate for 1 through N endmembers
    for i in range(1, N + 1):
        # Extract the i x i top-left submatrix
        sub_gram = gram[:i, :i]
        
        # Calculate the Gramian determinant
        det = np.linalg.det(sub_gram)
        
        # Guard against floating-point inaccuracies that can cause tiny 
        # negative determinants near the linear dependence threshold
        if det < 0:
            det = 0.0
            
    # Volume is the square root of the Gramian determinant
        volumes[i-1] = np.sqrt(det)
        
    return volumes

def process_volume_sliding_tile_batch(batch_data, tile_size, stride, num_endmembers):
    """
    Batched sliding window processing across multiple spatial patch tiles on CPU.

    Args:
        batch_data: ndarray of shape (B, bands, height, width) or (bands, height, width).
        tile_size: int, spatial window size (e.g., 3).
        stride: int, sliding window stride.
        num_endmembers: int, maximum number of endmembers to extract per tile.

    Returns:
        final_maps: ndarray of shape (B, height, width) or (height, width).
    """
    is_3d = (batch_data.ndim == 3)
    if is_3d:
        batch_data = batch_data[np.newaxis, ...]

    B, bands, height, width = batch_data.shape
    final_maps = np.zeros((B, height, width), dtype=np.float32)

    for b in range(B):
        final_maps[b] = process_volume_sliding_tile(batch_data[b], tile_size, stride, num_endmembers)

    if is_3d:
        return final_maps[0]
    return final_maps


def process_volume_sliding_tile(frame_data, tile_size, stride, num_endmembers):
    """
    Sliding window processing.
    Strict Validity: Window is only processed if ALL pixels are valid.
    Output is masked with NaN for any pixel identified as invalid.
    """
    if hasattr(frame_data, "ndim") and frame_data.ndim == 4:
        return process_volume_sliding_tile_batch(frame_data, tile_size, stride, num_endmembers)

    bands, height, width = frame_data.shape
    img = np.transpose(frame_data, (1, 2, 0))
    
    out_h = (height - tile_size) // stride + 1
    out_w = (width - tile_size) // stride + 1
    center_offset = tile_size // 2
    
    neighborhood_map = np.full((height, width), np.nan, dtype=np.float32)
    
    for y_start in range(0, height - tile_size + 1, stride):
        for x_start in range(0, width - tile_size + 1, stride):
            y_end, x_end = y_start + tile_size, x_start + tile_size
            
            tile = img[y_start:y_end, x_start:x_end, :]
            
            # Pre-emptive validity check to prevent inpainting/smearing
            if np.isnan(tile).any():
                continue
                
            endmembers, _ = maximumDistance(tile, num_endmembers)

            minimum_endmember = endmembers[:, 1] #selecting the normalization translation vector
            remaining_endmembers = np.delete(endmembers, 1, axis=1) # removing the normalization factor
            volumes = calcGramLocalVolumes(remaining_endmembers, minimum_endmember)
            volumes = np.insert(volumes,0,0.0) # correcting the volume indexing

            
            if len(volumes) > 2:
                vol_val = np.max(volumes[2:])
            else:
                vol_val = 0.0
                
            cy = y_start + center_offset
            cx = x_start + center_offset
            neighborhood_map[cy, cx] = vol_val

    clean_neighborhood = np.nan_to_num(neighborhood_map, nan=0.0)
    valid_binary = ~np.isnan(neighborhood_map)
    
    sum_map = uniform_filter(clean_neighborhood, size=tile_size, mode='constant', cval=0.0) 
    count_map = uniform_filter(valid_binary.astype(np.float32), size=tile_size, mode='constant', cval=0.0)
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        final_map = np.where(count_map > 0, sum_map / count_map, np.nan)
        
    return final_map


def _extract_localized_heights(endmembers):
    """
    Computes sequential orthogonal projection heights (h_1=0, h_2, ..., h_k)
    from raw MaxD endmembers localized to the minimum-norm endmember (index 1).

    Args:
        endmembers: ndarray of shape (bands, num_endmembers).

    Returns:
        heights: ndarray of shape (num_endmembers,) where heights[0] = 0.0 (origin)
                 and heights[m] corresponds to endmember k = m + 1.
    """
    num_bands, num_endmembers = endmembers.shape
    heights = np.zeros(num_endmembers, dtype=np.float32)
    if num_endmembers < 2 or np.isnan(endmembers).any():
        return heights

    epsilon = np.sqrt(num_bands) * np.finfo(np.float32).eps
    origin = endmembers[:, 1].astype(np.float64)
    u_basis = np.zeros((num_bands, num_endmembers - 1), dtype=np.float64)

    # First orthogonal vector (max-norm endmember at index 0 relative to min-norm origin at index 1)
    v_first = endmembers[:, 0].astype(np.float64) - origin
    h1 = float(np.linalg.norm(v_first))
    if h1 <= epsilon:
        return heights

    heights[1] = np.float32(h1)
    u_basis[:, 0] = v_first / h1

    for i in range(2, num_endmembers):
        x_new = endmembers[:, i].astype(np.float64) - origin
        k = i - 1
        u_k = u_basis[:, :k]
        coeffs = u_k.T @ x_new
        v_new = x_new - u_k @ coeffs
        h_j = float(np.linalg.norm(v_new))
        if h_j <= epsilon:
            break
        heights[i] = np.float32(h_j)
        u_basis[:, k] = v_new / h_j

    return heights


def calculate_growing_volume(heights, bands, separability_threshold=0.005):
    """
    Computes the 3-Endmember Normalized Growing Volume (Vol^{3EM}_{n*}) with a floor
    at k = 3 endmembers (2 non-zero heights: h_2 * h_3, matching maxVol) and a 0.5%
    reflectance stopping rule for higher-order terms (j >= 4):

        h_crit = separability_threshold * sqrt(bands)
        Vol^{3EM}_{n*} = (h_2 * h_3) + sum_{j=4}^{n*} ( prod_{k=2}^{j} h_k )^(2 / (j - 1))

    where n* >= 3 is the last endmember prior to the first h_k < h_crit. When fewer than
    4 endmembers meet h_k >= h_crit, this reduces identically to the 3-endmember base
    volume (h_2 * h_3).

    Args:
        heights: ndarray of shape (..., num_endmembers) with heights[..., 0] == 0.0 (origin),
                 or (..., num_endmembers - 1) containing [h_2, h_3, ..., h_n] directly.
        bands: int, number of spectral bands (B).
        separability_threshold: float, minimum reflectance separation threshold (default 0.005 = 0.5%).

    Returns:
        vol_3em: ndarray of shape heights.shape[:-1] (or float scalar for 1D input).
    """
    h_arr = np.asarray(heights, dtype=np.float64)
    is_1d = (h_arr.ndim == 1)
    if is_1d:
        h_arr = h_arr[np.newaxis, :]

    if h_arr.shape[-1] > 1 and np.all(h_arr[..., 0] == 0.0):
        h_nz = h_arr[..., 1:]
    else:
        h_nz = h_arr

    M = h_nz.shape[-1]  # Number of non-zero heights [h_2, ..., h_n] (k = 2..num_endmembers)
    if M < 2:
        out = np.zeros(h_arr.shape[:-1], dtype=np.float32)
        return float(out[0]) if is_1d else out

    h_nz = np.clip(h_nz, 0.0, None)
    cum_prod = np.cumprod(h_nz, axis=-1)              # cum_prod[..., j-2] = prod_{k=2}^{j} h_k

    m_steps = np.arange(2, M + 1, dtype=np.float64)   # j - 1 for j = 3..n (exponents: 1, 2/3, 2/4, ...)
    norm_terms = np.power(cum_prod[..., 1:], 2.0 / m_steps)

    # Stop accumulating terms once any height drops below h_crit, always keeping the j=3 floor (h_2 * h_3)
    h_crit = float(separability_threshold) * math.sqrt(float(bands))
    valid_prefix = np.cumprod(h_nz >= h_crit, axis=-1, dtype=bool)
    include_term = valid_prefix[..., 1:].copy()
    include_term[..., 0] = True

    vol_3em = np.sum(np.where(include_term, norm_terms, 0.0), axis=-1).astype(np.float32)
    if is_1d:
        return float(vol_3em[0])
    return vol_3em


def process_growing_volume_sliding_tile_batch(
    batch_data,
    tile_size,
    stride,
    num_endmembers,
    separability_threshold=0.005,
    return_neighborhood=False,
):
    """
    Batched CPU sliding window computation for the 3-Endmember Normalized Growing Volume.
    """
    is_3d = (batch_data.ndim == 3)
    if is_3d:
        batch_data = batch_data[np.newaxis, ...]

    B, bands, height, width = batch_data.shape
    final_maps = np.zeros((B, height, width), dtype=np.float32)
    neighborhood_maps = np.zeros((B, height, width), dtype=np.float32) if return_neighborhood else None

    for b in range(B):
        res = process_growing_volume_sliding_tile(
            batch_data[b],
            tile_size,
            stride,
            num_endmembers,
            separability_threshold=separability_threshold,
            return_neighborhood=return_neighborhood,
        )
        if return_neighborhood:
            final_maps[b], neighborhood_maps[b] = res
        else:
            final_maps[b] = res

    if is_3d:
        if return_neighborhood:
            return final_maps[0], neighborhood_maps[0]
        return final_maps[0]

    if return_neighborhood:
        return final_maps, neighborhood_maps
    return final_maps


def _geometric_mean_sliding_filter(neighborhood_map, tile_size):
    """
    Applies a tile_size x tile_size geometric-mean spatial filter exp(mean(log(V)))
    over valid positive neighborhood values, preserving NaN where no valid windows exist.
    """
    is_valid = ~np.isnan(neighborhood_map)
    pos_valid = is_valid & (neighborhood_map > 0.0)

    log_vals = np.zeros_like(neighborhood_map, dtype=np.float64)
    log_vals[pos_valid] = np.log(neighborhood_map[pos_valid].astype(np.float64))

    log_sum = uniform_filter(log_vals, size=tile_size, mode='constant', cval=0.0)
    pos_count = uniform_filter(pos_valid.astype(np.float64), size=tile_size, mode='constant', cval=0.0)
    valid_count = uniform_filter(is_valid.astype(np.float64), size=tile_size, mode='constant', cval=0.0)

    min_count = 0.5 / float(tile_size * tile_size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        geom_vals = np.where(pos_count > min_count, np.exp(log_sum / pos_count), 0.0)
        final_map = np.where(valid_count > min_count, geom_vals, np.nan).astype(np.float32)

    return final_map


def process_growing_volume_sliding_tile(
    frame_data,
    tile_size,
    stride,
    num_endmembers,
    separability_threshold=0.005,
    return_neighborhood=False,
):
    """
    CPU sliding window computation for the 3-Endmember Normalized Growing Volume (Vol^{3EM}_{n*})
    with 0.5% reflectance stopping criterion (k=3 floor) and geometric-mean spatial averaging.
    """
    if hasattr(frame_data, "ndim") and frame_data.ndim == 4:
        return process_growing_volume_sliding_tile_batch(
            frame_data,
            tile_size,
            stride,
            num_endmembers,
            separability_threshold=separability_threshold,
            return_neighborhood=return_neighborhood,
        )

    if num_endmembers > tile_size * tile_size:
        warnings.warn(f"Clamping num_endmembers ({num_endmembers}) to tile pixel count ({tile_size * tile_size})")
        num_endmembers = tile_size * tile_size

    bands, height, width = frame_data.shape
    img = np.transpose(frame_data, (1, 2, 0))
    center_offset = tile_size // 2

    neighborhood_map = np.full((height, width), np.nan, dtype=np.float32)

    for y_start in range(0, height - tile_size + 1, stride):
        for x_start in range(0, width - tile_size + 1, stride):
            y_end, x_end = y_start + tile_size, x_start + tile_size
            tile = img[y_start:y_end, x_start:x_end, :]

            if np.isnan(tile).any():
                continue

            endmembers, _ = maximumDistance(tile, num_endmembers)
            heights = _extract_localized_heights(endmembers)
            vol_val = calculate_growing_volume(heights, bands, separability_threshold=separability_threshold)

            cy = y_start + center_offset
            cx = x_start + center_offset
            neighborhood_map[cy, cx] = vol_val

    final_map = _geometric_mean_sliding_filter(neighborhood_map, tile_size)

    if return_neighborhood:
        return final_map, neighborhood_map
    return final_map

def calculate_global_z_score_batch(volume_array, valid_pixel_mask=None, array_mean=None, array_std=None):
    """
    Calculates global Z-scores across a batch of spectral complexity volume frames (B, H, W).

    Args:
        volume_array (np.ndarray): 3D array [batch, height, width] of spectral complexity volumes.
        valid_pixel_mask (np.ndarray, optional): Boolean 2D or 3D mask of valid pixels.
        array_mean (float or np.ndarray, optional): Pre-computed mean(s) (in log space).
        array_std (float or np.ndarray, optional): Pre-computed standard deviation(s) (in log space).

    Returns:
        tuple: (z_scores, array_mean, array_std)
            - z_scores (np.ndarray): 3D array [batch, height, width] of Z-scores.
            - array_mean: Mean(s) used for normalization.
            - array_std: Standard deviation(s) used for normalization.
    """
    B, height, width = volume_array.shape
    z_scores = np.full((B, height, width), np.nan, dtype=np.float32)
    global_valid_mask = volume_array > 0.0

    if array_mean is not None and array_std is not None:
        mean_arr = np.asarray(array_mean, dtype=np.float32)
        std_arr = np.asarray(array_std, dtype=np.float32)

        if mean_arr.ndim == 0:
            mean_arr = np.full((B, 1, 1), float(mean_arr), dtype=np.float32)
            std_arr = np.full((B, 1, 1), float(std_arr), dtype=np.float32)
        elif mean_arr.ndim == 1:
            mean_arr = mean_arr[:, np.newaxis, np.newaxis]
            std_arr = std_arr[:, np.newaxis, np.newaxis]

        if valid_pixel_mask is not None:
            mask_val = np.asarray(valid_pixel_mask, dtype=bool)
            if mask_val.ndim == 2:
                mask = global_valid_mask & mask_val[np.newaxis, :, :]
            else:
                mask = global_valid_mask & mask_val
        else:
            mask = global_valid_mask

        valid_eval = mask & (std_arr > 0) & (~np.isnan(mean_arr))
        with np.errstate(divide="ignore", invalid="ignore"):
            z_scores = np.where(valid_eval, (np.log(volume_array) - mean_arr) / std_arr, np.nan)

        return z_scores, array_mean, array_std
    else:
        for b in range(B):
            vm = valid_pixel_mask[b] if (valid_pixel_mask is not None and valid_pixel_mask.ndim == 3) else valid_pixel_mask
            z_scores[b], _, _ = calculate_global_z_score(volume_array[b], valid_pixel_mask=vm)
        return z_scores, np.nan, np.nan


def calculate_global_z_score(volume_array, valid_pixel_mask=None, array_mean=None, array_std=None):
    """
    Calculates the global Z-score for an entire frame of spectral complexity volumes.
    Decouples the evaluation space from the background statistics space by strictly 
    calculating the mean and standard deviation from radiometrically valid pixels, 
    preventing artifacts from skewing the background model.
    Alternatively accepts a separately determined mean and standard deviation (array_mean, array_std).

    Args:
        volume_array (np.ndarray): 2D array [height, width] of spectral complexity volumes.
        valid_pixel_mask (np.ndarray, optional): Boolean 2D mask [height, width] of radiometrically
            valid pixels. Required if array_mean and array_std are not provided.
        array_mean (float or np.ndarray, optional): Pre-computed mean (in log space) to use for Z-score.
        array_std (float or np.ndarray, optional): Pre-computed standard deviation (in log space) to use for Z-score.

    Returns:
        tuple: (z_scores, global_mean, global_std)
            - z_scores (np.ndarray): 2D array [height, width] of Z-scores.
            - global_mean (float or np.ndarray): Mean used for normalization.
            - global_std (float or np.ndarray): Standard deviation used for normalization.
    """
    # Support 3D batched inputs (B, height, width)
    if hasattr(volume_array, "ndim") and volume_array.ndim == 3:
        return calculate_global_z_score_batch(volume_array, valid_pixel_mask=valid_pixel_mask, array_mean=array_mean, array_std=array_std)

    height, width = volume_array.shape
    z_scores = np.full((height, width), np.nan, dtype=np.float32)
    
    # Identify globally valid pixels (strictly positive for log transform)
    global_valid_mask = volume_array > 0.0

    if array_mean is not None and array_std is not None:
        if np.ndim(array_mean) == 0:
            global_mean = float(array_mean)
            global_std = float(array_std)
            if np.isnan(global_mean) or np.isnan(global_std):
                warnings.warn("calculate_global_z_score warning: NaN found in array_mean or array_std. Returning NaNs.")
                return z_scores, np.nan, np.nan
            if global_std <= 0:
                raise ValueError(f"calculate_global_z_score failed: Global standard deviation must be positive, got {global_std}.")
            mean_eval = global_mean
            std_eval = global_std
        else:
            mean_arr = np.asarray(array_mean, dtype=np.float32)
            std_arr = np.asarray(array_std, dtype=np.float32)
            if mean_arr.size == 1:
                global_mean = float(mean_arr.item())
                global_std = float(std_arr.item())
                if np.isnan(global_mean) or np.isnan(global_std):
                    warnings.warn("calculate_global_z_score warning: NaN found in array_mean or array_std. Returning NaNs.")
                    return z_scores, np.nan, np.nan
                if global_std <= 0:
                    raise ValueError(f"calculate_global_z_score failed: Global standard deviation must be positive, got {global_std}.")
                mean_eval = global_mean
                std_eval = global_std
            else:
                if mean_arr.shape != (height, width) or std_arr.shape != (height, width):
                    raise ValueError(f"calculate_global_z_score failed: array_mean shape {mean_arr.shape} and array_std shape {std_arr.shape} must match volume_array shape ({height}, {width}).")
                if np.any(std_arr[global_valid_mask] <= 0):
                    raise ValueError("calculate_global_z_score failed: Global standard deviation must be positive.")
                if np.any(np.isnan(mean_arr[global_valid_mask])) or np.any(np.isnan(std_arr[global_valid_mask])):
                    warnings.warn("calculate_global_z_score warning: NaN found in array_mean or array_std. Returning NaNs.")
                    return z_scores, np.nan, np.nan
                global_mean = mean_arr
                global_std = std_arr
                mean_eval = mean_arr[global_valid_mask]
                std_eval = std_arr[global_valid_mask]
    elif (array_mean is not None) or (array_std is not None):
        raise ValueError("calculate_global_z_score failed: Both array_mean and array_std must be provided together.")
    else:
        if valid_pixel_mask is None:
            raise ValueError("calculate_global_z_score failed: valid_pixel_mask must be provided when array_mean and array_std are not specified.")
            
        # Intersect with radiometrically valid pixels for the statistical background model
        stats_mask = global_valid_mask & valid_pixel_mask
        
        # Extract subset volumes strictly for statistical estimation
        stats_vols = volume_array[stats_mask]

        # Graceful fallback per user directive: Return NaNs for entire frame if no valid background exists.
        if len(stats_vols) < 9 or len(np.unique(stats_vols)) <= 1:
            warnings.warn("calculate_global_z_score warning: Insufficient valid pixels (< 9) or zero variance found. Returning NaNs.")
            return z_scores, np.nan, np.nan
            
        log_stats_vols = np.log(stats_vols)
        
        # Calculate global scene statistics (using ddof=1 for unbiased sample estimator)
        global_mean = float(np.mean(log_stats_vols))
        global_std = float(np.std(log_stats_vols, ddof=1))
        
        # Strict failure handling: Prevent training on synthetically flat frames
        if global_std == 0:
            raise ValueError("calculate_global_z_score failed: Global standard deviation of the radiometrically valid subset is exactly zero.")
        mean_eval = global_mean
        std_eval = global_std
        
    # Evaluate ALL geometrically valid pixels using the pure background model
    apply_vols = volume_array[global_valid_mask]
    if len(apply_vols) > 0:
        log_apply_vols = np.log(apply_vols)
        # Apply standard Z-score equation
        z_scores[global_valid_mask] = (log_apply_vols - mean_eval) / std_eval
    
    return z_scores, global_mean, global_std
    
def scale_to_int16(arr, scale_factor, nodata_val):
    out = np.full(arr.shape, nodata_val, dtype=np.int16)
    valid = ~np.isnan(arr) & (arr != nodata_val)
    scaled = np.round(arr[valid] * scale_factor)
    out[valid] = scaled.astype(np.int16)
    return out