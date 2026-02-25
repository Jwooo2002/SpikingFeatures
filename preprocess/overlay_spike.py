import numpy as np
from PIL import Image, ImageDraw
import os
import argparse
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial


# ==========================================
# 1. Utility Functions
# ==========================================
def sigmoid(x):
    """Sigmoid function implemented without scipy"""
    return 1 / (1 + np.exp(-x))


def create_dummy_images(size=(200, 200)):
    """Create dummy images for testing"""
    img_b = Image.new('L', size, 128)
    draw_b = ImageDraw.Draw(img_b)
    draw_b.ellipse([50, 50, 150, 150], fill=0)
    img_b.save('spikeB.png')

    img_w = Image.new('L', size, 128)
    draw_w = ImageDraw.Draw(img_w)
    draw_w.ellipse([50, 50, 150, 150], fill=255)
    img_w.save('spikeW.png')
    print("Created test images (spikeB.png, spikeW.png).")


# 4 directions only (realistic motion: left/right head rotation, up/down nodding)
DIRECTIONS = ['right', 'left', 'down', 'up']


# ==========================================
# 2. Core Logic
# ==========================================

def load_masks_from_two_files(path_b, path_w, black_thresh=50, white_thresh=200):
    img_b = Image.open(path_b).convert('L')
    arr_b = np.array(img_b)
    black_mask = arr_b < black_thresh

    img_w = Image.open(path_w).convert('L')
    arr_w = np.array(img_w)
    white_mask = arr_w > white_thresh

    gray_mask = ~(black_mask | white_mask)

    gray_value = int(np.median(arr_b[gray_mask])) if np.any(gray_mask) else 128

    return black_mask, white_mask, gray_mask, arr_b.shape, gray_value


def shift_image(mask, direction, shift_amount):
    """
    Shift mask by shift_amount pixels in the given direction.
    """
    shifted = np.zeros_like(mask)
    n = int(shift_amount)

    h, w = mask.shape
    if n >= h or n >= w:
        return shifted

    if direction == 'right':
        shifted[:, n:] = mask[:, :-n]
    elif direction == 'left':
        shifted[:, :-n] = mask[:, n:]
    elif direction == 'down':
        shifted[n:, :] = mask[:-n, :]
    elif direction == 'up':
        shifted[:-n, :] = mask[n:, :]

    return shifted


def precompute_probability_maps(shape, steepness=5.0):
    """Pre-compute probability maps for 4 directions."""
    h, w = shape
    y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')

    x_norm = (x_coords - w / 2) / (w / 2)
    y_norm = (y_coords - h / 2) / (h / 2)

    gradients = {
        'right': x_norm, 'left': -x_norm,
        'down': y_norm, 'up': -y_norm,
    }

    return {d: sigmoid(g * steepness) for d, g in gradients.items()}


def add_salt_and_pepper(result, noise_ratio=0.01):
    """
    Add salt & pepper noise to simulate real DVS background activity.

    Args:
        result: 2D array (0=background, 1=black spike, 2=white spike)
        noise_ratio: fraction of background pixels to corrupt (default 1%)

    Returns:
        result with noise added to background regions
    """
    bg_mask = (result == 0)
    num_bg_pixels = np.sum(bg_mask)

    if num_bg_pixels == 0:
        return result

    num_noise = int(num_bg_pixels * noise_ratio)
    if num_noise == 0:
        return result

    # Get background pixel coordinates
    bg_coords = np.argwhere(bg_mask)

    # Randomly select pixels to corrupt
    noise_indices = np.random.choice(len(bg_coords), size=num_noise, replace=False)
    noise_pixels = bg_coords[noise_indices]

    # Randomly assign black(1) or white(2) polarity
    polarities = np.random.randint(1, 3, size=num_noise)  # 1 or 2

    result[noise_pixels[:, 0], noise_pixels[:, 1]] = polarities

    return result


def overlay_with_probability(black_mask, white_mask, gray_mask, direction,
                             prob_map, shift_amount=30, noise_ratio=0.01):
    """Probabilistic overlay calculation with salt & pepper noise"""
    h, w = black_mask.shape

    black_shifted = shift_image(black_mask, direction, shift_amount)

    result = np.zeros((h, w), dtype=np.uint8)
    overlap_BW = black_shifted & white_mask

    random_values = np.random.random((h, w))
    choose_black = random_values < prob_map

    result[gray_mask] = 0
    result[white_mask] = 2
    result[black_shifted] = 1

    result[overlap_BW & choose_black] = 1
    result[overlap_BW & ~choose_black] = 2

    # Add salt & pepper noise to background
    result = add_salt_and_pepper(result, noise_ratio=noise_ratio)

    return result


def save_result_image(result_array, filename, gray_value=128):
    h, w = result_array.shape
    rgb_img = np.zeros((h, w, 3), dtype=np.uint8)
    rgb_img[result_array == 0] = [gray_value, gray_value, gray_value]
    rgb_img[result_array == 1] = [0, 0, 0]
    rgb_img[result_array == 2] = [255, 255, 255]

    img = Image.fromarray(rgb_img)
    img.save(filename)


# ==========================================
# 3. Main Execution Functions
# ==========================================
def process_all_directions(img_b_path, img_w_path, output_dir, base_name,
                           prob_maps, shift_amount=30, gray_value=128, noise_ratio=0.01):
    black_mask, white_mask, gray_mask, shape, _ = load_masks_from_two_files(img_b_path, img_w_path)

    for direction in DIRECTIONS:
        result = overlay_with_probability(
            black_mask, white_mask, gray_mask, direction,
            prob_map=prob_maps[direction],
            shift_amount=shift_amount,
            noise_ratio=noise_ratio,
        )

        save_path = os.path.join(output_dir, f'{base_name}_{direction}.png')
        save_result_image(result, save_path, gray_value=gray_value)


def _process_one_file(fname, dir_b, dir_w, output_base_dir, prob_maps,
                      shift_amount, gray_value, noise_ratio, seed=None):
    """Worker function for multiprocessing."""
    if seed is not None:
        # Per-file deterministic seed: base seed XOR crc32 of filename.
        # zlib.crc32 is stable across runs (unlike hash() which uses PYTHONHASHSEED).
        per_file_seed = (seed ^ zlib.crc32(fname.encode())) & 0x7FFFFFFF
        np.random.seed(per_file_seed)

    img_b_path = os.path.join(dir_b, fname)
    img_w_path = os.path.join(dir_w, fname)
    base_name = os.path.splitext(fname)[0]
    process_all_directions(img_b_path, img_w_path, output_base_dir, base_name,
                           prob_maps=prob_maps, shift_amount=shift_amount,
                           gray_value=gray_value, noise_ratio=noise_ratio)
    return fname


def process_directories(dir_b, dir_w, output_base_dir, steepness=5.0,
                        shift_amount=5, noise_ratio=0.01, workers=None, seed=None):
    """
    Find matching filenames between spikeB and spikeW directories and process each pair.
    Output is flat: output_dir/000002_ch_001_right.png, etc.
    """
    files_b = {f for f in os.listdir(dir_b) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))}
    files_w = {f for f in os.listdir(dir_w) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))}

    common_files = sorted(files_b & files_w)

    if not common_files:
        print(f"No matching image files found between:\n  B: {dir_b}\n  W: {dir_w}")
        return

    print(f"Found {len(common_files)} matching image pairs")
    print(f"Directions: {DIRECTIONS} ({len(DIRECTIONS)} directions)")
    print(f"Noise ratio: {noise_ratio * 100:.1f}%")
    os.makedirs(output_base_dir, exist_ok=True)

    # Extract gray value and image shape once from the first image pair
    first_b = os.path.join(dir_b, common_files[0])
    first_w = os.path.join(dir_w, common_files[0])
    _, _, _, shape, gray_value = load_masks_from_two_files(first_b, first_w)
    print(f"Detected gray value from input: {gray_value}")

    # Pre-compute probability maps for 4 directions
    print("Pre-computing probability maps...")
    prob_maps = precompute_probability_maps(shape, steepness)

    if workers is None:
        workers = min(os.cpu_count() or 1, len(common_files))

    worker_fn = partial(_process_one_file,
                        dir_b=dir_b, dir_w=dir_w,
                        output_base_dir=output_base_dir,
                        prob_maps=prob_maps,
                        shift_amount=shift_amount,
                        gray_value=gray_value,
                        noise_ratio=noise_ratio,
                        seed=seed)

    if workers <= 1:
        for fname in common_files:
            worker_fn(fname)
            print(f"Done: {fname}")
    else:
        print(f"Processing with {workers} workers...")
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for fname in executor.map(worker_fn, common_files):
                print(f"Done: {fname}")

    total_output = len(common_files) * len(DIRECTIONS)
    print(f"All done. {total_output} images saved to '{output_base_dir}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Overlay spikeB and spikeW images with probabilistic shifting")
    parser.add_argument("--dir_b", type=str, default='imgs_sel_GrayBack/res_vgg16/vgg16_bn_LIF_T8_thresh0.5_tau2.0_spikeB', help="Directory containing spikeB images")
    parser.add_argument("--dir_w", type=str, default='imgs_sel_GrayBack/res_vgg16/vgg16_bn_LIF_T8_thresh0.5_tau2.0_spikeW', help="Directory containing spikeW images")
    parser.add_argument("--output", type=str, default="overlay_output/vgg", help="Output base directory")
    parser.add_argument("--steepness", type=float, default=5.0, help="Sigmoid steepness")
    parser.add_argument("--shift", type=int, default=5, help="Shift amount in pixels")
    parser.add_argument("--noise", type=float, default=0.02, help="Salt & pepper noise ratio (default: 0.01 = 1%)")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel workers (default: CPU count)")
    args = parser.parse_args()

    process_directories(args.dir_b, args.dir_w, args.output,
                        steepness=args.steepness, shift_amount=args.shift,
                        noise_ratio=args.noise, workers=args.workers)