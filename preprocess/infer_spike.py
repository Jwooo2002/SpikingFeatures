import argparse
import os
import glob
import random
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from spikingjelly.activation_based import functional
from model import HybridInferenceModel

# Set base path relative to script location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Background / spike color constant
BG_GRAY = 192


# --- Dataset class for optimized data loading ---
class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, image_files, transform):
        self.image_files = image_files
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        try:
            img = Image.open(img_path).convert('RGB')
            original_size = img.size
            transformed_img = self.transform(img)
            filename = os.path.splitext(os.path.basename(img_path))[0]
            # Return transformed image, filename, and original size
            return transformed_img, filename, original_size
        except Exception as e:
            print(f"\n[!] Image loading error {img_path}: {e}")
            # Return None on error; handled by collate_fn
            return None, None, None


def collate_fn(batch):
    """
    Custom collate function for DataLoader.
    Filters out None entries from failed image loads.
    """
    # Filter out None entries
    batch = [b for b in batch if b[0] is not None]
    if not batch:
        return None, None, None

    images = torch.stack([item[0] for item in batch])
    filenames = [item[1] for item in batch]
    original_sizes = [item[2] for item in batch]
    return images, filenames, original_sizes


# --- Save functions ---
def save_spike_images(out_spikes, output_dir, filename, channels=None,
                      original_size=None, spike_white=False):
    """
    Save SNN output as images (flat structure: output_dir/{filename}_ch_{i:03d}.png).

    background(0) -> gray(192)
    spike(1) -> black(0) (default) or white(255) (spike_white=True)

    Args:
        original_size: (width, height) tuple. If given, resize output to this size.
        spike_white: If True, spike color is white(255); else black(0).
    """
    os.makedirs(output_dir, exist_ok=True)

    # out_spikes is assumed to have shape (T, 1, C, H, W)
    spikes = out_spikes[:, 0, :, :, :].cpu()
    accumulated = spikes.sum(dim=0).numpy()

    spike_val = 255 if spike_white else 0

    target_channels = channels if channels else range(accumulated.shape[0])

    for i in target_channels:
        if i >= accumulated.shape[0]:
            print(f"    [!] Channel {i} is out of range (max: {accumulated.shape[0] - 1})")
            continue

        fired = accumulated[i] > 0
        img_arr = np.full(accumulated[i].shape, BG_GRAY, dtype=np.uint8)
        img_arr[fired] = spike_val

        pil_img = Image.fromarray(img_arr)

        # Resize to original size
        if original_size is not None:
            pil_img = pil_img.resize(original_size, Image.NEAREST)

        save_path = os.path.join(output_dir, f'{filename}_ch_{i:03d}.png')
        pil_img.save(save_path)


def save_raw_features(feat, output_dir, filename, channels=None, original_size=None):
    """
    Save Conv+BN feature map as grayscale image (per-channel min-max normalization).

    Args:
        feat: (C, H, W) numpy array (float)
        original_size: (width, height) tuple. If given, resize output.
    """
    os.makedirs(output_dir, exist_ok=True)

    target_channels = channels if channels else range(feat.shape[0])

    for i in target_channels:
        if i >= feat.shape[0]:
            print(f"    [!] Channel {i} is out of range (max: {feat.shape[0] - 1})")
            continue

        ch = feat[i]
        ch_min, ch_max = ch.min(), ch.max()
        if ch_max > ch_min:
            ch_norm = (ch - ch_min) / (ch_max - ch_min) * 255
        else:
            ch_norm = np.zeros_like(ch)

        pil_img = Image.fromarray(ch_norm.astype(np.uint8))

        if original_size is not None:
            pil_img = pil_img.resize(original_size, Image.BILINEAR)

        save_path = os.path.join(output_dir, f'{filename}_ch_{i:03d}.png')
        pil_img.save(save_path)


# --- Main execution ---
def get_args():
    """
    SNN inference parameters:

        1. --T (Time Steps)
           : Number of time steps to feed the static image into the SNN.
           - Higher T: richer representation (finer detail), but slower.
           - Lower T: faster, but may lose information.
           - Recommended: 4 ~ 8. (T=1 effectively disables SNN dynamics)

        2. --thresh (v_threshold, firing threshold)
           : Minimum membrane potential required to emit a spike (1).
           - Too low (e.g. 0.1): everything fires -> noisy output (white noise).
           - Too high (e.g. 10.0): nothing fires -> silent output (dead neurons).
           - Tip: start around 1.0 and tune so that firing rate is 5%~30%.

        3. --tau (time constant)
           : Controls how quickly the membrane potential decays (leaks) over time.
           - Small value (fast decay): forgets past input quickly.
           - Large value (slow decay): integrates past stimuli over longer periods.
           - Tip: 2.0 is a reasonable default in SpikingJelly.
    """
    parser = argparse.ArgumentParser(description="Batch SNN Inference - Gray Background (LIF/PLIF)")

    # All timm models are supported (no choices restriction)
    # Recommended: resnet50, efficientnet_b0, convnext_tiny, densenet121, vgg16_bn, inception_v3
    parser.add_argument('--model', type=str, default='vgg16_bn', help='timm model name')

    # Neuron type
    parser.add_argument('--node', type=str, default='LIF', choices=['LIF', 'PLIF'],
                        help='SNN neuron model (LIF or PLIF)')

    # GPU ID
    parser.add_argument('--gpu_id', type=int, default=1,
                        help='GPU device ID (default: 1). Ignored if CUDA is unavailable.')

    parser.add_argument('--data_dir', type=str, default='./data', help='Input image directory')
    parser.add_argument('--out_dir', type=str, default='./output', help='Output root directory')

    # SNN parameters
    parser.add_argument('--T', type=int, default=8, help='Time steps')
    parser.add_argument('--thresh', type=float, default=1.5, help='Firing threshold (v_threshold)')
    parser.add_argument('--tau', type=float, default=2.0, help='Membrane time constant (tau)')

    # Performance parameters
    parser.add_argument('--batch_size', type=int, default=32, help='Inference batch size')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader worker processes')

    # Optional channel selection (None = save all channels)
    parser.add_argument('--channels', type=str, default=None,
                        help='Channel numbers to save (comma-separated e.g. "0,5,10" or range "0-10"). None saves all.')

    # Keep original image size (default: True)
    parser.add_argument('--no_keep_size', action='store_true',
                        help='Keep 224x224 output size instead of resizing to original')

    # Spike color: default=white(255), --no_spike_white -> black(0)
    parser.add_argument('--no_spike_white', action='store_true',
                        help='Save spikes as black(0) instead of white(255). Produces spikeB.')

    return parser.parse_args()


def parse_channels(channel_str):
    """Parse channel string to list (e.g. "0,5,10" -> [0,5,10], "0-10" -> [0,1,...,10])"""
    if channel_str is None:
        return None

    channels = []
    for part in channel_str.split(','):
        part = part.strip()
        if '-' in part:
            start, end = part.split('-')
            channels.extend(range(int(start), int(end) + 1))
        else:
            channels.append(int(part))
    return sorted(set(channels))


def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def run_inference(model_name='vgg16_bn', node='LIF', T=8, thresh=1.5, tau=2.0,
                  data_dir=None, out_dir=None, channels='18,28', gpu_id=0,
                  batch_size=32, num_workers=4, no_keep_size=False, spike_white=True,
                  seed=None, mode='spike'):
    """
    Programmatic entry point for SNN inference.
    Can be called directly from other scripts without argparse.

    Args:
        model_name: timm model name (e.g. 'vgg16_bn')
        node: neuron type ('LIF' or 'PLIF')
        T: time steps
        thresh: voltage threshold
        tau: time constant
        data_dir: input image directory (absolute path)
        out_dir: output root directory (absolute path)
        channels: comma-separated channel numbers (e.g. "18,28")
        gpu_id: GPU device ID
        batch_size: inference batch size
        num_workers: DataLoader workers
        no_keep_size: if True, keep 224x224 output instead of original size
        spike_white: if True, spike color is white(255); else black(0)
    """
    if data_dir is None or out_dir is None:
        raise ValueError("data_dir and out_dir must be specified")

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_id}")
        print(f"[*] Using CUDA device: {device}")
    else:
        device = torch.device("cpu")
        print("[*] CUDA not available, using CPU.")

    spike_color_str = "white(255)" if spike_white else "black(0)"
    print(f"[*] Input directory : {data_dir}")
    print(f"[*] Output directory: {out_dir}")
    print(f"[*] Keep original size: {not no_keep_size}")
    print(f"[*] Background: gray({BG_GRAY}), spike: {spike_color_str}")
    print(f"[*] Batch size: {batch_size}, Num workers: {num_workers}")

    # Parse channels
    selected_channels = parse_channels(channels)
    if selected_channels:
        print(f"[*] Selected channels: {selected_channels}")
    else:
        print("[*] Saving all channels")

    # 1. Build model
    try:
        hybrid_model = HybridInferenceModel(
            model_name,
            node_type=node,
            T=T,
            v_threshold=thresh,
            tau=tau
        ).to(device)
    except Exception as e:
        print(f"[Error] {e}")
        return

    hybrid_model.eval()
    hybrid_model.snn_node.reset()

    # 2. Collect image files
    image_files = sorted(glob.glob(os.path.join(data_dir, '*.*')))
    image_files = [f for f in image_files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    if not image_files:
        print("[!] No images found.")
        return

    # Output path: raw features are model-only (no SNN params)
    if mode == 'raw':
        save_root = os.path.join(out_dir, f"{model_name}_raw")
    else:
        color_tag = "spikeW" if spike_white else "spikeB"
        save_root = os.path.join(
            out_dir,
            f"{model_name}_{node}_T{T}_thresh{thresh}_tau{tau}_{color_tag}"
        )
    print(f"[*] Results will be saved to: {save_root}")

    transform = get_transform()

    # --- Data loading and batch processing ---
    dataset = ImageDataset(image_files, transform)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )

    processed_count = 0
    total_images = len(dataset)
    for i, (x, filenames, original_sizes) in enumerate(data_loader):
        if x is None:
            continue

        current_batch_size = len(filenames)
        print(f"[*] Batch {i + 1}/{len(data_loader)} | "
              f"Processing {current_batch_size} images... (Total: {processed_count + current_batch_size}/{total_images})")

        try:
            x = x.to(device)

            with torch.no_grad():
                feat_before, out_spikes = hybrid_model(x)

            for j in range(current_batch_size):
                filename = filenames[j]
                original_size = None if no_keep_size else original_sizes[j]

                if mode == 'raw':
                    feat = feat_before[j].cpu().numpy()  # (C, H, W)
                    save_raw_features(feat, save_root, filename,
                                      channels=selected_channels, original_size=original_size)
                else:
                    single_out_spikes = out_spikes[:, j:j + 1, :, :, :]
                    save_spike_images(single_out_spikes, save_root, filename,
                                      channels=selected_channels, original_size=original_size,
                                      spike_white=spike_white)

            hybrid_model.snn_node.reset()
            processed_count += current_batch_size

        except Exception as e:
            print(f"    [!] Batch processing failed: {e}")
            continue

    print(f"\n[*] All {processed_count} images processed.")

    # Cleanup GPU memory
    del hybrid_model
    torch.cuda.empty_cache()


def main():
    args = get_args()

    # Convert relative paths to absolute paths relative to script location
    data_dir = args.data_dir
    out_dir = args.out_dir
    if not os.path.isabs(data_dir):
        data_dir = os.path.join(SCRIPT_DIR, data_dir)
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(SCRIPT_DIR, out_dir)

    run_inference(
        model_name=args.model,
        node=args.node,
        T=args.T,
        thresh=args.thresh,
        tau=args.tau,
        data_dir=data_dir,
        out_dir=out_dir,
        channels=args.channels,
        gpu_id=args.gpu_id,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        no_keep_size=args.no_keep_size,
        spike_white=not args.no_spike_white,
    )


if __name__ == "__main__":
    main()
