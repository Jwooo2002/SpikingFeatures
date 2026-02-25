"""
eval_arfid_overlay.py

Compute per-channel ArtFID ranking from overlay images.

Pipeline step 3':
  overlay images (per channel, 4 directions) -> average ArtFID vs event frame -> Top-K channels

Usage:
    python eval_arfid_overlay.py \
        --overlay_dir <overlay_output_dir> \
        --sty <event_frame_dir> \
        --cnt <original_photo_dir> \
        --k 5 \
        --device cuda
"""

import argparse
import os
import re
import shutil
from collections import defaultdict
from glob import glob

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import linalg
from torchvision.transforms import Compose, Resize, ToTensor
from tqdm import tqdm

import utils
import inception
import image_metrics

ALLOWED_IMAGE_EXTENSIONS = ['jpg', 'JPG', 'jpeg', 'JPEG', 'png', 'PNG']
CKPT_URL = 'https://huggingface.co/matthias-wright/art_inception/resolve/main/art_inception.pth'

DIRECTIONS = ['right', 'left', 'down', 'up']

# Channel parsing pattern: extract ch_XXX and direction from filename
# e.g. 01_ch_000_right.png -> ch_idx='000', direction='right'
CH_PATTERN = re.compile(r'_ch_(\d+)_(right|left|up|down)')


# ==========================================
# Core ArtFID functions
# ==========================================

class ImagePathDataset(torch.utils.data.Dataset):
    def __init__(self, files, transforms=None):
        self.files = files
        self.transforms = transforms

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert('RGB')
        if self.transforms is not None:
            img = self.transforms(img)
        return img


def get_activations(files, model, batch_size=50, device='cpu'):
    model.eval()
    dataset = ImagePathDataset(files, transforms=Compose([Resize((512, 512)), ToTensor()]))
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=min(batch_size, len(files)), shuffle=False
    )
    pred_arr = np.empty((len(files), 2048))
    start_idx = 0
    for batch in dataloader:
        batch = batch.to(device)
        with torch.no_grad():
            features = model(batch, return_features=True)
        features = features.cpu().numpy()
        pred_arr[start_idx:start_idx + features.shape[0]] = features
        start_idx += features.shape[0]
    return pred_arr


def compute_frechet_distance(mu1, sigma1, mu2, sigma2):
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)


def get_image_paths(path):
    paths = []
    for ext in ALLOWED_IMAGE_EXTENSIONS:
        paths.extend(glob(os.path.join(path, f'*.{ext}')))
    return paths


def compute_art_fid_single(img_path, path_to_style, path_to_content,
                            inception_model, lpips_metric, device, tmp_tar, tmp_cnt):
    """Compute ArtFID, FID, and LPIPS for a single image."""
    for d in [tmp_tar, tmp_cnt]:
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)

    shutil.copy(img_path, tmp_tar)
    content_images = get_image_paths(path_to_content)
    if not content_images:
        raise FileNotFoundError(f"No content image found in {path_to_content}")
    shutil.copy(content_images[0], tmp_cnt)

    # FID (style distribution comparison)
    act_tar = get_activations(get_image_paths(tmp_tar), inception_model, batch_size=1, device=device)
    act_sty = get_activations(get_image_paths(path_to_style), inception_model, batch_size=1, device=device)

    mu_tar, sigma_tar = np.mean(act_tar, 0), np.cov(act_tar, rowvar=False)
    mu_sty, sigma_sty = np.mean(act_sty, 0), np.cov(act_sty, rowvar=False)
    fid_val = compute_frechet_distance(mu_tar, sigma_tar, mu_sty, sigma_sty)

    # LPIPS (content structure comparison)
    img_tar = ImagePathDataset(
        get_image_paths(tmp_tar),
        transforms=Compose([Resize((512, 512)), ToTensor()])
    )[0].unsqueeze(0).to(device)
    img_cnt = ImagePathDataset(
        get_image_paths(tmp_cnt),
        transforms=Compose([Resize((512, 512)), ToTensor()])
    )[0].unsqueeze(0).to(device)
    cnt_val = lpips_metric(img_tar, img_cnt).item()

    artfid = (cnt_val + 1) * (fid_val + 1)
    return artfid, fid_val, cnt_val


# ==========================================
# Channel grouping
# ==========================================

def group_images_by_channel(overlay_dir):
    """
    Group images in overlay_dir by channel index.

    Returns:
        dict: { '000': {'right': path, 'left': path, ...}, '001': {...}, ... }
    """
    all_files = []
    for ext in ALLOWED_IMAGE_EXTENSIONS:
        all_files.extend(glob(os.path.join(overlay_dir, f'*.{ext}')))

    channel_groups = defaultdict(dict)
    unmatched = []

    for fpath in all_files:
        fname = os.path.basename(fpath)
        match = CH_PATTERN.search(fname)
        if match:
            ch_idx = match.group(1)    # e.g. '000'
            direction = match.group(2)  # e.g. 'right'
            channel_groups[ch_idx][direction] = fpath
        else:
            unmatched.append(fname)

    if unmatched:
        print(f"[!] {len(unmatched)} files did not match pattern (skipped): {unmatched[:5]}...")

    return dict(sorted(channel_groups.items()))


# ==========================================
# Main execution
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        description="Per-channel ArtFID ranking from overlay images (averaged over 4 directions)"
    )
    parser.add_argument('--overlay_dir', type=str, required=True,
                        help='Output directory of overlay_spike.py (files named ch_XXX_direction.png)')
    parser.add_argument('--sty', type=str, required=True,
                        help='Event frame image directory (style reference)')
    parser.add_argument('--cnt', type=str, required=True,
                        help='Original photo directory (content reference)')
    parser.add_argument('--k', type=int, default=5,
                        help='Number of top-K channels to report (default: 5)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Compute device (cuda / cpu)')
    parser.add_argument('--tar_tmp', type=str, default='../output_overlay_tmp',
                        help='Temporary target directory')
    parser.add_argument('--cnt_tmp', type=str, default='../cnt_overlay_tmp',
                        help='Temporary content directory')
    parser.add_argument('--tag', type=str, default=None,
                        help='Tag appended to CSV filename (e.g. efficientnet_b0_LIF_T8_thresh1.5_tau2.0)')
    parser.add_argument('--output_csv', type=str, default=None,
                        help='Single CSV path to accumulate all results. If set, --tag is recorded as Model column.')
    args = parser.parse_args()

    device = args.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        print("[!] CUDA unavailable. Falling back to CPU.")
        device = 'cpu'

    # --- Load models ---
    print("[*] Loading ArtFID model...")
    ckpt_file = utils.download(CKPT_URL)
    inception_model = inception.Inception3().to(device)
    inception_model.load_state_dict(torch.load(ckpt_file, map_location=device), strict=False)
    inception_model.eval()

    lpips_metric = image_metrics.LPIPS().to(device)

    # --- Channel grouping ---
    print(f"[*] Scanning overlay directory: {args.overlay_dir}")
    channel_groups = group_images_by_channel(args.overlay_dir)

    if not channel_groups:
        print("[!] No channel images found. Check --overlay_dir path and filename pattern.")
        print("    Expected filename format: {prefix}_ch_{idx}_{direction}.png")
        return

    print(f"[*] Found {len(channel_groups)} channels")

    # --- Per-channel ArtFID computation ---
    all_results = []

    for ch_idx, direction_map in tqdm(channel_groups.items(), desc="Evaluating channels"):
        found_directions = list(direction_map.keys())
        scores = {'ArtFID': [], 'FID': [], 'LPIPS': []}

        for direction in DIRECTIONS:
            if direction not in direction_map:
                print(f"    [!] ch_{ch_idx}: '{direction}' direction image missing (skipped)")
                continue

            img_path = direction_map[direction]
            try:
                artfid, fid, lpips = compute_art_fid_single(
                    img_path=img_path,
                    path_to_style=args.sty,
                    path_to_content=args.cnt,
                    inception_model=inception_model,
                    lpips_metric=lpips_metric,
                    device=device,
                    tmp_tar=args.tar_tmp,
                    tmp_cnt=args.cnt_tmp,
                )
                scores['ArtFID'].append(artfid)
                scores['FID'].append(fid)
                scores['LPIPS'].append(lpips)
            except Exception as e:
                print(f"    [!] ch_{ch_idx} / {direction}: error - {e}")

        if not scores['ArtFID']:
            print(f"    [!] ch_{ch_idx}: no valid scores. Skipping.")
            continue

        avg_artfid = float(np.mean(scores['ArtFID']))
        avg_fid = float(np.mean(scores['FID']))
        avg_lpips = float(np.mean(scores['LPIPS']))

        all_results.append({
            'Channel': f'ch_{ch_idx}',
            'Directions': ','.join(found_directions),
            'ArtFID_avg': round(avg_artfid, 4),
            'FID_avg': round(avg_fid, 4),
            'LPIPS_avg': round(avg_lpips, 4),
        })

    # --- Sort and display ---
    all_results.sort(key=lambda x: x['ArtFID_avg'])

    print(f"\n[*] Top-{min(args.k, len(all_results))} channels (lower ArtFID is better):")
    for rank, res in enumerate(all_results[:args.k], start=1):
        print(f"  Rank {rank}: {res['Channel']} | ArtFID={res['ArtFID_avg']:.4f} | "
              f"FID={res['FID_avg']:.4f} | LPIPS={res['LPIPS_avg']:.4f}")

    # Add Rank column
    for rank, res in enumerate(all_results, start=1):
        res['Rank'] = rank

    # --- Save CSV ---
    top_k_results = all_results[:args.k]

    if args.output_csv:
        # Accumulate in a single CSV (append mode)
        output_csv = args.output_csv
        os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
        write_header = not os.path.exists(output_csv)

        with open(output_csv, 'a', encoding='utf-8-sig', newline='') as f:
            import csv
            fieldnames = ['Model', 'Rank', 'Channel', 'ArtFID_avg', 'FID_avg', 'LPIPS_avg']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            for r in top_k_results:
                writer.writerow({
                    'Model': args.tag or '',
                    'Rank': r['Rank'],
                    'Channel': r['Channel'],
                    'ArtFID_avg': r['ArtFID_avg'],
                    'FID_avg': r['FID_avg'],
                    'LPIPS_avg': r['LPIPS_avg'],
                })
        print(f"\n[*] CSV appended: {output_csv}")
    else:
        # Per-combo individual CSV
        script_dir = os.path.dirname(os.path.abspath(__file__))
        csv_dir = os.path.join(script_dir, 'csv')
        os.makedirs(csv_dir, exist_ok=True)

        base_name = f'overlay_ranking_{args.tag}' if args.tag else 'overlay_channel_ranking'
        suffix = 1
        while True:
            output_csv = os.path.join(csv_dir, f'{base_name}_{suffix}.csv')
            if not os.path.exists(output_csv):
                break
            suffix += 1

        df = pd.DataFrame(top_k_results, columns=['Rank', 'Channel', 'Directions', 'ArtFID_avg', 'FID_avg', 'LPIPS_avg'])
        df.to_csv(output_csv, index=False, encoding='utf-8-sig')
        print(f"\n[*] CSV saved: {output_csv}")

    print(f"    Top-{args.k} channels: {[r['Channel'] for r in top_k_results]}")

    # --- Cleanup ---
    for d in [args.tar_tmp, args.cnt_tmp]:
        if os.path.exists(d):
            shutil.rmtree(d)


if __name__ == '__main__':
    main()
