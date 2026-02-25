"""
eval_arfid_overlay.py

Overlay 이미지를 채널별로 그룹핑하여 ArtFID 랭킹을 계산합니다.

기존 파이프라인 (Step 3):
  raw spike channel image → ArtFID vs event frame → Top-K channel

새 파이프라인 (Step 3'):
  overlay images (per channel, 4 directions) → ArtFID 평균 vs event frame → Top-K channel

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

# 채널 파싱 패턴: 파일명에서 ch_XXX 와 direction 추출
# 예: 01_ch_000_right.png -> ch_idx='000', direction='right'
CH_PATTERN = re.compile(r'_ch_(\d+)_(right|left|up|down)')


# ==========================================
# ArtFID 핵심 함수 (eval_arfid_multi_dir.py에서 재사용)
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
    """단일 이미지에 대해 ArtFID, FID, LPIPS를 계산합니다."""
    for d in [tmp_tar, tmp_cnt]:
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)

    shutil.copy(img_path, tmp_tar)
    content_images = get_image_paths(path_to_content)
    if not content_images:
        raise FileNotFoundError(f"No content image found in {path_to_content}")
    shutil.copy(content_images[0], tmp_cnt)

    # FID (Style 분포 비교)
    act_tar = get_activations(get_image_paths(tmp_tar), inception_model, batch_size=1, device=device)
    act_sty = get_activations(get_image_paths(path_to_style), inception_model, batch_size=1, device=device)

    mu_tar, sigma_tar = np.mean(act_tar, 0), np.cov(act_tar, rowvar=False)
    mu_sty, sigma_sty = np.mean(act_sty, 0), np.cov(act_sty, rowvar=False)
    fid_val = compute_frechet_distance(mu_tar, sigma_tar, mu_sty, sigma_sty)

    # LPIPS (Content 구조 비교)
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
# 채널 그룹핑
# ==========================================

def group_images_by_channel(overlay_dir):
    """
    overlay_dir 내 이미지를 채널 인덱스별로 그룹핑합니다.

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
            ch_idx = match.group(1)   # e.g. '000'
            direction = match.group(2) # e.g. 'right'
            channel_groups[ch_idx][direction] = fpath
        else:
            unmatched.append(fname)

    if unmatched:
        print(f"[!] 패턴 불일치 파일 {len(unmatched)}개 무시됨: {unmatched[:5]}...")

    return dict(sorted(channel_groups.items()))


# ==========================================
# 메인 실행부
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        description="Overlay 이미지 채널별 ArtFID 랭킹 (4방향 평균)"
    )
    parser.add_argument('--overlay_dir', type=str, required=True,
                        help='overlay_spike.py 출력 디렉토리 (ch_XXX_direction.png 파일들)')
    parser.add_argument('--sty', type=str, required=True,
                        help='이벤트 프레임 이미지 디렉토리 (스타일 기준)')
    parser.add_argument('--cnt', type=str, required=True,
                        help='원본 사진 이미지 디렉토리 (콘텐츠 기준)')
    parser.add_argument('--k', type=int, default=5,
                        help='상위 K개 채널 출력 (기본: 5)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='연산 장치 (cuda / cpu)')
    parser.add_argument('--tar_tmp', type=str, default='../output_overlay_tmp',
                        help='임시 타겟 디렉토리')
    parser.add_argument('--cnt_tmp', type=str, default='../cnt_overlay_tmp',
                        help='임시 콘텐츠 디렉토리')
    parser.add_argument('--tag', type=str, default=None,
                        help='CSV 파일명에 붙을 태그 (예: efficientnet_b0_LIF_T8_thresh1.5_tau2.0)')
    parser.add_argument('--output_csv', type=str, default=None,
                        help='모든 콤보 결과를 누적할 단일 CSV 경로. 지정 시 --tag를 Model 컬럼으로 기록하고 append.')
    args = parser.parse_args()

    device = args.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        print("[!] CUDA 불가. CPU로 전환합니다.")
        device = 'cpu'

    # --- 모델 로드 ---
    print("[*] ArtFID 모델 로드 중...")
    ckpt_file = utils.download(CKPT_URL)
    inception_model = inception.Inception3().to(device)
    inception_model.load_state_dict(torch.load(ckpt_file, map_location=device), strict=False)
    inception_model.eval()

    lpips_metric = image_metrics.LPIPS().to(device)

    # --- 채널 그룹핑 ---
    print(f"[*] overlay 디렉토리 스캔: {args.overlay_dir}")
    channel_groups = group_images_by_channel(args.overlay_dir)

    if not channel_groups:
        print("[!] 채널 이미지를 찾을 수 없습니다. --overlay_dir 경로와 파일명 패턴을 확인하세요.")
        print("    예상 파일명 형식: {prefix}_ch_{idx}_{direction}.png")
        return

    print(f"[*] 총 {len(channel_groups)}개 채널 발견")

    # --- 채널별 ArtFID 계산 ---
    all_results = []

    for ch_idx, direction_map in tqdm(channel_groups.items(), desc="채널 평가 중"):
        found_directions = list(direction_map.keys())
        scores = {'ArtFID': [], 'FID': [], 'LPIPS': []}

        for direction in DIRECTIONS:
            if direction not in direction_map:
                print(f"    [!] ch_{ch_idx}: '{direction}' 방향 이미지 없음 (건너뜀)")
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
                print(f"    [!] ch_{ch_idx} / {direction}: 오류 발생 - {e}")

        if not scores['ArtFID']:
            print(f"    [!] ch_{ch_idx}: 유효한 점수 없음. 건너뜁니다.")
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

    # --- 정렬 및 출력 ---
    all_results.sort(key=lambda x: x['ArtFID_avg'])

    print(f"\n[★] Top-{min(args.k, len(all_results))} 채널 (ArtFID 낮을수록 좋음):")
    for rank, res in enumerate(all_results[:args.k], start=1):
        print(f"  Rank {rank}: {res['Channel']} | ArtFID={res['ArtFID_avg']:.4f} | "
              f"FID={res['FID_avg']:.4f} | LPIPS={res['LPIPS_avg']:.4f}")

    # Rank 컬럼 추가
    for rank, res in enumerate(all_results, start=1):
        res['Rank'] = rank

    # --- CSV 저장 ---
    top_k_results = all_results[:args.k]

    if args.output_csv:
        # 단일 CSV에 append 모드로 누적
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
        print(f"\n[★] CSV append 완료: {output_csv}")
    else:
        # 기존 방식: 콤보별 개별 CSV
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
        print(f"\n[★] CSV 저장 완료: {output_csv}")

    print(f"    Top-{args.k} 채널: {[r['Channel'] for r in top_k_results]}")

    # --- 정리 ---
    for d in [args.tar_tmp, args.cnt_tmp]:
        if os.path.exists(d):
            shutil.rmtree(d)


if __name__ == '__main__':
    main()
