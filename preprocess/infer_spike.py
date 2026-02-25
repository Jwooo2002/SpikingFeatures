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

# 스크립트 위치 기준 경로 설정 (PyCharm Run에서도 동작)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 배경/스파이크 색상 상수
BG_GRAY = 192


# --- 데이터 로딩 최적화를 위한 Dataset 클래스 ---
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
            # 변환된 이미지, 파일명, 원본 크기를 반환
            return transformed_img, filename, original_size
        except Exception as e:
            print(f"\n[!] Image loading error {img_path}: {e}")
            # 오류 발생 시 None을 반환하여 collate_fn에서 처리
            return None, None, None


def collate_fn(batch):
    """
    DataLoader를 위한 커스텀 collate 함수.
    - None 항목 (이미지 로딩 실패)을 필터링합니다.
    """
    # Filter out None entries
    batch = [b for b in batch if b[0] is not None]
    if not batch:
        return None, None, None

    images = torch.stack([item[0] for item in batch])
    filenames = [item[1] for item in batch]
    original_sizes = [item[2] for item in batch]
    return images, filenames, original_sizes


# --- 저장 함수들 ---
def save_spike_images(out_spikes, output_dir, filename, channels=None,
                      original_size=None, spike_white=False):
    """
    SNN 출력을 이미지로 저장 (단순 구조: output_dir/{filename}_ch_{i:03d}.png)

    배경(0) → 회색(192)
    spike(1) → 검정(0) (기본) 또는 흰색(255) (spike_white=True)

    Args:
        original_size: (width, height) 튜플. 지정 시 해당 크기로 resize
        spike_white: True면 spike를 흰색(255)으로, False면 검정(0)으로
    """
    os.makedirs(output_dir, exist_ok=True)

    # out_spikes는 (T, 1, C, H, W) 형태를 가정
    spikes = out_spikes[:, 0, :, :, :].cpu()
    accumulated = spikes.sum(dim=0).numpy()

    spike_val = 255 if spike_white else 0

    target_channels = channels if channels else range(accumulated.shape[0])

    for i in target_channels:
        if i >= accumulated.shape[0]:
            print(f"    [!] 채널 {i}은(는) 범위를 벗어남 (최대: {accumulated.shape[0] - 1})")
            continue

        fired = accumulated[i] > 0
        img_arr = np.full(accumulated[i].shape, BG_GRAY, dtype=np.uint8)
        img_arr[fired] = spike_val

        pil_img = Image.fromarray(img_arr)

        # 원본 크기로 resize
        if original_size is not None:
            pil_img = pil_img.resize(original_size, Image.NEAREST)

        save_path = os.path.join(output_dir, f'{filename}_ch_{i:03d}.png')
        pil_img.save(save_path)


def save_raw_features(feat, output_dir, filename, channels=None, original_size=None):
    """
    Conv+BN feature map을 grayscale 이미지로 저장 (채널별 min-max 정규화)

    Args:
        feat: (C, H, W) numpy array (float)
        original_size: (width, height) 튜플. 지정 시 resize
    """
    os.makedirs(output_dir, exist_ok=True)

    target_channels = channels if channels else range(feat.shape[0])

    for i in target_channels:
        if i >= feat.shape[0]:
            print(f"    [!] 채널 {i}은(는) 범위를 벗어남 (최대: {feat.shape[0] - 1})")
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


# --- 메인 실행부 ---
def get_args():
    """
        1. --T (Time Steps, 시간 차원)
           : 정지된 이미지(Static)를 몇 번의 시간(Time) 동안 SNN에 흘려보낼지 결정.
           - T가 클수록: 정보 표현력 증가 (섬세함), 하지만 연산량/시간 증가.
           - T가 작을수록: 빠르지만 정보 손실 가능성 있음.
           - 추천: 보통 4 ~ 8 사이를 많이 사용. (T=1이면 사실상 SNN 효과 없음)

        2. --thresh (v_threshold, 발화 역치)
           : 입력값이 이 값을 넘어야 스파이크(1)를 쏩니다.
           - 너무 낮음 (예: 0.1): 개나 소나 다 발화함 -> 노이즈만 가득함 (White Noise)
           - 너무 높음 (예: 10.0): 아무도 발화 안 함 -> 정보가 전달 안 됨 (Dead/Silence)
           - 꿀팁: Conv 레이어의 출력값 범위에 따라 다르지만, 보통 1.0 전후로 시작해서
                  결과 로그의 'Firing Rate'가 0.05 ~ 0.3 (5%~30%) 나오게 맞추는 게 베스트.

        3. --tau (init_tau, 시상수)
           : 전압이 시간이 지남에 따라 얼마나 빨리 줄어드는지(Leak) 결정.
           - 작은 값 (Fast Decay): 과거 정보를 금방 까먹음. 즉각적인 입력에만 반응.
           - 큰 값 (Slow Decay): 과거의 자극을 오래 기억하고 적분함.
           - 꿀팁: SpikingJelly에서 2.0은 sigmoid 시상수 함수 기준 적절한 초기값.
        """
    parser = argparse.ArgumentParser(description="Batch SNN Inference - Gray Background (LIF/PLIF)")

    # timm 라이브러리의 모든 모델 사용 가능 (choices 제한 제거)
    # 추천: resnet50, efficientnet_b0, convnext_tiny, densenet121, vgg16_bn, inception_v3
    parser.add_argument('--model', type=str, default='vgg16_bn', help='사용할 모델 (timm 라이브러리)')

    # [NEW] 노드 타입 선택
    parser.add_argument('--node', type=str, default='LIF', choices=['LIF', 'PLIF'],
                        help='사용할 뉴런 모델 (LIF 또는 PLIF)')

    # [NEW] GPU ID 설정
    parser.add_argument('--gpu_id', type=int, default=1,
                        help='사용할 GPU ID (기본값: 0). CUDA를 사용할 수 없는 경우 무시됩니다.')

    # parser.add_argument('--data_dir', type=str, default='celebA_grayscale', help='입력 이미지 폴더')
    parser.add_argument('--data_dir', type=str, default='./data', help='입력 이미지 폴더')
    parser.add_argument('--out_dir', type=str, default='./output', help='결과 저장 루트 폴더')

    # SNN 파라미터
    parser.add_argument('--T', type=int, default=8, help='Time Steps')
    parser.add_argument('--thresh', type=float, default=0.5, help='V Threshold')
    parser.add_argument('--tau', type=float, default=2.0, help='Tau')

    # 성능 최적화 파라미터
    parser.add_argument('--batch_size', type=int, default=32, help='Inference batch size')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader worker processes')

    # 선택적 채널 저장
    # parser.add_argument('--channels', type=str, default="1, 4,14,23,27",
    # parser.add_argument('--channels', type=str, default="1,4,14",
    # parser.add_argument('--channels', type=str, default="18, 28",
    parser.add_argument('--channels', type=str, default=None,
                        help='저장할 채널 번호 (콤마로 구분, 예: "0,5,10,15" 또는 범위 "0-10"). None이면 전체 저장')

    # 원본 크기 resize 옵션 (기본값: True)
    parser.add_argument('--no_keep_size', action='store_true',
                        help='출력 이미지를 224x224로 유지 (기본: 원본 크기로 resize)')

    # spike 색상 옵션: 기본=흰색(255), --no_spike_white 시 검정(0)
    parser.add_argument('--no_spike_white', action='store_true',
                        help='spike를 검정(0)으로 저장 (기본: 흰색(255), spikeW)')

    return parser.parse_args()


def parse_channels(channel_str):
    """채널 문자열을 리스트로 변환 (예: "0,5,10" -> [0,5,10], "0-10" -> [0,1,...,10])"""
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


def run_inference(model_name='vgg16_bn', node='LIF', T=8, thresh=0.5, tau=2.0,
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

    spike_color_str = "흰색(255)" if spike_white else "검정(0)"
    print(f"[*] 입력 폴더: {data_dir}")
    print(f"[*] 출력 폴더: {out_dir}")
    print(f"[*] 원본 크기 유지: {not no_keep_size}")
    print(f"[*] 배경: 회색({BG_GRAY}), spike: {spike_color_str}")
    print(f"[*] Batch size: {batch_size}, Num workers: {num_workers}")

    # 채널 파싱
    selected_channels = parse_channels(channels)
    if selected_channels:
        print(f"[*] 선택된 채널: {selected_channels}")
    else:
        print("[*] 전체 채널 저장")

    # 1. 모델 생성 (node_type 전달)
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

    # 2. 이미지 리스트업
    image_files = sorted(glob.glob(os.path.join(data_dir, '*.*')))
    image_files = [f for f in image_files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    if not image_files:
        print("[!] 이미지가 없습니다.")
        return

    # 저장 경로: raw는 SNN 파라미터 무관하므로 별도 태그
    if mode == 'raw':
        save_root = os.path.join(out_dir, f"{model_name}_raw")
    else:
        color_tag = "spikeW" if spike_white else "spikeB"
        save_root = os.path.join(
            out_dir,
            f"{model_name}_{node}_T{T}_thresh{thresh}_tau{tau}_{color_tag}"
        )
    print(f"[*] 결과가 저장될 위치: {save_root}")

    transform = get_transform()

    # --- 데이터 로딩 및 배치 처리 ---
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

    # cleanup GPU memory
    del hybrid_model
    torch.cuda.empty_cache()


def main():
    args = get_args()

    # 상대 경로를 스크립트 기준 절대 경로로 변환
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
