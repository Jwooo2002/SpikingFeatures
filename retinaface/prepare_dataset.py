"""
RetinaFace Dataset Preparation Script
- DVS_like 데이터를 WIDER FACE format으로 변환
- train/val split (같은 원본 이미지는 같은 set에)
- 640x640 → 112x112 스케일링 적용
"""

import os
import shutil
import random
import argparse
from pathlib import Path
from collections import defaultdict

# ===================== DEFAULTS =====================
# DIRECTIONS = ['right', 'left', 'down', 'up',
              # 'down-right', 'up-left', 'down-left', 'up-right']
DIRECTIONS = ['right', 'left', 'down', 'up']

CHANNELS_TOP3 = ["ch_001", "ch_004", "ch_014"]
CHANNELS_TOP2 = ["ch_018", "ch_028"]
CHANNELS_TOP5 = ["ch_001", "ch_004", "ch_014", "ch_023", "ch_027"]

RANDOM_SEED = 42
# ====================================================


def parse_annotation_line(line):
    """
    원본 annotation 파싱 (WIDER FACE format)
    Input: "179 261 273 240 248 322 0 384 328 0 291 396 0 251 443 0 388 449 0 0"
    Output: [179, 261, 273, 240, 248, 322, 0, 384, 328, 0, 291, 396, 0, 251, 443, 0, 388, 449, 0]

    Format: x y w h lm0x lm0y 0 lm1x lm1y 0 lm2x lm2y 0 lm3x lm3y 0 lm4x lm4y 0
    """
    nums = list(map(float, line.strip().split()))

    # 마지막 패딩 0 제거 (19개로 맞춤)
    if len(nums) >= 19:
        return nums[:19]

    return None


def scale_annotation(anno, scale_ratio):
    """
    전체 annotation 스케일링 (640 → 112)
    Input: [x, y, w, h, lm0x, lm0y, 0, lm1x, lm1y, 0, ...]
    """
    scaled = []
    for i, val in enumerate(anno):
        if i == 6 or i == 9 or i == 12 or i == 15 or i == 18:
            # visibility flag (0)은 그대로
            scaled.append(val)
        else:
            # 좌표는 스케일링
            scaled.append(int(val * scale_ratio))
    return scaled


def format_widerface_annotation(anno):
    """
    WIDER FACE format 문자열로 변환
    Input: [x, y, w, h, lm0x, lm0y, 0, lm1x, lm1y, 0, ...]
    Output: "x y w h lm0x lm0y 0 lm1x lm1y 0 ..."
    """
    return " ".join(map(str, anno))


def parse_input_label_file(label_file):
    """
    원본 label.txt 파싱
    Returns: dict { image_name: annotation_list }
             예: { "000002": [179, 261, 273, ...], "000003": [...] }
    """
    data = {}
    current_image = None

    with open(label_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith('#'):
                # "# DVS_like/000002.jpg" → "000002"
                img_path = line[1:].strip()
                img_name = Path(img_path).stem  # "000002"
                current_image = img_name
            else:
                # annotation line
                if current_image:
                    anno = parse_annotation_line(line)
                    if anno:
                        data[current_image] = anno
                    current_image = None

    return data


def split_train_val(image_names, train_ratio, seed):
    """같은 원본 이미지는 같은 set에 들어가도록 split"""
    random.seed(seed)

    names = list(image_names)
    random.shuffle(names)

    split_idx = int(len(names) * train_ratio)
    train_names = set(names[:split_idx])
    val_names = set(names[split_idx:])

    return train_names, val_names


def create_directory_structure(output_dir):
    """출력 폴더 구조 생성"""
    dirs = [
        f"{output_dir}/train/images/DVS_like",
        f"{output_dir}/train",
        f"{output_dir}/val/images/DVS_like",
        f"{output_dir}/val",
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print(f"[INFO] Created directory structure at {output_dir}")


def main(input_label, input_image_dir, output_dir, channels, train_ratio=0.9, use_directions=True):
    """
    use_directions=True  : overlay 모드 — {img}_{ch}_{direction}.png
    use_directions=False : spikeB/spikeW 모드 — {img}_{ch}.png (방향 없음)
    """
    scale_ratio = 1.0  # 640 -> 640
    directions = DIRECTIONS if use_directions else [None]

    print("=" * 60)
    print("RetinaFace Dataset Preparation")
    print("=" * 60)
    print(f"[CONFIG]")
    print(f"  - Input label: {input_label}")
    print(f"  - Input images: {input_image_dir}")
    print(f"  - Output dir: {output_dir}")
    print(f"  - Train ratio: {train_ratio} ({int(train_ratio*100)}:{int((1-train_ratio)*100)})")
    print(f"  - Channels: {channels}")
    print(f"  - Directions: {DIRECTIONS if use_directions else '(none — spikeB/W mode)'}")
    print("=" * 60)

    print("\n[1/5] Parsing input label file...")
    data = parse_input_label_file(input_label)
    print(f"  Found {len(data)} images with annotations")

    print("\n[2/5] Splitting train/val...")
    train_names, val_names = split_train_val(data.keys(), train_ratio, RANDOM_SEED)
    print(f"  Train: {len(train_names)} images")
    print(f"  Val: {len(val_names)} images")

    print("\n[3/5] Creating directory structure...")
    create_directory_structure(output_dir)

    print("\n[4/5] Generating label files and copying images...")

    stats = {"train": 0, "val": 0}

    for split_name, split_names in [("train", train_names), ("val", val_names)]:
        label_lines = []

        for img_name in sorted(split_names):
            anno_original = data[img_name]
            anno_scaled = scale_annotation(anno_original, scale_ratio)

            for ch in channels:
                for direction in directions:
                    if direction is not None:
                        img_filename = f"{img_name}_{ch}_{direction}.png"
                    else:
                        img_filename = f"{img_name}_{ch}.png"
                    src_path = os.path.join(input_image_dir, img_filename)

                    if not os.path.exists(src_path):
                        continue

                    dst_path = os.path.join(output_dir, split_name, "images/DVS_like", img_filename)
                    shutil.copy2(src_path, dst_path)

                    label_lines.append(f"# DVS_like/{img_filename}")
                    label_lines.append(format_widerface_annotation(anno_scaled))
                    stats[split_name] += 1

        label_path = os.path.join(output_dir, split_name, "label.txt")
        with open(label_path, 'w') as f:
            f.write("\n".join(label_lines))
        print(f"  Saved {label_path} ({stats[split_name]} entries)")

    print("\n[5/5] Done!")
    print("=" * 60)
    print(f"[SUMMARY]")
    print(f"  - Train samples: {stats['train']}")
    print(f"  - Val samples: {stats['val']}")
    print(f"  - Total samples: {stats['train'] + stats['val']}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare RetinaFace dataset from overlay_spike output")
    parser.add_argument("--label", type=str, default="./label.txt", help="Path to label.txt")
    parser.add_argument("--input_dir", type=str, default='./output', help="Directory containing overlay images")
    parser.add_argument("--output_dir", type=str, default='data/vgg_top2', help="Output dataset directory")
    parser.add_argument("--channels", type=str, default="top2", choices=["top3", "top5"],
                        help="Channel set: top3 or top5")
    parser.add_argument("--train_ratio", type=float, default=0.9, help="Train/val split ratio")
    args = parser.parse_args()

    channels = CHANNELS_TOP2 if args.channels == "top2" else (
        CHANNELS_TOP3 if args.channels == "top3" else CHANNELS_TOP5)

    main(args.label, args.input_dir, args.output_dir, channels, args.train_ratio)