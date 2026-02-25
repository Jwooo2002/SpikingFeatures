"""
Preprocessing Pipeline: SNN Feature Extraction -> Overlay -> Dataset Preparation
(Steps 4~6)

Usage:
    CUDA_VISIBLE_DEVICES=0 python preprocess.py \
        --model vgg16_bn --channels "28" \
        --data_dir ./data/celebA_grayscale \
        --label ./label.txt \
        --work_dir ./experiments/vgg16_ch28

    # Skip steps already done
    python preprocess.py ... --skip infer overlay   # run prepare only
"""
import argparse
import os
import random
import sys
import shutil

import numpy as np
import torch


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==============================================================================
# TeeLogger
# ==============================================================================
class TeeLogger:
    """Duplicates writes to both the original stream and a log file."""

    def __init__(self, log_path):
        self.log_file = open(log_path, 'w')
        self.stdout_orig = sys.stdout
        self.stderr_orig = sys.stderr
        sys.stdout = self._Tee(self.stdout_orig, self.log_file)
        sys.stderr = self._Tee(self.stderr_orig, self.log_file)

    class _Tee:
        def __init__(self, stream, log_file):
            self.stream = stream
            self.log_file = log_file

        def write(self, data):
            self.stream.write(data)
            self.log_file.write(data)
            self.log_file.flush()

        def flush(self):
            self.stream.flush()
            self.log_file.flush()

        def __getattr__(self, name):
            return getattr(self.stream, name)

    def close(self):
        sys.stdout = self.stdout_orig
        sys.stderr = self.stderr_orig
        self.log_file.close()


# ==============================================================================
# Argument parsing
# ==============================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocessing: SNN Feature Extraction -> Overlay -> Dataset Preparation"
    )

    # SNN inference
    parser.add_argument('--model', default='vgg16_bn', help='timm model name')
    parser.add_argument('--node', default='LIF', choices=['LIF', 'PLIF'], help='Neuron type')
    parser.add_argument('--T', type=int, default=8, help='Time steps')
    parser.add_argument('--thresh', type=float, default=1.5, help='Firing threshold')
    parser.add_argument('--tau', type=float, default=2.0, help='Membrane time constant')
    parser.add_argument('--channels', type=str, default="18,28", help='Channels to use (comma-separated)')
    parser.add_argument('--data_dir', required=True, help='Input image directory (e.g. CelebA grayscale)')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU device ID')
    parser.add_argument('--snn_batch_size', type=int, default=32, help='SNN inference batch size')
    parser.add_argument('--snn_num_workers', type=int, default=4, help='SNN DataLoader workers')

    # Overlay (MPI)
    parser.add_argument('--shift', type=int, default=5, help='Spike shift in pixels')
    parser.add_argument('--steepness', type=float, default=5.0, help='Sigmoid steepness (k)')
    parser.add_argument('--noise', type=float, default=0.02, help='Salt & pepper noise ratio (r)')
    parser.add_argument('--spike_mode', default='overlay',
                        choices=['overlay', 'spikeB', 'spikeW', 'raw'],
                        help='Training image source: overlay / spikeB / spikeW / raw')

    # Dataset preparation
    parser.add_argument('--label', required=True, help='Path to label.txt (CelebA annotations)')
    parser.add_argument('--train_ratio', type=float, default=0.9, help='Train/val split ratio')
    parser.add_argument('--prepare_src_dir', default=None,
                        help='Explicitly set source directory for prepare step (overrides spike_mode path)')

    # Global
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--work_dir', default='./pipeline_output', help='Working directory for all outputs')
    parser.add_argument('--skip', nargs='*', default=[],
                        choices=['infer', 'overlay', 'prepare'],
                        help='Steps to skip')

    return parser.parse_args()


# ==============================================================================
# Steps
# ==============================================================================
def step_infer(args, dir_b, dir_w, dir_raw):
    """Step 1/3: SNN feature extraction on input dataset."""
    print("\n" + "=" * 60)
    print("[STEP 1/3] SNN Feature Extraction")
    print("=" * 60)

    preprocess_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'preprocess')
    if preprocess_dir not in sys.path:
        sys.path.insert(0, preprocess_dir)

    from infer_spike import run_inference

    data_dir = os.path.abspath(args.data_dir)
    common_kwargs = dict(
        model_name=args.model, node=args.node, T=args.T,
        thresh=args.thresh, tau=args.tau,
        data_dir=data_dir,
        channels=args.channels, gpu_id=args.gpu_id,
        batch_size=args.snn_batch_size, num_workers=args.snn_num_workers,
        seed=args.seed,
    )

    if args.spike_mode == 'raw':
        print("\n--- Generating raw conv features ---")
        run_inference(**common_kwargs, out_dir=dir_raw, spike_white=False, mode='raw')
    else:
        if args.spike_mode in ('spikeB', 'overlay'):
            print("\n--- Generating spikeB (black spikes) ---")
            run_inference(**common_kwargs, out_dir=dir_b, spike_white=False, mode='spike')
        if args.spike_mode in ('spikeW', 'overlay'):
            print("\n--- Generating spikeW (white spikes) ---")
            run_inference(**common_kwargs, out_dir=dir_w, spike_white=True, mode='spike')


def step_overlay(args, dir_b, dir_w, overlay_dir):
    """Step 2/3: Probabilistic overlay (MPI), then remove intermediate spike dirs."""
    print("\n" + "=" * 60)
    print("[STEP 2/3] Overlay")
    print("=" * 60)

    preprocess_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'preprocess')
    if preprocess_dir not in sys.path:
        sys.path.insert(0, preprocess_dir)

    from overlay_spike import process_directories

    spike_subdir = f"{args.model}_{args.node}_T{args.T}_thresh{args.thresh}_tau{args.tau}"
    actual_dir_b = os.path.join(dir_b, f"{spike_subdir}_spikeB")
    actual_dir_w = os.path.join(dir_w, f"{spike_subdir}_spikeW")

    print(f"  spikeB dir: {actual_dir_b}")
    print(f"  spikeW dir: {actual_dir_w}")

    process_directories(
        actual_dir_b, actual_dir_w, overlay_dir,
        steepness=args.steepness,
        shift_amount=args.shift,
        noise_ratio=args.noise,
        seed=args.seed,
    )

    print(f"\n[*] Cleaning up intermediate spike directories...")
    shutil.rmtree(dir_b, ignore_errors=True)
    shutil.rmtree(dir_w, ignore_errors=True)
    print(f"  Deleted: {dir_b}")
    print(f"  Deleted: {dir_w}")


def step_prepare(args, src_dir, dataset_dir):
    """Step 3/3: Format dataset into RetinaFace (WIDER FACE) format."""
    print("\n" + "=" * 60)
    print("[STEP 3/3] Dataset Preparation")
    print("=" * 60)

    retinaface_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'retinaface')
    if retinaface_dir not in sys.path:
        sys.path.insert(0, retinaface_dir)

    from prepare_dataset import main as prepare_main

    channels = [f"ch_{int(c):03d}" for c in args.channels.split(",")]
    label_path = os.path.abspath(args.label)

    print(f"  Source dir: {src_dir}")
    print(f"  Channels  : {channels}")
    print(f"  Label     : {label_path}")

    use_directions = (args.spike_mode == 'overlay')
    prepare_main(label_path, src_dir, dataset_dir, channels, args.train_ratio,
                 use_directions=use_directions)


# ==============================================================================
# Main
# ==============================================================================
def main():
    args = parse_args()
    set_seed(args.seed)

    work_dir = os.path.abspath(args.work_dir)
    os.makedirs(work_dir, exist_ok=True)

    log_path = os.path.join(work_dir, "preprocess_log.txt")
    tee = TeeLogger(log_path)

    print("=" * 60)
    print("  Preprocessing Pipeline")
    print("=" * 60)
    print(f"  Work dir   : {work_dir}")
    print(f"  Spike mode : {args.spike_mode}")
    print(f"  Channels   : {args.channels}")
    print(f"  Skip steps : {args.skip if args.skip else 'none'}")
    print("=" * 60)

    # Path layout
    dir_b       = os.path.join(work_dir, "spikeB")
    dir_w       = os.path.join(work_dir, "spikeW")
    dir_raw     = os.path.join(work_dir, "raw")
    overlay_dir = os.path.join(work_dir, "overlay")
    dataset_dir = os.path.join(work_dir, "dataset")

    # Determine prepare source directory
    if args.prepare_src_dir:
        prepare_src_dir = os.path.abspath(args.prepare_src_dir)
    else:
        spike_subdir = f"{args.model}_{args.node}_T{args.T}_thresh{args.thresh}_tau{args.tau}"
        if args.spike_mode == 'spikeB':
            prepare_src_dir = os.path.join(dir_b, f"{spike_subdir}_spikeB")
        elif args.spike_mode == 'spikeW':
            prepare_src_dir = os.path.join(dir_w, f"{spike_subdir}_spikeW")
        elif args.spike_mode == 'raw':
            prepare_src_dir = os.path.join(dir_raw, f"{args.model}_raw")
        else:
            prepare_src_dir = overlay_dir

    print(f"  Prepare src: {prepare_src_dir}\n")

    try:
        # Step 1: SNN Feature Extraction
        if 'infer' not in args.skip:
            step_infer(args, dir_b, dir_w, dir_raw)
        else:
            print("\n[SKIP] Step 1: SNN Feature Extraction")

        # Step 2: Overlay (skip if spike_mode != overlay)
        if args.spike_mode == 'overlay' and 'overlay' not in args.skip:
            step_overlay(args, dir_b, dir_w, overlay_dir)
        elif args.spike_mode != 'overlay':
            print(f"\n[SKIP] Step 2: Overlay (spike_mode={args.spike_mode})")
        else:
            print("\n[SKIP] Step 2: Overlay")

        # Step 3: Dataset Preparation
        if 'prepare' not in args.skip:
            step_prepare(args, prepare_src_dir, dataset_dir)
        else:
            print("\n[SKIP] Step 3: Dataset Preparation")

        print("\n" + "=" * 60)
        print("  Preprocessing complete!")
        print(f"  Dataset ready at: {dataset_dir}")
        print("=" * 60)

    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        tee.close()


if __name__ == '__main__':
    main()
