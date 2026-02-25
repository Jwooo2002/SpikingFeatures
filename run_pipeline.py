"""
Unified Pipeline: SNN Feature Extraction -> Overlay -> Data Prep -> Train -> Eval

Usage:
    CUDA_VISIBLE_DEVICES=0 python run_pipeline.py \
        --data_dir ./preprocess/celebA_grayscale \
        --label ./label.txt \
        --test_dir ./retinaface/data/jw \
        --channels "18,28" \
        --max_epoch 500

    # Skip specific steps
    python run_pipeline.py ... --skip infer overlay  # start from train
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
# TeeLogger: simultaneous terminal + file output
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

        # Support attributes like encoding, isatty etc. for compatibility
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
        description="Unified Pipeline: SNN Feature Extraction -> Overlay -> Data Prep -> Train -> Eval"
    )

    # Step 1: SNN feature extraction
    parser.add_argument('--model', default='vgg16_bn', help='timm model name')
    parser.add_argument('--node', default='LIF', choices=['LIF', 'PLIF'], help='Neuron type')
    parser.add_argument('--T', type=int, default=8, help='Time steps')
    parser.add_argument('--thresh', type=float, default=1.5, help='Voltage threshold')
    parser.add_argument('--tau', type=float, default=2.0, help='Time constant')
    parser.add_argument('--channels', type=str, default="18,28", help='Channel numbers (comma-separated)')
    parser.add_argument('--data_dir', required=True, help='Input image directory (e.g. CelebA)')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU device ID')
    parser.add_argument('--snn_batch_size', type=int, default=32, help='SNN inference batch size')
    parser.add_argument('--snn_num_workers', type=int, default=4, help='SNN DataLoader workers')

    # Step 2: Overlay
    parser.add_argument('--shift', type=int, default=5, help='Shift amount in pixels')
    parser.add_argument('--steepness', type=float, default=5.0, help='Sigmoid steepness')
    parser.add_argument('--noise', type=float, default=0.02, help='Salt & pepper noise ratio (r)')

    # Step 3: Data prepare
    parser.add_argument('--label', required=True, help='Path to label.txt')
    parser.add_argument('--train_ratio', type=float, default=0.9, help='Train/val split ratio')

    # Step 4: Train
    parser.add_argument('--max_epoch', type=int, default=300, help='Max training epochs')
    parser.add_argument('--network', default='mobile0.25', help='Backbone: mobile0.25 or resnet50')
    parser.add_argument('--train_batch_size', type=int, default=160, help='Training batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Initial learning rate')
    parser.add_argument('--wandb_project', default='retinaface', help='WandB project name')
    parser.add_argument('--wandb_run_name', default=None, help='WandB run name')

    # Step 5: Eval
    parser.add_argument('--test_dir', required=True, help='Test image directory for detection')
    parser.add_argument('--vis_thres', type=float, default=0.6, help='Visualization threshold')
    parser.add_argument('--use_final', action='store_true', default=False,
                        help='Use final weight instead of best')

    # Global
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--work_dir', default='./pipeline_output', help='Working directory for all outputs')
    parser.add_argument('--weights_dir', default=None, help='Override weights save directory (default: <work_dir>/weights)')
    parser.add_argument('--skip', nargs='*', default=[],
                        choices=['infer', 'overlay', 'prepare', 'train', 'eval'],
                        help='Steps to skip')
    parser.add_argument('--no_landmarks', action='store_true', default=False,
                        help='Do not draw landmark points (eyes/nose/mouth) on detection results')
    parser.add_argument('--spike_mode', default='overlay',
                        choices=['overlay', 'spikeB', 'spikeW', 'raw'],
                        help='Training image source: overlay (default) / spikeB / spikeW / raw (conv features before SNN)')
    parser.add_argument('--prepare_src_dir', default=None,
                        help='Explicitly set prepare step source directory (overrides auto-computed spike_mode path)')

    return parser.parse_args()


# ==============================================================================
# Pipeline steps
# ==============================================================================
def step_infer(args, dir_b, dir_w, dir_raw):
    """Step 1: SNN Feature Extraction
    - overlay  : generate both spikeB and spikeW
    - spikeB   : generate spikeB only
    - spikeW   : generate spikeW only
    """
    print("\n" + "=" * 60)
    print("[STEP 1/5] SNN Feature Extraction")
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
            print("\n--- Generating spikeB (black) ---")
            run_inference(**common_kwargs, out_dir=dir_b, spike_white=False, mode='spike')

        if args.spike_mode in ('spikeW', 'overlay'):
            print("\n--- Generating spikeW (white) ---")
            run_inference(**common_kwargs, out_dir=dir_w, spike_white=True, mode='spike')


def step_overlay(args, dir_b, dir_w, overlay_dir):
    """Step 2: Overlay spikeB + spikeW, then delete B/W dirs"""
    print("\n" + "=" * 60)
    print("[STEP 2/5] Overlay")
    print("=" * 60)

    preprocess_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'preprocess')
    if preprocess_dir not in sys.path:
        sys.path.insert(0, preprocess_dir)

    from overlay_spike import process_directories

    # Find the actual spike subdirectories
    # run_inference saves to: out_dir/{model}_{node}_T{T}_thresh{thresh}_tau{tau}_{spikeB|spikeW}/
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

    # Delete B/W directories to save disk space
    print(f"\n[*] Cleaning up intermediate B/W directories...")
    shutil.rmtree(dir_b, ignore_errors=True)
    shutil.rmtree(dir_w, ignore_errors=True)
    print(f"  Deleted: {dir_b}")
    print(f"  Deleted: {dir_w}")


def step_prepare(args, overlay_dir, dataset_dir):
    """Step 3: Prepare RetinaFace dataset"""
    print("\n" + "=" * 60)
    print("[STEP 3/5] Data Preparation")
    print("=" * 60)

    # Add retinaface to path
    retinaface_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'retinaface')
    if retinaface_dir not in sys.path:
        sys.path.insert(0, retinaface_dir)

    from prepare_dataset import main as prepare_main

    channels = [f"ch_{int(c):03d}" for c in args.channels.split(",")]
    label_path = os.path.abspath(args.label)

    print(f"  Channels: {channels}")
    print(f"  Label: {label_path}")

    use_directions = (args.spike_mode == 'overlay')
    prepare_main(label_path, overlay_dir, dataset_dir, channels, args.train_ratio,
                 use_directions=use_directions)


def step_train(args, dataset_dir, weights_dir):
    """Step 4: Train RetinaFace"""
    print("\n" + "=" * 60)
    print("[STEP 4/5] Training")
    print("=" * 60)

    # Add retinaface to path
    retinaface_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'retinaface')
    if retinaface_dir not in sys.path:
        sys.path.insert(0, retinaface_dir)

    # Change working directory so that relative imports in training code work
    original_cwd = os.getcwd()
    os.chdir(retinaface_dir)

    try:
        from train import run_training

        config = {
            'training_dataset': os.path.join(dataset_dir, 'train', 'label.txt'),
            'val_dataset': os.path.join(dataset_dir, 'val', 'label.txt'),
            'save_folder': weights_dir + '/',
            'network': args.network,
            'batch_size': args.train_batch_size,
            'lr': args.lr,
            'max_epoch': args.max_epoch,
            'wandb_project': args.wandb_project,
            'wandb_run_name': args.wandb_run_name,
        }

        print(f"  Training config:")
        for k, v in config.items():
            print(f"    {k}: {v}")

        run_training(config)
    finally:
        os.chdir(original_cwd)


def step_eval(args, weights_dir, results_dir):
    """Step 5: Detection evaluation"""
    print("\n" + "=" * 60)
    print("[STEP 5/5] Evaluation (Detection)")
    print("=" * 60)

    # Add retinaface to path
    retinaface_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'retinaface')
    if retinaface_dir not in sys.path:
        sys.path.insert(0, retinaface_dir)

    from detect import run_detection

    # Determine weight filename based on network (prefer Best over Final)
    if args.network == 'mobile0.25':
        cfg_name = 'mobilenet0.25'
    elif args.network == 'resnet50':
        cfg_name = 'Resnet50'
    else:
        cfg_name = 'mobilenet0.25'

    best_path = os.path.join(weights_dir, f'{cfg_name}_Best.pth')
    final_path = os.path.join(weights_dir, f'{cfg_name}_Final.pth')

    if args.use_final:
        weight_name = f'{cfg_name}_Final.pth'
        print(f"  Using final model: {weight_name}")
    elif os.path.exists(best_path):
        weight_name = f'{cfg_name}_Best.pth'
        print(f"  Using best model: {weight_name}")
    else:
        weight_name = f'{cfg_name}_Final.pth'
        print(f"  Best model not found, using: {weight_name}")

    weight_path = os.path.join(weights_dir, weight_name)
    test_dir = os.path.abspath(args.test_dir)

    print(f"  Weight: {weight_path}")
    print(f"  Test dir: {test_dir}")
    print(f"  Output: {results_dir}")

    results = run_detection(
        weight_path=weight_path,
        test_dir=test_dir,
        output_dir=results_dir,
        network=args.network,
        gpu_id=args.gpu_id,
        vis_thres=args.vis_thres,
        draw_landmarks=not args.no_landmarks,
    )

    # Save detection summary to txt
    if results:
        summary_path = os.path.join(results_dir, "detection_results.txt")
        os.makedirs(results_dir, exist_ok=True)
        with open(summary_path, 'w') as f:
            f.write(f"Weight: {weight_path}\n")
            f.write(f"Test dir: {test_dir}\n")
            f.write(f"Vis threshold: {args.vis_thres}\n")
            f.write("=" * 50 + "\n")
            total_images = 0
            total_faces = 0
            for dir_name, num_images, num_faces in results:
                f.write(f"  {dir_name}: {num_images} images -> {num_faces} faces\n")
                total_images += num_images
                total_faces += num_faces
            f.write("=" * 50 + "\n")
            f.write(f"  Total: {total_images} images -> {total_faces} faces\n")
        print(f"\n[*] Detection summary saved: {summary_path}")


# ==============================================================================
# Main
# ==============================================================================
def main():
    args = parse_args()

    # Setup working directory and logging
    work_dir = os.path.abspath(args.work_dir)
    os.makedirs(work_dir, exist_ok=True)

    log_path = os.path.join(work_dir, "pipeline_log.txt")
    tee = TeeLogger(log_path)

    print("=" * 60)
    print("  Unified Pipeline")
    print("=" * 60)
    print(f"  Work dir  : {work_dir}")
    print(f"  Log file  : {log_path}")
    print(f"  Skip steps: {args.skip if args.skip else 'none'}")
    print("=" * 60)

    # Path layout
    dir_b       = os.path.join(work_dir, "spikeB")
    dir_w       = os.path.join(work_dir, "spikeW")
    dir_raw     = os.path.join(work_dir, "raw")
    overlay_dir = os.path.join(work_dir, "overlay")
    dataset_dir = os.path.join(work_dir, "dataset")
    weights_dir = os.path.abspath(args.weights_dir) if args.weights_dir else os.path.join(work_dir, "weights")
    results_dir = os.path.join(work_dir, "results")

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

    print(f"  Spike mode : {args.spike_mode}")
    print(f"  Prepare src: {prepare_src_dir}")

    try:
        # Step 1: SNN Feature Extraction
        if 'infer' not in args.skip:
            step_infer(args, dir_b, dir_w, dir_raw)
        else:
            print("\n[SKIP] Step 1: SNN Feature Extraction")

        # Step 2: Overlay + cleanup (forced skip when spike_mode != overlay to preserve spike dirs)
        if args.spike_mode == 'overlay' and 'overlay' not in args.skip:
            step_overlay(args, dir_b, dir_w, overlay_dir)
        else:
            if args.spike_mode != 'overlay':
                print(f"\n[SKIP] Step 2: Overlay (spike_mode={args.spike_mode}, preserving spike dirs)")
            else:
                print("\n[SKIP] Step 2: Overlay")

        # Step 3: Data Preparation
        if 'prepare' not in args.skip:
            step_prepare(args, prepare_src_dir, dataset_dir)
        else:
            print("\n[SKIP] Step 3: Data Preparation")

        # Step 4: Training
        if 'train' not in args.skip:
            step_train(args, dataset_dir, weights_dir)
        else:
            print("\n[SKIP] Step 4: Training")

        # Step 5: Evaluation
        if 'eval' not in args.skip:
            step_eval(args, weights_dir, results_dir)
        else:
            print("\n[SKIP] Step 5: Evaluation")

        print("\n" + "=" * 60)
        print("  Pipeline completed successfully!")
        print("=" * 60)

    except Exception as e:
        print(f"\n[PIPELINE ERROR] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    finally:
        tee.close()


if __name__ == '__main__':
    main()
