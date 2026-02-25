"""
Train & Detect Pipeline: RetinaFace Training -> Face Detection Evaluation
(Step 7)

Expects dataset prepared by preprocess.py under --work_dir.

Usage:
    CUDA_VISIBLE_DEVICES=0 python train_detect.py \
        --work_dir ./experiments/vgg16_ch28 \
        --test_dir ./data/eval \
        --wandb_run_name vgg16_ch28

    # Skip training, run detection only
    python train_detect.py ... --skip train
"""
import argparse
import os
import random
import sys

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
        description="Train & Detect: RetinaFace Training -> Face Detection Evaluation"
    )

    # Training
    parser.add_argument('--network', default='mobile0.25', help='Backbone: mobile0.25 or resnet50')
    parser.add_argument('--max_epoch', type=int, default=300, help='Max training epochs')
    parser.add_argument('--train_batch_size', type=int, default=160, help='Training batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Initial learning rate')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum')
    parser.add_argument('--gamma', type=float, default=0.1, help='LR decay gamma')
    parser.add_argument('--wandb_project', default='SpikingFeatures', help='WandB project name')
    parser.add_argument('--wandb_run_name', default=None, help='WandB run name')

    # Detection
    parser.add_argument('--test_dir', required=True, help='Test image directory (e.g. ./data/eval)')
    parser.add_argument('--vis_thres', type=float, default=0.6, help='Visualization confidence threshold')
    parser.add_argument('--use_final', action='store_true', default=False,
                        help='Use final weight instead of best')
    parser.add_argument('--no_landmarks', action='store_true', default=False,
                        help='Do not draw landmark points on detection results')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU device ID')

    # Global
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--work_dir', default='./pipeline_output',
                        help='Working directory (must contain dataset/ from preprocess.py)')
    parser.add_argument('--weights_dir', default=None,
                        help='Override weights directory (default: <work_dir>/weights)')
    parser.add_argument('--skip', nargs='*', default=[],
                        choices=['train', 'detect'],
                        help='Steps to skip')

    return parser.parse_args()


# ==============================================================================
# Steps
# ==============================================================================
def step_train(args, dataset_dir, weights_dir):
    """Step 1/2: Train RetinaFace on prepared dataset."""
    print("\n" + "=" * 60)
    print("[STEP 1/2] Training")
    print("=" * 60)

    retinaface_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'retinaface')
    if retinaface_dir not in sys.path:
        sys.path.insert(0, retinaface_dir)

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
            'momentum': args.momentum,
            'gamma': args.gamma,
            'max_epoch': args.max_epoch,
            'wandb_project': args.wandb_project,
            'wandb_run_name': args.wandb_run_name,
            'seed': args.seed,
        }

        print(f"  Training config:")
        for k, v in config.items():
            print(f"    {k}: {v}")

        run_training(config)
    finally:
        os.chdir(original_cwd)


def step_detect(args, weights_dir, results_dir):
    """Step 2/2: Run face detection on test images."""
    print("\n" + "=" * 60)
    print("[STEP 2/2] Detection")
    print("=" * 60)

    retinaface_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'retinaface')
    if retinaface_dir not in sys.path:
        sys.path.insert(0, retinaface_dir)

    from detect import run_detection

    if args.network == 'mobile0.25':
        cfg_name = 'mobilenet0.25'
    elif args.network == 'resnet50':
        cfg_name = 'Resnet50'
    else:
        cfg_name = 'mobilenet0.25'

    best_path = os.path.join(weights_dir, f'{cfg_name}_Best.pth')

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

    print(f"  Weight  : {weight_path}")
    print(f"  Test dir: {test_dir}")
    print(f"  Output  : {results_dir}")

    results = run_detection(
        weight_path=weight_path,
        test_dir=test_dir,
        output_dir=results_dir,
        network=args.network,
        gpu_id=args.gpu_id,
        vis_thres=args.vis_thres,
        draw_landmarks=not args.no_landmarks,
    )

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
    set_seed(args.seed)

    work_dir = os.path.abspath(args.work_dir)
    dataset_dir = os.path.join(work_dir, "dataset")
    weights_dir = os.path.abspath(args.weights_dir) if args.weights_dir else os.path.join(work_dir, "weights")
    results_dir = os.path.join(work_dir, "results")

    os.makedirs(work_dir, exist_ok=True)
    log_path = os.path.join(work_dir, "train_detect_log.txt")
    tee = TeeLogger(log_path)

    print("=" * 60)
    print("  Train & Detect Pipeline")
    print("=" * 60)
    print(f"  Work dir   : {work_dir}")
    print(f"  Dataset dir: {dataset_dir}")
    print(f"  Weights dir: {weights_dir}")
    print(f"  Skip steps : {args.skip if args.skip else 'none'}")
    print("=" * 60)

    if not os.path.isdir(dataset_dir) and 'train' not in args.skip:
        print(f"\n[ERROR] Dataset not found: {dataset_dir}")
        print("  Run preprocess.py first to prepare the dataset.")
        sys.exit(1)

    try:
        if 'train' not in args.skip:
            step_train(args, dataset_dir, weights_dir)
        else:
            print("\n[SKIP] Step 1: Training")

        if 'detect' not in args.skip:
            step_detect(args, weights_dir, results_dir)
        else:
            print("\n[SKIP] Step 2: Detection")

        print("\n" + "=" * 60)
        print("  Train & Detect complete!")
        print(f"  Results at: {results_dir}")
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
