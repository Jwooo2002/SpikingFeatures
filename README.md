# SpikingFeatures

SNN (Spiking Neural Network) based image feature extraction and face detection pipeline.

Event camera data is scarce, but SNN spike features from ordinary photos closely resemble event frames.
This pipeline leverages that similarity to convert large-scale face datasets (e.g. CelebA) into event-camera-style training data, enabling face detection on DVS-like imagery.

## Pipeline Overview

```
[Event Camera .aedat4]              [Reference Photo (1 shot)]
        |                                   |
   Step 1: dv.py                   Step 2: infer_spike.py
   (event frame generation)        (SNN all-channel spikeB + spikeW extraction)
        |                                   |
        |                          Step 3: overlay_spike.py
        |                          (all-channel overlay, 4 directions)
        |                                   |
        +------------- Step 3' -------------+
               eval_arfid_overlay.py
           (per-channel overlay vs event frame ArtFID -> Top-K channels)
                          |
             Step 4: infer_spike.py
          (CelebA full dataset, Top-K channels only -> spikeB + spikeW)
                          |
             Step 5: overlay_spike.py
          (spikeB + spikeW probabilistic overlay, 4 directions)
                          |
             Step 6: prepare_dataset.py
          (overlay output + label.txt -> RetinaFace format)
                          |
             Step 7: train.py -> detect.py
          (RetinaFace training & face detection)
```

## Setup

```bash
pip install -r requirements.txt
```

## Data

Place your data under the `data/` directory (not tracked by git — large files should be stored on HDD):

```
data/
├── celebA_grayscale/        # Grayscale CelebA face images (input for Steps 4~7)
│   ├── 000001.jpg
│   └── ...
└── eval/                    # Test images for face detection evaluation
    ├── images_ncaltech/     # N-Caltech event images (required for accuracy metric)
    └── images_<subject>/    # Any additional test directories
```

`label.txt` (CelebA face bounding box annotations) should be placed at the project root.
It is also not tracked by git — download or generate it separately.

## Project Structure

```
SpikingFeatures/
├── README.md
├── requirements.txt
├── label.txt                        # CelebA face annotation labels
│
├── preprocess/                      # SNN feature extraction & overlay
│   ├── model.py                     # Hybrid SNN model definition
│   ├── infer_spike.py               # SNN spikeB/W extraction (--no_spike_white)
│   ├── overlay_spike.py             # spikeB + spikeW probabilistic overlay (MPI)
│   └── dv.py                        # .aedat4 -> event frames
│
├── evaluation/                      # ArtFID channel ranking
│   ├── eval_arfid_overlay.py        # Overlay-based ArtFID channel ranking
│   ├── inception.py                 # ArtFID inception model
│   ├── image_metrics.py             # LPIPS metrics
│   ├── net.py                       # Network utilities
│   └── utils.py                     # Checkpoint download utilities
│
├── retinaface/                      # Face detection (RetinaFace)
│   ├── prepare_dataset.py           # Dataset formatting (WIDER FACE format)
│   ├── train.py                     # Training with W&B + validation
│   ├── detect.py                    # Batch face detection inference
│   ├── data/                        # Data loading & config
│   ├── models/                      # RetinaFace model definition
│   ├── layers/                      # Prior box, multibox loss
│   └── utils/                       # Box utils, NMS, timer
│
├── run_pipeline.py                  # Steps 4~7 unified pipeline
├── notify_notion.py                 # Notion DB experiment status update
│
└── scripts/                         # Shell script runners
    ├── run_experiments.sh            # Multi-experiment parallel runner
    ├── run_top_experiments.sh        # ArtFID top-channel experiments
    └── run_overlay_ranking.sh        # Multi-param ArtFID ranking
```

## Channel Calibration (Steps 1~3')

Evaluate which SNN channels produce overlays most similar to real event frames.

### Multi-parameter grid search

```bash
chmod +x scripts/run_overlay_ranking.sh
CUDA_VISIBLE_DEVICES=0 ./scripts/run_overlay_ranking.sh
```

### Single parameter run

```bash
cd preprocess

# Step 2: spikeW (default)
python infer_spike.py \
    --model vgg16_bn --node LIF --T 8 --thresh 1.5 --tau 2.0 \
    --data_dir <reference_photo_dir> --out_dir <spike_out_dir>

# Step 2: spikeB
python infer_spike.py \
    --model vgg16_bn --node LIF --T 8 --thresh 1.5 --tau 2.0 \
    --data_dir <reference_photo_dir> --out_dir <spike_out_dir> \
    --no_spike_white

# Step 3: overlay
python overlay_spike.py \
    --dir_b <spikeB_dir> --dir_w <spikeW_dir> \
    --output <overlay_dir> --shift 5 --noise 0.02

# Step 3': ArtFID ranking
cd ../evaluation
python eval_arfid_overlay.py \
    --overlay_dir <overlay_dir> \
    --sty <event_frame_dir> \
    --cnt <reference_photo_dir> \
    --k 5 --device cuda \
    --output_csv ./csv/overlay_ranking.csv \
    --tag "vgg16_bn_LIF_T8_thresh1.5_tau2.0"
```

## CelebA Training Pipeline (Steps 4~7)

### Single experiment

```bash
CUDA_VISIBLE_DEVICES=0 python run_pipeline.py \
    --model vgg16_bn \
    --data_dir ./data/celebA_grayscale \
    --label ./label.txt \
    --test_dir ./retinaface/data/jw \
    --channels "28" \
    --T 8 --thresh 1.5 --tau 2.0 \
    --shift 5 --noise 0.02 \
    --max_epoch 300 --lr 1e-3 --train_batch_size 160 \
    --network mobile0.25 \
    --work_dir ./experiments/vgg16_ch28
```

### Multi-experiment (2-GPU parallel)

```bash
chmod +x scripts/run_top_experiments.sh
./scripts/run_top_experiments.sh
```

## Key Parameters

### SNN (LIF neuron)

| Parameter | Role | Default |
|-----------|------|---------|
| `--T` | Time steps (higher = finer detail, slower) | `8` |
| `--thresh` | Firing threshold (low = noisy, high = silent) | `1.5` |
| `--tau` | Membrane decay constant (must be > 1.0) | `2.0` |

### MPI (Overlay)

| Parameter | Role | Default |
|-----------|------|---------|
| `--shift` | Spike shift pixels | `5` |
| `--noise` | Salt & pepper noise ratio (r) | `0.02` |
| `--steepness` | Direction probability sigmoid slope (k) | `5.0` |

### run_pipeline.py

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | timm backbone model | `vgg16_bn` |
| `--channels` | Channel numbers (comma-separated) | `"18,28"` |
| `--skip` | Steps to skip (`infer overlay prepare train eval`) | - |
| `--spike_mode` | Training image source (`overlay` / `spikeB` / `spikeW`) | `overlay` |
| `--work_dir` | Experiment output directory | `./pipeline_output` |
| `--max_epoch` | Training epochs | `300` |
| `--train_batch_size` | Training batch size | `160` |
| `--lr` | Initial learning rate | `1e-3` |
| `--network` | RetinaFace backbone (`mobile0.25` / `resnet50`) | `mobile0.25` |
