# SpikingFeatures

SNN (Spiking Neural Network) based image feature extraction and face detection pipeline.

Event camera data is scarce, but SNN spike features from ordinary photos closely resemble event frames.
This pipeline converts large-scale face datasets (e.g. CelebA) into event-camera-style training data, enabling face detection on DVS-like imagery.

## Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────┐
│  PHASE 1: Channel Calibration          calibrate.py             │
│                                                                  │
│  data/prepare/raw/*.aedat4                                       │
│       │  Step 1: dv.py                                          │
│       ▼                                                          │
│  data/prepare/frames/   ◄── event frames (style reference)      │
│                                                                  │
│  data/prepare/ref/      ◄── reference photo(s)                  │
│       │  Step 2: infer_spike.py (SNN, all channels)             │
│       ▼                                                          │
│  spikeB + spikeW                                                 │
│       │  Step 3: overlay_spike.py (MPI, 4 directions)           │
│       ▼                                                          │
│  overlay images                                                  │
│       │  Step 3': eval_arfid_overlay.py                         │
│       ▼                                                          │
│  channel_ranking.csv  ──►  select Top-K channels                │
└─────────────────────────────────────────────────────────────────┘
                               │
                   --channels "ch1,ch2,..."
                               │
┌─────────────────────────────────────────────────────────────────┐
│  PHASE 2: Training Data Preparation    preprocess.py            │
│                                                                  │
│  data/celebA_grayscale/                                          │
│       │  Step 4: infer_spike.py (Top-K channels only)           │
│       │  Step 5: overlay_spike.py (MPI)                         │
│       │  Step 6: prepare_dataset.py (WIDER FACE format)         │
│       ▼                                                          │
│  {work_dir}/dataset/                                             │
└─────────────────────────────────────────────────────────────────┘
                               │
┌─────────────────────────────────────────────────────────────────┐
│  PHASE 3: Train & Detect               train_detect.py          │
│                                                                  │
│       │  Step 7a: train.py (RetinaFace)                         │
│       │  Step 7b: detect.py                                      │
│       ▼                                                          │
│  {work_dir}/weights/   {work_dir}/results/                       │
└─────────────────────────────────────────────────────────────────┘
```

## Setup

```bash
pip install -r requirements.txt
```

## Data

Place your data under the `data/` directory (not tracked by git):

```
data/
├── prepare/                 # Calibration data (Phase 1)
│   ├── raw/                 # .aedat4 event camera recordings
│   ├── ref/                 # Reference photo(s) for channel calibration
│   └── frames/              # Auto-generated event frames (dv.py output)
│
├── celebA_grayscale/        # CelebA face images for training (Phase 2)
│   ├── 000001.jpg
│   └── ...
│
└── eval/                    # Test images for face detection evaluation (Phase 3)
    ├── images_ncaltech/     # N-Caltech event images (required for accuracy metric)
    └── images_<subject>/    # Any additional test directories
```

`label.txt` (CelebA face bounding box annotations) should be placed at the project root.

## Project Structure

```
SpikingFeatures/
├── calibrate.py             # Phase 1: Channel calibration (Steps 1~3')
├── preprocess.py            # Phase 2: Training data preparation (Steps 4~6)
├── train_detect.py          # Phase 3: Train & detect (Step 7)
│
├── preprocess/              # SNN feature extraction & overlay modules
│   ├── model.py             # Hybrid SNN model
│   ├── infer_spike.py       # SNN spikeB/W extraction
│   ├── overlay_spike.py     # Probabilistic overlay (MPI)
│   └── dv.py                # .aedat4 -> event frames
│
├── evaluation/              # ArtFID channel ranking modules
│   ├── eval_arfid_overlay.py
│   ├── inception.py
│   ├── image_metrics.py
│   ├── net.py
│   └── utils.py
│
├── retinaface/              # Face detection (RetinaFace)
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── detect.py
│   ├── data/
│   ├── models/
│   ├── layers/
│   └── utils/
│
├── notify_notion.py         # Notion DB experiment status update
├── label.txt                # CelebA annotations (not tracked)
├── requirements.txt
└── scripts/                 # Legacy shell script runners
```

---

## Phase 1: Channel Calibration

Find which SNN channels produce spike overlays most visually similar to real event frames.

```bash
python calibrate.py \
    --model vgg16_bn --T 8 --thresh 1.5 --tau 2.0 \
    --prepare_dir ./data/prepare \
    --work_dir ./calibration/vgg16_T8

# Skip event frame generation if frames/ already exists
python calibrate.py ... --skip frames

# Skip to ArtFID ranking only
python calibrate.py ... --skip frames infer overlay
```

**Output:** `./calibration/vgg16_T8/channel_ranking.csv`

```
Rank,Channel,ArtFID_avg,FID_avg,LPIPS_avg
1,ch_028,12.34,8.21,0.41
2,ch_018,13.10,9.05,0.43
...
```

Use the top channels as `--channels` input to Phase 2.

---

## Phase 2: Training Data Preparation

Run SNN inference on the full CelebA dataset using the selected channels, generate overlay images, and format into RetinaFace training format.

```bash
CUDA_VISIBLE_DEVICES=0 python preprocess.py \
    --model vgg16_bn --channels "28,18" \
    --T 8 --thresh 1.5 --tau 2.0 \
    --data_dir ./data/celebA_grayscale \
    --label ./label.txt \
    --work_dir ./experiments/vgg16_ch28

# Skip steps already done
python preprocess.py ... --skip infer overlay   # run prepare only
```

**Output:** `./experiments/vgg16_ch28/dataset/`

---

## Phase 3: Train & Detect

Train RetinaFace on the prepared dataset and run face detection evaluation.

```bash
CUDA_VISIBLE_DEVICES=0 python train_detect.py \
    --work_dir ./experiments/vgg16_ch28 \
    --test_dir ./data/eval \
    --wandb_run_name vgg16_ch28

# Skip training, run detection only
python train_detect.py ... --skip train
```

**Output:** `./experiments/vgg16_ch28/weights/` and `./experiments/vgg16_ch28/results/`

---

## Key Parameters

### SNN (LIF neuron)

| Parameter | Role | Default |
|-----------|------|---------|
| `--T` | Time steps | `8` |
| `--thresh` | Firing threshold | `1.5` |
| `--tau` | Membrane decay constant (> 1.0) | `2.0` |

### MPI (Overlay)

| Parameter | Role | Default |
|-----------|------|---------|
| `--shift` | Spike shift in pixels | `5` |
| `--noise` | Salt & pepper noise ratio (r) | `0.02` |
| `--steepness` | Sigmoid steepness (k) | `5.0` |

### Training

| Parameter | Role | Default |
|-----------|------|---------|
| `--max_epoch` | Training epochs | `300` |
| `--train_batch_size` | Batch size | `160` |
| `--lr` | Initial learning rate | `1e-3` |
| `--momentum` | SGD momentum | `0.9` |
| `--gamma` | LR decay gamma | `0.1` |
| `--network` | RetinaFace backbone | `mobile0.25` |
