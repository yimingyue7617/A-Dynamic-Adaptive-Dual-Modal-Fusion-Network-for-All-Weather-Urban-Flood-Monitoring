# LDAF Net

**A Dynamic Adaptive Dual-Modal Fusion Network for All-Weather Urban Flood Monitoring**

This repository contains the implementation of LDAF Net, a dual-modal (RGB + Thermal Infrared) detection framework built on YOLOv8 for robust perception under adverse weather conditions.

## Highlights

- **LEGF**: Lightweight environment-guided RGB-IR fusion
- **LFPE**: Few-shot prototype enhancement for underrepresented categories
- **LMCA**: MAML-inspired conditional feature adaptation
- **LTME**: Lightweight multi-scale feature enhancement before detection

## Architecture

```text
RGB ──→ Backbone ──┐
                   ├──→ LEGF (P3/P4/P5) ──→ LFPE / LMCA ──→ FPN Neck ──→ LTME ──→ Detect
IR  ──→ Backbone ──┘
```

## Environment

| Item | Requirement |
|------|------------|
| Python | >= 3.8 (tested with 3.10) |
| PyTorch | >= 2.0 |
| CUDA | >= 11.7 (recommended) |
| OS | Windows / Linux |
| Base framework | Ultralytics 8.3.28 (bundled in this repo) |

## Quick Start (Reproduce in 6 Steps)

Below is the shortest end-to-end procedure for reviewers and users to reproduce the experiments.

### Step 1 — Clone and install

```bash
git clone https://github.com/yimingyue7617/LDAF-Net.git "LDAF Net"
cd "LDAF Net"

# (Optional) Create a conda environment
conda create -n ldafnet python=3.10 -y
conda activate ldafnet

# Install dependencies
pip install -r requirements.txt
```

### Step 2 — Download the datasets

Datasets are **not included** in this repository due to their size. Please download them from the official sources listed below.

| Dataset | Classes | Download |
|---------|---------|----------|
| FLIR Aligned | person, car, bicycle | [FLIR Official](https://www.flir.com/oem/adas/adas-dataset-form/) |
| M3FD | People, Car, Bus, Motorcycle, Lamp, Truck | [TarDAL / M3FD](https://github.com/JinyuanLiu-CV/TarDAL) |

> **Note on FLIR dataset:** The FLIR ADAS download page requires you to fill in a registration form. After submission you will receive an email with the download link. This is the official distribution method — it is not an error on this repository's part.

### Step 3 — Organize the dataset directory

After downloading, organize the data into the following structure under `datasets/` in the project root. **Both RGB and IR images must have matching filenames** (same stem, e.g., `000001.jpg` in both `rgb/images/` and `ir/images/`). Each image must have a corresponding YOLO-format `.txt` label file with the same stem in the `labels/` directory.

```text
LDAF Net/
├── datasets/
│   ├── FLIR/
│   │   ├── train/
│   │   │   ├── rgb/images/    # RGB images (.jpg / .png)
│   │   │   ├── rgb/labels/    # YOLO-format .txt labels
│   │   │   ├── ir/images/     # IR images (.jpg / .png)
│   │   │   └── ir/labels/     # YOLO-format .txt labels (same as rgb/labels/)
│   │   └── val/
│   │       ├── rgb/images/
│   │       ├── rgb/labels/
│   │       ├── ir/images/
│   │       └── ir/labels/
│   └── M3FD/
│       └── (same structure as FLIR)
```

**YOLO label format:** Each `.txt` file contains one line per object: `class_id x_center y_center width height` (all values normalized to [0, 1]).

**Class mappings:**

| Dataset | ID | Name |
|---------|----|------|
| FLIR | 0 | person |
| FLIR | 1 | car |
| FLIR | 2 | bicycle |
| M3FD | 0 | People |
| M3FD | 1 | Car |
| M3FD | 2 | Bus |
| M3FD | 3 | Motorcycle |
| M3FD | 4 | Lamp |
| M3FD | 5 | Truck |

> **Important:** The official raw datasets may not come pre-organized in this exact directory layout. You will likely need to reorganize the downloaded files (split into train/val, separate RGB and IR into sub-folders, and ensure YOLO-format labels are present). If the original dataset provides annotations in a different format (e.g., COCO JSON), you will need to convert them to YOLO `.txt` format first.

### Step 4 — Verify the dataset structure

```bash
python scripts/prepare_dataset.py
```

This script checks that all required directories exist, that images and labels are present and properly paired, and that RGB–IR file counts match.

### Step 5 — Train

Train on FLIR:

```bash
python train_FLIR.py --model ultralytics/cfg/models/v8/yolov8-flir.yaml \
                      --data ultralytics/cfg/datasets/flir.yaml \
                      --epochs 200 --batch 4 --device 0
```

Train on M3FD:

```bash
python train_M3FD.py --model ultralytics/cfg/models/v8/yolov8-m3fd.yaml \
                      --data ultralytics/cfg/datasets/M3FD.yaml \
                      --epochs 200 --batch 4 --device 0
```

Resume training from a checkpoint:

```bash
python train_FLIR.py --resume
python train_M3FD.py --resume
```

### Step 6 — Check results

All outputs (weights, logs, metrics) are saved under `runs/`.

## Pretrained Weights

Pretrained weights will be released upon paper acceptance. Stay tuned.

<!-- After release, update the table below:
| Model | Dataset | mAP@0.5 | mAP@0.5:0.95 | Weights |
|-------|---------|---------|---------------|---------|
| LDAF Net | FLIR | - | - | [download]() |
| LDAF Net | M3FD | - | - | [download]() |
-->

## Dataset Config Files

- FLIR: `ultralytics/cfg/datasets/flir.yaml`
- M3FD: `ultralytics/cfg/datasets/M3FD.yaml`

## Project Structure

```text
LDAF Net/
├── train_FLIR.py                  # FLIR training entry
├── train_M3FD.py                  # M3FD training entry
├── requirements.txt               # Python dependencies
├── scripts/
│   └── prepare_dataset.py         # Dataset structure & integrity checker
├── ultralytics/
│   ├── cfg/
│   │   ├── datasets/
│   │   │   ├── flir.yaml          # FLIR dataset config
│   │   │   └── M3FD.yaml          # M3FD dataset config
│   │   └── models/v8/
│   │       ├── yolov8-flir.yaml   # FLIR model config
│   │       └── yolov8-m3fd.yaml   # M3FD model config
│   └── nn/modules/
│       ├── block.py               # Fusion-related modules (LEGF etc.)
│       ├── fewshot.py             # LFPE module
│       ├── maml.py                # LMCA module
│       ├── temporal.py            # LTME module
│       └── attention.py           # Attention mechanisms
├── datasets/                      # (not tracked) Place datasets here
└── runs/                          # (not tracked) Training outputs
```

## License

This project contains two licenses:

- **[AGPL-3.0](LICENSE)** — applies to the overall repository, including all code inherited from or derived from [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics). Any redistribution or network deployment of the whole project must comply with AGPL-3.0.
- **[MIT](LICENSE-MIT)** — applies to the original research modules contributed by the authors (e.g., `fewshot.py`, `maml.py`, `temporal.py`, `attention.py`, and the fusion-related portions in `block.py`). These modules may be extracted and used independently under the MIT license.

A Chinese translation of the AGPL-3.0 license is available at [LICENSE.zh-CN](LICENSE.zh-CN) (unofficial, for reference only).

## Citation

```bibtex
@article{yue2026ldafnet,
  title={LDAF Net: A Dynamic Adaptive Dual-Modal Fusion Network for All-Weather Urban Flood Monitoring},
  author={Yue, Yiming},
  year={2026}
}
```

See also [CITATION.cff](CITATION.cff) for machine-readable citation metadata.

## Acknowledgments

Built upon [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics). Public datasets used: [FLIR](https://www.flir.com/oem/adas/adas-dataset-form/) and [M3FD](https://github.com/JinyuanLiu-CV/TarDAL).
