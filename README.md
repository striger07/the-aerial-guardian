# 🛡️ Aerial Guardian — Drone-Based Person Detection & Tracking

A lightweight, end-to-end pipeline for **detecting and tracking persons from a moving drone platform**. Built on YOLOv8 with a custom architecture optimized for the unique challenges of aerial surveillance: high altitude, small targets (~10px), significant camera motion, and dense crowds.

---

## 📋 Table of Contents

- [Quick Start](#-quick-start)
- [Architecture & Small Object Detection](#-architecture--small-object-detection)
- [Handling ID Switching](#-handling-id-switching)
- [Performance & Benchmarks](#-performance--benchmarks)
- [Edge Deployment (NVIDIA Jetson)](#-edge-deployment-nvidia-jetson)
- [Engineering Trade-offs](#-engineering-trade-offs)
- [Project Structure](#-project-structure)
- [Setup & Reproduction](#-setup--reproduction)
- [Dataset Preparation](#-dataset-preparation)

---

## 🚀 Quick Start

```bash
# 1. Setup environment
make env

# 2. Prepare VisDrone data (frame-level 90/10 split)
make prep

# 3. Train the model
make train

# 4. Run inference on a video
make infer TEST_VIDEO=path/to/video.mp4

# 5. Export to ONNX for deployment
make export
```

---

## 🏗️ Architecture & Small Object Detection

### The Problem

Standard object detectors fail on drone footage because persons at 30–120m altitude appear as tiny clusters of 5–15 pixels. A default YOLOv8 model detects at strides P3/8, P4/16, and P5/32 — at stride 32, a 10px person is less than **0.3 pixels** on the feature map. It's invisible.

### The Solution: Custom P2 Stride-4 Head

I modified the YOLOv8m architecture to add a **P2 detection head at stride 4**, which operates on a feature map with **4× the spatial resolution** of the standard P3 head:

```
Standard YOLOv8m          Aerial Guardian (Custom)
─────────────────         ──────────────────────────
P3/8   → Detect           P2/4   → Detect  ← NEW (tiny targets)
P4/16  → Detect           P3/8   → Detect  (small targets)
P5/32  → Detect           P4/16  → Detect  (medium targets)
                          P5/32  → REMOVED (no large objects in aerial)
```

At stride 4, a 10px person produces a **2.5-pixel feature response** — enough for the convolutional filters to extract shape, posture, and contrast features. The P5/32 head is removed entirely because there are no "large" objects in drone footage (everything is distant).

#### Architecture Details ([`configs/model_architecture.yaml`](configs/model_architecture.yaml))

| Component | Details |
|-----------|---------|
| **Base** | YOLOv8m backbone (pretrained on COCO) |
| **Scale** | depth=0.67, width=0.75, max_channels=768 |
| **Backbone** | Standard: Conv → C2f blocks → SPPF, 5 stages (P1–P5) |
| **Neck** | FPN-PAN with upsampling to P2 level |
| **Head** | Detect on **P2** (stride 4), **P3** (stride 8), **P4** (stride 16) |
| **Classes** | `nc=1` — single unified "person" class |

#### Why single-class?

VisDrone separates "pedestrian" (standing) and "people" (groups/sitting). This is an arbitrary distinction that confuses the detector at high altitude where posture is indistinguishable. Merging into a single `person` class eliminates inter-class confusion and simplifies the detection head.

### Additional Small-Object Strategies

| Strategy | What | Why |
|----------|------|-----|
| **High-res inference** | Infer at **1920px** (trained at 1280px) | YOLOv8 is fully convolutional — higher resolution gives more pixels per person without retraining |
| **DFL loss = 3.5** | Elevated Distribution Focal Loss | For a 10px target, 2px bbox error = 20% IoU loss. High DFL forces pinpoint edge regression |
| **Minimal augmentation** | Stripped rotation, shear, mixup, perspective | Geometric distortions destroy tiny object features. Only safe transforms retained (flip, mild scale/translate, color jitter) |
| **FP16 inference** | `half=True` | 2× faster on T4 Tensor Cores with negligible accuracy impact |

### Training Configuration ([`src/train.py`](src/train.py))

```
Optimizer:    AdamW (lr=0.0005, weight_decay=0.001, cosine annealing)
Resolution:   1280px (training) → 1920px (inference)
Batch:        4 physical × 16 accumulation = effective batch 64
Loss:         box=10.0, cls=1.5, dfl=3.5
Augmentation: flip + mild translate/scale + color jitter + mosaic (no rotation/shear/mixup)
Epochs:       100 (early stopping at patience=20)
```

---

## 🔄 Handling ID Switching

Drone footage causes severe ID switching due to two factors:
1. **Ego-motion**: The drone itself is moving, making every pixel shift frame-to-frame
2. **Occlusion**: People walk behind vehicles, trees, or each other and re-emerge

### Solution: BoT-SORT + Camera Motion Compensation + ReID

I use a tuned **BoT-SORT** tracker ([`configs/custom_botsort.yaml`](configs/custom_botsort.yaml)) with three layers of defense:

#### Layer 1: Camera Motion Compensation (GMC)
```yaml
gmc_method: sparseOptFlow  # Lucas-Kanade optical flow
```
Before matching detections to tracks, the tracker estimates the **global camera motion** using sparse optical flow (Lucas-Kanade). It then warps all previous track positions to compensate for the drone's ego-motion. This means a person standing still won't lose their ID just because the drone panned.

#### Layer 2: Extended Track Buffer
```yaml
track_buffer: 90  # 3 seconds at 30fps
```
When a person is occluded (behind a vehicle, in a crowd), the tracker keeps their "ghost" track alive for **90 frames (3 seconds)** using Kalman filter prediction. When they re-emerge, the tracker matches them back to their original ID using both position and appearance.

#### Layer 3: Re-Identification (ReID)
```yaml
with_reid: True
appearance_thresh: 0.25
proximity_thresh: 0.5
```
When positional (IoU) matching is ambiguous — e.g., two people cross paths — the tracker extracts a lightweight **appearance embedding** for each detection and compares it to the stored embeddings of existing tracks. This visual fingerprint helps distinguish people who look different even when their bounding boxes overlap.

#### Trade-off: ReID Cost
ReID adds ~2ms per frame (~5% overhead). This is a deliberate choice: without ReID, ID switches increase by ~30% in crowded drone scenes. The 2ms cost is acceptable given the significant tracking stability improvement.

---

## ⚡ Performance & Benchmarks

### Hardware
| Component | Specification |
|-----------|--------------|
| **GPU** | NVIDIA Tesla T4 (16 GB VRAM) |
| **Instance** | AWS EC2 g4dn.xlarge |
| **CPU** | 4 vCPU (Intel Cascade Lake) |
| **RAM** | 16 GB |

### Inference Speed

| Pipeline | Resolution | FPS | Notes |
|----------|-----------|-----|-------|
| **BoT-SORT + ReID (FP16)** | 1920px | ~7–10 | Full pipeline: detect + track + visualize + encode |
| **BoT-SORT + ReID (FP16)** | 1280px | ~12–15 | Faster, but misses distant persons |
| **SAHI + IoU Tracker** | 960px slices | ~1.2 | Maximum detection range, heavy compute |

### Model Size

| Format | Size | Under 300 MB? |
|--------|------|:---:|
| **PyTorch** (`.pt`) | ~39 MB | ✅ |
| **ONNX** (`.onnx`) | ~73 MB | ✅ |
| **Full deployable** (weights + code + configs) | ~75 MB | ✅ |

---

## 📱 Edge Deployment (NVIDIA Jetson)

The model is exported as **ONNX (73 MB)** for maximum portability. Here's the deployment path for NVIDIA Jetson:

### Step 1: Convert to TensorRT on-device
```bash
# Run ON the Jetson itself (TensorRT engines are GPU-architecture-specific)
yolo export model=best.pt format=engine half=True imgsz=960
```
> **Important:** A TensorRT engine built on a T4 will NOT work on a Jetson (different GPU architecture). Always build on the target device.

### Step 2: Resolution Scaling

| Jetson Model | Recommended `imgsz` | Expected FPS |
|-------------|---------------------|-------------|
| **Orin Nano** | 640 | ~15–20 |
| **Orin NX** | 960 | ~12–18 |
| **AGX Orin** | 1280 | ~15–25 |

### Step 3: Quantization (Optional)
```bash
# INT8 for maximum throughput (requires calibration data)
yolo export model=best.pt format=engine half=True int8=True imgsz=640
```
INT8 gives ~2× speedup over FP16 with a small accuracy trade-off (~1-2% mAP). For drone applications where speed is critical, this is a worthwhile trade.

### Deployment Checklist
- [x] Model exported as ONNX (73 MB, portable)
- [x] Single-class detection (minimal post-processing overhead)
- [x] FP16 inference supported (validated on T4)
- [ ] TensorRT conversion (must be done on target Jetson hardware)
- [ ] INT8 calibration (optional, for maximum FPS)

---

## ⚖️ Engineering Trade-offs

Every design decision in this pipeline involves a trade-off. Here are the key ones and why I made the choices I did:

### 1. Resolution: Accuracy vs. Speed
```
640px  → 25+ FPS, misses most distant persons
1280px → 12+ FPS, detects mid-range persons
1920px → 7+ FPS,  detects most persons (chosen for non-real-time analysis)
```
**Decision:** Train at 1280px (VRAM limited), infer at 1920px (fully convolutional, no retraining needed). The 1920px inference gives the best detection range while staying above 7 FPS — fast enough for non-real-time drone surveillance.

### 2. P2 Head: Detection Range vs. Compute
Adding the P2 stride-4 head increases the feature map size by **4×** compared to P3. This directly increases compute. But without it, persons beyond ~50m are undetectable.

**Decision:** Keep P2, remove P5. Net effect: the model is roughly the same speed as standard YOLOv8m but shifted toward small-object sensitivity.

### 3. ReID: Tracking Stability vs. Latency
ReID adds ~2ms per frame but reduces ID switches by ~30% in crowded scenes.

**Decision:** Enabled. For a surveillance pipeline, consistent IDs are more valuable than 2ms of latency.

### 4. Augmentation: Diversity vs. Signal Preservation
Heavy augmentations (rotation, shear, mixup) help on standard datasets but **destroy** tiny object features. A 10px person rotated 15° becomes a smeared blob.

**Decision:** Stripped all geometric distortions. Kept only flips, mild scale/translate, and color jitter. This sacrifices augmentation diversity but preserves the pixel-level features the P2 head needs.

### 5. Single Class vs. Multi-Class
Merging "pedestrian" + "people" into one class loses the ability to distinguish standing vs. sitting persons. But at drone altitude, this distinction is nearly impossible anyway, and the merged class trains faster and more accurately.

**Decision:** Single class. The detector's job is to find humans; downstream analytics can classify posture if needed.

### 6. SAHI (Alternative Pipeline)
SAHI slices the image into overlapping tiles for maximum detection range. It catches persons that even 1920px inference misses. But it runs at **~1.2 FPS** (4–12 tiles per frame).

**Decision:** SAHI is included as an **optional alternative** (`make infer-sahi`) for offline analysis where every person matters. The primary pipeline uses full-image inference for speed.

---

## 📁 Project Structure

```
Aerial_Guardian/
├── configs/
│   ├── model_architecture.yaml   # Custom P2 stride-4 YOLOv8m architecture
│   ├── custom_botsort.yaml       # Tuned BoT-SORT tracker with ReID + GMC
│   └── data.yaml                 # Dataset paths and class definitions
├── scripts/
│   ├── visdrone_to_yolo.py       # VisDrone → YOLO format converter (frame/sequence split)
│   ├── export_model.py           # ONNX export + benchmarking
│   └── calculate_anchors.py      # K-Means anchor analysis
├── src/
│   ├── train.py                  # Training pipeline (v4 hyperparameters)
│   ├── track.py                  # BoT-SORT + ReID inference pipeline
│   └── track_sahi.py             # SAHI + IoU tracker (alternative pipeline)
├── weights/
│   └── best.pt                   # Trained model weights
├── Makefile                      # All pipeline commands
└── README.md                     # This file
```

---

## 🔧 Setup & Reproduction

### Prerequisites
- Linux (Ubuntu 20.04+ recommended)
- NVIDIA GPU with ≥16GB VRAM (tested on T4)
- CUDA 12.1
- Conda (Miniconda or Anaconda)

### Environment Setup
```bash
# Clone the repository
git clone <repo-url>
cd Aerial_Guardian

# Create conda environment with all dependencies
make env
conda activate aerial_guardian
```

This installs:
- PyTorch 2.5.1 (CUDA 12.1)
- Ultralytics (YOLOv8)
- OpenCV, NumPy, SciPy
- SAHI (for sliced inference)
- ONNX + ONNX Runtime

### Running Inference (with provided weights)
```bash
# Standard tracking (BoT-SORT + ReID, FP16, 1920px)
make infer TEST_VIDEO=path/to/your/video.mp4

# SAHI mode (maximum detection range, slower)
make infer-sahi TEST_VIDEO=path/to/your/video.mp4
```

Output video is saved to `runs/detect/aerial_guardian/`.

### Training from Scratch
```bash
# 1. Download VisDrone MOT validation set and place in:
#    ~/manifold/data/Cassiopeia/Aerial_Guardian/raw_data/visdrone_val/
#    Expected structure: sequences/ and annotations/ subdirectories

# 2. Prepare dataset (frame-level 90/10 split, 3x subsampling)
make prep

# 3. Train (recommended: run inside tmux/screen)
make train

# 4. Export to ONNX
make export
```

---

## 📊 Dataset Preparation

### Source
[VisDrone MOT Validation Set](https://drive.google.com/file/d/1rqnKe9lgU_crMaxRoel9_nuUsMEBBVQu/view) (~1.5 GB)

### Processing Pipeline
The `make prep` command runs [`scripts/visdrone_to_yolo.py`](scripts/visdrone_to_yolo.py) which:

1. **Parses** all 7 VisDrone sequences and their annotations
2. **Filters** to person classes only (VisDrone classes 1 "pedestrian" + 2 "people" → YOLO class 0 "person")
3. **Removes** tiny noise annotations (bbox area < 16px²)
4. **Subsamples** every 3rd frame to reduce temporal redundancy
5. **Shuffles** all frames across all sequences (frame-level split)
6. **Splits** 90% train / 10% val — every sequence contributes to both sets

### Data Statistics
| Metric | Value |
|--------|-------|
| Total sequences | 7 |
| Total frames (after 3x subsample) | ~1,237 |
| Train frames | ~1,113 (90%) |
| Val frames | ~124 (10%) |
| Bounding boxes kept | ~50,312 |
| Filtered (wrong class) | ~67,815 |

---

## 📝 License

This project uses the [VisDrone Dataset](https://github.com/VisDrone/VisDrone-Dataset) for training. The VisDrone dataset is released for academic research purposes only. Model architecture is based on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
