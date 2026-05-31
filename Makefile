.PHONY: help env cluster prep prep-full train train-resume infer infer-sahi export clean

# Configuration Variables
ENV_NAME = aerial_guardian
PYTHON_VER = 3.12.12

# Model/Data Versioning
DATA_PREFIX = ~/manifold/data/Cassiopeia/Aerial_Guardian/
MODEL_CONFIG = configs/model_architecture.yaml
DATASET_CONFIG = configs/data.yaml
TRACKER_CONFIG = configs/custom_botsort.yaml
WEIGHTS = yolov8m.pt

# Trained model weights (update after each training run)
# v3: augmentation-heavy training (mAP50=0.583, peaked at epoch 15)
# v4: stripped augmentations, lower LR (next training run)
BEST_WEIGHTS = runs/detect/aerial_guardian/v4/weights/best.pt
V3_WEIGHTS = runs/detect/aerial_guardian/v3/weights/best.pt

# Test video for inference (override with: make infer TEST_VIDEO=path/to/video)
TEST_VIDEO = $(DATA_PREFIX)raw_data/visdrone_val/sequences/uav0000117_02622_v

help:
	@echo "╔══════════════════════════════════════════════════════════╗"
	@echo "║       The Aerial Guardian v4 - Project Commands         ║"
	@echo "╠══════════════════════════════════════════════════════════╣"
	@echo "║  make env          : Setup Conda environment            ║"
	@echo "║  make cluster      : K-Means anchor analysis            ║"
	@echo "║  make prep         : Convert VisDrone → YOLO (3x sub)   ║"
	@echo "║  make prep-full    : Convert VisDrone → YOLO (all)      ║"
	@echo "║  make train        : Train v4 detector (minimal aug)    ║"
	@echo "║  make train-resume : Resume interrupted training        ║"
	@echo "║  make infer        : Run BoT-SORT+ReID tracking         ║"
	@echo "║  make infer-sahi   : Run SAHI sliced detection+tracking ║"
	@echo "║  make export       : Export to ONNX for edge deploy     ║"
	@echo "║  make clean        : Remove caches and temp files       ║"
	@echo "╚══════════════════════════════════════════════════════════╝"

env:
	@echo "Checking if Conda environment $(ENV_NAME) exists..."
	@conda env list | grep -q "^$(ENV_NAME) " || (echo "Creating environment..." && conda create -n $(ENV_NAME) python=$(PYTHON_VER) -y)
	@echo "Ensuring PyTorch for CUDA 12.1 is installed..."
	@conda run --no-capture-output -n $(ENV_NAME) pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121 --force-reinstall --no-cache-dir
	@echo "Ensuring additional pipeline dependencies are installed..."
	@conda run --no-capture-output -n $(ENV_NAME) pip install ultralytics opencv-python-headless numpy scipy lapx onnx onnxruntime-gpu sahi
	@echo "Environment setup complete. Run 'conda activate $(ENV_NAME)' to begin."

cluster:
	@echo "Running K-Means Anchor Clustering..."
	@conda run --no-capture-output -n $(ENV_NAME) python scripts/calculate_anchors.py --data $(DATA_PREFIX)raw_data/visdrone

# v4: Frame-level split — shuffled frames from ALL sequences, 90% train / 10% val
# Uses only the 1.5GB visdrone_val set with 3x frame subsampling
prep:
	@echo "Converting VisDrone → YOLO (Frame-Level Split, 3x Subsampling)..."
	@conda run --no-capture-output -n $(ENV_NAME) python scripts/visdrone_to_yolo.py \
		--data $(DATA_PREFIX)raw_data/visdrone_val \
		--output $(DATA_PREFIX)data/visdrone \
		--frame-split \
		--val-ratio 0.1 \
		--subsample 3

# Alternative: use ALL frames (more data but higher temporal redundancy)
prep-full:
	@echo "Converting VisDrone → YOLO (Frame-Level Split, ALL Frames)..."
	@conda run --no-capture-output -n $(ENV_NAME) python scripts/visdrone_to_yolo.py \
		--data $(DATA_PREFIX)raw_data/visdrone_val \
		--output $(DATA_PREFIX)data/visdrone \
		--frame-split \
		--val-ratio 0.1 \
		--subsample 1

train:
	@echo "Training Aerial Guardian v4 (Stride-4, Single-Class, Minimal Augmentation)..."
	@conda run --no-capture-output -n $(ENV_NAME) python src/train.py \
		--config $(MODEL_CONFIG) \
		--batch 4 \
		--accumulate 4 \
		--weights $(WEIGHTS)

train-resume:
	@echo "Resuming Aerial Guardian v4 training from last checkpoint..."
	@conda run --no-capture-output -n $(ENV_NAME) python src/train.py \
		--config $(MODEL_CONFIG) \
		--batch 4 \
		--accumulate 4 \
		--weights $(WEIGHTS) \
		--resume

# Standard BoT-SORT tracking (full-image detection)
infer:
	@echo "Running BoT-SORT+ReID Tracking Pipeline..."
	@conda run --no-capture-output -n $(ENV_NAME) python src/track.py \
		--weights $(BEST_WEIGHTS) \
		--tracker $(TRACKER_CONFIG) \
		--video $(TEST_VIDEO) \
		--conf 0.25 \
		--imgsz 1920 \
		--max-det 500

# SAHI sliced detection + IoU tracking (catches distant/tiny people)
# Defaults: conf=0.30, slices=960x960, overlap=15%, with geometric filters
infer-sahi:
	@echo "Running SAHI + IoU Tracker Pipeline..."
	@conda run --no-capture-output -n $(ENV_NAME) python src/track_sahi.py \
		--weights $(BEST_WEIGHTS) \
		--video $(TEST_VIDEO)

export:
	@echo "Exporting model to ONNX..."
	@conda run --no-capture-output -n $(ENV_NAME) python scripts/export_model.py \
		--weights $(BEST_WEIGHTS) \
		--format onnx \
		--imgsz 1280 \
		--dynamic \
		--benchmark

clean:
	@echo "Cleaning up __pycache__ and temp files..."
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache
