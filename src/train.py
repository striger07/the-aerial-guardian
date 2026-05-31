import argparse
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description="Train Aerial Guardian v2 — Stride-4 YOLO for drone person detection")
    parser.add_argument("--config", type=str, required=True, help="Path to custom model architecture YAML")
    parser.add_argument("--batch", type=int, default=4, help="Physical batch size per GPU (keep low for 16GB VRAM)")
    parser.add_argument("--accumulate", type=int, default=4, help="Gradient accumulation steps (effective_batch = batch * accumulate)")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    parser.add_argument("--weights", type=str, default="yolov8m.pt", help="Pretrained weights for transfer learning")
    return parser.parse_args()

def main():
    args = parse_args()
    
    effective_batch = args.batch * args.accumulate
    
    print(f"╔══════════════════════════════════════════════════════════╗")
    print(f"║      Aerial Guardian v2 — Training Pipeline             ║")
    print(f"╠══════════════════════════════════════════════════════════╣")
    print(f"║  Architecture Config : {args.config:<34s}║")
    print(f"║  Physical Batch Size : {args.batch:<34d}║")
    print(f"║  Accumulate Steps    : {args.accumulate:<34d}║")
    print(f"║  Effective Batch Size: {effective_batch:<34d}║")
    print(f"║  Pretrained Weights  : {args.weights:<34s}║")
    print(f"║  Resume Training     : {str(args.resume):<34s}║")
    print(f"╚══════════════════════════════════════════════════════════╝\n")

    # 1. Build the custom Stride-4 architecture from YAML
    print("[1/3] Building custom Stride-4 P2 architecture...")
    model = YOLO(args.config)

    # 2. Weight Transfer Surgery
    # Loads pre-trained YOLOv8m weights. Maps perfectly for backbone + standard heads.
    # The injected P2 layer remains randomly initialized (fine — it will learn).
    print(f"[2/3] Loading pretrained weights from {args.weights}...")
    model = model.load(args.weights)

    # 3. Dataset Configuration
    dataset_yaml = "configs/data.yaml" 

    # 4. Training with v4 Hyperparameters
    # Key changes from v3:
    #   - STRIPPED aggressive augmentations (degrees, copy_paste, mixup, erasing, multi_scale)
    #   - Halved LR (0.001 → 0.0005) for more gradual convergence
    #   - v3 peaked at epoch 15 due to augmentation noise on tiny objects
    #   - Keeping mosaic (good for diversity) and basic flips (safe for aerial)
    print("[3/3] Starting Training Engine...\n")
    
    results = model.train(
        data=dataset_yaml,
        
        # --- Core Training ---
        epochs=100,                  # More headroom; early stopping will protect
        imgsz=1280,                  # Mandatory high resolution for drone footage
        batch=args.batch,            # Keep low (4) to prevent OOM on 16GB VRAM
        workers=4,                   # Throttled to prevent ConnectionResetError
        device="0",                  # Force CUDA GPU
        cache="disk",                # Disk caching: faster data loading without RAM explosion
        resume=args.resume,          # Resume from checkpoint if specified
        
        # --- Optimizer & LR ---
        optimizer='AdamW',           # AdamW handles complex architectures better than SGD
        lr0=0.0005,                  # Halved: more gradual convergence to avoid early plateau
        lrf=0.001,                   # Lower final LR ratio (cosine decays to lr0 * lrf)
        cos_lr=True,                 # Cosine annealing: smoother decay, better convergence
        warmup_epochs=5.0,           # Longer warmup for randomly initialized P2 layer
        weight_decay=0.001,          # Stronger regularization for small dataset
        
        # --- Loss Weights ---
        box=10.0,                    # Prioritize localization accuracy for tiny objects
        cls=1.5,                     # Higher cls weight: single class = easier classification
        dfl=3.5,                     # Elevated: forces precise edge regression for tiny boxes
        
        # --- Early Stopping ---
        patience=20,                 # Allow more exploration with cosine LR
        
        # --- Augmentation (MINIMAL — preserve tiny object features) ---
        # v4: Stripped aggressive augmentations that were destroying tiny person features
        # and causing the model to plateau at epoch 15.
        flipud=0.5,                  # Vertical flip: aerial view is symmetric (safe)
        fliplr=0.5,                  # Horizontal flip: standard (safe)
        degrees=0.0,                 # REMOVED: rotation distorts tiny bboxes into noise
        translate=0.1,               # Mild translation only
        scale=0.3,                   # Reduced: ±30% scale (was ±50%)
        shear=0.0,                   # REMOVED: shear warps tiny objects
        perspective=0.0,             # REMOVED: perspective warps tiny objects
        
        # Color augmentations (safe — don't affect geometry)
        hsv_h=0.015,                 # Hue jitter (standard)
        hsv_s=0.5,                   # Saturation jitter (reduced)
        hsv_v=0.3,                   # Value/brightness jitter (reduced)
        
        # Advanced augmentations
        mosaic=1.0,                  # Mosaic: keeps — good for diversity without distortion
        close_mosaic=10,             # Disable mosaic earlier for fine-grained learning
        mixup=0.0,                   # REMOVED: blending makes tiny people invisible
        copy_paste=0.0,              # REMOVED: pasting distorted copies hurts tiny objects
        erasing=0.0,                 # REMOVED: erasing can delete entire tiny persons
        
        # --- Multi-Scale Training ---
        multi_scale=0.0,             # REMOVED: random rescaling hurts tiny object learning
        
        # --- Regularization ---
        dropout=0.05,                # Reduced: less aggressive with more data
        
        # --- Output ---
        project="aerial_guardian",
        name="v4",
        plots=True,                  # Generate training plots
        save_period=10,              # Save checkpoint every 10 epochs
        
        # --- Nominal Batch Size for gradient accumulation ---
        nbs=64,                      # Ultralytics auto-calculates accumulation: nbs / batch = 16 steps
    )
    
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Best weights: aerial_guardian/v4/weights/best.pt")
    print(f"Last weights: aerial_guardian/v4/weights/last.pt")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
