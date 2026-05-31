"""
Aerial Guardian v2 — Model Export for Edge Deployment
Exports trained PyTorch model to ONNX and optionally TensorRT for NVIDIA Jetson deployment.
"""
import argparse
import sys
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export Aerial Guardian model to ONNX/TensorRT for edge deployment"
    )
    parser.add_argument("--weights", type=str, required=True, 
                        help="Path to trained .pt weights")
    parser.add_argument("--format", type=str, default="onnx",
                        choices=["onnx", "torchscript", "engine"],
                        help="Export format: onnx (default), torchscript, engine (TensorRT)")
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="Export image size (must match training)")
    parser.add_argument("--half", action="store_true",
                        help="Export with FP16 half precision (TensorRT/ONNX)")
    parser.add_argument("--dynamic", action="store_true",
                        help="Enable dynamic batch size for ONNX")
    parser.add_argument("--simplify", action="store_true", default=True,
                        help="Simplify ONNX graph (default: True)")
    parser.add_argument("--benchmark", action="store_true",
                        help="Run inference benchmark after export")
    return parser.parse_args()


def main():
    args = parse_args()
    
    print(f"╔══════════════════════════════════════════════════════════╗")
    print(f"║     Aerial Guardian v2 — Model Export                   ║")
    print(f"╠══════════════════════════════════════════════════════════╣")
    print(f"║  Weights  : {args.weights:<44s}║")
    print(f"║  Format   : {args.format:<44s}║")
    print(f"║  Image Size: {args.imgsz:<43d}║")
    print(f"║  Half (FP16): {str(args.half):<42s}║")
    print(f"║  Dynamic  : {str(args.dynamic):<44s}║")
    print(f"╚══════════════════════════════════════════════════════════╝\n")
    
    # Load model
    model = YOLO(args.weights)
    
    # Export
    print(f"Exporting to {args.format}...")
    export_path = model.export(
        format=args.format,
        imgsz=args.imgsz,
        half=args.half,
        dynamic=args.dynamic,
        simplify=args.simplify,
    )
    
    print(f"\nExport complete: {export_path}")
    
    # Optional benchmark
    if args.benchmark:
        print("\nRunning inference benchmark (100 iterations)...")
        import time
        import numpy as np
        
        # Reload exported model
        exported_model = YOLO(export_path)
        
        # Create dummy input
        dummy = np.random.randint(0, 255, (args.imgsz, args.imgsz, 3), dtype=np.uint8)
        
        # Warmup
        for _ in range(10):
            exported_model(dummy, verbose=False)
        
        # Benchmark
        times = []
        for _ in range(100):
            t0 = time.perf_counter()
            exported_model(dummy, verbose=False)
            times.append(time.perf_counter() - t0)
        
        avg_ms = np.mean(times) * 1000
        std_ms = np.std(times) * 1000
        fps = 1000 / avg_ms
        
        print(f"\n{'='*50}")
        print(f"  Benchmark Results ({args.format})")
        print(f"{'='*50}")
        print(f"  Average: {avg_ms:.1f} ± {std_ms:.1f} ms/frame")
        print(f"  FPS:     {fps:.1f}")
        print(f"{'='*50}")
    
    # Print edge deployment notes
    print(f"""
╔══════════════════════════════════════════════════════════╗
║  Edge Deployment Notes (NVIDIA Jetson)                  ║
╠══════════════════════════════════════════════════════════╣
║  1. Copy the exported model to Jetson                   ║
║  2. For TensorRT: export with --format engine --half    ║
║     on the TARGET Jetson device (not cross-compile)     ║
║  3. For ONNX: use onnxruntime-gpu on Jetson             ║
║  4. Consider reducing imgsz to 960 or 640 for           ║
║     real-time performance on Jetson Nano/NX             ║
║  5. Use INT8 quantization for maximum throughput:       ║
║     ultralytics export --format engine --int8           ║
╚══════════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    main()
