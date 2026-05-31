import argparse
import time
import cv2
import numpy as np
from collections import defaultdict
from pathlib import Path
from ultralytics import YOLO

# Per-ID color palette for visually distinct trajectory tails
# 20 maximally distinct colors (BGR format for OpenCV)
PALETTE = [
    (255, 56, 56),    # Red
    (56, 56, 255),    # Blue
    (255, 157, 56),   # Orange
    (56, 255, 56),    # Green
    (255, 56, 255),   # Magenta
    (56, 255, 255),   # Cyan
    (255, 255, 56),   # Yellow
    (169, 56, 255),   # Purple
    (56, 169, 255),   # Light Blue
    (255, 56, 169),   # Pink
    (169, 255, 56),   # Lime
    (56, 255, 169),   # Mint
    (255, 169, 56),   # Amber
    (56, 169, 169),   # Teal
    (169, 56, 169),   # Violet
    (200, 200, 200),  # Light Gray
    (100, 200, 255),  # Sky Blue
    (255, 200, 100),  # Peach
    (100, 255, 200),  # Sea Green
    (200, 100, 255),  # Lavender
]


def get_track_color(track_id: int) -> tuple:
    """Return a consistent color for a given track ID."""
    return PALETTE[track_id % len(PALETTE)]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aerial Guardian v2 — BoT-SORT Tracking with ReID & Trajectory Tails"
    )
    parser.add_argument("--video", type=str, required=True, 
                        help="Path to input video OR folder of images (VisDrone sequence)")
    parser.add_argument("--weights", type=str, required=True, 
                        help="Path to trained model weights (.pt or .onnx)")
    parser.add_argument("--tracker", type=str, default="configs/custom_botsort.yaml", 
                        help="Tracker config file")
    parser.add_argument("--conf", type=float, default=0.15,
                        help="Detection confidence threshold (lower = more candidates for tracker)")
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="Inference image size (must match training resolution)")
    parser.add_argument("--max-det", type=int, default=500,
                        help="Maximum detections per frame (increase for dense aerial scenes)")
    parser.add_argument("--tail-length", type=int, default=30,
                        help="Number of frames for trajectory tail visualization")
    parser.add_argument("--output", type=str, default=None,
                        help="Output video path (default: runs/detect/aerial_guardian/)")
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     Aerial Guardian v2 — Tracking Engine                ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print(f"║  Weights       : {args.weights:<40s}║")
    print(f"║  Tracker       : {args.tracker:<40s}║")
    print(f"║  Confidence    : {args.conf:<40.2f}║")
    print(f"║  Image Size    : {args.imgsz:<40d}║")
    print(f"║  Max Detections: {args.max_det:<40d}║")
    print(f"║  Tail Length   : {args.tail_length:<40d}║")
    print("╚══════════════════════════════════════════════════════════╝\n")
    
    # 1. Load Model
    try:
        model = YOLO(args.weights)
        print(f"Model loaded successfully: {args.weights}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    input_path = Path(args.video)
    is_folder = input_path.is_dir()

    # 2. Initialize Input Reader
    if is_folder:
        print(f"Input: Image sequence folder ({input_path})")
        image_files = sorted(list(input_path.glob("*.jpg")))
        if not image_files:
            print("Error: No JPG files found in the folder.")
            return
        
        sample = cv2.imread(str(image_files[0]))
        h, w = sample.shape[:2]
        fps = 30  # Drone video standard
        total_frames = len(image_files)
    else:
        print(f"Input: Video file ({input_path})")
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            print("Error: Could not open video file.")
            return
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Resolution: {w}x{h} | FPS: {fps} | Total Frames: {total_frames}")

    # 3. Setup Video Writer
    out_dir = Path(args.output) if args.output else Path("runs/detect/aerial_guardian")
    if out_dir.suffix:
        # args.output is a file path
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        out_path = str(out_dir)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = str(out_dir / "track_output_v2.mp4")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    # 4. Tracking State
    track_history = defaultdict(list)
    tail_length = args.tail_length
    frame_idx = 0
    
    # FPS measurement (required deliverable)
    inference_times = []
    total_detections = 0
    total_tracked = 0
    max_simultaneous_tracks = 0

    print(f"\nOutput: {out_path}")
    print("Processing frames...\n")

    # 5. Main Tracking Loop
    while True:
        # Fetch the next frame
        if is_folder:
            if frame_idx >= len(image_files):
                break
            frame = cv2.imread(str(image_files[frame_idx]))
            success = frame is not None
        else:
            success, frame = cap.read()
            
        if not success:
            break
            
        frame_idx += 1
        
        # --- Inference + Tracking ---
        t_start = time.perf_counter()
        results = model.track(
            frame, 
            persist=True, 
            tracker=args.tracker, 
            verbose=False,
            conf=args.conf,          # Lower threshold: let tracker decide, not NMS
            imgsz=args.imgsz,        # Consistent with training resolution
            max_det=args.max_det,    # Handle dense aerial scenes
            half=True,               # FP16: ~2x faster on T4 Tensor Cores
        )
        t_end = time.perf_counter()
        inference_times.append(t_end - t_start)
        
        # --- Draw Output & Trajectory Tails ---
        annotated_frame = frame.copy()
        
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().numpy()
            
            n_tracks = len(track_ids)
            total_tracked += n_tracks
            max_simultaneous_tracks = max(max_simultaneous_tracks, n_tracks)

            for box, track_id, conf in zip(boxes, track_ids, confs):
                x1, y1, x2, y2 = map(int, box)
                color = get_track_color(track_id)
                
                # Draw bounding box
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw label with ID and confidence
                label = f"person #{track_id} {conf:.2f}"
                label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                label_y = max(y1 - 4, label_size[1] + 4)
                cv2.rectangle(annotated_frame, 
                              (x1, label_y - label_size[1] - 4), 
                              (x1 + label_size[0], label_y + baseline), 
                              color, -1)
                cv2.putText(annotated_frame, label, (x1, label_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Track trajectory (bottom-center of bbox)
                center_x = int((x1 + x2) / 2)
                center_y = int(y2)
                
                track = track_history[track_id]
                track.append((center_x, center_y))
                
                if len(track) > tail_length:
                    track.pop(0)

                # Draw trajectory tail with color-coded line and fading opacity
                if len(track) > 1:
                    for j in range(1, len(track)):
                        # Fade: older points are thinner
                        thickness = max(1, int(2 * (j / len(track))))
                        cv2.line(annotated_frame, track[j-1], track[j], color, thickness)
        
        # Draw frame info overlay
        current_fps = 1.0 / inference_times[-1] if inference_times[-1] > 0 else 0
        avg_fps = len(inference_times) / sum(inference_times) if inference_times else 0
        info_text = f"Frame: {frame_idx}/{total_frames} | FPS: {current_fps:.1f} (avg: {avg_fps:.1f})"
        cv2.putText(annotated_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        out.write(annotated_frame)
        
        if frame_idx % 50 == 0:
            print(f"  [{frame_idx:>5d}/{total_frames}] "
                  f"FPS: {current_fps:.1f} (avg: {avg_fps:.1f}) | "
                  f"Tracks this frame: {len(track_ids) if results[0].boxes is not None and results[0].boxes.id is not None else 0}")

    # 6. Cleanup
    if not is_folder:
        cap.release()
    out.release()

    # 7. Performance Report (Required Deliverable)
    avg_inference_time = sum(inference_times) / len(inference_times) if inference_times else 0
    avg_fps = 1.0 / avg_inference_time if avg_inference_time > 0 else 0
    
    print(f"\n{'='*60}")
    print(f"  Aerial Guardian v2 — Performance Report")
    print(f"{'='*60}")
    print(f"  Total Frames Processed : {frame_idx}")
    print(f"  Average Inference Time : {avg_inference_time*1000:.1f} ms/frame")
    print(f"  Average FPS            : {avg_fps:.1f}")
    print(f"  Min FPS                : {1.0/max(inference_times):.1f}" if inference_times else "  Min FPS                : N/A")
    print(f"  Max FPS                : {1.0/min(inference_times):.1f}" if inference_times else "  Max FPS                : N/A")
    print(f"  Max Simultaneous Tracks: {max_simultaneous_tracks}")
    print(f"  Total Track Assignments: {total_tracked}")
    print(f"  Unique Track IDs       : {len(track_history)}")
    print(f"  Output Video           : {out_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
