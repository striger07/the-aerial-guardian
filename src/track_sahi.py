"""
Aerial Guardian v2 — SAHI + IoU Tracker Pipeline

SAHI (Sliced Aided Hyper Inference) slices the frame into overlapping tiles,
runs detection on each tile at full resolution, then merges results with NMS.
This makes distant/tiny people (~5-15px) visible to the detector.

A lightweight IoU-based tracker assigns persistent IDs across frames for
trajectory tail visualization — no double inference.

Pipeline: Frame → SAHI Slice → YOLO Detect per tile → NMS Merge → IoU Track → Output
"""
import argparse
import time
import cv2
import numpy as np
from collections import defaultdict
from pathlib import Path

try:
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    SAHI_AVAILABLE = True
except ImportError:
    SAHI_AVAILABLE = False

# Per-ID color palette for visually distinct trajectory tails (BGR for OpenCV)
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


# ─── Lightweight IoU Tracker ─────────────────────────────────────────────────
class IoUTracker:
    """Simple IoU-based multi-object tracker with Hungarian assignment.
    
    Assigns persistent IDs to detections across frames by matching
    current detections to existing tracks using IoU overlap.
    Uses scipy's linear_sum_assignment for optimal matching.
    """
    
    def __init__(self, iou_threshold=0.25, max_age=8):
        """
        Args:
            iou_threshold: Minimum IoU to consider a detection-track match.
            max_age: Frames to keep a lost track alive before deletion.
        """
        self.tracks = {}          # track_id -> {'bbox': [x1,y1,x2,y2], 'age': int}
        self.next_id = 1
        self.iou_threshold = iou_threshold
        self.max_age = max_age
    
    @staticmethod
    def _compute_iou(box_a, box_b):
        """Compute IoU between two [x1, y1, x2, y2] boxes."""
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        
        if x1 >= x2 or y1 >= y2:
            return 0.0
        
        inter = (x2 - x1) * (y2 - y1)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - inter
        
        return inter / union if union > 0 else 0.0
    
    def update(self, detections):
        """Match detections to tracks and return tracked results.
        
        Args:
            detections: List of [x1, y1, x2, y2, conf] arrays
            
        Returns:
            List of (track_id, x1, y1, x2, y2, conf) tuples
        """
        if len(detections) == 0:
            # Age all tracks, remove dead ones
            dead = []
            for tid in self.tracks:
                self.tracks[tid]['age'] += 1
                if self.tracks[tid]['age'] > self.max_age:
                    dead.append(tid)
            for tid in dead:
                del self.tracks[tid]
            return []
        
        det_boxes = np.array([d[:4] for d in detections])
        det_confs = np.array([d[4] for d in detections])
        
        if not self.tracks:
            # First frame: assign new IDs
            results = []
            for i, det in enumerate(detections):
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {'bbox': det_boxes[i].tolist(), 'age': 0}
                results.append((tid, *det_boxes[i].tolist(), det_confs[i]))
            return results
        
        # Build IoU cost matrix: tracks × detections
        track_ids = list(self.tracks.keys())
        track_boxes = np.array([self.tracks[tid]['bbox'] for tid in track_ids])
        
        n_tracks = len(track_ids)
        n_dets = len(det_boxes)
        
        iou_matrix = np.zeros((n_tracks, n_dets))
        for i in range(n_tracks):
            for j in range(n_dets):
                iou_matrix[i, j] = self._compute_iou(track_boxes[i], det_boxes[j])
        
        # Hungarian assignment (minimize cost = maximize IoU)
        from scipy.optimize import linear_sum_assignment
        cost_matrix = 1.0 - iou_matrix  # convert IoU to cost
        row_indices, col_indices = linear_sum_assignment(cost_matrix)
        
        matched_tracks = set()
        matched_dets = set()
        results = []
        
        for row, col in zip(row_indices, col_indices):
            if iou_matrix[row, col] >= self.iou_threshold:
                tid = track_ids[row]
                self.tracks[tid] = {'bbox': det_boxes[col].tolist(), 'age': 0}
                results.append((tid, *det_boxes[col].tolist(), det_confs[col]))
                matched_tracks.add(row)
                matched_dets.add(col)
        
        # Create new tracks for unmatched detections
        for j in range(n_dets):
            if j not in matched_dets:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {'bbox': det_boxes[j].tolist(), 'age': 0}
                results.append((tid, *det_boxes[j].tolist(), det_confs[j]))
        
        # Age unmatched tracks, remove dead ones
        dead = []
        for i, tid in enumerate(track_ids):
            if i not in matched_tracks:
                self.tracks[tid]['age'] += 1
                if self.tracks[tid]['age'] > self.max_age:
                    dead.append(tid)
        for tid in dead:
            del self.tracks[tid]
        
        return results


# ─── Argument Parsing ────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Aerial Guardian v2 — SAHI + IoU Tracker Pipeline"
    )
    parser.add_argument("--video", type=str, required=True, 
                        help="Path to input video OR folder of images (VisDrone sequence)")
    parser.add_argument("--weights", type=str, required=True, 
                        help="Path to trained model weights (.pt)")
    parser.add_argument("--conf", type=float, default=0.30,
                        help="Detection confidence threshold (default: 0.30)")
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="Inference image size per slice")
    parser.add_argument("--tail-length", type=int, default=30,
                        help="Number of frames for trajectory tail visualization")
    parser.add_argument("--output", type=str, default=None,
                        help="Output video path")
    
    # SAHI slicing parameters
    parser.add_argument("--slice-width", type=int, default=960,
                        help="Width of each SAHI slice in pixels (default: 960)")
    parser.add_argument("--slice-height", type=int, default=960,
                        help="Height of each SAHI slice in pixels (default: 960)")
    parser.add_argument("--overlap-ratio", type=float, default=0.15,
                        help="Overlap ratio between adjacent slices (default: 0.15)")
    
    # Geometric post-filters (reject non-person-shaped detections)
    parser.add_argument("--min-aspect-ratio", type=float, default=0.8,
                        help="Min height/width ratio — people are taller than wide (default: 0.8)")
    parser.add_argument("--max-aspect-ratio", type=float, default=5.0,
                        help="Max height/width ratio — reject extreme slivers (default: 5.0)")
    parser.add_argument("--max-box-width", type=int, default=120,
                        help="Max detection width in px — a person from drone is <120px wide (default: 120)")
    parser.add_argument("--min-box-area", type=int, default=100,
                        help="Min detection area in px² — reject tiny noise (default: 100)")
    
    # Tracker parameters
    parser.add_argument("--iou-threshold", type=float, default=0.25,
                        help="IoU threshold for track-detection matching (default: 0.25)")
    parser.add_argument("--max-age", type=int, default=8,
                        help="Frames to keep a lost track alive (default: 8)")
    
    return parser.parse_args()


# ─── Main Pipeline ───────────────────────────────────────────────────────────
def main():
    args = parse_args()
    
    if not SAHI_AVAILABLE:
        print("ERROR: sahi package is required. Install with: pip install sahi")
        return
    
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   Aerial Guardian v2 — SAHI + IoU Tracker Pipeline     ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print(f"║  Weights        : {args.weights:<38s}║")
    print(f"║  Confidence     : {args.conf:<38.2f}║")
    print(f"║  Inference Size : {args.imgsz:<38d}║")
    slice_info = f"{args.slice_width}x{args.slice_height} @ {args.overlap_ratio:.0%} overlap"
    print(f"║  SAHI Slicing   : {slice_info:<38s}║")
    filter_info = f"AR[{args.min_aspect_ratio}-{args.max_aspect_ratio}] W<={args.max_box_width}px"
    print(f"║  Geo Filters    : {filter_info:<38s}║")
    track_info = f"IoU≥{args.iou_threshold}, max_age={args.max_age}"
    print(f"║  Tracker        : {track_info:<38s}║")
    print(f"║  Tail Length    : {args.tail_length:<38d}║")
    print("╚══════════════════════════════════════════════════════════╝\n")
    
    # 1. Load SAHI Detection Model (wraps YOLO — single model instance)
    try:
        detection_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=args.weights,
            confidence_threshold=args.conf,
            image_size=args.imgsz,
            device="cuda:0",
        )
        print(f"SAHI detection model loaded: {args.weights}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 2. Initialize IoU Tracker
    tracker = IoUTracker(iou_threshold=args.iou_threshold, max_age=args.max_age)
    print(f"IoU tracker initialized (threshold={args.iou_threshold}, max_age={args.max_age})\n")

    input_path = Path(args.video)
    is_folder = input_path.is_dir()

    # 3. Initialize Input Reader
    if is_folder:
        print(f"Input: Image sequence folder ({input_path})")
        image_files = sorted(list(input_path.glob("*.jpg")))
        if not image_files:
            print("Error: No JPG files found in the folder.")
            return
        
        sample = cv2.imread(str(image_files[0]))
        h, w = sample.shape[:2]
        fps = 30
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

    # 4. Setup Video Writer
    out_dir = Path(args.output) if args.output else Path("runs/detect/aerial_guardian")
    if out_dir.suffix:
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        out_path = str(out_dir)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = str(out_dir / "track_output_sahi.mp4")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    # 5. Tracking State
    track_history = defaultdict(list)
    tail_length = args.tail_length
    frame_idx = 0
    
    inference_times = []
    total_tracked = 0
    max_simultaneous_tracks = 0

    print(f"\nOutput: {out_path}")
    print("Processing frames...\n")

    # 6. Main Loop: SAHI Detect → IoU Track → Visualize
    while True:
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
        
        # ─── SAHI Sliced Detection (single inference pass) ───
        t_start = time.perf_counter()
        
        result = get_sliced_prediction(
            image=frame,
            detection_model=detection_model,
            slice_height=args.slice_height,
            slice_width=args.slice_width,
            overlap_height_ratio=args.overlap_ratio,
            overlap_width_ratio=args.overlap_ratio,
            verbose=0,
        )
        
        # Convert SAHI predictions to [x1, y1, x2, y2, conf] arrays
        # then apply geometric filters to reject non-person detections
        raw_count = len(result.object_prediction_list)
        detections = []
        filtered_geo = 0
        for pred in result.object_prediction_list:
            bbox = pred.bbox.to_xyxy()  # [x1, y1, x2, y2]
            x1d, y1d, x2d, y2d = bbox[0], bbox[1], bbox[2], bbox[3]
            bw = x2d - x1d
            bh = y2d - y1d
            
            # Geometric filters: reject non-person shapes
            if bw <= 0 or bh <= 0:
                filtered_geo += 1
                continue
            aspect_ratio = bh / bw  # people are taller than wide
            area = bw * bh
            
            if aspect_ratio < args.min_aspect_ratio or aspect_ratio > args.max_aspect_ratio:
                filtered_geo += 1
                continue
            if bw > args.max_box_width:
                filtered_geo += 1
                continue
            if area < args.min_box_area:
                filtered_geo += 1
                continue
            
            detections.append([x1d, y1d, x2d, y2d, pred.score.value])
        
        # ─── IoU Tracker Update ───
        tracked = tracker.update(detections)
        
        t_end = time.perf_counter()
        inference_times.append(t_end - t_start)
        
        # ─── Visualization ───
        annotated_frame = frame.copy()
        
        n_tracks = len(tracked)
        total_tracked += n_tracks
        max_simultaneous_tracks = max(max_simultaneous_tracks, n_tracks)
        
        for (track_id, x1, y1, x2, y2, conf) in tracked:
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            color = get_track_color(track_id)
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"person #{track_id} {conf:.2f}"
            label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_y = max(y1 - 4, label_size[1] + 4)
            cv2.rectangle(annotated_frame, 
                          (x1, label_y - label_size[1] - 4), 
                          (x1 + label_size[0], label_y + baseline), 
                          color, -1)
            cv2.putText(annotated_frame, label, (x1, label_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Trajectory tail
            center_x = int((x1 + x2) / 2)
            center_y = int(y2)
            
            track = track_history[track_id]
            track.append((center_x, center_y))
            
            if len(track) > tail_length:
                track.pop(0)

            if len(track) > 1:
                for j in range(1, len(track)):
                    thickness = max(1, int(2 * (j / len(track))))
                    cv2.line(annotated_frame, track[j-1], track[j], color, thickness)
        
        # Frame info overlay
        current_fps = 1.0 / inference_times[-1] if inference_times[-1] > 0 else 0
        avg_fps = len(inference_times) / sum(inference_times) if inference_times else 0
        info_text = f"Frame: {frame_idx}/{total_frames} | FPS: {current_fps:.1f} (avg: {avg_fps:.1f}) | SAHI | Tracks: {n_tracks}"
        cv2.putText(annotated_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        out.write(annotated_frame)
        
        if frame_idx % 50 == 0:
            print(f"  [{frame_idx:>5d}/{total_frames}] "
                  f"FPS: {current_fps:.1f} (avg: {avg_fps:.1f}) | "
                  f"Raw: {raw_count} → Filtered: {filtered_geo} → Kept: {len(detections)} | Tracks: {n_tracks}")

    # 7. Cleanup
    if not is_folder:
        cap.release()
    out.release()

    # 8. Performance Report
    avg_inference_time = sum(inference_times) / len(inference_times) if inference_times else 0
    avg_fps = 1.0 / avg_inference_time if avg_inference_time > 0 else 0
    
    print(f"\n{'='*60}")
    print(f"  Aerial Guardian v2 — SAHI Performance Report")
    print(f"{'='*60}")
    print(f"  SAHI Slice Size        : {args.slice_width}x{args.slice_height}")
    print(f"  SAHI Overlap           : {args.overlap_ratio:.0%}")
    print(f"  Tracker IoU Threshold  : {args.iou_threshold}")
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
