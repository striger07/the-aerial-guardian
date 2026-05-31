import cv2
import shutil
import argparse
import random
from pathlib import Path
from collections import defaultdict

def parse_args():
    parser = argparse.ArgumentParser(description="Convert VisDrone MOT sequences to YOLO format")
    
    # Option A: Pre-split dataset (new 8GB dataset)
    parser.add_argument("--train-data", type=str, default=None,
                        help="Path to VisDrone TRAIN split (has sequences/ and annotations/)")
    parser.add_argument("--val-data", type=str, default=None,
                        help="Path to VisDrone VAL split (has sequences/ and annotations/)")
    
    # Option B: Single directory with auto-split
    parser.add_argument("--data", type=str, default=None,
                        help="Path to single VisDrone dataset (auto-splits into train/val)")
    
    parser.add_argument("--output", type=str, required=True, help="Output path for YOLO formatted dataset")
    parser.add_argument("--val-count", type=int, default=1,
                        help="Number of sequences to reserve for validation (default: 1). "
                             "Only used with --data mode + sequence-level split.")
    parser.add_argument("--frame-split", action="store_true",
                        help="Split at frame level instead of sequence level. "
                             "Frames from ALL sequences are shuffled and split by --val-ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.1,
                        help="Fraction of frames for validation when using --frame-split (default: 0.1 = 10%%).")
    parser.add_argument("--subsample", type=int, default=3, 
                        help="Use every Nth frame to reduce temporal redundancy (default: 3). "
                             "Set to 1 to use all frames.")
    parser.add_argument("--min-bbox-area", type=float, default=16.0,
                        help="Minimum bbox area in pixels to filter noise annotations (default: 16)")
    return parser.parse_args()

def convert_bbox_to_yolo(img_width, img_height, bbox_left, bbox_top, bbox_width, bbox_height):
    """Convert VisDrone absolute bbox to YOLO normalized format with boundary clamping."""
    x_center = bbox_left + (bbox_width / 2.0)
    y_center = bbox_top + (bbox_height / 2.0)
    
    x_center_norm = x_center / img_width
    y_center_norm = y_center / img_height
    width_norm = bbox_width / img_width
    height_norm = bbox_height / img_height
    
    return (
        max(0.0, min(1.0, x_center_norm)),
        max(0.0, min(1.0, y_center_norm)),
        max(0.0, min(1.0, width_norm)),
        max(0.0, min(1.0, height_norm))
    )

def process_split(visdrone_dir, yolo_dir, target_split, subsample_rate, min_bbox_area, class_mapping):
    """Process a single VisDrone split directory into YOLO format.
    
    Args:
        visdrone_dir: Path to VisDrone split (contains sequences/ and annotations/)
        yolo_dir: Output YOLO dataset root
        target_split: 'train' or 'val'
        subsample_rate: Frame subsampling rate (1 = all frames)
        min_bbox_area: Minimum bounding box area to keep
        class_mapping: Dict mapping VisDrone class IDs to YOLO class IDs
    
    Returns:
        Dict with processing statistics
    """
    seq_dir = visdrone_dir / "sequences"
    ann_dir = visdrone_dir / "annotations"
    
    if not ann_dir.exists():
        print(f"  Warning: annotations/ not found in {visdrone_dir}. Skipping.")
        return {'total_frames': 0, 'kept_frames': 0, 'total_bboxes': 0, 
                'kept_bboxes': 0, 'filtered_tiny': 0, 'filtered_class': 0}
    
    if not seq_dir.exists():
        print(f"  Warning: sequences/ not found in {visdrone_dir}. Skipping.")
        return {'total_frames': 0, 'kept_frames': 0, 'total_bboxes': 0, 
                'kept_bboxes': 0, 'filtered_tiny': 0, 'filtered_class': 0}
    
    # Create output directories
    yolo_img_dest = yolo_dir / "images" / target_split
    yolo_lbl_dest = yolo_dir / "labels" / target_split
    yolo_img_dest.mkdir(parents=True, exist_ok=True)
    yolo_lbl_dest.mkdir(parents=True, exist_ok=True)
    
    stats = {
        'total_frames': 0,
        'kept_frames': 0,
        'total_bboxes': 0,
        'kept_bboxes': 0,
        'filtered_tiny': 0,
        'filtered_class': 0,
    }
    
    all_annotations = sorted(ann_dir.glob("*.txt"))
    print(f"  Found {len(all_annotations)} sequences in {visdrone_dir.name}/")
    
    for ann_file in all_annotations:
        seq_name = ann_file.stem
        seq_images_dir = seq_dir / seq_name
        
        if not seq_images_dir.exists():
            print(f"  Warning: Image sequence {seq_name} not found. Skipping.")
            continue
            
        print(f"  Processing: {seq_name} → [{target_split.upper()}]")
        
        frame_annotations = defaultdict(list)
        
        with open(ann_file, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) < 8: continue
                
                stats['total_bboxes'] += 1
                
                frame_id = int(parts[0])
                obj_class = int(parts[7])
                
                # Filter: only keep target classes
                if obj_class not in class_mapping:
                    stats['filtered_class'] += 1
                    continue
                
                yolo_class = class_mapping[obj_class]
                bbox_left, bbox_top, bbox_width, bbox_height = map(float, parts[2:6])
                
                # Filter: skip tiny/degenerate bounding boxes (annotation noise)
                bbox_area = bbox_width * bbox_height
                if bbox_area < min_bbox_area:
                    stats['filtered_tiny'] += 1
                    continue
                
                stats['kept_bboxes'] += 1
                frame_annotations[frame_id].append((yolo_class, bbox_left, bbox_top, bbox_width, bbox_height))

        # Sort frame IDs and apply subsampling
        sorted_frame_ids = sorted(frame_annotations.keys())
        stats['total_frames'] += len(sorted_frame_ids)
        
        for i, frame_id in enumerate(sorted_frame_ids):
            if i % subsample_rate != 0:
                continue
                
            bboxes = frame_annotations[frame_id]
            img_filename = f"{frame_id:07d}.jpg" 
            src_img_path = seq_images_dir / img_filename
            
            if not src_img_path.exists():
                possible_files = list(seq_images_dir.glob(f"*{frame_id}.jpg"))
                if possible_files:
                    src_img_path = possible_files[0]
                else:
                    continue
            
            img = cv2.imread(str(src_img_path))
            if img is None: continue
            img_height, img_width = img.shape[:2]
            
            dst_prefix = f"{seq_name}_{frame_id:07d}"
            dst_img_path = yolo_img_dest / f"{dst_prefix}.jpg"
            dst_lbl_path = yolo_lbl_dest / f"{dst_prefix}.txt"
            
            with open(dst_lbl_path, 'w') as lbl_f:
                for yolo_class, bl, bt, bw, bh in bboxes:
                    xn, yn, wn, hn = convert_bbox_to_yolo(img_width, img_height, bl, bt, bw, bh)
                    lbl_f.write(f"{yolo_class} {xn:.6f} {yn:.6f} {wn:.6f} {hn:.6f}\n")
            
            shutil.copy2(src_img_path, dst_img_path)
            stats['kept_frames'] += 1
    
    return stats


def main():
    args = parse_args()
    
    # v2 CHANGE: Map BOTH VisDrone pedestrian (1) and people (2) to single YOLO class 0
    # Rationale: At drone altitude, the visual distinction between standing/sitting/crouching
    # humans is ~16x30px. The classifier wastes capacity on an impossible distinction.
    # Confusion matrix showed 84% of "people" were missed entirely with 2-class setup.
    class_mapping = {1: 0, 2: 0}  # Both pedestrian + people → single "person" class

    yolo_dir = Path(args.output)

    print(f"=== VisDrone → YOLO Conversion (v2: Single-Class) ===")
    print(f"Output: {yolo_dir}")
    print(f"Frame Subsampling: every {args.subsample}th frame")
    print(f"Min BBox Area: {args.min_bbox_area} px²")
    print(f"Class Mapping: VisDrone [1,2] → YOLO [0] (person)")
    print()

    # ─── Mode A: Pre-split dataset (--train-data / --val-data) ───
    if args.train_data or args.val_data:
        if not args.train_data or not args.val_data:
            print("Error: Both --train-data and --val-data must be specified together.")
            return
        
        train_dir = Path(args.train_data)
        val_dir = Path(args.val_data)
        
        print(f"Mode: Pre-split dataset")
        print(f"Train Source: {train_dir}")
        print(f"Val Source:   {val_dir}")
        print()
        
        # Process train split (with subsampling)
        print(f"─── Processing TRAIN split (subsample={args.subsample}x) ───")
        train_stats = process_split(train_dir, yolo_dir, "train", args.subsample, 
                                     args.min_bbox_area, class_mapping)
        
        # Process val split (NO subsampling — use all frames for honest evaluation)
        print(f"\n─── Processing VAL split (no subsampling) ───")
        val_stats = process_split(val_dir, yolo_dir, "val", 1, 
                                   args.min_bbox_area, class_mapping)
        
        # Combined report
        print(f"\n{'='*60}")
        print(f"Conversion Complete!")
        print(f"{'='*60}")
        print(f"TRAIN: {train_stats['kept_frames']} frames kept / {train_stats['total_frames']} total "
              f"(subsample={args.subsample}x → "
              f"{train_stats['kept_frames']/max(1,train_stats['total_frames'])*100:.0f}%)")
        print(f"       {train_stats['kept_bboxes']} bboxes kept / {train_stats['total_bboxes']} total")
        print(f"VAL:   {val_stats['kept_frames']} frames kept / {val_stats['total_frames']} total (all frames)")
        print(f"       {val_stats['kept_bboxes']} bboxes kept / {val_stats['total_bboxes']} total")
        total_filtered_class = train_stats['filtered_class'] + val_stats['filtered_class']
        total_filtered_tiny = train_stats['filtered_tiny'] + val_stats['filtered_tiny']
        print(f"  - Filtered (wrong class): {total_filtered_class}")
        print(f"  - Filtered (too tiny):    {total_filtered_tiny}")
        print(f"{'='*60}")
        return

    # ─── Mode B: Combined dataset with auto-split (--data) ───
    if not args.data:
        print("Error: Must specify either --data (combined) or --train-data + --val-data (pre-split).")
        return
    
    visdrone_dir = Path(args.data)
    seq_dir = visdrone_dir / "sequences"
    ann_dir = visdrone_dir / "annotations"

    # Create both train and val directories
    for split in ['train', 'val']:
        (yolo_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    all_annotations = list(ann_dir.glob("*.txt"))

    if args.frame_split:
        # ─── Frame-Level Split ───────────────────────────────────────────
        # Pool frames from ALL sequences, shuffle, then split by ratio.
        # Every sequence contributes to both train and val.
        print(f"Mode: Frame-level split (val_ratio={args.val_ratio:.0%})")
        print(f"Source: {visdrone_dir}")
        print()

        # Phase 1: Collect all frames from all sequences
        all_frames = []  # list of (seq_name, frame_id, bboxes_list)
        stats = {
            'total_frames': 0, 'kept_frames': 0,
            'total_bboxes': 0, 'kept_bboxes': 0,
            'filtered_tiny': 0, 'filtered_class': 0,
        }

        for ann_file in sorted(all_annotations):
            seq_name = ann_file.stem
            seq_images_dir = seq_dir / seq_name
            if not seq_images_dir.exists():
                print(f"Warning: Image sequence {seq_name} not found. Skipping.")
                continue

            print(f"  Parsing: {seq_name}")
            frame_annotations = defaultdict(list)

            with open(ann_file, 'r') as f:
                for line in f:
                    parts = line.strip().split(',')
                    if len(parts) < 8: continue
                    stats['total_bboxes'] += 1
                    frame_id = int(parts[0])
                    obj_class = int(parts[7])
                    if obj_class not in class_mapping:
                        stats['filtered_class'] += 1
                        continue
                    yolo_class = class_mapping[obj_class]
                    bbox_left, bbox_top, bbox_width, bbox_height = map(float, parts[2:6])
                    bbox_area = bbox_width * bbox_height
                    if bbox_area < args.min_bbox_area:
                        stats['filtered_tiny'] += 1
                        continue
                    stats['kept_bboxes'] += 1
                    frame_annotations[frame_id].append((yolo_class, bbox_left, bbox_top, bbox_width, bbox_height))

            # Apply subsampling within each sequence
            sorted_frame_ids = sorted(frame_annotations.keys())
            stats['total_frames'] += len(sorted_frame_ids)

            for i, frame_id in enumerate(sorted_frame_ids):
                if i % args.subsample != 0:
                    continue
                all_frames.append((seq_name, frame_id, frame_annotations[frame_id]))

        # Phase 2: Shuffle and split
        random.seed(42)
        random.shuffle(all_frames)

        val_count = max(1, int(len(all_frames) * args.val_ratio))
        split_idx = len(all_frames) - val_count

        train_frames = all_frames[:split_idx]
        val_frames = all_frames[split_idx:]

        # Count sequences represented in each split
        train_seq_names = set(f[0] for f in train_frames)
        val_seq_names = set(f[0] for f in val_frames)

        print(f"\nTotal Sequences: {len(all_annotations)}")
        print(f"Total Frames (after {args.subsample}x subsample): {len(all_frames)}")
        print(f"Train Frames: {len(train_frames)} (from {len(train_seq_names)} sequences)")
        print(f"Val Frames:   {len(val_frames)} (from {len(val_seq_names)} sequences)")
        print()

        # Phase 3: Write frames to disk
        for target_split, frame_list in [("train", train_frames), ("val", val_frames)]:
            print(f"─── Writing {target_split.upper()} split ({len(frame_list)} frames) ───")
            yolo_img_dest = yolo_dir / "images" / target_split
            yolo_lbl_dest = yolo_dir / "labels" / target_split

            for seq_name, frame_id, bboxes in frame_list:
                seq_images_dir = seq_dir / seq_name
                img_filename = f"{frame_id:07d}.jpg"
                src_img_path = seq_images_dir / img_filename

                if not src_img_path.exists():
                    possible_files = list(seq_images_dir.glob(f"*{frame_id}.jpg"))
                    if possible_files:
                        src_img_path = possible_files[0]
                    else:
                        continue

                img = cv2.imread(str(src_img_path))
                if img is None: continue
                img_height, img_width = img.shape[:2]

                dst_prefix = f"{seq_name}_{frame_id:07d}"
                dst_img_path = yolo_img_dest / f"{dst_prefix}.jpg"
                dst_lbl_path = yolo_lbl_dest / f"{dst_prefix}.txt"

                with open(dst_lbl_path, 'w') as lbl_f:
                    for yolo_class, bl, bt, bw, bh in bboxes:
                        xn, yn, wn, hn = convert_bbox_to_yolo(img_width, img_height, bl, bt, bw, bh)
                        lbl_f.write(f"{yolo_class} {xn:.6f} {yn:.6f} {wn:.6f} {hn:.6f}\n")

                shutil.copy2(src_img_path, dst_img_path)
                stats['kept_frames'] += 1

    else:
        # ─── Sequence-Level Split (original behavior) ─────────────────────
        print(f"Mode: Sequence-level split (val_count={args.val_count})")
        print(f"Source: {visdrone_dir}")
        print()

        if args.val_count >= len(all_annotations):
            print(f"Error: --val-count ({args.val_count}) >= total sequences ({len(all_annotations)}). "
                  f"Need at least 1 sequence for training.")
            return

        random.seed(42)
        random.shuffle(all_annotations)

        split_idx = len(all_annotations) - args.val_count
        train_seqs = set(ann.stem for ann in all_annotations[:split_idx])
        val_seqs = set(ann.stem for ann in all_annotations[split_idx:])

        print(f"Total Sequences: {len(all_annotations)}")
        print(f"Train Sequences ({len(train_seqs)}): {sorted(train_seqs)}")
        print(f"Val Sequences   ({len(val_seqs)}): {sorted(val_seqs)}")
        print()

        stats = {
            'total_frames': 0, 'kept_frames': 0,
            'total_bboxes': 0, 'kept_bboxes': 0,
            'filtered_tiny': 0, 'filtered_class': 0,
        }

        for ann_file in sorted(all_annotations):
            seq_name = ann_file.stem
            seq_images_dir = seq_dir / seq_name
            if not seq_images_dir.exists():
                print(f"Warning: Image sequence {seq_name} not found. Skipping.")
                continue

            target_split = "train" if seq_name in train_seqs else "val"
            print(f"Processing sequence: {seq_name} → [{target_split.upper()}]")

            yolo_img_dest = yolo_dir / "images" / target_split
            yolo_lbl_dest = yolo_dir / "labels" / target_split
            frame_annotations = defaultdict(list)

            with open(ann_file, 'r') as f:
                for line in f:
                    parts = line.strip().split(',')
                    if len(parts) < 8: continue
                    stats['total_bboxes'] += 1
                    frame_id = int(parts[0])
                    obj_class = int(parts[7])
                    if obj_class not in class_mapping:
                        stats['filtered_class'] += 1
                        continue
                    yolo_class = class_mapping[obj_class]
                    bbox_left, bbox_top, bbox_width, bbox_height = map(float, parts[2:6])
                    bbox_area = bbox_width * bbox_height
                    if bbox_area < args.min_bbox_area:
                        stats['filtered_tiny'] += 1
                        continue
                    stats['kept_bboxes'] += 1
                    frame_annotations[frame_id].append((yolo_class, bbox_left, bbox_top, bbox_width, bbox_height))

            sorted_frame_ids = sorted(frame_annotations.keys())
            stats['total_frames'] += len(sorted_frame_ids)
            subsample_rate = args.subsample if target_split == "train" else 1

            for i, frame_id in enumerate(sorted_frame_ids):
                if i % subsample_rate != 0:
                    continue
                bboxes = frame_annotations[frame_id]
                img_filename = f"{frame_id:07d}.jpg"
                src_img_path = seq_images_dir / img_filename
                if not src_img_path.exists():
                    possible_files = list(seq_images_dir.glob(f"*{frame_id}.jpg"))
                    if possible_files:
                        src_img_path = possible_files[0]
                    else:
                        continue
                img = cv2.imread(str(src_img_path))
                if img is None: continue
                img_height, img_width = img.shape[:2]
                dst_prefix = f"{seq_name}_{frame_id:07d}"
                dst_img_path = yolo_img_dest / f"{dst_prefix}.jpg"
                dst_lbl_path = yolo_lbl_dest / f"{dst_prefix}.txt"
                with open(dst_lbl_path, 'w') as lbl_f:
                    for yolo_class, bl, bt, bw, bh in bboxes:
                        xn, yn, wn, hn = convert_bbox_to_yolo(img_width, img_height, bl, bt, bw, bh)
                        lbl_f.write(f"{yolo_class} {xn:.6f} {yn:.6f} {wn:.6f} {hn:.6f}\n")
                shutil.copy2(src_img_path, dst_img_path)
                stats['kept_frames'] += 1

    # Print summary statistics
    print(f"\n{'='*60}")
    print(f"Conversion Complete!")
    print(f"{'='*60}")
    print(f"Frames: {stats['kept_frames']} kept / {stats['total_frames']} total "
          f"(subsample={args.subsample}x → {stats['kept_frames']/max(1,stats['total_frames'])*100:.0f}%)")
    print(f"BBoxes: {stats['kept_bboxes']} kept / {stats['total_bboxes']} total")
    print(f"  - Filtered (wrong class): {stats['filtered_class']}")
    print(f"  - Filtered (too tiny):    {stats['filtered_tiny']}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
