import os
import argparse
import numpy as np
from scipy.cluster.vq import kmeans

def parse_args():
    parser = argparse.ArgumentParser(description="Calculate custom anchors for VisDrone using K-Means")
    # Matching the arguments Makefile
    parser.add_argument("--data", type=str, required=True, help="Path to base VisDrone dataset folder")
    parser.add_argument("--classes", type=str, default="1,2", help="Comma-separated target classes")
    parser.add_argument("--num_anchors", type=int, default=9, help="Number of anchor boxes to generate")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Parse target classes from string to a set of integers
    target_classes = set(int(c.strip()) for c in args.classes.split(','))
    annotations_dir = os.path.join(args.data, "annotations")
    
    if not os.path.exists(annotations_dir):
        print(f"Error: Could not find annotations folder at {annotations_dir}")
        return

    boxes = []
    
    print(f"Scanning annotations in {annotations_dir} for classes: {target_classes}...")
    
    # Parse all VisDrone MOT annotation files
    for entry in os.scandir(annotations_dir):
        if not entry.name.endswith('.txt') or not entry.is_file():
            continue
            
        with open(entry.path, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                # Ensure the line is valid VisDrone format
                if len(parts) < 8:
                    continue
                    
                try:
                    w = float(parts[4])
                    h = float(parts[5])
                    obj_class = int(parts[7])
                    
                    if obj_class in target_classes:
                        # Append width and height
                        boxes.append([w, h])
                except ValueError:
                    continue
    
    if not boxes:
        print("No bounding boxes found for the target classes.")
        return

    boxes_array = np.array(boxes)
    print(f"Extracted {len(boxes_array)} bounding boxes for Persons/Pedestrians.")
    
    # Run K-Means clustering on the width and height dimensions
    print(f"Running K-Means to find {args.num_anchors} optimal anchor boxes...")
    centroids, _ = kmeans(boxes_array, args.num_anchors)
    
    # Sort centroids by area (width * height) so they are ordered small to large
    centroids = centroids[np.argsort(centroids[:, 0] * centroids[:, 1])]
    
    print("\n=== Optimized Anchor Boxes (Width x Height) ===")
    formatted_anchors = []
    for w, h in centroids:
        print(f"Width: {w:>5.1f} px  |  Height: {h:>5.1f} px")
        formatted_anchors.append(f"[{int(w)}, {int(h)}]")
        
    print("\n[Copy-Paste Format for YAML Config]")
    print(", ".join(formatted_anchors))
    print("===============================================\n")

if __name__ == "__main__":
    main()
