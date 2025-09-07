#!/usr/bin/env python3
"""
Script to prepare and organize the custom dataset for training.
"""

import os
import argparse
from src.utils import prepare_dataset

def main():
    parser = argparse.ArgumentParser(description='Prepare dataset for drone object detection')
    parser.add_argument('--source_images', required=True, help='Path to source images directory')
    parser.add_argument('--source_labels', required=True, help='Path to source labels directory')
    parser.add_argument('--dest_dir', default='data', help='Destination directory for organized dataset')

    args = parser.parse_args()

    if not os.path.exists(args.source_images):
        print(f"Error: Source images directory {args.source_images} does not exist")
        return

    if not os.path.exists(args.source_labels):
        print(f"Error: Source labels directory {args.source_labels} does not exist")
        return

    print("Preparing dataset...")
    prepare_dataset(args.source_images, args.source_labels, args.dest_dir)
    print(f"Dataset prepared and saved to {args.dest_dir}")

    # Create data.yaml for YOLO training
    data_yaml = f"""
train: {args.dest_dir}/images/train
val: {args.dest_dir}/images/val

nc: 80  # number of classes
names: ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
        'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
        'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
        'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
        'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
        'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
        'hair drier', 'toothbrush']  # class names
"""

    with open('data.yaml', 'w') as f:
        f.write(data_yaml)

    print("data.yaml created for YOLO training")

if __name__ == "__main__":
    main()
