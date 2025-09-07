#!/usr/bin/env python3
"""
Script to optimize the trained model for edge device deployment.
"""

import torch
from ultralytics import YOLO
from src.utils import optimize_for_edge

def main():
    model_path = 'models/drone_yolo.pt'
    optimized_path = 'models/optimized_drone_yolo.pt'

    if not torch.cuda.is_available():
        print("Warning: CUDA not available. Optimization may be slower on CPU.")

    print("Loading model...")
    model = YOLO(model_path)

    print("Optimizing model for edge devices...")
    # Note: optimize_for_edge is a placeholder. In practice, use torch's quantization tools
    optimized_model = optimize_for_edge(model)

    print("Saving optimized model...")
    optimized_model.save(optimized_path)

    print(f"Optimized model saved to {optimized_path}")

    # Additional optimizations can be added here:
    # - TensorRT conversion for NVIDIA devices
    # - ONNX export for various platforms
    # - Pruning and quantization

if __name__ == "__main__":
    main()
