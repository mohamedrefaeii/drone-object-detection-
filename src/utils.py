import os
import shutil
from sklearn.metrics import average_precision_score
import numpy as np

def prepare_dataset(source_images, source_labels, dest_dir):
    """
    Organize images and labels into train/val directories
    """
    os.makedirs(os.path.join(dest_dir, 'images', 'train'), exist_ok=True)
    os.makedirs(os.path.join(dest_dir, 'images', 'val'), exist_ok=True)
    os.makedirs(os.path.join(dest_dir, 'labels', 'train'), exist_ok=True)
    os.makedirs(os.path.join(dest_dir, 'labels', 'val'), exist_ok=True)

    # Split and copy files (80/20 train/val)
    image_files = [f for f in os.listdir(source_images) if f.endswith(('.jpg', '.png'))]
    split_idx = int(0.8 * len(image_files))

    for i, img_file in enumerate(image_files):
        label_file = img_file.replace('.jpg', '.txt').replace('.png', '.txt')

        if i < split_idx:
            shutil.copy(os.path.join(source_images, img_file), os.path.join(dest_dir, 'images', 'train', img_file))
            if os.path.exists(os.path.join(source_labels, label_file)):
                shutil.copy(os.path.join(source_labels, label_file), os.path.join(dest_dir, 'labels', 'train', label_file))
        else:
            shutil.copy(os.path.join(source_images, img_file), os.path.join(dest_dir, 'images', 'val', img_file))
            if os.path.exists(os.path.join(source_labels, label_file)):
                shutil.copy(os.path.join(source_labels, label_file), os.path.join(dest_dir, 'labels', 'val', label_file))

def calculate_map(predictions, ground_truths, num_classes=80):
    """
    Calculate mean Average Precision (mAP)
    Simplified version
    """
    aps = []
    for cls in range(num_classes):
        pred_cls = [p for p in predictions if p['class'] == cls]
        gt_cls = [g for g in ground_truths if g['class'] == cls]

        if len(gt_cls) == 0:
            continue

        # Simplified AP calculation
        ap = average_precision_score([1]*len(pred_cls), [p['conf'] for p in pred_cls])
        aps.append(ap)

    mAP = np.mean(aps) if aps else 0
    return mAP

def optimize_for_edge(model):
    """
    Placeholder for model optimization (quantization, pruning)
    """
    # Implement quantization, pruning, etc.
    print("Optimizing model for edge devices...")
    # model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    return model
