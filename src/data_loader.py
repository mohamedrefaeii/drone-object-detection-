import os
import torch
from torch.utils.data import Dataset
import cv2
import pandas as pd
from PIL import Image

class DroneObjectDataset(Dataset):
    def __init__(self, img_dir, label_dir, transform=None):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transform = transform
        self.img_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg') or f.endswith('.png')]

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_files[idx])
        label_path = os.path.join(self.label_dir, self.img_files[idx].replace('.jpg', '.txt').replace('.png', '.txt'))

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load labels (YOLO format: class x_center y_center width height)
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                labels = f.readlines()
            labels = [list(map(float, line.strip().split())) for line in labels]
            labels = torch.tensor(labels)
        else:
            labels = torch.empty(0, 5)  # No labels

        if self.transform:
            image = self.transform(image)

        return image, labels

# Function to create data loaders
def get_data_loaders(img_dir, label_dir, batch_size=16, train_split=0.8):
    dataset = DroneObjectDataset(img_dir, label_dir)
    train_size = int(train_split * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader
