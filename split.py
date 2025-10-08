import os
import shutil
import random
from pathlib import Path

# Source: where your PlantVillage crop folders are
SRC_DIR = "PlantVillage-Dataset/raw/color"
# Destination: where we will create train/val/test structure
DST_DIR = "data_split"

# Train/Val/Test ratios
SPLIT = [0.7, 0.2, 0.1]  # 70% train, 20% val, 10% test

random.seed(42)  # reproducibility

# Create output dirs
for split in ["train", "val", "test"]:
    Path(os.path.join(DST_DIR, split)).mkdir(parents=True, exist_ok=True)

# Go through each class folder (e.g. Tomato___healthy, Corn_(maize)___rust)
for class_name in os.listdir(SRC_DIR):
    class_path = os.path.join(SRC_DIR, class_name)
    if not os.path.isdir(class_path):
        continue

    print(f"Processing {class_name}...")

    images = os.listdir(class_path)
    random.shuffle(images)

    n_total = len(images)
    n_train = int(SPLIT[0] * n_total)
    n_val = int(SPLIT[1] * n_total)

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train+n_val],
        "test": images[n_train+n_val:]
    }

    for split, split_imgs in splits.items():
        split_class_dir = os.path.join(DST_DIR, split, class_name)
        os.makedirs(split_class_dir, exist_ok=True)
        for img in split_imgs:
            shutil.copy(
                os.path.join(class_path, img),
                os.path.join(split_class_dir, img)
            )

print("✅ Done! Dataset split into train/val/test at", DST_DIR)
