import os, csv
import numpy as np
import cv2
from PIL import Image, ImageDraw
from pathlib import Path

# Input image + CSV
IMG_PATH = "uploads/current.png"
CSV_PATH = "uploads/latest_detections.csv"   # your CSV file

# Output dataset
BASE = Path("yolo_dataset")
IMG_TRAIN = BASE/"images/train"
IMG_VAL = BASE/"images/val"
LBL_TRAIN = BASE/"labels/train"
LBL_VAL = BASE/"labels/val"

# Make folders
for d in [IMG_TRAIN, IMG_VAL, LBL_TRAIN, LBL_VAL]:
    d.mkdir(parents=True, exist_ok=True)

# Load image
img = Image.open(IMG_PATH).convert("RGB")
W,H = img.size

# Load CSV
rows = []
with open(CSV_PATH, 'r') as f:
    reader = csv.DictReader(f)
    for r in reader:
        rows.append(r)

# Create mask
mask = Image.new("L", (W,H), 0)
draw = ImageDraw.Draw(mask)

for r in rows:
    x = int(float(r["X"]))
    y = int(float(r["Y"]))
    rad = int(float(r["Radius"]))
    draw.ellipse((x-rad, y-rad, x+rad, y+rad), fill=255)

# Save mask & image into train folder
img.save(IMG_TRAIN/"img_001.png")
mask_np = np.array(mask)

# Convert mask to YOLO segmentation format
contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

label_path = LBL_TRAIN/"img_001.txt"
with open(label_path, "w") as f:
    for cnt in contours:
        norm_pts = []
        for p in cnt:
            px, py = p[0]
            norm_pts.append(px / W)
            norm_pts.append(py / H)

        if len(norm_pts) >= 6:  # YOLO requires at least 3 points (x,y pairs)
            f.write("0 " + " ".join([f"{v:.6f}" for v in norm_pts]) + "\n")

print("Dataset created successfully!")
print("Check yolo_dataset/images/train and yolo_dataset/labels/train")
