# batch_blob_only.py
import os, csv, math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from skimage.feature import blob_log
from skimage.color import rgb2gray

# CONFIG - adjust if needed
IN_DIR = Path("uploads/batch_images")
OUT_DIR = Path("batch_blob_output")
OUT_DIR.mkdir(exist_ok=True)
# Blob params (tune these if needed)
MIN_SIGMA = 1.5
MAX_SIGMA = 8.0
NUM_SIGMA = 12
THRESHOLD = 0.02
OVERLAP = 0.4
RADIUS_MIN = 1.2
RADIUS_MAX = 30.0

def detect_blobs_for_image(img_path):
    pil = Image.open(img_path).convert('RGB')
    img_np = np.array(pil)
    gray = rgb2gray(img_np).astype(np.float32)
    # basic preprocessing
    proc = (255*(gray - gray.min())/(gray.max()-gray.min())).astype(np.uint8)
    proc = cv2.equalizeHist(proc)
    proc = cv2.GaussianBlur(proc, (5,5), 0)
    proc_norm = proc.astype(np.float32) / 255.0
    blobs = blob_log(proc_norm, min_sigma=MIN_SIGMA, max_sigma=MAX_SIGMA,
                     num_sigma=NUM_SIGMA, threshold=THRESHOLD, overlap=OVERLAP)
    detected = []
    for y,x,s in blobs:
        r = math.sqrt(2) * s
        if r < RADIUS_MIN or r > RADIUS_MAX:
            continue
        detected.append((int(x), int(y), float(r)))
    # simple NMS/merge by distance
    final = []
    used = [False]*len(detected)
    for i,(x,y,r) in enumerate(detected):
        if used[i]: continue
        neigh = [j for j,(x2,y2,r2) in enumerate(detected)
                 if not used[j] and ((x-x2)**2 + (y-y2)**2) <= (max(r,r2)*1.2)**2]
        best = max(neigh, key=lambda j: detected[j][2])
        final.append(detected[best])
        for j in neigh: used[j] = True
    # overlay & CSV rows
    overlay = img_np.copy()
    rows = []
    for idx,(x,y,r) in enumerate(final, start=1):
        cv2.circle(overlay, (int(x),int(y)), int(max(2,round(r))), (0,255,0), 1)
        rows.append([idx,int(x),int(y),float(r)])
    return final, overlay, rows

def main():
    all_master = []
    img_paths = sorted([p for p in IN_DIR.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg','.tif')])
    if not img_paths:
        print("No images in", IN_DIR)
        return
    for i,p in enumerate(img_paths, start=1):
        print(f"Processing {i}/{len(img_paths)}: {p}")
        dets, overlay, rows = detect_blobs_for_image(p)
        out_overlay = OUT_DIR / f"{p.stem}_blob_overlay.png"
        out_csv = OUT_DIR / f"{p.stem}_blob_detections.csv"
        cv2.imwrite(str(out_overlay), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        with open(out_csv,'w',newline='') as f:
            w = csv.writer(f); w.writerow(['id','x','y','radius']); w.writerows(rows)
        for r in rows:
            all_master.append([p.name] + r)
        print(" -> detections:", len(rows), "saved:", out_overlay.name, out_csv.name)
    # master csv
    with open(OUT_DIR/"master_blob_detections.csv",'w',newline='') as f:
        w = csv.writer(f); w.writerow(['image','id','x','y','radius']); w.writerows(all_master)
    print("Batch done. Outputs:", OUT_DIR)

if __name__ == "__main__":
    main()
