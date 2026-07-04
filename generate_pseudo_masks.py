# generate_pseudo_masks.py
# Usage: python generate_pseudo_masks.py --src uploads/train_images --dst uploads/train_masks
import os
import cv2
import numpy as np
from pathlib import Path
import argparse

def preprocess_and_mask(img_bgr):
    # convert to gray and enhance
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    g = clahe.apply(gray)
    g = cv2.bilateralFilter(g, d=9, sigmaColor=75, sigmaSpace=75)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51,51))
    bg = cv2.morphologyEx(g, cv2.MORPH_OPEN, se)
    proc = cv2.subtract(g, bg)
    proc = cv2.normalize(proc, None, 0, 255, cv2.NORM_MINMAX)
    proc = cv2.medianBlur(proc, 3)

    # adaptive threshold
    try:
        from skimage import filters, morphology
        thresh = filters.threshold_local(proc, block_size=51, offset=10)
        bw = proc > thresh
        bw = morphology.remove_small_objects(bw, min_size=30)
        mask = (bw.astype(np.uint8) * 255)
    except Exception:
        _, mask = cv2.threshold(proc, 0, 255, cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    return mask

def main(src, dst):
    src = Path(src)
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted([p for p in src.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg','.tif','.tiff','.bmp')])
    if not files:
        print("No images found in", src)
        return
    for p in files:
        img = cv2.imread(str(p))
        mask = preprocess_and_mask(img)
        out = dst / (p.stem + '_mask.png')
        cv2.imwrite(str(out), mask)
        print("Wrote mask:", out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', default='uploads/train_images', help='Source images directory')
    parser.add_argument('--dst', default='uploads/train_masks', help='Output masks directory')
    args = parser.parse_args()
    main(args.src, args.dst)
