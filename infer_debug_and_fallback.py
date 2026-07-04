# infer_debug_and_fallback.py
import os, csv, sys
import numpy as np
import cv2
from skimage import measure
from skimage.feature import blob_log
from skimage.color import rgb2gray
from PIL import Image
from ultralytics import YOLO

# CONFIG - adjust only if necessary
MODEL = "runs/segment/train2/weights/best.pt"   # path to your trained model
IMG = "uploads/current.png"                      # path to image
OUTDIR = "inference_debug"
os.makedirs(OUTDIR, exist_ok=True)

def run_yolo_try(model_path, img_path, imgsz=1024, conf=0.15):
    print(f"\n--- Running YOLO predict (imgsz={imgsz}, conf={conf}) ---")
    model = YOLO(model_path)
    res = model(img_path, imgsz=imgsz, conf=conf)[0]
    # Print boxes info if any
    try:
        boxes = res.boxes
        confs = boxes.conf.cpu().numpy() if hasattr(boxes, 'conf') else None
        classes = boxes.cls.cpu().numpy() if hasattr(boxes, 'cls') else None
        print("Boxes count:", len(boxes) if boxes is not None else 0)
        if confs is not None:
            print("Box confidences (first 10):", confs[:10])
        if classes is not None:
            print("Box classes (first 10):", classes[:10])
    except Exception as e:
        print("No boxes attribute or error:", e)
    # Masks
    masks = None
    if hasattr(res, 'masks') and res.masks is not None:
        try:
            masks = res.masks.data.cpu().numpy()
            print("Masks shape:", masks.shape)
        except Exception as e:
            print("Mask extraction failed:", e)
    else:
        print("No masks returned by model.")
    return res, masks

def masks_to_detections_and_overlay(masks, img_path, out_overlay_path, min_area=8):
    img = cv2.imread(img_path)
    H,W = img.shape[:2]
    detections = []
    if masks is None or masks.size == 0:
        return detections, img
    # Resize masks to original if needed
    if masks.shape[1:] != (H,W):
        tmp = np.zeros((masks.shape[0], H, W), dtype=np.uint8)
        for i in range(masks.shape[0]):
            m = (masks[i]*255).astype('uint8')
            tmp[i] = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 127
        masks = tmp
    overlay = img.copy()
    for i, m in enumerate(masks):
        lbl = measure.label(m)
        props = measure.regionprops(lbl)
        if not props:
            continue
        p = max(props, key=lambda x: x.area)
        if p.area < min_area:
            continue
        cy, cx = p.centroid
        area = p.area
        radius = (area / np.pi) ** 0.5
        detections.append((int(cx), int(cy), int(area), float(radius)))
        overlay[m>0] = (0,200,0)
        cv2.circle(overlay, (int(cx), int(cy)), max(2, int(radius)), (0,255,0), 2)
    cv2.imwrite(out_overlay_path, overlay)
    return detections, overlay

def blob_fallback(img_path, out_overlay_path, out_csv_path,
                  min_sigma=1.5, max_sigma=8.0, threshold=0.02, radius_filter=(1.2,30)):
    print("\n--- Running blob_log fallback ---")
    pil = Image.open(img_path).convert('RGB')
    img_np = np.array(pil)
    gray = rgb2gray(img_np).astype(np.float32)
    # basic preprocess: normalize + small blur
    proc = (255*(gray - gray.min())/(gray.max()-gray.min())).astype(np.uint8)
    proc = cv2.equalizeHist(proc)
    proc = cv2.GaussianBlur(proc, (5,5), 0)
    proc_norm = proc.astype(np.float32)/255.0
    blobs = blob_log(proc_norm, min_sigma=min_sigma, max_sigma=max_sigma,
                     num_sigma=12, threshold=threshold, overlap=0.5)
    detected = []
    import math
    for y,x,s in blobs:
        r = math.sqrt(2)*s
        if r>=radius_filter[0] and r<=radius_filter[1]:
            detected.append((int(x), int(y), float(r)))
    # simple NMS/merge
    final = []
    used = [False]*len(detected)
    for i,(x,y,r) in enumerate(detected):
        if used[i]: continue
        neigh = [j for j,(x2,y2,r2) in enumerate(detected) if not used[j] and ((x-x2)**2+(y-y2)**2) <= (max(r,r2)*1.2)**2]
        best = max(neigh, key=lambda j: detected[j][2])
        final.append(detected[best])
        for j in neigh: used[j]=True
    # overlay & csv
    overlay = img_np.copy()
    rows = []
    for idx,(x,y,r) in enumerate(final, start=1):
        cv2.circle(overlay, (int(x),int(y)), int(max(2,round(r))), (0,255,0), 1)
        rows.append([idx,int(x),int(y),float(r)])
    cv2.imwrite(out_overlay_path, overlay)
    with open(out_csv_path,'w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id','x','y','radius'])
        writer.writerows(rows)
    print("Blob detections:", len(final))
    return final

# Main
if not os.path.exists(MODEL):
    print("MODEL not found:", MODEL)
    sys.exit(1)
if not os.path.exists(IMG):
    print("IMAGE not found:", IMG)
    sys.exit(1)

# Try multiple inference settings to force detections
settings = [
    {'imgsz':1024, 'conf':0.20},
    {'imgsz':1280, 'conf':0.12},
    {'imgsz':1280, 'conf':0.06},
    {'imgsz':1536, 'conf':0.04},
]

all_detections = None
used_setting = None
for s in settings:
    try:
        res, masks = run_yolo_try(MODEL, IMG, imgsz=s['imgsz'], conf=s['conf'])
    except Exception as e:
        print("YOLO inference error:", e)
        masks = None
        res = None
    dets, overlay = masks_to_detections_and_overlay(masks, IMG, os.path.join(OUTDIR, f"overlay_yolo_{s['imgsz']}_{s['conf']}.png"), min_area=6)
    print("Detections from masks:", len(dets))
    if len(dets) > 0:
        all_detections = dets
        used_setting = s
        print("Using YOLO detections from setting:", s)
        # write CSV
        csvp = os.path.join(OUTDIR, "yolo_detections.csv")
        with open(csvp,'w',newline='') as f:
            w = csv.writer(f)
            w.writerow(['x','y','area','radius'])
            w.writerows(dets)
        break

if all_detections is None:
    # fallback to blob detector
    blob_out_overlay = os.path.join(OUTDIR, "overlay_blob.png")
    blob_out_csv = os.path.join(OUTDIR, "blob_detections.csv")
    blob_res = blob_fallback(IMG, blob_out_overlay, blob_out_csv)
    print("Fallback used. Blob overlay/C SV saved to:", blob_out_overlay, blob_out_csv)
    print("DONE (fallback).")
else:
    print("YOLO successful. Overlay saved at one of overlay_yolo_* files and CSV at yolo_detections.csv")
    print("Used YOLO setting:", used_setting)
    print("DONE (YOLO).")
