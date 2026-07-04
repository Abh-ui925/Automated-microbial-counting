# batch_infer_combine.py
import os, csv, math, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image
from skimage.feature import blob_log
from skimage import morphology, measure, segmentation
from scipy import ndimage
from skimage.color import rgb2gray
from ultralytics import YOLO

# CONFIG - edit if needed
MODEL = "runs/segment/train2/weights/best.pt"   # or "models/colony_seg.pt"
IN_DIR = Path("uploads/batch_images")
OUT_DIR = Path("batch_output")
OUT_DIR.mkdir(exist_ok=True)
YOLO_SETTINGS = [
    {"imgsz": 1536, "conf": 0.04},
    {"imgsz": 1280, "conf": 0.06},
    {"imgsz": 1024, "conf": 0.10},
]
# blob params
MIN_SIGMA = 1.5; MAX_SIGMA = 7.5; BLOB_THRESH = 0.02
BLOB_RADIUS_MIN = 1.2; BLOB_RADIUS_MAX = 24
MIN_AREA = 6
WATERSHED_MIN_DISTANCE = 3

# helper functions (similar to combine script)
def run_yolo_masks(model_path, img_path, imgsz=1280, conf=0.06):
    model = YOLO(model_path)
    res = model(str(img_path), imgsz=imgsz, conf=conf)[0]
    masks = None
    if hasattr(res, "masks") and res.masks is not None:
        try: masks = res.masks.data.cpu().numpy()
        except: masks = None
    return masks

def get_blob_proposals(img_np):
    gray = rgb2gray(img_np).astype(np.float32)
    proc = (255*(gray - gray.min())/(gray.max()-gray.min())).astype(np.uint8)
    proc = cv2.equalizeHist(proc); proc = cv2.GaussianBlur(proc, (5,5), 0)
    blobs = blob_log(proc.astype(np.float32)/255.0, min_sigma=MIN_SIGMA, max_sigma=MAX_SIGMA,
                     num_sigma=12, threshold=BLOB_THRESH, overlap=0.4)
    proposals=[]
    for y,x,s in blobs:
        r=math.sqrt(2)*s
        if r<BLOB_RADIUS_MIN or r>BLOB_RADIUS_MAX: continue
        proposals.append((int(x),int(y),r))
    # merge
    final=[]; used=[False]*len(proposals)
    for i,(x,y,r) in enumerate(proposals):
        if used[i]: continue
        neigh=[j for j,(x2,y2,r2) in enumerate(proposals) if not used[j] and ((x-x2)**2+(y-y2)**2) <= (max(r,r2)*1.2)**2]
        best=max(neigh, key=lambda j: proposals[j][2])
        final.append(proposals[best])
        for j in neigh: used[j]=True
    return final

def resize_masks_to_image(masks, H,W):
    if masks is None or masks.size==0: return np.zeros((H,W),dtype=bool)
    N, mh, mw = masks.shape
    resized = np.zeros((N,H,W), dtype=bool)
    for i in range(N):
        m=(masks[i]*255).astype('uint8')
        mres = cv2.resize(m, (W,H), interpolation=cv2.INTER_NEAREST)
        resized[i] = (mres>127)
    return np.any(resized, axis=0)

def build_combined_mask(yolo_mask_bool, blob_props, H,W):
    combined = np.zeros((H,W), dtype=bool)
    if yolo_mask_bool is not None: combined |= yolo_mask_bool
    for (x,y,r) in blob_props:
        rr=max(2,int(round(r)))
        yy, xx = np.ogrid[:H,:W]
        maskc = (xx-x)**2 + (yy-y)**2 <= rr*rr
        combined[maskc]=True
    return combined

def watershed_split(combined):
    if combined.sum()==0: return [], None
    clean = morphology.remove_small_objects(combined, min_size=MIN_AREA)
    distance = ndimage.distance_transform_edt(clean)
    from skimage.feature import peak_local_max
    coords = peak_local_max(distance, min_distance=WATERSHED_MIN_DISTANCE, labels=clean)
    markers = np.zeros(distance.shape, dtype=np.int32)
    for i,(r,c) in enumerate(coords, start=1): markers[r,c]=i
    if coords.size==0:
        lbl0 = measure.label(clean); markers = lbl0
    labels = segmentation.watershed(-distance, markers, mask=clean)
    labels[labels<1]=0
    lbl = measure.label(labels>0)
    props = measure.regionprops(lbl)
    props = [p for p in props if p.area>=MIN_AREA]
    return props, clean

# process loop
master_rows=[]
for img_path in sorted(IN_DIR.glob("*.*")):
    out_prefix = OUT_DIR/img_path.stem
    print("Processing", img_path)
    pil = Image.open(img_path).convert("RGB")
    img_np = np.array(pil); H,W = img_np.shape[:2]

    yolo_mask=None
    for s in YOLO_SETTINGS:
        masks = run_yolo_masks(MODEL, img_path, imgsz=s['imgsz'], conf=s['conf'])
        if masks is not None:
            yolo_mask = resize_masks_to_image(masks, H,W)
            break

    blobs = get_blob_proposals(img_np)
    combined = build_combined_mask(yolo_mask, blobs, H,W)
    props, cleanmask = watershed_split(combined)

    # build overlay and CSV rows
    overlay = img_np.copy(); rows=[]
    for i,p in enumerate(props, start=1):
        cy,cx = p.centroid; area=p.area; r=int(max(2,(area/math.pi)**0.5))
        rows.append([i,int(cx),int(cy),int(area),r])
        cv2.circle(overlay, (int(cx),int(cy)), r, (0,255,0), 1)
    # save per-image outputs
    cv2.imwrite(str(out_prefix.with_suffix("_overlay.png")), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    csvp = out_prefix.with_suffix("_detections.csv")
    with open(csvp,'w',newline='') as f:
        w=csv.writer(f); w.writerow(['id','x','y','area','radius']); w.writerows(rows)
    # add to master CSV with filename
    for r in rows:
        master_rows.append([img_path.name] + r)
    print(" ->", len(rows), "detections")
# write master CSV
with open(OUT_DIR/"master_detections.csv",'w',newline='') as f:
    w=csv.writer(f); w.writerow(['image','id','x','y','area','radius']); w.writerows(master_rows)
print("Batch done. Outputs in", OUT_DIR)
