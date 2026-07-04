# combine_yolo_blob_watershed.py
import os, csv, math
import cv2
import numpy as np
from PIL import Image
from skimage.feature import blob_log
from skimage import filters, morphology, measure, segmentation
from scipy import ndimage
from skimage.color import rgb2gray
from ultralytics import YOLO

# CONFIG - adjust if needed
MODEL = "runs/segment/train2/weights/best.pt"   # path to your trained model
IMG = "uploads/current.png"                      # image to process
OUTDIR = "combine_results"
os.makedirs(OUTDIR, exist_ok=True)

# YOLO inference settings to try (aggressive -> conservative)
YOLO_SETTINGS = [
    {"imgsz": 1536, "conf": 0.04},
    {"imgsz": 1280, "conf": 0.06},
    {"imgsz": 1024, "conf": 0.10},
]

# Blob params (tuned for small dense colonies)
MIN_SIGMA = 1.5
MAX_SIGMA = 7.5
BLOB_THRESH = 0.02
BLOB_RADIUS_MIN = 1.2
BLOB_RADIUS_MAX = 24

# Postprocess params
MIN_AREA = 6               # remove tiny specks (px)
MERGE_DIST = 6             # merge blob proposals closer than this
WATERSHED_MIN_DISTANCE = 3 # minimum distance between markers

def run_yolo_masks(model_path, img_path, imgsz=1280, conf=0.06):
    print(f"YOLO infer imgsz={imgsz}, conf={conf}")
    model = YOLO(model_path)
    res = model(img_path, imgsz=imgsz, conf=conf)[0]
    masks = None
    if hasattr(res, "masks") and res.masks is not None:
        try:
            masks = res.masks.data.cpu().numpy()  # (N, h, w) in model scale
        except Exception:
            masks = None
    return masks

def get_blob_proposals(img_path):
    pil = Image.open(img_path).convert("RGB")
    img_np = np.array(pil)
    gray = rgb2gray(img_np).astype(np.float32)
    proc = (255*(gray - gray.min())/(gray.max()-gray.min())).astype(np.uint8)
    proc = cv2.equalizeHist(proc)
    proc = cv2.GaussianBlur(proc, (5,5), 0)
    proc_norm = proc.astype(np.float32)/255.0
    blobs = blob_log(proc_norm, min_sigma=MIN_SIGMA, max_sigma=MAX_SIGMA, num_sigma=12,
                     threshold=BLOB_THRESH, overlap=0.4)
    proposals = []
    for y,x,s in blobs:
        r = math.sqrt(2)*s
        if r < BLOB_RADIUS_MIN or r > BLOB_RADIUS_MAX: continue
        proposals.append((int(x), int(y), r))
    # merge close proposals (non-max suppression by radius)
    final = []
    used = [False]*len(proposals)
    for i,(x,y,r) in enumerate(proposals):
        if used[i]: continue
        neigh = [j for j,(x2,y2,r2) in enumerate(proposals) if not used[j] and ((x-x2)**2+(y-y2)**2) <= (max(r,r2)*1.2)**2]
        best = max(neigh, key=lambda j: proposals[j][2])
        final.append(proposals[best])
        for j in neigh: used[j]=True
    print("Blob proposals:", len(final))
    return final

def resize_masks_to_image(masks, target_shape):
    if masks is None or masks.size == 0:
        return np.zeros(target_shape, dtype=bool)
    # masks shape might be (N, mh, mw)
    N, mh, mw = masks.shape
    H, W = target_shape
    resized = np.zeros((N, H, W), dtype=bool)
    for i in range(N):
        m = (masks[i]*255).astype('uint8')
        m_res = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        resized[i] = (m_res > 127)
    combined = np.any(resized, axis=0)
    return combined

def build_combined_mask(yolo_mask_bool, blob_props, img_shape):
    H, W = img_shape
    combined = np.zeros((H,W), dtype=bool)
    if yolo_mask_bool is not None:
        combined = combined | yolo_mask_bool
    # add small disks for blob proposals
    for (x,y,r) in blob_props:
        rr = max(2, int(round(r)))
        cv2.circle(combined.astype('uint8'), (x,y), rr, 1, -1)  # not great for bool, we'll draw separately
    # better drawing using numpy
    for (x,y,r) in blob_props:
        rr = max(2, int(round(r)))
        yy, xx = np.ogrid[:H, :W]
        maskc = (xx - x)**2 + (yy - y)**2 <= rr*rr
        combined[maskc] = True
    return combined

def watershed_split(combined_mask):
    if combined_mask.sum() == 0:
        return None, []
    # remove tiny noise
    clean = morphology.remove_small_objects(combined_mask, min_size=MIN_AREA)
    # distance transform
    distance = ndimage.distance_transform_edt(clean)
    # find local peaks for markers
    from skimage.feature import peak_local_max
    coords = peak_local_max(distance, min_distance=WATERSHED_MIN_DISTANCE, labels=clean)
    markers = np.zeros(distance.shape, dtype=np.int32)
    for i,(r,c) in enumerate(coords, start=1):
        markers[r,c] = i
    # if no markers, use distance threshold peaks
    if coords.size == 0:
        # fallback: label connected components as markers
        lbl0 = measure.label(clean)
        markers = lbl0
    labels = segmentation.watershed(-distance, markers, mask=clean)
    labels[labels<1] = 0
    lbl = measure.label(labels>0)
    props = measure.regionprops(lbl)
    # filter tiny
    props = [p for p in props if p.area >= MIN_AREA]
    return lbl, props

def save_overlay_and_csv(props, combined_mask, img_path, out_prefix):
    img = cv2.imread(img_path)
    rows = []
    for i,p in enumerate(props, start=1):
        cy,cx = p.centroid
        area = p.area
        r = int(max(2, math.sqrt(area/math.pi)))
        rows.append((i, int(cx), int(cy), int(area), r))
        cv2.circle(img, (int(cx), int(cy)), r, (0,255,0), 2)
        cv2.putText(img, str(i), (int(cx)+3, int(cy)-3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0,0,255), 1, cv2.LINE_AA)
    ov = os.path.join(OUTDIR, f"{out_prefix}_overlay.png")
    csvp = os.path.join(OUTDIR, f"{out_prefix}_detections.csv")
    cv2.imwrite(ov, img)
    with open(csvp, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id','x','y','area','radius'])
        for row in rows: w.writerow(row)
    return ov, csvp, len(rows)

def main():
    assert os.path.exists(MODEL), f"Model not found: {MODEL}"
    assert os.path.exists(IMG), f"Image not found: {IMG}"
    pil = Image.open(IMG).convert("RGB")
    W,H = pil.size
    # run YOLO with the first setting that gives masks
    yolo_mask = None
    used_setting = None
    for s in YOLO_SETTINGS:
        masks = run_yolo_masks(MODEL, IMG, imgsz=s['imgsz'], conf=s['conf'])
        if masks is not None:
            yolo_mask = resize_masks_to_image(masks, (H,W))
            used_setting = s
            print("YOLO returned masks with setting", s)
            break
    if yolo_mask is None:
        print("YOLO returned no masks; proceeding with blob only proposals")

    # blob proposals
    blobs = get_blob_proposals(IMG)

    # build combined mask
    combined = build_combined_mask(yolo_mask, blobs, (H,W))

    # watershed split
    lbl, props = watershed_split(combined)
    if props is None:
        print("No props found after watershed. Saving combined overlay and exiting.")
        # save simple overlay
        ovpath = os.path.join(OUTDIR, "combined_empty_overlay.png")
        img = cv2.imread(IMG)
        cv2.imwrite(ovpath, img)
        return

    ov, csvp, count = save_overlay_and_csv(props, combined, IMG, "combined")
    print("Final count:", count)
    print("Overlay saved:", ov)
    print("CSV saved:", csvp)
    print("YOLO setting used:", used_setting)

if __name__ == "__main__":
    main()
