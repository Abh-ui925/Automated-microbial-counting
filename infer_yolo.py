# infer_yolo.py
from ultralytics import YOLO
import cv2, numpy as np, csv, os
from skimage import measure
MODEL = "runs/segment/train2/weights/best.pt"   # trained model
IMG = "uploads/current.png"
OUT_DIR = "inference_output"
os.makedirs(OUT_DIR, exist_ok=True)
model = YOLO(MODEL)
res = model(IMG, imgsz=1024, conf=0.15)[0]   # adjust conf downward if missing small colonies
img = cv2.imread(IMG)
H,W = img.shape[:2]
detections = []

# Extract masks robustly
try:
    masks = res.masks.data.cpu().numpy()  # shape (N, h, w)
except Exception:
    masks = None

if masks is not None and masks.size:
    # Resize masks to original image size (nearest)
    if masks.shape[1:] != (H, W):
        import cv2
        tmp = np.zeros((masks.shape[0], H, W), dtype=np.uint8)
        for i in range(masks.shape[0]):
            m = (masks[i] * 255).astype('uint8')
            tmp[i] = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 127
        masks = tmp
    for i, m in enumerate(masks):
        lbl = measure.label(m)
        props = measure.regionprops(lbl)
        if not props: continue
        # choose largest component in mask (usually single)
        p = max(props, key=lambda x: x.area)
        cy, cx = p.centroid
        area = p.area
        radius = (area / np.pi) ** 0.5
        detections.append((int(cx), int(cy), int(area), float(radius)))
        # draw overlay
        img[m > 0] = (0, 200, 0)  # tint mask
        cv2.circle(img, (int(cx), int(cy)), max(2, int(radius)), (0,255,0), 2)

# Save overlay and CSV
overlay_path = os.path.join(OUT_DIR, "overlay.png")
csv_path = os.path.join(OUT_DIR, "detections.csv")
cv2.imwrite(overlay_path, img)
with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['x','y','area','radius'])
    for row in detections:
        writer.writerow(row)
print("Detections:", len(detections))
print("Overlay:", overlay_path)
print("CSV:", csv_path)
