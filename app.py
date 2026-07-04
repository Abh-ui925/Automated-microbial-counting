from flask import Flask, render_template, request, jsonify, send_file
import os
import io
import numpy as np
import cv2
from skimage import filters, morphology, measure, segmentation, color, util
from PIL import Image
from scipy import ndimage
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage import measure as skmeasure
# top of app.py
import os, io, csv, base64
from PIL import Image
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify, send_file
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except Exception:
    ULTRALYTICS_AVAILABLE = False

# configure model path
MODEL_PATH = os.path.join('models', 'colony_seg.pt')  # change name if needed


app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


def pil_to_cv(img_pil):
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def cv_to_pil(img_cv):
    return Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

def create_mask_from_polygon(shape, polygon):
    # polygon: list of [x,y] pairs (canvas coords) float/int
    mask = np.zeros((shape[1], shape[0]), dtype=np.uint8)  # note: canvas uses width,height
    pts = np.array(polygon, dtype=np.int32)
    if pts.size == 0:
        return mask
    cv2.fillPoly(mask, [pts], 255)
    return mask.astype(bool)


def preprocess_image(img_gray):
    """
    Improved preprocessing to reduce speckle noise and flatten uneven illumination.
    Input: uint8 grayscale image
    Output: uint8 processed image (0-255)
    """
    # 1) CLAHE (contrast limited adaptive histogram equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img = clahe.apply(img_gray)

    # 2) bilateral filter to remove speckle while preserving edges
    img = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)

    # 3) morphological opening for background estimation (smaller kernel than before)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51,51))
    bg = cv2.morphologyEx(img, cv2.MORPH_OPEN, se)

    # 4) subtract background and normalize
    proc = cv2.subtract(img, bg)
    proc = cv2.normalize(proc, None, 0, 255, cv2.NORM_MINMAX)

    # 5) optional small median blur to reduce tiny noise
    proc = cv2.medianBlur(proc, 3)

    return proc.astype(np.uint8)


def detect_hough(proc, rmin, rmax, polarity, sensitivity):
    dp = 1.2
    minDist = max(5, int(rmin))  # avoid double counting
    # Hough expects edges / blur, so use a slight blur then HoughCircles
    proc_blur = cv2.GaussianBlur(proc, (5,5), 0)
    # For polarity: if bright colonies on dark background -> use original; if dark -> invert
    if polarity == 'dark':
        proc_blur = cv2.bitwise_not(proc_blur)
    # Hough needs 8-bit
    circles = cv2.HoughCircles(proc_blur, cv2.HOUGH_GRADIENT, dp=dp, minDist=minDist,
                               param1=50, param2=max(10, int(sensitivity*50)),
                               minRadius=int(rmin), maxRadius=int(rmax))
    centers = []
    radii = []
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for (x, y, r) in circles:
            centers.append([x, y])
            radii.append(float(r))
    return np.array(centers), np.array(radii)


def detect_watershed(proc, polarity):
    """
    proc: 2D uint8 image (grayscale, 0-255)
    polarity: 'bright' or 'dark'
    Returns centers (N x 2) and radii (N)
    """
    # Ensure proc is a numpy array and grayscale
    img = proc.copy()
    if polarity == 'dark':
        img = cv2.bitwise_not(img)

    # Adaptive/local threshold (skimage.filters.threshold_local returns float threshold)
    try:
        thresh = filters.threshold_local(img, block_size=51, offset=10)
        bw = img > thresh
    except Exception:
        # fallback to Otsu if local threshold fails
        thr_otsu = filters.threshold_otsu(img)
        bw = img > thr_otsu

    # Ensure boolean array
    bw = morphology.remove_small_objects(bw.astype(bool), min_size=30)

    # distance transform using scipy.ndimage
    distance = ndimage.distance_transform_edt(bw)

    # find local maxima for markers
    # use a footprint to detect peaks - h_maxima alternative
    # We convert distance to float and compute peaks
    from skimage.feature import peak_local_max
    coords = peak_local_max(distance, footprint=np.ones((3, 3)), labels=bw)
    if coords.size == 0:
        return np.array([]), np.array([])

    # Create markers image for watershed
    markers = np.zeros(distance.shape, dtype=np.int32)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i

    # Watershed on the negative distance
    labels = segmentation.watershed(-distance, markers, mask=bw)

    props = measure.regionprops(labels)
    centers = []
    radii = []
    for p in props:
        # p.centroid -> (row, col)
        row, col = p.centroid
        centers.append([int(col), int(row)])   # convert to (x, y)
        radii.append(float(np.sqrt(p.area / np.pi)))
    return np.array(centers), np.array(radii)


def detect_plate_mask(orig_img, debug=False):
    """
    Detect the largest circular object (the petri dish) and return boolean mask of plate interior.
    orig_img: color BGR image
    """
    gray = cv2.cvtColor(orig_img, cv2.COLOR_BGR2GRAY)
    # Smooth a bit
    g = cv2.GaussianBlur(gray, (7,7), 0)
    # Use Hough to find large circle (the dish rim)
    circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.0, minDist=1000,
                               param1=100, param2=40, minRadius=int(min(g.shape)/4), maxRadius=int(min(g.shape)/1.5))
    mask = np.ones(gray.shape, dtype=bool)  # default: everything allowed
    if circles is not None and len(circles) > 0:
        c = np.round(circles[0,0]).astype(int)
        cx, cy, r = c[0], c[1], c[2]
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(mask, (cx, cy), int(r*0.95), 255, -1)  # slightly smaller than rim
        mask = mask.astype(bool)
    return mask


def filter_detections_by_shape(centers, radii, orig_proc_img):
    """
    Remove obviously / extremely small detections and use circularity constraint.
    """
    keep_idx = []
    h, w = orig_proc_img.shape
    img_bin = orig_proc_img > filters.threshold_otsu(orig_proc_img) if orig_proc_img.max() > 0 else orig_proc_img>0
    for i, (c, r) in enumerate(zip(centers, radii)):
        x, y = int(c[0]), int(c[1])
        rr = int(max(1, round(r)))
        # extract local patch
        x1, x2 = max(0, x-rr), min(w, x+rr)
        y1, y2 = max(0, y-rr), min(h, y+rr)
        patch = img_bin[y1:y2, x1:x2]
        area = np.count_nonzero(patch)
        if area == 0:
            continue
        # compute circularity: 4*pi*area / perimeter^2 approximate via contours
        contours, _ = cv2.findContours((patch.astype(np.uint8)*255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perim = 0
        for cnt in contours:
            perim += cv2.arcLength(cnt, True)
        if perim <= 0:
            continue
        circ = 4*np.pi*area/(perim*perim)
        # basic area/circularity thresholds
        if area < 20:  # removes tiny specks; tune as needed
            continue
        if circ < 0.2 and rr < 10:  # not circular enough and too small
            continue
        keep_idx.append(i)
    if len(keep_idx) == 0:
        return np.array([]), np.array([])
    return centers[np.array(keep_idx)], radii[np.array(keep_idx)]


def deduplicate_centers(centers, radii, min_dist=6):
    """
    Remove centers that are too close to each other (keep larger radius).
    """
    if centers.size == 0:
        return centers, radii
    keep = []
    used = np.zeros(len(centers), dtype=bool)
    for i in range(len(centers)):
        if used[i]:
            continue
        ci = centers[i]
        ri = radii[i]
        # find neighbors
        dists = np.linalg.norm(centers - ci, axis=1)
        neighbors = np.where((dists < min_dist) & (~used))[0]
        # choose the neighbor with largest radius
        best = neighbors[np.argmax(radii[neighbors])]
        keep.append(best)
        used[neighbors] = True
    keep = np.unique(keep)
    return centers[keep], radii[keep]


def combined_detection(orig_img, proc_img, rmin, rmax, polarity, sensitivity, polygon_mask=None):
    """
    Run plate detection + Hough + watershed, merge and filter results.
    Returns centers (N,2) and radii (N)
    """
    # 0) plate mask
    plate_mask = detect_plate_mask(orig_img)
    if polygon_mask is not None:
        combined_mask = polygon_mask & plate_mask
    else:
        combined_mask = plate_mask

    proc_masked = proc_img.copy()
    proc_masked[~combined_mask] = 0

    # 1) Hough (good for circular colonies)
    centers_h, radii_h = detect_hough(proc_masked, rmin, rmax, polarity, sensitivity)

    # 2) Watershed (better for overlapping/irregular)
    centers_w, radii_w = detect_watershed(proc_masked, polarity)

    # 3) Combine
    centers = np.vstack([centers_h, centers_w]) if centers_h.size and centers_w.size else (centers_h if centers_h.size else centers_w)
    radii = np.hstack([radii_h, radii_w]) if radii_h.size and radii_w.size else (radii_h if radii_h.size else radii_w)

    # 4) Filter by shape/area
    centers, radii = filter_detections_by_shape(centers, radii, proc_masked)

    # 5) Deduplicate
    centers, radii = deduplicate_centers(centers, radii, min_dist=max(4, int(rmin/2)))

    return centers, radii

# --- In your /process endpoint replace previous detection selection logic with:
    # choose detection method via combined pipeline
    # apply ROI mask handling as before to get polygon mask (boolean array)
    # then:
    centers, radii = combined_detection(cv, proc, rmin, rmax, polarity, sensitivity, polygon_mask=mask)

# lazy-load model (global)
_yolo_model = None
def load_segmentation_model(device=None):
    global _yolo_model
    if _yolo_model is not None:
        return _yolo_model
    if not ULTRALYTICS_AVAILABLE:
        print("Ultralytics not installed. Install with: pip install ultralytics")
        return None
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH}. Put your .pt there.")
        return None
    # prefer GPU if available, else CPU
    if device is None:
        device = 0 if (YOLO in globals() and hasattr(YOLO, '__name__') and (os.environ.get('CUDA_VISIBLE_DEVICES') is not None or False)) else 'cpu'
    print(f"Loading YOLO model from {MODEL_PATH} on device {device} ...")
    _yolo_model = YOLO(MODEL_PATH)
    return _yolo_model


def masks_to_detections_and_overlay(orig_bgr, masks):
    """
    orig_bgr: HxWx3 numpy BGR image
    masks: numpy array (N, H, W) boolean or 0/1
    Returns: centers (Nx2), radii (N), overlay_bgr (HxWx3), csv_text
    """
    import skimage.measure as skmeasure
    H, W = orig_bgr.shape[:2]
    overlay = orig_bgr.copy()
    centers = []
    radii = []
    rows = []
    for i, m in enumerate(masks):
        # ensure boolean mask with same shape
        mask = (m > 0).astype(np.uint8)
        if mask.sum() == 0:
            continue
        # compute regionprops on the mask
        lbl = skmeasure.label(mask)
        props = skmeasure.regionprops(lbl)
        # there may be multiple regions - take largest
        if len(props) == 0:
            continue
        prop = max(props, key=lambda p: p.area)
        area = prop.area
        cy, cx = prop.centroid  # row, col
        # radius from area (approx)
        radius = float(np.sqrt(area / np.pi))
        centers.append([int(cx), int(cy)])
        radii.append(radius)
        rows.append([int(cx), int(cy), float(radius), int(area)])
        # draw a semi-transparent mask on overlay (green)
        color_mask = np.zeros_like(overlay, dtype=np.uint8)
        color_mask[mask.astype(bool)] = (0, 200, 0)  # BGR green
        alpha = 0.45
        overlay = cv2.addWeighted(overlay, 1.0, color_mask, alpha, 0)
        # draw centroid circle
        cv2.circle(overlay, (int(cx), int(cy)), max(2, int(radius)), (0,255,0), 2)
    # prepare CSV text
    csv_io = io.StringIO()
    writer = csv.writer(csv_io)
    writer.writerow(['X','Y','Radius','Area'])
    for r in rows:
        writer.writerow(r)
    csv_text = csv_io.getvalue()
    return np.array(centers), np.array(radii), overlay, csv_text


@app.route('/process_model', methods=['POST'])
def process_model_image():
    """
    Uses segmentation model if available. Accepts same payload as /process:
    JSON fields: rmin, rmax, sensitivity, polarity, mode, polygon, canvasWidth, canvasHeight, area_thresh (optional)
    """
    data = request.get_json(force=True)
    # ensure current uploaded image exists
    img_path = os.path.join(app.config['UPLOAD_FOLDER'], 'current.png')
    if not os.path.exists(img_path):
        return jsonify({'error':'No image on server. Upload first.'}), 400

    # load image (PIL -> BGR)
    pil = Image.open(img_path).convert('RGB')
    orig_bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    # Map polygon coords from canvas to original if provided (same mapping you already use)
    poly = data.get('polygon', [])
    canvas_w = int(data.get('canvasWidth', 0))
    canvas_h = int(data.get('canvasHeight', 0))
    orig_w, orig_h = pil.size
    poly_scaled = []
    if poly and canvas_w and canvas_h:
        sx = orig_w / canvas_w
        sy = orig_h / canvas_h
        poly_scaled = [[int(pt[0]*sx), int(pt[1]*sy)] for pt in poly]

    # load model
    model = load_segmentation_model()
    if model is None:
        # fallback: call classical pipeline if model missing
        return jsonify({'error':'Segmentation model not available on server. Use fallback /process endpoint.'}), 500

    # run inference
    # Ultralytics model accepts numpy images in RGB or BGR depending on API; use cv2 image (BGR) and pass to model()
    res = model(orig_bgr[:,:,::-1], imgsz=640)  # convert to RGB for model
    r0 = res[0]

    # masks available as r0.masks.data (tensor) in ultralytics
    masks_tensor = None
    try:
        masks_tensor = r0.masks.data.cpu().numpy()  # shape (N, H, W)
    except Exception:
        # older ultralytics versions: r0.masks.xy may be different; try r0.masks.xy or r0.masks.data
        try:
            masks_tensor = r0.masks.cpu().numpy()
        except Exception:
            masks_tensor = None

    if masks_tensor is None or masks_tensor.size == 0:
        # no detections
        return jsonify({'count':0, 'proc_image':None, 'overlay_image':None, 'csv':''})

    # If the model output mask size differs from original, resize masks
    if masks_tensor.shape[1:] != orig_bgr.shape[:2]:
        # masks are (N, h_m, w_m) - need to resize each to orig_h, orig_w
        N, hm, wm = masks_tensor.shape
        masks_resized = np.zeros((N, orig_h, orig_w), dtype=np.uint8)
        for i in range(N):
            m = (masks_tensor[i].astype(np.uint8) * 255)
            m_res = cv2.resize(m, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            masks_resized[i] = (m_res > 127).astype(np.uint8)
        masks = masks_resized
    else:
        masks = (masks_tensor > 0.5).astype(np.uint8)

    # If polygon ROI given, zero-out masks outside polygon
    if poly_scaled and len(poly_scaled) >= 3:
        roi_mask = create_mask_from_polygon((orig_w, orig_h), poly_scaled)  # expects (width, height)
        for i in range(masks.shape[0]):
            masks[i][~roi_mask] = 0

    # Convert masks -> detections + overlay + csv
    centers, radii, overlay, csv_text = masks_to_detections_and_overlay(orig_bgr, masks)

    # save overlay and csv to uploads
    overlay_png = None
    _, overlay_png = cv2.imencode('.png', overlay)
    with open(os.path.join(app.config['UPLOAD_FOLDER'], 'latest_overlay.png'), 'wb') as f:
        f.write(overlay_png.tobytes())
    with open(os.path.join(app.config['UPLOAD_FOLDER'], 'latest_detections.csv'), 'w', newline='') as f:
        f.write(csv_text)

    # prepare base64 for frontend
    proc_png_b64 = None
    overlay_b64 = 'data:image/png;base64,' + base64.b64encode(overlay_png.tobytes()).decode('ascii')

    return jsonify({
        'count': int(len(centers)),
        'overlay_image': overlay_b64,
        'csv': csv_text
    })
# -------------------------
# UNet model (small)
# -------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNetSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.d1 = DoubleConv(3, 32)
        self.pool = nn.MaxPool2d(2)
        self.d2 = DoubleConv(32, 64)
        self.d3 = DoubleConv(64, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)

        self.outc = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        x1 = self.d1(x)
        x2 = self.d2(self.pool(x1))
        x3 = self.d3(self.pool(x2))

        x = self.up2(x3)
        x = torch.cat([x, x2], dim=1)

        x = self.up1(x)
        x = torch.cat([x, x1], dim=1)

        return self.outc(x)

_unet_model = None

def load_unet_model(path='models/colony_seg.pt'):
    global _unet_model
    if _unet_model is not None:
        return _unet_model

    if not os.path.exists(path):
        print("NO MODEL FOUND AT:", path)
        return None

    model = UNetSmall()
    model.load_state_dict(torch.load(path, map_location='cpu'))
    model.eval()

    _unet_model = model
    return _unet_model

@app.route('/process_unet', methods=['POST'])
def process_unet():
    data = request.get_json(force=True)
    img_path = os.path.join(app.config['UPLOAD_FOLDER'], 'current.png')
    if not os.path.exists(img_path): return jsonify({'error':'No image on server'}), 400
    pil = Image.open(img_path).convert('RGB')
    orig_w, orig_h = pil.size
    img = pil.resize((512,512))
    img_t = TF.to_tensor(img).unsqueeze(0)  # 1x3xHxW
    model = load_unet_model()
    if model is None: return jsonify({'error':'UNet model not found on server'}), 500
    with torch.no_grad():
        out = model(img_t).squeeze(0).cpu().numpy()  # 1xHxW -> HxW (logits)
    import scipy.ndimage as ndi
    prob = 1/(1+np.exp(-out))  # sigmoid
    mask = (prob[0] > 0.5).astype(np.uint8)*255 if out.ndim==3 else (prob > 0.5).astype(np.uint8)*255
    # resize mask back to orig
    mask_orig = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    # regionprops & overlay
    from skimage import measure
    lbl = measure.label(mask_orig>0)
    props = measure.regionprops(lbl)
    centers=[]; radii=[]; rows=[]
    overlay = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    for p in props:
        cy, cx = p.centroid
        area = p.area
        r = float(np.sqrt(area/np.pi))
        centers.append([int(cx), int(cy)]); radii.append(r)
        rows.append([int(cx), int(cy), float(r)])
        cv2.circle(overlay, (int(cx), int(cy)), int(max(2,r)), (0,255,0), 2)
    # save overlay + csv as before
    _, overlay_png = cv2.imencode('.png', overlay)
    csv_io = io.StringIO(); csv.writer(csv_io).writerow(['X','Y','Radius'])
    for rr in rows: csv.writer(csv_io).writerow(rr)
    csv_text = csv_io.getvalue()
    with open(os.path.join(app.config['UPLOAD_FOLDER'], 'latest_overlay.png'),'wb') as f:
        f.write(overlay_png.tobytes())
    with open(os.path.join(app.config['UPLOAD_FOLDER'], 'latest_detections.csv'),'w') as f:
        f.write(csv_text)
    overlay_b64 = 'data:image/png;base64,' + base64.b64encode(overlay_png.tobytes()).decode('ascii')
    return jsonify({'count': len(centers), 'overlay_image': overlay_b64, 'csv': csv_text})

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_image():
    f = request.files.get('image')
    if not f:
        return jsonify({'error': 'No file uploaded'}), 400
    img = Image.open(f.stream).convert('RGB')
    fn = os.path.join(app.config['UPLOAD_FOLDER'], 'current.png')
    img.save(fn)
    w, h = img.size
    return jsonify({'status': 'ok', 'width': w, 'height': h})


@app.route('/process', methods=['POST'])
def process_image():
    # params: rmin, rmax, sensitivity, polarity, mode, polygon (list)
    data = request.get_json()
    rmin = float(data.get('rmin', 5))
    rmax = float(data.get('rmax', 40))
    sensitivity = float(data.get('sensitivity', 0.95))
    polarity = data.get('polarity', 'bright')
    mode = data.get('mode', 'Hough')
    polygon = data.get('polygon', [])  # list of [x,y]
    img_path = os.path.join(app.config['UPLOAD_FOLDER'], 'current.png')
    if not os.path.exists(img_path):
        return jsonify({'error': 'No image on server. Upload first.'}), 400
    pil = Image.open(img_path).convert('RGB')
    cv = pil_to_cv(pil)
    orig = cv.copy()
    gray = cv2.cvtColor(cv, cv2.COLOR_BGR2GRAY)

    proc = preprocess_image(gray)

    # Apply ROI mask if provided
    if polygon and len(polygon) >= 3:
        mask = create_mask_from_polygon(pil.size, polygon)  # pil.size = (width,height)
        # mask shape is (height, width) -> proc is (h,w)
        if mask.shape != proc.shape:
            # shape mismatch fix if needed
            mask = cv2.resize(mask.astype(np.uint8)*255, (proc.shape[1], proc.shape[0])) > 0
        proc[~mask] = 0

    # choose detection method
    centers = np.array([]); radii = np.array([])
    if mode == 'Hough':
        centers, radii = detect_hough(proc, rmin, rmax, polarity, sensitivity)
    else:
        centers, radii = detect_watershed(proc, polarity)

    # create overlay image (original with circles)
    overlay = orig.copy()
    if centers.size > 0:
        for (x, y), r in zip(centers.astype(int), radii):
            cv2.circle(overlay, (int(x), int(y)), int(max(1, r)), (0,255,0), 2)

    # Save processed and overlay images to memory and return as base64 images
    _, proc_png = cv2.imencode('.png', proc)
    _, overlay_png = cv2.imencode('.png', overlay)

    # Also prepare CSV content in memory
    csv_io = io.StringIO()
    writer = csv.writer(csv_io)
    writer.writerow(['X','Y','Radius'])
    for (x,y), r in zip(centers.astype(int), radii):
        writer.writerow([int(x), int(y), float(r)])
    csv_content = csv_io.getvalue()
    

    resp = {
        'count': int(len(centers)),
        'proc_image': 'data:image/png;base64,' + (base64_encode(proc_png.tobytes())),
        'overlay_image': 'data:image/png;base64,' + (base64_encode(overlay_png.tobytes())),
        'csv': csv_content
    }
    # store latest results on disk for download endpoints
    with open(os.path.join(app.config['UPLOAD_FOLDER'], 'latest_detections.csv'), 'w', newline='') as fcsv:
        fcsv.write(csv_content)
    with open(os.path.join(app.config['UPLOAD_FOLDER'], 'latest_overlay.png'), 'wb') as fov:
        fov.write(overlay_png.tobytes())

    return jsonify(resp)


import base64
def base64_encode(b):
    return base64.b64encode(b).decode('ascii')



@app.route('/download/overlay')
def download_overlay():
    path = os.path.join(app.config['UPLOAD_FOLDER'], 'latest_overlay.png')
    return send_file(path, mimetype='image/png', as_attachment=True, attachment_filename='overlay.png')



@app.route('/download/csv')
def download_csv():
    path = os.path.join(app.config['UPLOAD_FOLDER'], 'latest_detections.csv')
    if not os.path.exists(path):
        return "No CSV available", 404
    return send_file(path, mimetype='text/csv', as_attachment=True, download_name='detections.csv')


if __name__ == '__main__':
    app.run(debug=True)
