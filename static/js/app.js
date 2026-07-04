let canvas = document.getElementById('canvas');
let ctx = canvas.getContext('2d');
let img = new Image();
let polygon = [];
let draggingIndex = -1;
let dragMode = false;

const sens = document.getElementById('sens');
const sensVal = document.getElementById('sensVal');
sens.addEventListener('input', ()=> sensVal.innerText = sens.value);

// add extra controls programmatically for ROI editing
const controlsEl = document.createElement('div');
controlsEl.style.marginTop = '8px';
controlsEl.innerHTML = `
  <button id="btnUndo">Undo Last Point</button>
  <button id="btnFinish">Finish Polygon</button>
  <button id="btnDragToggle">Toggle Drag Points</button>
`;
document.querySelector('.controls').appendChild(controlsEl);

document.getElementById('btnUndo').addEventListener('click', ()=>{
    polygon.pop();
    drawPolygon();
});
document.getElementById('btnFinish').addEventListener('click', ()=>{
    // close polygon by duplicating first point if more than 2
    if (polygon.length >= 3) {
        // nothing else needed, drawPolygon will close path
        drawPolygon();
    } else {
        alert('Add at least 3 points to finish polygon.');
    }
});
document.getElementById('btnDragToggle').addEventListener('click', ()=>{
    dragMode = !dragMode;
    document.getElementById('btnDragToggle').innerText = dragMode ? 'Dragging: ON' : 'Toggle Drag Points';
});

// file load unchanged
document.getElementById('imgFile').addEventListener('change', function(e){
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = function(ev){
        img.onload = function(){
            let maxDim = 512;
            let w = img.width, h = img.height;
            let scale = Math.min(maxDim/w, maxDim/h, 1);
            canvas.width = Math.round(w*scale);
            canvas.height = Math.round(h*scale);
            ctx.drawImage(img,0,0,canvas.width,canvas.height);
            polygon = [];
            drawPolygon();
        }
        img.src = ev.target.result;
    }
    reader.readAsDataURL(file);
});

document.getElementById('btnUpload').addEventListener('click', ()=> {
    const input = document.getElementById('imgFile');
    if (!input.files[0]) { alert('Select an image first'); return; }
    const fd = new FormData();
    fd.append('image', input.files[0]);
    fetch('/upload', {method:'POST', body: fd})
      .then(r=>r.json())
      .then(j=>{
        if (j.status === 'ok') alert('Uploaded. Image size: ' + j.width + 'x' + j.height);
      });
});

canvas.addEventListener('mousedown', function(e){
    let rect = canvas.getBoundingClientRect();
    let x = Math.round((e.clientX - rect.left));
    let y = Math.round((e.clientY - rect.top));
    if (dragMode) {
        // check if clicking near existing vertex
        for (let i=0;i<polygon.length;i++){
            let dx = polygon[i][0]-x, dy = polygon[i][1]-y;
            if (Math.hypot(dx,dy) < 8) { draggingIndex = i; return; }
        }
    } else {
        // add point
        polygon.push([x,y]);
        drawPolygon();
    }
});
canvas.addEventListener('mousemove', function(e){
    if (draggingIndex >= 0) {
        let rect = canvas.getBoundingClientRect();
        let x = Math.round((e.clientX - rect.left));
        let y = Math.round((e.clientY - rect.top));
        polygon[draggingIndex] = [x,y];
        drawPolygon();
    }
});
canvas.addEventListener('mouseup', function(e){
    draggingIndex = -1;
});
canvas.addEventListener('dblclick', function(e){
    // double click closes polygon if >=3 points
    if (polygon.length >= 3) {
        drawPolygon();
    }
});

function drawPolygon(){
    ctx.clearRect(0,0,canvas.width,canvas.height);
    if (img.src) ctx.drawImage(img,0,0,canvas.width,canvas.height);
    if (polygon.length === 0) return;
    ctx.fillStyle = 'rgba(255,0,0,0.20)';
    ctx.strokeStyle = 'red';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(polygon[0][0], polygon[0][1]);
    for (let i=1;i<polygon.length;i++) ctx.lineTo(polygon[i][0], polygon[i][1]);
    if (polygon.length >= 3) ctx.closePath();
    ctx.fill();
    ctx.stroke();
    // vertices
    ctx.fillStyle = 'yellow';
    for (let p of polygon) ctx.fillRect(p[0]-4,p[1]-4,8,8);
}

document.getElementById('btnClearROI').addEventListener('click', ()=>{
    polygon = [];
    drawPolygon();
});

// COUNT button - call process_model route (model inference)
document.getElementById('btnCount').addEventListener('click', async ()=>{
  if (!img.src) { alert('Load and upload image first'); return; }
  const payload = {
    rmin: parseFloat(document.getElementById('rmin').value),
    rmax: parseFloat(document.getElementById('rmax').value),
    sensitivity: parseFloat(document.getElementById('sens').value),
    polarity: document.getElementById('polarity').value,
    mode: document.getElementById('mode').value,
    polygon: polygon,
    canvasWidth: canvas.width,
    canvasHeight: canvas.height,
    area_thresh: parseInt(document.getElementById('area_thresh') ? document.getElementById('area_thresh').value : '50')
  };

  try {
    const resp = await fetch('/process_model', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    const j = await resp.json();
    // keep response for debugging
    window.__lastProcessResponse__ = j;
    console.log("process_model response:", j);

    // Set overlay image (prefer base64 from server)
    if (j.overlay_image && j.overlay_image.startsWith('data:image')) {
      document.getElementById('overlayImg').src = j.overlay_image;
    } else if (j.overlay_url) {
      document.getElementById('overlayImg').src = j.overlay_url;
    } else {
      // fallback: try server download endpoint (this will 404 if file missing)
      document.getElementById('overlayImg').src = '/download/overlay';
    }

    // show processed/proc image if provided
    if (j.proc_image) document.getElementById('procImg').src = j.proc_image;

    // update count safely
    const countEl = document.getElementById('detectedCount');
    if (typeof j.count !== 'undefined') countEl.innerText = j.count;
    else if (Array.isArray(j.centers)) countEl.innerText = j.centers.length;
    else countEl.innerText = '0';

    // store CSV text for client-side download fallback
    window.latestCSV = j.csv || null;

  } catch (err) {
    console.error('Error calling /process_model', err);
    alert('Processing failed — check server logs. See console for details.');
  }
});


// Save Overlay Button
document.getElementById('btnSaveOverlay').addEventListener('click', ()=> {
  const src = document.getElementById('overlayImg').src || '';
  if (src.startsWith('data:image')) {
    const a = document.createElement('a');
    a.href = src;
    a.download = 'overlay.png';
    document.body.appendChild(a);
    a.click();
    a.remove();
    return;
  }
  // fallback to server download endpoint
  window.location = '/download/overlay';
});

document.getElementById('btnExportCSV').addEventListener('click', ()=> {
  if (window.latestCSV) {
    const blob = new Blob([window.latestCSV], {type: 'text/csv'});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'detections.csv';
    document.body.appendChild(a);
    a.click();
    setTimeout(()=>{ URL.revokeObjectURL(url); a.remove(); }, 1000);
    return;
  }
  // fallback to server endpoint (works only if server saved CSV to disk)
  window.location = '/download/csv';
});


// Save CSV Button
document.getElementById('btnExportCSV').addEventListener('click', ()=> {
    if (window.latestCSV) {
        const blob = new Blob([window.latestCSV], {type:'text/csv'});
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'detections.csv';
        a.click();
        URL.revokeObjectURL(url);
        return;
    }
    window.location = '/download/csv';
});
