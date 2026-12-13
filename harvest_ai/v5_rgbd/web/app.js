'use strict';

const $ = id => document.getElementById(id);
const canvas = $('frame');
const ctx = canvas.getContext('2d');
const modes = [...document.querySelectorAll('[data-mode]')];
const labels = {
  l_fully_ripened: ['Chín hoàn toàn', '#ff9a91'],
  l_half_ripened: ['Chín một phần', '#ffd181'],
  l_green: ['Xanh', '#77efb3'],
};
const states = {
  STARTING: 'Đang khởi tạo', LIVE: 'Camera trực tiếp', STALLED: 'Đang chờ frame',
  DISCONNECTED: 'Mất kết nối camera', OPEN_ERROR: 'Mở camera thất bại',
  DEPTH_ERROR: 'Lỗi tính depth / XYZ', GRAB_ERROR: 'Lỗi thu frame',
  IDLE: 'Camera chưa kết nối', OPENING: 'Đang mở camera', STOPPING: 'Đang nhả camera', RELEASED: 'Worker đã giải phóng',
  USB_HIGH_SPEED: 'USB đang ở High-Speed', VIDEO_INTERFACE_MISSING: 'Thiếu giao diện video',
  CAMERA_BUSY: 'Camera đang được giữ', WORKER_TIMEOUT: 'Worker quá thời gian', WORKER_EXITED: 'Worker đã thoát',
  WORKER_START_ERROR: 'Không khởi động được worker', CAPTURE_PIPELINE_ERROR: 'Lỗi xử lý capture',
  RETRYING: 'Đang thử lại', ERROR: 'Lỗi pipeline', OFFLINE: 'Mất kết nối dashboard',
};
const reasons = {
  INSUFFICIENT_ALIGNED_PIXELS: 'Thiếu pixel hợp lệ hoặc hộp chồng lấn',
  DISPERSED_OR_COMPETING_DEPTH: 'Depth phân tán hoặc có nhiều lớp',
  ROI_TOO_FEW_ALIGNED_PIXELS: 'Số pixel depth/XYZ hợp lệ dưới 12',
  ROI_ALIGNED_FRACTION_LOW: 'Tỷ lệ pixel hợp lệ dưới 55%',
  DEPTH_MAD_HIGH: 'Độ phân tán depth vượt ngưỡng',
  NEAR_LAYER_MIX: 'Có lớp sâu gần hơn, có thể là vật che',
  FAR_LAYER_MIX: 'Có lớp sâu xa hơn, có thể là nền',
  CORE_SUPPORT_LOW: 'Vùng lõi có ít hơn 4 pixel hợp lệ',
  CORE_LAYER_DISAGREES: 'Vùng lõi thiếu đồng thuận với lớp sâu trội',
  PIXEL_DEPTH_INVALID: 'Depth thiếu hoặc ngoài cửa sổ đo',
  PIXEL_XYZ_UNALIGNED: 'XYZ thiếu hoặc không khớp pixel',
};
const dateFormatter = new Intl.DateTimeFormat('vi-VN', {
  timeZone: 'Asia/Ho_Chi_Minh', dateStyle: 'short', timeStyle: 'medium',
});
const distance = (v, digits = 3) => v == null ? '—' : v.toFixed(digits);
const fraction = v => Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : '—';
const state = {
  mode: 'yolo', current: null, paused: false, epoch: 0, token: '', selection: null, pixel: null,
  zoom: 1, yaw: 0, pitch: 0, cloudCenter: null, dragging: null, stream: null, holdPromise: null,
  rendered: [], renderFrameId: null,
};

class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function request(url, frameId = null, params = {}) {
  const response = await fetch(url, {...params, cache: 'no-store', signal: AbortSignal.timeout(4500)});
  if (!response.ok) {
    const failure = await response.json().catch(() => ({}));
    throw new HttpError(response.status, failure.error || `HTTP ${response.status}`);
  }
  if (frameId != null && response.headers.get('X-Frame-ID') !== frameId) throw new Error('Frame ID không khớp');
  return response;
}

function post(action, frameId, extra = {}) {
  return request(`/api/${action}`, frameId, {
    method: 'POST', headers: {'Content-Type': 'application/json', 'X-V5-Token': state.token},
    body: JSON.stringify({frame_id: frameId, session_id: window.cameraControl?.session(), ...extra}),
  });
}

const path = (id, asset) => `/api/frame/${encodeURIComponent(id)}/${asset}`;
const visualFor = mode => mode === 'cloud' ? 'cloud' : mode === 'depth' ? 'depth.png' : 'rgb.jpg';

async function loadFrame(frameId, mode, epoch) {
  if (state.current?.meta.frame_id === frameId && state.current?.asset === visualFor(mode)
      && !canvas.hidden) return;
  const previous = state.current;
  const asset = visualFor(mode);
  const [meta, payload] = await Promise.all([
    request(path(frameId, 'meta'), frameId).then(response => response.json()),
    request(path(frameId, asset), frameId).then(async response => {
      if (asset === 'cloud') return new Float32Array(await response.arrayBuffer());
      return createImageBitmap(await response.blob());
    }),
  ]);
  if (epoch !== state.epoch || mode !== state.mode) {
    payload.close?.();
    return;
  }
  const k = meta.camera.intrinsics;
  if (meta.frame_id !== frameId || meta.predictions.some(p => p.surface.frame_id !== frameId)
      || (meta.harvest && (meta.harvest.frame_id !== frameId || meta.harvest.timestamp_ns !== meta.timestamp_ns))
      || (asset === 'cloud' ? payload.length % 6 : payload.width !== k.width || payload.height !== k.height)) {
    payload.close?.();
    throw new Error('Dữ liệu RGB-D không cùng frame hoặc kích thước');
  }
  if (previous?.meta.frame_id !== frameId) {
    state.selection = null;
    state.pixel = null;
  }
  state.current?.payload.close?.();
  state.current = {meta, payload, asset};
  canvas.width = k.width;
  canvas.height = k.height;
  canvas.hidden = false;
  $('placeholder').hidden = true;
  $('legend').hidden = mode !== 'depth';
  $('cloud-guide').hidden = mode !== 'cloud';
  const meters = value => `${Number(value.toPrecision(5))} m`;
  $('near').textContent = `${meters(k.minimum_m)} · gần`;
  $('far').textContent = `${meters(k.maximum_m)} · xa`;
  canvas.classList.toggle('cloud', mode === 'cloud');
  renderCanvas();
  if (!state.paused && state.renderFrameId !== frameId) {
    const now = performance.now();
    state.rendered = state.rendered.filter(value => now-value < 2000);
    state.rendered.push(now);
    state.renderFrameId = frameId;
  }
  renderInspector();
  controls();
}

function controls() {
  const visible = Boolean(state.current && !canvas.hidden);
  for (const id of ['pause', 'snapshot', 'save']) $(id).disabled = !visible;
  $('pause').disabled = !visible && !state.paused;
  $('pause').textContent = state.paused ? 'Tiếp tục' : 'Tạm dừng';
  $('pause').setAttribute('aria-pressed', state.paused);
  window.v5Measure?.controls();
  window.v5Harvest?.controls();
  window.v62Live?.controls();
}

function showStatus(data) {
  state.stream = data;
  const status = $('status');
  const replay = data.state === 'LIVE' && data.source_kind !== 'ZED2_LIVE';
  status.textContent = replay ? 'Đang xem dữ liệu lưu' : states[data.state] || data.state;
  if (state.paused) status.textContent += ' · Đang xem frame giữ lại';
  status.title = data.detail || '';
  status.classList.toggle('live', data.state === 'LIVE' && !replay && !state.paused);
  status.classList.toggle('error', ['OFFLINE', 'ERROR', 'OPEN_ERROR', 'DEPTH_ERROR', 'GRAB_ERROR', 'DISCONNECTED'].includes(data.state));
  const usb = data.usb || {};
  const topology = {SUPERSPEED_PORT: 'cổng SuperSpeed', HIGH_SPEED_PORT: 'cổng High-Speed',
    VIDEO_NOT_ENUMERATED: usb.sensor_present ? 'chỉ thấy cảm biến' : 'thiếu video'};
  $('usb-info').textContent = `USB · ${usb.negotiated?.speed || topology[usb.topology] || 'chưa rõ'}`;
  $('usb-info').title = usb.zed_apps?.length ? `Ứng dụng ZED đang mở: ${usb.zed_apps.join(', ')}` : '';
  const resources = data.resources || {};
  const gpu = resources.gpus?.[0];
  $('gpu').textContent = gpu ? `${gpu.vram_used_mib} / ${gpu.vram_total_mib} MiB` : '—';
  $('gpu-name').textContent = gpu ? `${gpu.name} · ${distance(gpu.utilization_percent, 0)}%` : 'GPU chưa có số liệu';
  $('ram').textContent = resources.ram_total_mib
    ? `${(resources.ram_used_mib / 1024).toFixed(1)} / ${(resources.ram_total_mib / 1024).toFixed(1)} GiB · ${distance(resources.cpu_percent, 0)}%` : '—';
  $('errors').textContent = `Lỗi thu frame ${Object.values(data.errors || {}).reduce((a, b) => a + b, 0)}`;
  if (!state.current && data.state !== 'LIVE') {
    $('placeholder').querySelector('p').textContent = status.textContent;
    $('placeholder').querySelector('small').textContent = data.detail || 'Đang chờ dữ liệu RGB-D từ ZED 2.';
  }
  window.v5Measure?.controls();
  window.v5Harvest?.status(data);
  window.cameraControl?.status(data);
  window.depthSettings?.status(data);
}

function clearFrame() {
  state.current?.payload.close?.();
  state.current = state.selection = state.pixel = null;
  state.rendered = [];
  state.renderFrameId = null;
  window.v5Measure?.clearSelection();
  window.v5Harvest?.clear();
  canvas.hidden = $('legend').hidden = $('cloud-guide').hidden = true;
  $('placeholder').hidden = false;
  renderInspector();
  controls();
}

async function poll() {
  try {
    const status = await request('/api/status').then(response => response.json());
    state.token = status.token;
    if (status.camera_control && !status.latest && state.current) {
      state.paused = false;
      ++state.epoch;
      clearFrame();
    }
    if (!state.paused) {
      if (status.latest) {
        await loadFrame(status.latest, state.mode, state.epoch);
      } else if (state.current) {
        clearFrame();
      }
    }
    showStatus(status);
    const age = $('frame-age');
    if (age) {
      const stamp = state.current?.meta.captured_utc;
      age.textContent = stamp && status.source_kind === 'ZED2_LIVE'
        ? ` · Tuổi ${Math.max(0, Date.now()-Date.parse(stamp))} ms` : '';
    }
  } catch (error) {
    if (error.status !== 410) {
      if (!state.paused || state.stream?.camera_control) {
        state.paused = false;
        ++state.epoch;
        clearFrame();
      }
      showStatus({state: 'OFFLINE', detail: error.message});
    }
  } finally {
    setTimeout(poll, state.stream?.state === 'LIVE' && !state.paused && !document.hidden ? 35 : 200);
  }
}

async function freeze() {
  const id = state.current?.meta.frame_id;
  if (!id) return false;
  if (state.paused) return state.holdPromise || true;
  state.paused = true;
  const epoch = ++state.epoch;
  controls();
  const hold = post('hold', id).then(() => epoch === state.epoch && id === state.current?.meta.frame_id)
    .catch(error => {
      if (epoch === state.epoch) {
        state.paused = false;
        $('notice').textContent = error.message;
        controls();
      }
      return false;
    }).finally(() => { if (state.holdPromise === hold) state.holdPromise = null; });
  state.holdPromise = hold;
  return hold;
}

function renderInspector() {
  const meta = state.current?.meta;
  const list = $('detections');
  const selection = state.selection;
  list.replaceChildren();
  $('count').textContent = meta?.predictions.length ?? '—';
  $('identity').hidden = !meta?.predictions.length;
  if (!meta?.predictions.length) {
    const placeholder = document.createElement('p');
    placeholder.className = 'muted';
    placeholder.textContent = meta ? 'Không có hộp dự đoán trong frame.' : 'Chưa có dữ liệu';
    list.append(placeholder);
  }
  meta?.predictions.forEach((item, index) => {
    const button = document.createElement('button');
    button.className = 'detection';
    button.setAttribute('aria-pressed', selection === item);
    const label = document.createElement('span');
    label.textContent = `${index+1}. ${labels[item.class_name][0]}`;
    label.style.color = labels[item.class_name][1];
    const metrics = document.createElement('span');
    metrics.textContent = `${fraction(item.confidence)} · ${item.surface.xyz ? distance(item.surface.depth_m*1000, 0)+' mm' : 'Depth —'}`;
    button.append(label, metrics);
    button.onclick = () => selectDetection(item, meta.frame_id);
    list.append(button);
  });
  const elapsed = state.rendered.at(-1)-state.rendered[0];
  const renderFps = elapsed > 0 && !state.paused ? 1000*(state.rendered.length-1)/elapsed : null;
  $('fps').textContent = [meta?.metrics.capture_fps, meta?.metrics.pipeline_fps, renderFps].map(v => distance(v, 1)).join(' / ');
  $('camera-fps').textContent = `SDK ${distance(meta?.metrics.sdk_fps, 1)} FPS · Bỏ ${meta?.metrics.dropped_before_inference ?? '—'} frame`;
  $('latency').textContent = meta ? `${distance(meta.metrics.end_to_end_ms ?? meta.metrics.loop_ms, 1)} ms` : '—';
  $('inference').textContent = `Xử lý frame ${distance(meta?.metrics.inference_frame_ms, 1)} ms`;
  $('frame-label').textContent = meta ? `Frame ${meta.frame_id.split('-').at(-1)} · ${dateFormatter.format(new Date(meta.captured_utc))}` : 'Chưa có frame';
  $('frame-label').title = meta?.frame_id || '';
  $('camera-info').textContent = meta
    ? `${meta.camera.camera_model} · ${canvas.width} × ${canvas.height} · Depth hợp lệ ${fraction(meta.depth_quality.valid_fraction)}`
    : 'ZED 2 · ảnh trái rectified';
  const result = state.pixel || selection?.surface;
  $('detail-kind').textContent = result
    ? `${state.pixel ? 'Pixel RGB' : 'Điểm bề mặt'} · ${result.xyz ? 'Quan sát được' : 'DEPTH_INVALID'}`
    : 'Chọn một quả hoặc bấm trên ảnh để đo pixel.';
  const detail = $('detail');
  detail.hidden = !result;
  detail.replaceChildren();
  if (!result) return;
  const rows = [
    ['Pixel (u, v)', result.pixel?.join(', ') || '—'],
    ['Depth Z', result.depth_m == null ? '—' : `${distance(result.depth_m*1000, 1)} mm`],
    ['Khoảng cách 3D', result.range_m == null ? '—' : `${distance(result.range_m*1000, 1)} mm`],
    ['XYZ (mm)', result.xyz?.map(v => distance(v*1000, 1)).join(', ') || 'null'],
  ];
  if (selection && !state.pixel) {
    rows.push(['Pixel hợp lệ', fraction(result.valid_fraction)], ['Chồng lấn', fraction(result.overlap_fraction)],
      ['MAD depth', result.depth_mad_m == null ? '—' : `${distance(result.depth_mad_m * 1000, 1)} mm`],
      ['Lớp gần / xa', `${fraction(result.near_fraction)} / ${fraction(result.far_fraction)}`]);
    const roi = result.sampling_roi;
    if (roi) rows.push(['Tâm hộp (u, v)', roi.center_px.map(v => distance(v, 1)).join(', ')]);
    rows.push(['Tâm vật lý', 'Chưa xác định'],
      ['Z median ROI', result.depth_median_m == null ? '—' : `${distance(result.depth_median_m*1000, 1)} mm`],
      ['Cụm depth', result.depth_clusters?.count ?? '—']);
  }
  const codes = result.reason_codes?.length ? result.reason_codes : result.reason ? [result.reason] : [];
  if (codes.length) rows.push(['Lý do', codes.map(code => reasons[code] || code).join(' · ')]);
  for (const [key, value] of rows) {
    const dt = document.createElement('dt');
    const dd = document.createElement('dd');
    dt.textContent = key;
    dd.textContent = value;
    detail.append(dt, dd);
  }
}

async function selectDetection(item, frameId) {
  if (state.current?.meta.frame_id !== frameId || !await freeze()) return;
  if (state.current?.meta.frame_id !== frameId) return;
  state.selection = item;
  state.pixel = null;
  renderInspector();
  renderCanvas();
  window.v5Measure?.controls();
  window.v5Harvest?.controls();
}

function pointMarker(point) {
  if (!point) return;
  ctx.beginPath();
  ctx.arc(point[0]+.5, point[1]+.5, 6, 0, 2*Math.PI);
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 2;
  ctx.stroke();
}

function drawCloud(data) {
  const width = canvas.width, height = canvas.height;
  ctx.fillStyle = '#0c1013';
  ctx.fillRect(0, 0, width, height);
  if (!data.length) {
    ctx.fillStyle = '#c0d1d1';
    ctx.font = '20px Segoe UI';
    ctx.fillText('Frame không có điểm XYZ hợp lệ', 22, 38);
    drawCloudAxes();
    return;
  }
  if (!state.cloudCenter) {
    const z = [];
    for (let i = 2; i < data.length; i += 6) z.push(data[i]);
    z.sort((a, b) => a-b);
    state.cloudCenter = z[Math.floor(z.length/2)];
  }
  const center = state.cloudCenter;
  const cosY = Math.cos(state.yaw), sinY = Math.sin(state.yaw);
  const cosP = Math.cos(state.pitch), sinP = Math.sin(state.pitch);
  const camera = Math.max(center * 2, 1);
  const focal = width * .83 * state.zoom;
  const visible = [];
  for (let i = 0; i < data.length; i += 6) {
    const x = data[i], y = data[i+1], z = data[i+2]-center;
    const rx = x*cosY+z*sinY, rz = -x*sinY+z*cosY;
    const ry = y*cosP-rz*sinP, depth = camera+y*sinP+rz*cosP;
    if (depth <= .06) continue;
    const px = width/2 + focal*rx/depth, py = height/2 + focal*ry/depth;
    if (px >= 0 && px < width && py >= 0 && py < height) visible.push([depth, px, py, i]);
  }
  visible.sort((a, b) => b[0]-a[0]);
  for (const [depth, x, y, i] of visible) {
    ctx.fillStyle = `rgb(${data[i+3]},${data[i+4]},${data[i+5]})`;
    const size = Math.min(7, Math.max(1.5, 4*state.zoom*camera/depth));
    ctx.fillRect(x-size/2, y-size/2, size, size);
  }
  drawCloudAxes();
}

function drawCloudAxes() {
  const sx = canvas.width-60, sy = canvas.height-64, length = 32;
  const yaw = state.yaw, pitch = state.pitch;
  const axes = [['X', '#ff7777', Math.cos(yaw), Math.sin(yaw)*Math.sin(pitch)],
    ['Y', '#74e89d', 0, Math.cos(pitch)], ['Z', '#71bbff', Math.sin(yaw), -Math.cos(yaw)*Math.sin(pitch)]];
  ctx.font = '600 14px Segoe UI';
  ctx.lineWidth = 2;
  for (const [name, color, dx, dy] of axes) {
    const x = sx+length*dx, y = sy+length*dy;
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(x, y);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, 2*Math.PI);
    ctx.fill();
    ctx.fillText(name, x+5, y-4);
  }
}

function renderCanvas() {
  if (!state.current) return;
  const {payload, meta, asset} = state.current;
  if (asset !== visualFor(state.mode)) return;
  if (asset === 'cloud') {
    drawCloud(payload);
  } else {
    ctx.drawImage(payload, 0, 0);
    if (state.mode === 'v62') window.v62Live?.draw(ctx, meta);
    if (state.mode === 'yolo') {
      meta.predictions.forEach((item, index) => {
        const [x, y, right, bottom] = item.bbox_xyxy;
        const [label, color] = labels[item.class_name];
        ctx.lineWidth = item === state.selection ? 4 : 2;
        ctx.strokeStyle = color;
        ctx.strokeRect(x, y, right-x, bottom-y);
        const text = `${index+1} · ${label} · ${fraction(item.confidence)}`;
        ctx.font = '600 15px Segoe UI';
        const width = ctx.measureText(text).width+12;
        const tx = Math.min(x, canvas.width-width), ty = Math.max(0, y-21);
        ctx.fillStyle = color;
        ctx.fillRect(tx, ty, width, 21);
        ctx.fillStyle = '#131819';
        ctx.fillText(text, tx+6, ty+15);
      });
    }
    const roi = state.selection?.surface.sampling_roi;
    if (roi) {
      const [x, y] = roi.center_px;
      const [rx, ry] = roi.radii_px;
      ctx.save();
      ctx.beginPath();
      ctx.ellipse(x, y, rx, ry, 0, 0, Math.PI*2);
      ctx.clip();
      ctx.fillStyle = 'rgba(238, 107, 122, .28)';
      for (const other of meta.predictions) {
        if (other.prediction_id !== state.selection.prediction_id) {
          const [l, t, r, b] = other.bbox_xyxy;
          ctx.fillRect(l, t, r-l, b-t);
        }
      }
      ctx.restore();
      ctx.save();
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#9df9dd';
      ctx.setLineDash([6, 4]);
      for (const scale of [1, roi.core_radius_fraction]) {
        ctx.beginPath();
        ctx.ellipse(x, y, rx*scale, ry*scale, 0, 0, Math.PI*2);
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(x-6, y); ctx.lineTo(x+6, y);
      ctx.moveTo(x, y-6); ctx.lineTo(x, y+6);
      ctx.stroke();
      ctx.restore();
    }
    pointMarker(state.pixel?.pixel || state.selection?.surface.pixel);
    window.v5Measure?.draw(ctx, meta.frame_id);
    window.v5Harvest?.draw(ctx, meta);
  }
  fitCanvas();
}

function fitCanvas() {
  if (canvas.hidden) return;
  const box = $('scroll');
  const scale = Math.min(box.clientWidth/canvas.width, box.clientHeight/canvas.height);
  canvas.style.width = `${Math.floor(canvas.width*scale*(state.mode === 'cloud' ? 1 : state.zoom))}px`;
}

function viewportPixel(clientX, clientY, rect, width, height) {
  if (rect.width <= 0 || rect.height <= 0 || clientX < rect.left || clientY < rect.top
      || clientX >= rect.left+rect.width || clientY >= rect.top+rect.height) return null;
  return [
    Math.floor((clientX-rect.left)*width/rect.width),
    Math.floor((clientY-rect.top)*height/rect.height),
  ];
}

canvas.addEventListener('click', async event => {
  if (!state.current || state.mode === 'cloud') return;
  const coords = viewportPixel(event.clientX, event.clientY, canvas.getBoundingClientRect(), canvas.width, canvas.height);
  if (!coords) return;
  const meta = state.current.meta;
  if (!await freeze() || meta.frame_id !== state.current?.meta.frame_id) return;
  if (window.v62Live?.pick(coords, meta)) return;
  if (window.v5Harvest?.pick(coords, meta.frame_id)) return;
  if (window.v5Measure?.pick(coords, meta.frame_id)) return;
  if (state.mode === 'yolo' || state.mode === 'harvest') {
    const [u, v] = coords;
    const hits = meta.predictions.filter(({bbox_xyxy: [l, t, r, b]}) => l <= u+.5 && u+.5 < r && t <= v+.5 && v+.5 < b);
    if (hits.length === 1) {
      selectDetection(hits[0], meta.frame_id);
      return;
    }
  }
  try {
    const [u, v] = coords;
    const epoch = ++state.epoch;
    const response = await request(path(meta.frame_id, `pixel?u=${u}&v=${v}`), meta.frame_id);
    const pixel = await response.json();
    if (epoch !== state.epoch || state.current?.meta.frame_id !== pixel.frame_id) return;
    state.selection = null;
    state.pixel = pixel;
    renderInspector();
    renderCanvas();
  } catch (error) {
    $('notice').textContent = error.message;
  }
});

canvas.addEventListener('pointerdown', event => {
  if (state.mode !== 'cloud') {
    if (event.button === 0 && state.current) freeze();
    return;
  }
  state.dragging = [event.clientX, event.clientY];
  canvas.setPointerCapture(event.pointerId);
});
$('detections').addEventListener('pointerdown', event => {
  if (event.button === 0 && event.target.closest('.detection')) freeze();
});
canvas.addEventListener('pointermove', event => {
  if (state.mode !== 'cloud' || !state.dragging) return;
  state.yaw += (event.clientX-state.dragging[0])*.008;
  state.pitch += (event.clientY-state.dragging[1])*.008;
  state.dragging = [event.clientX, event.clientY];
  renderCanvas();
});
for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  canvas.addEventListener(name, () => { state.dragging = null; });
}

function zoom(scale) {
  state.zoom = Math.min(5, Math.max(state.mode === 'cloud' ? .35 : 1, state.zoom*scale));
  renderCanvas();
}
canvas.addEventListener('wheel', event => {
  if (state.mode !== 'cloud' && !event.ctrlKey) return;
  event.preventDefault();
  zoom(event.deltaY < 0 ? 1.18 : 1/1.18);
}, {passive: false});

for (const button of modes) button.onclick = async () => {
  const mode = button.dataset.mode;
  if (state.mode === mode) return;
  modes.forEach(other => other.setAttribute('aria-pressed', String(other === button)));
  state.mode = mode;
  window.v62Live?.modeChanged(mode);
  state.zoom = 1;
  const epoch = ++state.epoch;
  canvas.hidden = $('legend').hidden = $('cloud-guide').hidden = true;
  controls();
  if (state.paused && state.current) {
    try {
      await loadFrame(state.current.meta.frame_id, mode, epoch);
    } catch (error) {
      if (state.epoch !== epoch) return;
      $('notice').textContent = error.message;
      if (state.paused) {
        state.paused = false;
        ++state.epoch;
      }
      clearFrame();
    }
  }
};

$('pause').onclick = () => {
  if (state.paused) {
    state.paused = false;
    ++state.epoch;
    clearFrame();
  } else {
    freeze();
  }
};
$('full').onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await $('stage').requestFullscreen();
  } catch (error) {
    $('notice').textContent = error.message;
  }
};
$('zoom-in').onclick = () => zoom(1.25);
$('zoom-out').onclick = () => zoom(.8);
$('fit').onclick = () => {
  state.zoom = 1;
  state.yaw = state.pitch = 0;
  state.cloudCenter = null;
  renderCanvas();
};
$('snapshot').onclick = () => {
  if (!state.current || canvas.hidden) return;
  const file = `${state.current.meta.frame_id}-${state.mode}.png`;
  canvas.toBlob(blob => {
    if (!blob) return;
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = file;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 5000);
  }, 'image/png');
};
$('save').onclick = async () => {
  if (!state.current || !await freeze()) return;
  const id = state.current.meta.frame_id;
  $('save').disabled = true;
  try {
    const response = await post('save', id, {cloud: $('with-cloud').checked});
    const saved = await response.json();
    $('notice').textContent = `Đã lưu ${saved.directory}`;
  } catch (error) {
    $('notice').textContent = error.message;
  } finally {
    controls();
  }
};
new ResizeObserver(fitCanvas).observe($('scroll'));
controls();
poll();
