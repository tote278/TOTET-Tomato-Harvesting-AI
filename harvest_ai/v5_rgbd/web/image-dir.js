'use strict';

const el = id => document.getElementById(id);
const picker = el('image-select');
const preview = el('image-preview');
const download = el('image-export');
const modes = [...document.querySelectorAll('[data-image-view]')];
const selections = new Map();
const labels = {l_fully_ripened: 'Chín', l_half_ripened: 'Chín một phần', l_green: 'Xanh'};
const reasons = {
  NO_DEPTH_VALIDATION: 'Ảnh RGB chưa có đối chiếu depth.',
  NO_CONTINUOUS_CONTACT_BRANCH: 'Chưa thấy nhánh liên tục tiếp giáp quả.',
  ASSOCIATION_UNKNOWN: 'Chưa xác minh được nhánh thuộc quả này.',
  FRUIT_OCCLUSION_PROXY: 'Quả sát biên hoặc hộp chồng lấn.',
  MULTIPLE_COMPETING_PATHS: 'Có nhiều nhánh cạnh tranh.',
  RESEARCH_ROI_BUDGET: 'Vùng tìm nhánh vượt giới hạn xử lý.',
  SKELETON_BUDGET: 'Cấu trúc trong vùng quả quá phức tạp.',
  VEGETATION_MASK_TOO_DENSE: 'Vùng cây xanh quá dày để tách một nhánh.',
};
let catalog = null, active = null, view = 'overlay.png', task = null, objectUrl = null;

async function fetchAsset(url, signal, imageId) {
  const response = await fetch(url, {signal, cache: 'no-store'});
  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.error || `HTTP ${response.status}`);
  }
  if (imageId && response.headers.get('X-Frame-ID') !== imageId) throw new Error('ID ảnh không khớp');
  return response;
}

function controls() {
  el('image-prev').disabled = picker.selectedIndex <= 0;
  el('image-next').disabled = picker.selectedIndex < 0 || picker.selectedIndex >= picker.options.length-1;
  for (const button of modes) {
    button.disabled = !active;
    button.setAttribute('aria-pressed', String(button.dataset.imageView === view));
  }
}

function rows(meta, review) {
  const chosen = review.selected_fruit?.prediction_id;
  const list = el('image-fruits');
  list.replaceChildren();
  if (!meta.predictions.length) list.textContent = 'Chưa có dự đoán quả.';
  for (const item of meta.predictions) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'image-fruit';
    button.disabled = !catalog.harvest || item.class_name !== 'l_fully_ripened';
    button.setAttribute('aria-pressed', String(item.prediction_id === chosen));
    const name = document.createElement('span');
    name.textContent = labels[item.class_name];
    const score = document.createElement('span');
    score.className = 'muted';
    score.textContent = `${(100*item.confidence).toFixed(1)}%`;
    button.append(name, score);
    button.onclick = () => show(meta.image_id, item.prediction_id, 'overlay.png');
    list.append(button);
  }
  el('image-review').hidden = !chosen;
  el('image-selected').textContent = chosen ? `${chosen} · ${review.status}` : '';
  el('image-branch').textContent = `${review.branches.length} nhánh 2D · liên kết chưa xác minh`;
  el('image-reasons').replaceChildren(...review.reason_codes.map(code => {
    const item = document.createElement('li');
    item.textContent = reasons[code] || code;
    return item;
  }));
  el('image-structure-count').textContent = `${meta.structure_boxes.length} hộp cấu trúc`;
}

async function show(image, selected = selections.get(image) ?? null, mode = view) {
  task?.abort();
  task = new AbortController();
  const {signal} = task;
  view = mode;
  const base = `/api/images/${encodeURIComponent(image)}`;
  const query = selected ? `?selected=${encodeURIComponent(selected)}` : '';
  const cached = active?.meta.image_id === image ? active.meta : null;
  active = null;
  preview.hidden = download.hidden = el('image-review').hidden = true;
  el('image-fruits').replaceChildren();
  el('image-structure-count').textContent = '';
  el('image-dimensions').textContent = '';
  el('image-notice').textContent = '';
  const placeholder = el('image-placeholder');
  placeholder.hidden = false;
  placeholder.textContent = 'Đang đọc ảnh và chạy model…';
  controls();
  try {
    const [meta, review, imageBytes] = await Promise.all([
      cached || fetchAsset(`${base}/predictions`, signal, image).then(r => r.json()),
      fetchAsset(`${base}/review${query}`, signal, image).then(r => r.json()),
      fetchAsset(`${base}/${mode}${mode === 'original' ? '' : query}`, signal, image).then(r => r.blob()),
    ]);
    if (signal.aborted) return;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(imageBytes);
    preview.src = objectUrl;
    await preview.decode();
    if (signal.aborted) return;
    if (preview.naturalWidth !== meta.width || preview.naturalHeight !== meta.height) throw new Error('Kích thước ảnh không khớp');
    active = {meta, review};
    if (selected) selections.set(image, selected);
    else selections.delete(image);
    preview.alt = `${meta.name} · ${mode === 'original' ? 'ảnh gốc' : 'overlay'}`;
    preview.classList.toggle('selectable', catalog.harvest && mode === 'overlay.png');
    preview.hidden = false;
    placeholder.hidden = true;
    el('image-dimensions').textContent = `${meta.width} × ${meta.height} px · ${meta.name}`;
    download.href = `${base}/export.zip${query}`;
    download.download = `${image}-research.zip`;
    download.hidden = false;
    rows(meta, review);
    controls();
  } catch (error) {
    if (!signal.aborted) placeholder.textContent = error.message;
  }
}

preview.addEventListener('click', event => {
  if (!active || !catalog.harvest || view !== 'overlay.png') return;
  const {meta} = active;
  const rect = preview.getBoundingClientRect();
  const u = (event.clientX-rect.left)*meta.width/rect.width;
  const v = (event.clientY-rect.top)*meta.height/rect.height;
  const hits = meta.predictions.filter(item => {
    const [l,t,r,b] = item.bbox_xyxy;
    return item.class_name === 'l_fully_ripened' && u >= l && u < r && v >= t && v < b;
  });
  if (hits.length === 1) show(meta.image_id, hits[0].prediction_id, 'overlay.png');
  else if (hits.length > 1) el('image-notice').textContent = 'Hộp chồng lấn. Hãy chọn quả từ danh sách.';
});

picker.onchange = () => show(picker.value);
el('image-prev').onclick = () => { picker.selectedIndex -= 1; show(picker.value); };
el('image-next').onclick = () => { picker.selectedIndex += 1; show(picker.value); };
el('image-clear').onclick = () => show(picker.value, null);
for (const button of modes) button.onclick = () => show(picker.value, undefined, button.dataset.imageView);

fetchAsset('/api/images').then(r => r.json()).then(data => {
  catalog = data;
  picker.replaceChildren(...catalog.images.map(({image_id, name}) => new Option(name, image_id)));
  picker.disabled = false;
  el('image-help').textContent = catalog.harvest ? 'Chọn một quả dự đoán chín để tìm nhánh 2D.' : 'Bật --harvest để chọn quả và xem cấu trúc.';
  el('image-structure').hidden = !catalog.harvest;
  return show(picker.value);
}).catch(error => { el('image-placeholder').textContent = error.message; });
