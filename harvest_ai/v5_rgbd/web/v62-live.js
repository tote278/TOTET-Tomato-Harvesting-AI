'use strict';

(() => {
  const button = document.querySelector('[data-mode="v62"]');
  const el = name => $('v62-' + name);
  const live = {enabled: false, busy: false, generation: null, episode: null, timer: null,
    requestId: null, report: null, bitmaps: {}, listFrame: null, metricsFrame: null, streamTimes: []};
  const ripe = 'l_fully_ripened';
  const frame = () => state.current?.meta;
  const text = (id, value) => { el(id).textContent = value; };

  function cloudPlot(cloud) {
    const view = el('cloud'), pen = view.getContext('2d');
    pen.clearRect(0, 0, view.width, view.height);
    if (!cloud?.points.length) return;
    const skeleton = cloud.skeleton.filter(Boolean);
    const points = [...cloud.points, ...skeleton];
    const xs = points.map(point => point[0]), zs = points.map(point => point[2]);
    const x = Math.min(...xs), z = Math.min(...zs);
    const scale = Math.min((view.width-20)/Math.max(.001, Math.max(...xs)-x),
      (view.height-20)/Math.max(.001, Math.max(...zs)-z));
    for (const [rows, color, size] of [[cloud.points, '#98b6cb', 2], [skeleton, '#75f49b', 4]]) {
      pen.fillStyle = color;
      for (const row of rows) pen.fillRect(10+(row[0]-x)*scale, 10+(row[2]-z)*scale, size, size);
    }
  }

  function clearReport() {
    live.report = null;
    live.bitmaps = {};
    el('overlay').replaceChildren();
    el('crop').hidden = true;
    text('model-summary', '');
    cloudPlot();
  }

  function controls() {
    button.hidden = !state.stream?.v62_enabled && state.mode !== 'v62';
    el('panel').hidden = state.mode !== 'v62';
    if (el('panel').hidden) return;
    if (live.enabled && Number.isInteger(state.stream?.frame_generation)
        && state.stream.frame_generation !== live.generation) {
      live.enabled = false;
      live.episode = null;
      clearReport();
      clearTimeout(live.timer);
      live.requestId = null;
      live.streamTimes = [];
      text('status', 'Phiên camera đã đổi. Bật lại V6.2 để nghiên cứu tiếp.');
    }
    const meta = frame(), frozen = state.paused && meta;
    const replay = state.stream?.source_kind !== 'ZED2_LIVE';
    if (live.enabled && !replay && !state.paused && meta?.frame_id !== live.metricsFrame) {
      const elapsed = meta?.metrics.end_to_end_ms;
      live.metricsFrame = meta?.frame_id;
      if (Number.isFinite(elapsed)) {
        live.streamTimes.push(elapsed);
        if (live.streamTimes.length > 60) live.streamTimes.shift();
        const sorted = [...live.streamTimes].sort((a,b) => a-b);
        const p = q => sorted[Math.ceil(q*sorted.length)-1].toFixed(1);
        text('stream-timing', 'Pipeline live P50/P95 ' + p(.5) + '/' + p(.95) + ' ms · ' + sorted.length + ' frame');
      }
    }
    const usable = Boolean(frozen && (replay || meta.right_timestamp_ns === meta.timestamp_ns));
    const blocked = live.busy || !live.enabled;
    const freezeKey = frozen ? meta.frame_id : null;
    if (freezeKey !== live.listFrame) {
      live.listFrame = freezeKey;
      clearReport();
      const choices = frozen ? meta.predictions.filter(row => row.class_name === ripe) : [];
      el('fruit').replaceChildren(new Option(choices.length ? 'Chọn một quả' : 'Chưa chọn được quả chín', ''),
        ...choices.map(row => new Option(row.prediction_id.split('-').at(-1) +
          ' · ' + (row.confidence*100).toFixed(0) + '%', row.prediction_id)));
    }
    const selected = Boolean(el('fruit').value);
    el('toggle').textContent = live.enabled ? 'Tắt nghiên cứu stereo' : 'Bật nghiên cứu stereo';
    el('toggle').disabled = live.busy || Boolean(state.stream?.camera_control && !window.cameraControl?.session());
    el('freeze').disabled = blocked || !meta || (!replay && !state.stream?.v62_stereo_ready && !state.paused);
    el('freeze').textContent = state.paused ? 'Tiếp tục lấy frame' : 'Giữ frame này';
    el('fruit').disabled = blocked || !usable;
    el('preview').disabled = blocked || !usable || !selected;
    el('lock').disabled = blocked || !usable || !selected || Boolean(live.episode);
    el('context').disabled = blocked || !usable || Boolean(live.episode);
    el('episode').hidden = !live.episode;
    el('scene').disabled = Boolean(live.episode) || live.busy || replay;
    el('slot').disabled = live.busy || el('scene').value !== 'REAL_FRUIT_OPERATOR_DECLARED' || replay;
    el('mode').disabled = live.busy;
    el('request').disabled = blocked || !live.episode || live.episode.stage === 'STOP';
    el('observe').disabled = blocked || !usable || !live.episode?.request_id
      || live.episode.view_history.some(view => view.frame_id === meta?.frame_id);
    for (const name of ['release', 'save']) el(name).disabled = blocked || !live.episode;
  }

  async function api(action, values = {}) {
    const response = await fetch('/api/v62', {
      method: 'POST', cache: 'no-store', signal: AbortSignal.timeout(45000),
      headers: {'Content-Type': 'application/json', 'X-V5-Token': state.token},
      body: JSON.stringify({action, session_id: window.cameraControl?.session() || 'v62-replay', ...values}),
    });
    const answer = await response.json();
    if (!response.ok) throw new Error(answer.error || 'HTTP ' + response.status);
    return answer;
  }

  function updateEpisode(answer) {
    live.episode = answer.episode || null;
    const episode = live.episode;
    if (episode) {
      text('target', ['Quả đã khóa ' + episode.target_id, episode.stage, ...episode.reason_codes].join(' · '));
      el('history').replaceChildren(...episode.view_history.map(view => {
        const item = document.createElement('li');
        item.textContent = [view.frame_id, view.status, view.identity_status, view.reviewer,
          view.identity_note, ...(view.reasons || [])].filter(Boolean).join(' · ');
        return item;
      }));
    }
    const requestId = episode?.request_id || null;
    if (live.requestId !== requestId) {
      clearTimeout(live.timer);
      live.requestId = requestId;
      if (requestId) live.timer = setTimeout(async function checkDeadline() {
        if (!live.enabled || live.requestId !== requestId) return;
        if (live.busy) live.timer = setTimeout(checkDeadline, 220);
        else await perform('poll');
      }, 10300);
    }
    text('directory', answer.context_directory || answer.directory || '');
  }

  function updateModel() {
    const report = live.report, model = report?.models[el('overlay').value];
    const study = report?.adaptive_v63;
    if (!model) {
      if (study) text('model-summary', [study.outcome.status, ...study.outcome.reason_codes].join(' · '));
      renderCanvas();
      return;
    }
    const step = study?.history.findLast(row => row.model === el('overlay').value);
    const stem = Object.values(model.diagnostic.instances).filter(item => item.label === 'pedicel');
    const sizes = stem.map(({bbox_xyxy: [x, y, r, b], components}) => [r-x, b-y].join('×') + ' px · ' + components + ' phần');
    const paths = model.diagnostic.attachment_candidates.map(pair => pair.join('→'));
    const t = report.timing;
    const why = model.fusion.reason_codes;
    const guide = why.includes('PEDICEL_TOUCHES_ROI_EDGE') || stem.some(item => item.at_input_edge)
      ? 'Lấy thêm bối cảnh quanh đài và đầu xa của cuống.'
      : paths.length > 1 ? 'Đổi góc sang bên để tách các đường nối đang chồng nhau.'
      : 'Quan sát xiên để thấy chỗ tiếp giáp đài và hai phía cuống.';
    text('model-summary', [
      report.data_kind + ' · ' + model.input_kind,
      'Danh tính · ' + (report.identity_scope || 'FRAME_LOCAL_REVIEW_CANDIDATE'),
      'Quả ' + report.fruit_wh_px.map(Math.round).join('×') + ' px · Cuống ' + (sizes.join(', ') || 'chưa có mask'),
      [model.fusion.status, ...model.fusion.reason_codes].join(' · '),
      paths.length ? 'Ứng viên đài–cuống ' + paths.join(', ') : 'Chưa có đường nối đài–cuống',
      model.fusion.status === 'REOBSERVE' ? guide : '',
      'V6 P50/P95 ' + t.p50_ms.toFixed(1) + '/' + t.p95_ms.toFixed(1) + ' ms · ' + t.samples + ' mẫu',
      report.cnn_control ? 'CNN đối chứng ' + report.cnn_control.class_name : '',
      study ? ['V6.3', study.outcome.status, ...study.outcome.reason_codes,
        study.expansions + ' lượt mở ROI', study.elapsed_ms.toFixed(1) + ' ms', study.fallback_disposition].join(' · ') : '',
      step ? ['Cùng mask · V6.2', step.legacy.status, 'V6.3', step.trace.status,
        ...step.trace.reason_codes].join(' · ') : '',
      'Cloud X–Z · ' + model.cloud.status + ' · ' + model.cloud.points.length + ' điểm',
    ].filter(Boolean).join('\n'));
    cloudPlot(model.cloud);
    renderCanvas();
  }

  async function loadReport(report) {
    if (report.frame_id !== frame()?.frame_id || report.timestamp_ns !== frame()?.timestamp_ns) return;
    const keys = Object.keys(report.models);
    const bitmaps = {};
    await Promise.all(keys.map(async key => {
      bitmaps[key] = await Promise.all(Object.entries(report.models[key].layers).map(async ([id, item]) => {
        const img = new Image();
        img.src = 'data:image/png;base64,' + item.png;
        await img.decode();
        return [id, img];
      }));
    }));
    if (report.frame_id !== frame()?.frame_id) return;
    const selectedModel = el('overlay').value;
    live.report = report;
    live.bitmaps = bitmaps;
    el('overlay').replaceChildren(...keys.map(key => new Option(report.models[key].checkpoint.label, key)));
    if (report.adaptive_v63?.selected_model) el('overlay').value = report.adaptive_v63.selected_model;
    else if (keys.includes(selectedModel)) el('overlay').value = selectedModel;
    updateModel();
  }

  function resume() {
    if (state.paused) {
      clearReport();
      $('pause').click();
    }
  }

  async function perform(action, values = {}) {
    if (live.busy) return;
    live.busy = true;
    controls();
    try {
      const generation = state.stream?.frame_generation;
      const answer = await api(action, values);
      if (state.stream?.frame_generation !== generation && action !== 'disable') return;
      if (action === 'enable') {
        if (state.mode !== 'v62') {
          await api('disable');
          return;
        }
        live.enabled = true;
        live.generation = generation;
        el('slot').replaceChildren(new Option('Ngoài pilot', ''),
          ...answer.pilot_slots.map(row => new Option(row.capture_id, row.capture_id)));
      }
      if (action === 'disable') {
        live.enabled = false;
        live.streamTimes = [];
        text('stream-timing', '');
        clearReport();
      }
      updateEpisode(answer);
      if (answer.report) await loadReport(answer.report);
      if (action === 'request' || action === 'release') resume();
      if (action === 'observe') {
        el('ripe').checked = false;
        el('identity').value = 'UNKNOWN';
        el('note').value = '';
      }
      if (['observe', 'lock', 'context'].includes(action)) el('slot').value = '';
      text('status', answer.episode?.request_id
        ? 'Di chuyển camera bằng tay sang góc xiên thấy đài và cuống. Giữ frame mới và ghi nhận trong lượt V2 đang mở.'
        : action === 'enable' ? 'Giữ frame stereo mới rồi chọn quả cần quan sát.'
        : action === 'save' ? 'Đã ghi tổng kết vào thư mục episode.'
        : action === 'poll' ? 'Lượt quan sát đã hết thời gian.' : '');
    } catch (error) {
      text('status', error.message);
    } finally {
      live.busy = false;
      controls();
      if (state.mode !== 'v62' && live.enabled && action !== 'disable') perform('disable');
    }
  }

  function selection() {
    return {frame_id: frame()?.frame_id, prediction_id: el('fruit').value || null, mode: el('mode').value,
      scene: el('scene').value, pilot_slot: el('slot').disabled ? null : el('slot').value || null};
  }

  el('toggle').onclick = () => perform(live.enabled ? 'disable' : 'enable');
  el('freeze').onclick = () => { if (state.paused) resume(); else freeze(); };
  for (const id of ['fruit', 'scene', 'mode']) el(id).onchange = () => { clearReport(); controls(); renderCanvas(); };
  el('overlay').onchange = updateModel;
  el('wur').onchange = renderCanvas;
  for (const action of ['preview', 'context', 'lock']) el(action).onclick = () => perform(action, selection());
  for (const action of ['request', 'save', 'release']) el(action).onclick = () => perform(action);
  el('observe').onclick = () => perform('observe', {...selection(),
    request_id: live.episode?.request_id, view_kind: el('view').value,
    identity: el('identity').value, reviewer: el('reviewer').value,
    note: el('note').value, ripe: el('ripe').checked});

  window.v62Live = {
    controls,
    modeChanged(mode) {
      if (mode !== 'v62' && live.enabled && !live.busy) perform('disable');
      controls();
    },
    pick([u, v], meta) {
      if (state.mode !== 'v62' || !live.enabled) return false;
      const hits = meta.predictions.filter(({bbox_xyxy: [l, t, r, b], class_name}) =>
        class_name === ripe && l <= u && u < r && t <= v && v < b);
      if (hits.length === 1) {
        el('fruit').value = hits[0].prediction_id;
        el('fruit').onchange();
      } else text('status', 'Chọn đúng một quả chín từ danh sách của frame đã giữ.');
      return true;
    },
    draw(pen, meta) {
      const report = live.report?.frame_id === meta.frame_id ? live.report : null;
      const key = el('overlay').value, model = report?.models[key];
      if (model) {
        for (const [id, img] of live.bitmaps[key] || []) {
          const item = model.layers[id];
          pen.drawImage(img, ...item.bbox_xyxy.slice(0, 2));
          pen.fillStyle = '#b5ffd4';
          for (const [x, y] of item.skeleton_xy || []) pen.fillRect(x, y, 1.5, 1.5);
          pen.fillStyle = '#ffe189';
          for (const [x, y] of item.visible_ends_xy || []) pen.fillRect(x-2, y-2, 4, 4);
        }
      }
      pen.save();
      if (report && !report.adaptive_v63) {
        const [l, t, r, b] = report.roi;
        pen.strokeStyle = '#6cd9ff';
        pen.setLineDash([6, 4]);
        pen.strokeRect(l, t, r-l, b-t);
        pen.setLineDash([]);
      }
      if (report && el('wur').checked) {
        pen.strokeStyle = '#a8a2ff';
        pen.fillStyle = '#d6d1ff';
        for (const item of report.wur_context) {
          const [x, y, right, bottom] = item.bbox_xyxy;
          pen.strokeRect(x, y, right-x, bottom-y);
          pen.fillText('WUR · ' + item.class_name, x, Math.max(10, y-4));
        }
      }
      for (const row of meta.predictions.filter(p => p.class_name === ripe)) {
        const [l, t, r, b] = row.bbox_xyxy;
        const selected = row.prediction_id === el('fruit').value;
        pen.strokeStyle = selected ? '#ffe094' : '#ff9a91';
        pen.lineWidth = selected ? 3 : 1.5;
        pen.strokeRect(l, t, r-l, b-t);
      }
      const trace = model?.fusion.trace, path = trace?.centerline_xy || [];
      if (report?.adaptive_v63) {
        window.drawAdaptiveEvidence(pen, report.adaptive_v63, key, 2);
      } else if (path.length > 1) {
        pen.fillStyle = '#f9e173';
        for (const [x, y] of [path[0], path.at(-1), trace.attachment_xy].filter(Boolean)) {
          pen.beginPath(); pen.arc(x, y, 4, 0, 2*Math.PI); pen.fill();
        }
      }
      pen.restore();
      const crop = el('crop');
      crop.hidden = !report;
      if (report) {
        const [l, t, r, b] = report.roi;
        crop.height = Math.max(1, Math.round(crop.width*(b-t)/(r-l)));
        crop.getContext('2d').drawImage(canvas, l, t, r-l, b-t, 0, 0, crop.width, crop.height);
      }
    },
  };
})();
