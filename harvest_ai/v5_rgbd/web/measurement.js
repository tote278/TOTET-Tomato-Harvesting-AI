'use strict';

(() => {
  const m = {selection: null, frameId: null, corner: null, armed: false, series: null, busy: false, watchUntil: 0};
  const mode = () => $('measure-mode').value;
  const message = value => { $('measure-status').textContent = value; };
  const rectLabel = coords => coords.join(', ');
  const mm = value => value == null ? '—' : `${distance(value, 1)} mm`;

  function clearSelection() {
    m.selection = m.frameId = m.corner = null;
    m.armed = false;
    $('measure-selection').textContent = 'Chưa chọn vùng đo.';
  }

  function controls() {
    const fruit = mode() === 'fruit';
    const frameId = state.current?.meta.frame_id;
    const live = state.stream?.state === 'LIVE' && state.stream.source_kind === 'ZED2_LIVE';
    const selected = fruit ? Boolean(state.selection) : frameId === m.frameId && m.selection !== null;
    const collecting = m.series?.state === 'COLLECTING';
    $('measure-pick').disabled = fruit || !frameId || state.mode === 'cloud' || m.busy || collecting;
    $('measure-start').disabled = !live || !selected || m.busy || collecting;
    $('measure-reference').hidden = fruit;
    $('reference-z').required = $('reference-u').required = !fruit;
    if (fruit) $('measure-selection').textContent = selected
      ? `Hộp nguồn (${state.selection.bbox_xyxy.map(v => v.toFixed(1)).join(', ')}). Danh tính xuyên frame chưa xác minh.`
      : 'Chọn một hộp YOLO trên frame.';
  }

  function pick(coords, frameId) {
    if (!m.armed) return false;
    if (frameId !== m.frameId) {
      m.corner = null;
      m.frameId = frameId;
    }
    if (mode() === 'pixel') {
      m.selection = coords;
      m.armed = false;
    } else if (m.corner === null) {
      m.corner = coords;
      $('measure-selection').textContent = 'Bấm góc đối diện của ROI.';
      renderCanvas();
      return true;
    } else {
      const [x1, y1] = m.corner, [x2, y2] = coords;
      m.selection = [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2)+1, Math.max(y1, y2)+1];
      const [l, t, r, b] = m.selection;
      if ((r-l)*(b-t) < 12 || (r-l)*(b-t) > 65536) {
        m.selection = m.corner = null;
        $('measure-selection').textContent = 'Chọn lại ROI từ 12 đến 65.536 pixel.';
        renderCanvas();
        return true;
      }
      m.armed = false;
    }
    $('measure-selection').textContent = `Pixel nguồn (${rectLabel(m.selection)}) · Frame ${frameId.split('-').at(-1)}`;
    renderCanvas();
    controls();
    return true;
  }

  function draw(context, frameId) {
    if (m.frameId !== frameId || mode() === 'fruit') return;
    if (m.selection?.length === 4) {
      const [l, t, r, b] = m.selection;
      context.save();
      context.strokeStyle = '#a5e6ff';
      context.lineWidth = 2;
      context.setLineDash([5, 4]);
      context.strokeRect(l, t, r-l, b-t);
      context.restore();
    } else {
      pointMarker(m.selection || m.corner);
    }
  }

  function row(list, key, value) {
    const dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = key;
    dd.textContent = value;
    list.append(dt, dd);
  }

  function plot(report) {
    const element = $('measure-chart'), graph = element.getContext('2d');
    const observed = report.observations;
    const series = observed.map(item => item.xyz_mm?.[2] ?? null);
    const z = series.filter(value => value !== null);
    element.hidden = !z.length;
    if (!z.length) return;
    const reference = report.config.reference_z_mm;
    const uncertainty = report.config.uncertainty_mm;
    const limits = reference === null ? z : [...z, reference-uncertainty, reference+uncertainty];
    const pad = Math.max(1, (Math.max(...limits)-Math.min(...limits))*.08);
    const min = Math.min(...limits)-pad, max = Math.max(...limits)+pad;
    const width = element.width, height = element.height;
    const elapsed = observed.map(r => Number(BigInt(r.timestamp_ns)-BigInt(observed[0].timestamp_ns))/1e9);
    const seconds = Math.max(elapsed.at(-1), .001);
    const x = i => 64+(width-82)*elapsed[i]/seconds;
    const y = value => (height-27)-(height-48)*(value-min)/(max-min);
    graph.fillStyle = '#101417';
    graph.fillRect(0, 0, width, height);
    if (reference !== null) {
      graph.fillStyle = '#293847';
      graph.fillRect(64, y(reference+uncertainty), width-82, y(reference-uncertainty)-y(reference+uncertainty));
    }
    graph.font = '14px Segoe UI';
    graph.fillStyle = '#becad1';
    graph.fillText(`${max.toFixed(1)}`, 4, 24);
    graph.fillText(`${min.toFixed(1)}`, 4, height-25);
    graph.fillText('Z (mm)', 64, 15);
    graph.fillText('0 s', 64, height-6);
    graph.fillText(`${elapsed.at(-1).toFixed(2)} s`, width-66, height-6);
    graph.strokeStyle = '#72efb9';
    graph.fillStyle = '#72efb9';
    graph.lineWidth = 2;
    let connected = false;
    graph.beginPath();
    series.forEach((value, i) => {
      if (value === null) { connected = false; return; }
      if (connected) graph.lineTo(x(i), y(value)); else graph.moveTo(x(i), y(value));
      graph.fillRect(x(i)-2, y(value)-2, 4, 4);
      connected = true;
    });
    graph.stroke();
  }

  function render(report) {
    m.series = report;
    const {summary: s, config, state: seriesState} = report;
    const status = {COLLECTING: 'Đang thu', COMPLETE: 'Đã hoàn tất', INTERRUPTED: 'Đã dừng'};
    const last = report.observations.at(-1);
    message(`${status[seriesState]} · ${s.observed_frames}/${config.frames} frame${report.reason ? ' · '+report.reason : ''}`);
    const list = $('measure-stats');
    list.hidden = !s.observed_frames;
    list.replaceChildren();
    if (s.observed_frames) {
      row(list, 'Frame hợp lệ', fraction(s.valid_frame_fraction));
      row(list, 'Depth hợp lệ TB', fraction(s.mean_roi_valid_fraction));
      row(list, 'XYZ gần nhất (mm)', last?.xyz_mm?.map(v => distance(v, 1)).join(', ') || 'null');
      if (last?.reason_codes?.length) row(list, 'Frame gần nhất', last.reason_codes.map(code => reasons[code] || code).join(' · '));
      row(list, 'Z trung bình', mm(s.z_mm?.mean));
      row(list, 'Z median', mm(s.z_mm?.median));
      row(list, 'Độ lệch chuẩn Z', mm(s.z_mm?.sample_std));
      row(list, 'Khoảng cách 3D TB', mm(s.range_mm?.mean));
      if (config.reference_z_mm !== null) {
        row(list, 'Z tham chiếu', `${mm(config.reference_z_mm)} ± ${mm(config.uncertainty_mm)}`);
        row(list, 'Sai số tuyệt đối TB', mm(s.mean_absolute_error_mm));
      }
    }
    $('measure-export').hidden = seriesState === 'COLLECTING' || !s.observed_frames;
    plot(report);
    controls();
  }

  async function watch(id) {
    if (m.series?.series_id !== id || m.series.state !== 'COLLECTING') return;
    try {
      const response = await request(`/api/measure/${encodeURIComponent(id)}`);
      render(await response.json());
    } catch (error) {
      message(error.message);
      if (error.status === 410 || performance.now() > m.watchUntil) { m.series = null; controls(); return; }
    }
    if (m.series?.state === 'COLLECTING') setTimeout(() => watch(id), 350);
  }

  $('measure-mode').onchange = () => { clearSelection(); controls(); renderCanvas(); };
  $('measure-pick').onclick = async () => {
    clearSelection();
    if (!await freeze()) return;
    m.armed = true;
    m.frameId = state.current?.meta.frame_id;
    $('measure-selection').textContent = mode() === 'roi' ? 'Bấm hai góc đối diện trong ảnh.' : 'Bấm một pixel trong ảnh.';
    controls();
    renderCanvas();
  };
  $('measurement-form').onsubmit = async event => {
    event.preventDefault();
    const fruit = mode() === 'fruit';
    const frameId = state.current?.meta.frame_id;
    const selection = fruit ? state.selection?.bbox_xyxy : m.selection;
    if (!frameId || !selection || (!fruit && frameId !== m.frameId)) return;
    m.busy = true;
    $('measure-folder').textContent = '';
    controls();
    try {
      const response = await post('measure', frameId, {
        target: fruit ? 'fruit' : 'reference', selection,
        frames: $('measure-frames').valueAsNumber,
        reference_z_mm: fruit ? null : $('reference-z').valueAsNumber,
        uncertainty_mm: fruit ? null : $('reference-u').valueAsNumber,
        stationary: $('measure-stationary').checked,
      });
      const report = await response.json();
      render(report);
      m.watchUntil = performance.now()+35000;
      watch(report.series_id);
    } catch (error) {
      message(error.message);
    } finally {
      m.busy = false;
      controls();
    }
  };
  $('measure-save').onclick = async () => {
    const id = m.series?.series_id;
    if (!id) return;
    $('measure-save').disabled = true;
    try {
      const response = await post('measure/export', null, {series_id: id});
      const data = await response.json();
      $('measure-folder').textContent = `Đã lưu ${data.directory}`;
    } catch (error) {
      $('measure-folder').textContent = error.message;
    } finally {
      $('measure-save').disabled = false;
    }
  };
  window.v5Measure = {controls, clearSelection, pick, draw};
  controls();
})();
