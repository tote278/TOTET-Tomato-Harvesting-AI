'use strict';

(() => {
  const modesVisible = ['harvest', 'structure'];
  const states = {
    IDLE: 'Chưa khóa quả', AWAITING_MANUAL_CONFIRMATION: 'Đang giữ mục tiêu · cần xác nhận thủ công',
    STOP: 'Đã dừng khóa', REMOVED: 'Người dùng báo đã lấy quả bằng tay',
  };
  const groups = {
    research_candidates: ['Nghiên cứu', '#63dda8'],
    needs_reobservation: ['Cần nhìn thêm', '#efd280'],
    ignored: ['Bỏ qua', '#8997a3'],
  };
  const why = {
    MATURITY_OUTSIDE_RIPE_QUEUE: 'Ngoài nhóm dự đoán chín hoàn toàn',
    NO_CONTINUOUS_CONTACT_BRANCH: 'Chưa thấy nhánh liên tục chạm vùng quả',
    ASSOCIATION_UNKNOWN: 'Quan hệ quả–cuống chưa rõ',
    MULTIPLE_COMPETING_PATHS: 'Nhiều nhánh cạnh tranh',
    FRUIT_OCCLUSION_PROXY: 'Quả chồng lấn hoặc sát mép ảnh',
    FRUIT_DEPTH_INVALID: 'XYZ quả chưa đạt',
    PEDICEL_DEPTH_UNCERTAIN: 'Depth nhánh chưa đáng tin',
    OBSERVATION_STABILITY_PENDING: 'Chưa đủ frame ổn định',
    TARGET_LOST_OR_UNCERTAIN_MANUAL_CONFIRMATION: 'Mất dấu hoặc có khả năng nhầm quả',
    CHECK_SAME_FRUIT_AND_MATURITY: 'Tiếp tục luồng, di chuyển camera bằng tay và xác nhận lại cùng quả',
    OPERATOR_OBSERVATION_TIMEOUT: 'Hết thời gian xác nhận',
    UNIQUE_VISIBLE_ROUTE_PROXY: 'Một nhánh phù hợp để quan sát',
    ALIGNED_DEPTH: 'Đủ hỗ trợ depth cho quả và nhánh',
    TEMPORAL_SUPPORT: 'Vị trí ổn định trong các frame gần đây',
    RIPE_PROPOSAL: 'YOLO đề xuất chín hoàn toàn',
  };
  const structure = {
    tomato: ['Quả (WUR)', '#cbd5e1'], main_stem: ['Thân chính (WUR)', '#7dd3fc'],
    peduncle: ['Cuống chùm (WUR)', '#72dfb8'], petiole: ['Cuống lá (WUR)', '#f2c97d'],
  };
  const h = {key: '', branchKey: '', mark: null, armed: false, busy: false};
  const current = () => state.current?.meta;
  const data = () => current()?.harvest;
  const review = () => state.stream?.harvest_review;
  const selected = () => data()?.fruits.find(f => f.prediction_id === state.selection?.prediction_id);
  const output = message => { $('harvest-note-output').textContent = message; };
  const mm = x => x == null ? '—' : `${(x*1000).toFixed(0)} mm`;
  const describe = codes => codes.map(c => why[c] || c).join(' · ');

  function isObserved(id, frameId) {
    const target = review();
    return target?.state === 'AWAITING_MANUAL_CONFIRMATION'
      && target.last_frame_id === frameId && target.last_prediction_id === id;
  }

  function rows(value) {
    const list = $('harvest-queue');
    const key = `${value?.frame_id || ''}/${review()?.state || ''}/${review()?.last_prediction_id || ''}`;
    if (key === h.key) return;
    h.key = key;
    const fragment = document.createDocumentFragment();
    for (const [group, [label]] of Object.entries(groups)) {
      for (const [index, entry] of (value?.queue[group] || []).entries()) {
        const f = value.fruits.find(p => p.prediction_id === entry.prediction_id);
        const item = document.createElement('button');
        item.className = 'harvest-item';
        item.type = 'button';
        item.dataset.kind = group;
        item.dataset.locked = String(isObserved(entry.prediction_id, value.frame_id));
        item.textContent = `${label}${entry.score == null ? '' : ' #'+(index+1)} · ${labels[f.class_name][0]} · ${f.track.id} · ${mm(f.surface.depth_m)}`;
        item.title = describe(entry.reasons);
        item.addEventListener('pointerdown', () => freeze());
        item.onclick = () => {
          const p = current()?.predictions.find(row => row.prediction_id === entry.prediction_id);
          if (p) selectDetection(p, value.frame_id);
        };
        fragment.append(item);
      }
    }
    if (!fragment.childElementCount) {
      const paragraph = document.createElement('p');
      paragraph.className = 'muted';
      paragraph.textContent = 'Chưa có hộp để xếp ưu tiên.';
      fragment.append(paragraph);
    }
    list.replaceChildren(fragment);
  }

  function controls() {
    const value = data(), target = review(), fruit = selected();
    const on = Boolean(state.stream?.harvest_enabled || value);
    $('harvest-panel').hidden = !on || !modesVisible.includes(state.mode);
    modes.filter(btn => modesVisible.includes(btn.dataset.mode)).forEach(btn => { btn.hidden = !on; });
    if (!on || $('harvest-panel').hidden) return;
    rows(value);
    const hooked = target?.state === 'AWAITING_MANUAL_CONFIRMATION';
    const live = state.stream?.state === 'LIVE' && state.stream.source_kind === 'ZED2_LIVE' && Boolean(value);
    const isRipe = fruit?.class_name === 'l_fully_ripened';
    const observed = fruit && target?.last_frame_id === value?.frame_id && target.last_prediction_id === fruit.prediction_id;
    $('harvest-lock').disabled = h.busy || !live || !isRipe || hooked;
    $('harvest-confirm').disabled = h.busy || !live || !isRipe || !hooked || target.last_frame_id === value.frame_id;
    $('harvest-stop').disabled = h.busy || !hooked;
    $('harvest-mark').disabled = h.busy || !live || !observed || !fruit.roi_xyxy;
    $('harvest-export').disabled = h.busy || !observed || target.state === 'REMOVED';
    $('harvest-refresh').disabled = h.busy || !live || !target?.episode_id || target.state === 'REMOVED';
    $('harvest-target').textContent = `${states[target?.state || 'IDLE'] || target?.state || ''}${target?.reason ? ' · '+describe([target.reason]) : ''}`;
    const entry = value && fruit && Object.keys(groups).flatMap(group => value.queue[group]).find(e => e.prediction_id === fruit.prediction_id);
    const branch = fruit?.branches.find(b => b.branch_id === $('harvest-branch').value) || fruit?.branches[0];
    $('harvest-detail').textContent = fruit
      ? [describe(entry?.reasons || []), `Depth quả ${fraction(fruit.surface.valid_fraction)}`,
        fruit.track.xyz_std_mm == null ? '' : `Dao động XYZ ${fruit.track.xyz_std_mm.toFixed(1)} mm`,
        branch ? `${branch.status} · depth ${fraction(branch.depth.valid_fraction)} · σ Z ${branch.depth.z_std_mm == null ? '—' : branch.depth.z_std_mm.toFixed(1)+' mm'} · hướng 3D ${branch.depth.direction_unit_xyz?.map(v => v.toFixed(2)).join(', ') || '—'}` : '',
        branch?.depth.reason_codes.length ? describe(branch.depth.reason_codes) : '',
        fruit.cnn_control ? `CNN đối chứng ${labels[fruit.cnn_control.class_name][0]}` : ''].filter(Boolean).join(' · ')
      : 'Xanh dương: khóa · Xanh lá: nghiên cứu · Vàng: cần nhìn thêm · Xám: bỏ qua · Tím: nhánh chưa xác minh';
    $('harvest-timing').textContent = value ? ['wur_detect', 'peduncle_pose', 'petiole_pose', 'cnn'].map(name => {
      const t = value.model_timings[name];
      return `${name} ${t?.calls ? t.ms.toFixed(1)+' ms / '+t.calls : '—'}`;
    }).join(' · ') : '';
    const branchKey = `${value?.frame_id}/${fruit?.prediction_id}`;
    if (h.branchKey !== branchKey) {
      h.branchKey = branchKey;
      $('harvest-branch').replaceChildren(new Option('Chưa chọn', ''), ...(fruit?.branches || []).map((b, i) =>
        new Option(`${i+1} · ${b.status}`, b.branch_id)));
    }
  }

  function draw(context, meta) {
    const value = meta.harvest;
    if (!value || !modesVisible.includes(state.mode)) return;
    context.save();
    context.font = '600 15px Segoe UI';
    function box(bounds, label, color) {
      const [l, t, r, b] = bounds;
      context.strokeStyle = color;
      context.lineWidth = 2;
      context.strokeRect(l, t, r-l, b-t);
      const width = context.measureText(label).width + 10;
      const top = Math.max(0, t-21);
      context.fillStyle = color;
      context.fillRect(l, top, width, 20);
      context.fillStyle = '#101417';
      context.fillText(label, l+5, top+15);
    }
    if (state.mode === 'structure') {
      for (const item of value.wur_structures) {
        const label = structure[item.class_name];
        if (label) box(item.bbox_xyxy_px, label[0], label[1]);
      }
      for (const pose of value.wur_pose) {
        if (pose.status !== 'SUCCESS') continue;
        const pts = pose.candidates[pose.selected_index].keypoints;
        context.strokeStyle = structure[pose.class_name][1];
        context.lineWidth = 3;
        for (const [a, b] of pose.skeleton) {
          if (!pts[a-1].usable || !pts[b-1].usable) continue;
          context.beginPath();
          context.moveTo(...pts[a-1].xy_source_px);
          context.lineTo(...pts[b-1].xy_source_px);
          context.stroke();
        }
      }
    } else {
      const colors = new Map(Object.entries(groups).flatMap(([group, [, color]]) =>
        value.queue[group].map(item => [item.prediction_id, color])));
      for (const fruit of value.fruits) {
        const color = isObserved(fruit.prediction_id, value.frame_id) ? '#79b8ff' : colors.get(fruit.prediction_id);
        box(fruit.bbox_xyxy, `${labels[fruit.class_name][0]} · ${fruit.track.id} · ${fraction(fruit.confidence)}`, color);
        if (fruit.prediction_id === selected()?.prediction_id && fruit.roi_xyxy) {
          const [l, t, r, b] = fruit.roi_xyxy;
          context.setLineDash([5, 5]);
          context.strokeRect(l, t, r-l, b-t);
          context.setLineDash([]);
        }
        for (const b of fruit.branches) {
          context.strokeStyle = '#d6a3ff';
          context.lineWidth = 3;
          context.beginPath();
          b.centerline_uv.forEach(([u, v], index) => (index ? context.lineTo(u+.5, v+.5) : context.moveTo(u+.5, v+.5)));
          context.stroke();
          context.fillStyle = '#d6a3ff';
          context.fillRect(b.attachment_hint_uv[0]-2, b.attachment_hint_uv[1]-2, 5, 5);
        }
      }
      if (h.mark?.frameId === value.frame_id) pointMarker(h.mark.coords);
    }
    context.restore();
  }

  async function action(name, extra = {}) {
    const frameId = current()?.frame_id || review()?.last_frame_id;
    if (!frameId || h.busy) return;
    h.busy = true;
    controls();
    try {
      const response = await post('harvest', frameId, {
        action: name, episode_id: review()?.episode_id, prediction_id: selected()?.prediction_id, ...extra,
      });
      const result = await response.json();
      if (result.state) state.stream.harvest_review = result;
      output(result.directory ? `Đã lưu ${result.directory}` : states[result.state] || 'Đã cập nhật');
      if (name === 'lock') $('harvest-close').open = true;
      if (name === 'confirm') {
        $('harvest-same').checked = $('harvest-ripe').checked = false;
      }
      if (name === 'remove') {
        $('harvest-removed').checked = false;
        state.paused = false;
        ++state.epoch;
        clearFrame();
      }
      renderCanvas();
    } catch (error) {
      output(error.message);
    } finally {
      h.busy = false;
      controls();
    }
  }

  $('harvest-lock').onclick = () => action('lock');
  $('harvest-branch').onchange = controls;
  $('harvest-stop').onclick = () => action('stop');
  $('harvest-confirm').onclick = () => action('confirm', {
    same_fruit: $('harvest-same').checked, visually_ripe: $('harvest-ripe').checked,
    note: $('harvest-note').value.trim(),
  });
  $('harvest-refresh').onclick = () => action('remove', {stated_removed: $('harvest-removed').checked});
  $('harvest-mark').onclick = () => {
    h.armed = true;
    output('Bấm một pixel nghiên cứu trong ROI.');
  };
  $('harvest-export').onclick = () => action('export', {
    association: $('harvest-association').value, branch_id: $('harvest-branch').value || null,
    mark_uv: h.mark?.frameId === current()?.frame_id ? h.mark.coords : null, note: $('harvest-note').value.trim(),
  });
  window.v5Harvest = {
    controls,
    status: controls,
    clear() { h.mark = null; h.armed = false; },
    draw,
    pick(coords, frameId) {
      if (!h.armed) return false;
      h.armed = false;
      h.mark = {coords, frameId};
      output(`Pixel nghiên cứu (${coords.join(', ')})`);
      renderCanvas();
      return true;
    },
  };
  controls();
})();
