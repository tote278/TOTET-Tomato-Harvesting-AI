'use strict';

(() => {
  const panel = $('depth-settings-panel');
  const form = $('depth-settings-form');
  const notice = $('depth-settings-notice');
  const effective = $('depth-live-settings');
  let depth = null, presets = null, dirty = false, busy = false, serverToken = null, signature = null;

  function fill(values) {
    for (const [key, value] of Object.entries(values)) {
      const control = form.elements.namedItem(key);
      if (control.type === 'checkbox') control.checked = value;
      else control.value = value;
    }
  }

  function draft() {
    return Object.fromEntries(Array.from(form.elements).filter(control => control.name).map(control => [
      control.name, control.type === 'checkbox' ? control.checked :
        control.type === 'number' ? control.valueAsNumber : control.value,
    ]));
  }

  function enableActions() {
    const disabled = !window.cameraControl?.session() || busy || !depth || depth.shutting_down;
    $('depth-apply').disabled = disabled || depth.state === 'STOPPING';
    $('depth-save').disabled = disabled;
  }

  function usePreset(name) {
    if (!presets) return;
    fill(presets[name]);
    dirty = true;
    notice.textContent = 'Đã nạp vào biểu mẫu. Bấm Áp dụng để dùng hoặc Lưu cấu hình cho lần khởi động sau.';
  }

  async function submit(action) {
    const key = window.cameraControl?.session();
    if (!key || busy || !form.reportValidity()) return;
    const settings = draft();
    if (!(0 < settings.minimum_m && settings.minimum_m < settings.maximum_m)) {
      notice.textContent = 'Khoảng depth cần có 0 < min < max.';
      return;
    }
    busy = true;
    enableActions();
    try {
      const response = await request('/api/depth', null, {
        method: 'POST', headers: {'Content-Type': 'application/json', 'X-V5-Token': state.token},
        body: JSON.stringify({session_id: key, action, settings}),
      }).then(r => r.json());
      if (action === 'apply') {
        dirty = false;
        notice.textContent = response.state === 'STOPPING' ? 'Đang nhả worker và mở lại với cấu hình mới.' :
          response.worker_pid ? 'Đã gửi cấu hình. Bảng SDK sẽ cập nhật khi có frame mới.' :
            'Đã chọn cấu hình cho lần kết nối camera tiếp theo.';
      } else {
        notice.textContent = 'Đã lưu cấu hình cho lần khởi động dashboard tiếp theo.';
      }
    } catch (error) {
      notice.textContent = error.message;
    } finally {
      busy = false;
      enableActions();
    }
  }

  form.addEventListener('input', () => { dirty = true; });
  form.onsubmit = event => { event.preventDefault(); submit('apply'); };
  $('depth-near').onclick = () => usePreset('near');
  $('depth-reset').onclick = () => usePreset('baseline');
  $('depth-save').onclick = () => submit('save');
  window.depthSettings = {
    status(data) {
      depth = data.camera_control;
      if (!depth?.depth_settings) {
        enableActions();
        return;
      }
      presets = data.depth_presets;
      panel.hidden = false;
      if (serverToken !== state.token) {
        serverToken = state.token;
        dirty = false;
        signature = null;
      }
      const next = JSON.stringify(depth.depth_settings);
      if (!dirty && !busy && signature !== next) {
        fill(depth.depth_settings);
        signature = next;
      }
      const actual = depth.depth_actual;
      let desc = depth.worker_pid ? 'Đang chờ SDK xác nhận thông số.' : 'Camera chưa mở.';
      if (actual?.sdk_init) {
        const init = actual.sdk_init;
        const live = actual.sdk_runtime;
        desc = `SDK · ${init.mode} / ${init.precision} · ${Number(init.minimum_m.toPrecision(5))}–${Number(init.maximum_m.toPrecision(5))} m · stabilization ${init.stabilization}%`;
        if (live) desc += ` · confidence ${live.confidence_threshold}% · texture ${live.texture_confidence_threshold}% · loại vùng cháy sáng ${live.remove_saturated_areas ? 'ON' : 'OFF'}`;
      }
      if (effective.textContent !== desc) effective.textContent = desc;
      enableActions();
    },
  };
})();
