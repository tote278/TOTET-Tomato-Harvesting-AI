'use strict';

(() => {
  const panel = $('camera-control');
  const buttons = [...panel.querySelectorAll('[data-camera-action]')];
  const pipeline = $('pipeline-mode');
  let id = null, serverToken = null, active = false, pending = false, status = null;
  let busy = false, heartbeatInFlight = false, commandError = '';
  const releaseLabels = {
    NO_WORKER: 'Chưa có capture worker',
    WORKER_ACTIVE: 'Worker đang hoạt động',
    CLOSE_COMPLETED: 'SDK đã báo đóng',
    NO_SDK_CAMERA: 'Worker thoát trước khi tạo camera',
    WORKER_TERMINATED: 'Đã kết thúc worker sau timeout',
    WORKER_EXITED_NO_CLOSE_ACK: 'Worker thoát, chưa có xác nhận close',
  };

  function requestLease(action, body) {
    return request(action, null, {
      method: 'POST', headers: {'Content-Type': 'application/json', 'X-V5-Token': state.token},
      body: JSON.stringify(body),
    }).then(response => response.json());
  }

  async function pulse() {
    if (!active || heartbeatInFlight || !document.documentElement.isConnected) return;
    heartbeatInFlight = true;
    const currentToken = state.token;
    try {
      if (!id) {
        const answer = await requestLease('/api/session', {});
        if (active && currentToken === state.token) id = answer.session_id;
      } else {
        await requestLease('/api/heartbeat', {session_id: id});
      }
    } catch (error) {
      if (error.status === 403) id = null;
    } finally {
      heartbeatInFlight = false;
      render();
    }
  }

  function format(value) {
    return value ? dateFormatter.format(new Date(value)) : '—';
  }

  function render() {
    if (!status?.camera_control) return;
    const c = status.camera_control;
    const speed = status.usb?.negotiated?.speed || 'UNKNOWN';
    const check = status.conflict_check || {};
    $('camera-control-state').textContent =
      `${c.state} · Backend PID ${status.backend_pid} · Worker PID ${c.worker_pid ?? '—'} · ${c.sessions} tab · USB ${speed}`;
    $('camera-control-times').textContent =
      `Mở ${format(c.last_open)} · Đóng ${format(c.last_close)} · ${releaseLabels[c.release] || c.release} · Kiểm chứng phần cứng qua probe độc lập`;
    const matches = check.matches || [];
    const owners = matches.map(p => `${p.name} PID ${p.pid}`).join(', ');
    const ownWorker = matches.length > 0 && matches.every(p => p.parent_pid === status.backend_pid);
    let diagnostic = check.detail || '';
    if (check.status === 'CHECKING') diagnostic = 'Đang kiểm tra USB và handle video…';
    if (check.status === 'COMPLETED') {
      const finding = ownWorker ? 'Worker V5 trong lần kiểm tra gần nhất' : check.finding;
      diagnostic = `${finding} · ${owners || 'Chưa thấy handle video khớp'} · Quét handle ${check.handles.status}`;
    }
    $('camera-control-result').textContent = [commandError, c.detail, diagnostic].filter(Boolean).join(' · ');
    for (const button of buttons) {
      const action = button.dataset.cameraAction;
      const unavailable = action === 'connect' && c.worker_pid || action === 'stop' && !c.worker_pid
        || action === 'check' && check.status === 'CHECKING';
      button.disabled = !id || busy || c.shutting_down || Boolean(unavailable);
    }
    pipeline.value = c.pipeline_mode || 'serial';
    pipeline.disabled = !id || busy || c.shutting_down || Boolean(c.worker_pid);
  }

  for (const button of buttons) {
    button.onclick = async () => {
      if (!id) return;
      busy = true;
      commandError = '';
      render();
      try {
        await requestLease('/api/camera', {action: button.dataset.cameraAction, session_id: id});
      } catch (error) {
        commandError = error.message;
      } finally {
        busy = false;
        render();
      }
    };
  }

  pipeline.onchange = async () => {
    const mode = pipeline.value;
    busy = true;
    commandError = '';
    render();
    try {
      status.camera_control = await requestLease('/api/camera', {
        action: 'set_pipeline', pipeline_mode: mode, session_id: id,
      });
    } catch (error) {
      commandError = error.message;
    } finally {
      busy = false;
      render();
    }
  };

  window.addEventListener('pagehide', () => {
    pending = true;
    if (id && active) {
      navigator.sendBeacon('/api/session/leave',
        new Blob([JSON.stringify({session_id: id, token: state.token})], {type: 'application/json'}));
    }
  });
  window.addEventListener('pageshow', () => {
    pending = false;
    pulse();
  });
  setInterval(() => { if (!pending) pulse(); }, 2000);
  window.cameraControl = {
    session: () => id,
    status(data) {
      if (!data.camera_control) {
        if (active && data.state === 'OFFLINE') {
          active = false;
          id = status = null;
          $('camera-control-state').textContent = 'Mất kết nối với backend';
          $('camera-control-times').textContent = 'Kết quả nhả camera cần được kiểm tra';
          $('camera-control-result').textContent = '';
          for (const button of buttons) button.disabled = true;
          pipeline.disabled = true;
        }
        return;
      }
      status = data;
      const first = !active || state.token !== serverToken;
      active = true;
      panel.hidden = false;
      if (first) {
        serverToken = state.token;
        id = null;
        pulse();
      }
      render();
    },
  };
})();
