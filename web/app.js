const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

function makeSessionId() {
  if (globalThis.crypto?.randomUUID) return crypto.randomUUID();
  const bytes = new Uint8Array(16);
  if (globalThis.crypto?.getRandomValues) crypto.getRandomValues(bytes);
  else bytes.forEach((_, index) => { bytes[index] = (Date.now() + index * 37 + Math.random() * 256) & 255; });
  return [...bytes].map(value => value.toString(16).padStart(2, '0')).join('');
}

const state = {
  session: localStorage.getItem('sentinel-control-session') || makeSessionId(),
  controlled: false,
  activeTab: 'ballistic',
  fields: [],
  original: new Map(),
  draft: new Map(),
  revision: '',
  telemetry: null,
  trend: [],
  holdTimer: null,
  holdStarted: 0,
  eventSource: null,
};
localStorage.setItem('sentinel-control-session', state.session);

const TREND_WINDOW_MS = 10000;
const TREND_COLORS = {current: '#12d7df', target: '#f2b632', algorithm: '#57d58a', final: '#e6535a'};

const elements = {
  panel: $('#parameter-panel'),
  dirty: $('#dirty-state'),
  save: $('#save-button'),
  discard: $('#discard-button'),
  restartPanel: $('#restart-panel'),
  restart: $('#restart-button'),
  advanced: $('#advanced-unlock'),
  arm: $('#arm-button'),
  gimbalControl: $('#gimbal-control-button'),
  stream: $('#camera-stream'),
  canvas: $('#overlay-canvas'),
  trendCanvas: $('#trend-canvas'),
  empty: $('#viewer-empty'),
  history: $('#history-dialog'),
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {
      'X-Control-Session': state.session,
      ...(options.body ? {'Content-Type': 'application/json'} : {}),
      ...(options.headers || {}),
    },
  });
  const payload = await response.json().catch(() => ({ok: false, error: `HTTP ${response.status}`}));
  if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);
  return payload;
}

function toast(message, error = false) {
  const item = document.createElement('div');
  item.className = `toast${error ? ' error' : ''}`;
  item.textContent = message;
  $('#toast-region').append(item);
  setTimeout(() => item.remove(), 4200);
}

function formatValue(value, step = 0.01) {
  const decimals = Math.min(6, Math.max(0, String(step).split('.')[1]?.length || 0));
  return Number(value).toFixed(decimals).replace(/\.0+$/, '').replace(/(\.\d*?)0+$/, '$1');
}

async function claimControl() {
  try {
    await api('/api/v1/control/claim', {method: 'POST'});
    state.controlled = true;
    $('#control-indicator').textContent = '本页面持有控制权';
    $('#control-indicator').classList.add('owned');
    $('#lease-status').textContent = '控制端 · 3 秒安全租约';
    setInterval(async () => {
      if (!state.controlled) return;
      try { await api('/api/v1/control/heartbeat', {method: 'POST'}); }
      catch (error) { loseControl(error.message); }
    }, 1000);
  } catch (error) {
    loseControl(error.message);
  }
}

function loseControl(reason) {
  state.controlled = false;
  $('#control-indicator').textContent = '只读 · 其他页面正在控制';
  $('#control-indicator').classList.remove('owned');
  $('#lease-status').textContent = '只读';
  elements.arm.disabled = true;
  elements.gimbalControl.disabled = true;
  if (state.fields.length) renderParameters();
  updateDirtyState();
  if (reason) toast(reason, true);
}

async function loadConfig() {
  try {
    const payload = await api('/api/v1/config');
    state.fields = payload.fields;
    state.revision = payload.revision;
    state.original = new Map(payload.fields.map(field => [field.id, field.value]));
    state.draft = new Map(state.original);
    elements.restartPanel.hidden = !payload.restart_required;
    renderParameters();
    updateDirtyState();
  } catch (error) {
    elements.panel.innerHTML = `<div class="panel-loading">配置读取失败：${escapeHtml(error.message)}</div>`;
  }
}

function escapeHtml(value) {
  const span = document.createElement('span');
  span.textContent = value;
  return span.innerHTML;
}

function fieldControl(field) {
  const value = state.draft.get(field.id);
  if (field.kind === 'direction') {
    return `<div></div><div class="value-control"><select data-field="${field.id}" ${!state.controlled ? 'disabled' : ''}>
      <option value="1" ${value === 1 ? 'selected' : ''}>正向 +1</option>
      <option value="-1" ${value === -1 ? 'selected' : ''}>反向 -1</option></select><span class="unit"></span></div>`;
  }
  if (field.kind === 'mode') {
    return `<div></div><div class="value-control"><select data-field="${field.id}" ${!state.controlled ? 'disabled' : ''}>
      <option value="2" ${value === 2 ? 'selected' : ''}>小符</option>
      <option value="3" ${value === 3 ? 'selected' : ''}>大符</option></select><span class="unit"></span></div>`;
  }
  if (field.kind === 'target_mode') {
    return `<div></div><div class="value-control"><select data-field="${field.id}" ${!state.controlled ? 'disabled' : ''}>
      <option value="0" ${value === 0 ? 'selected' : ''}>旋转叶片预测点</option>
      <option value="1" ${value === 1 ? 'selected' : ''}>R 标旋转中心</option></select><span class="unit"></span></div>`;
  }
  const knob = field.kind === 'knob'
    ? `<button class="knob" type="button" role="slider" data-knob="${field.id}" aria-label="${field.label}" aria-valuemin="${field.hard_min}" aria-valuemax="${field.hard_max}" aria-valuenow="${value}"></button>`
    : '<div></div>';
  return `${knob}<div class="value-control"><input data-field="${field.id}" type="number" value="${formatValue(value, field.step)}" step="${field.step}" min="${field.hard_min}" max="${field.hard_max}" ${(!state.controlled || field.read_only) ? 'disabled' : ''}><span class="unit">${field.unit}</span></div>`;
}

function renderParameters() {
  const tabFields = state.fields.filter(field => field.tab === state.activeTab);
  const groups = new Map();
  for (const field of tabFields) {
    if (!groups.has(field.group)) groups.set(field.group, []);
    groups.get(field.group).push(field);
  }
  elements.panel.innerHTML = [...groups.entries()].map(([group, fields]) => {
    const advanced = fields.every(field => field.advanced);
    const tag = advanced ? 'details' : 'section';
    const open = advanced ? '' : '';
    return `<${tag} class="parameter-group" ${open}>
      <${advanced ? 'summary' : 'div'} class="group-heading"><span>${group}</span>${fields.some(field => field.high_risk) ? '<small>修改前请核对车辆标定</small>' : ''}</${advanced ? 'summary' : 'div'}>
      <div class="group-body">${fields.map(field => `<div class="parameter-row ${field.high_risk ? 'high-risk' : ''}" data-row="${field.id}">
        <div class="parameter-label"><span class="change-mark"></span><span>${field.label}</span>${field.restart_required ? '<small class="restart-badge">需热重启</small>' : ''}</div>${fieldControl(field)}
      </div>`).join('')}</div>
    </${tag}>`;
  }).join('');

  $$('[data-field]', elements.panel).forEach(input => {
    input.addEventListener('input', event => setDraft(event.target.dataset.field, Number(event.target.value)));
  });
  $$('[data-knob]', elements.panel).forEach(setupKnob);
  refreshControlValues();
}

function setDraft(id, value) {
  if (!Number.isFinite(value)) return;
  const field = state.fields.find(candidate => candidate.id === id);
  if (!field) return;
  value = Math.min(field.hard_max, Math.max(field.hard_min, value));
  state.draft.set(id, value);
  refreshControlValues(id);
  updateDirtyState();
}

function refreshControlValues(onlyId = null) {
  for (const field of state.fields) {
    if (onlyId && field.id !== onlyId) continue;
    const value = state.draft.get(field.id);
    const input = $(`[data-field="${CSS.escape(field.id)}"]`, elements.panel);
    if (input && document.activeElement !== input) input.value = formatValue(value, field.step);
    const row = $(`[data-row="${CSS.escape(field.id)}"]`, elements.panel);
    row?.classList.toggle('changed', value !== state.original.get(field.id));
    const knob = $(`[data-knob="${CSS.escape(field.id)}"]`, elements.panel);
    if (knob) {
      const ratio = (value - field.hard_min) / (field.hard_max - field.hard_min || 1);
      knob.style.setProperty('--angle', `${-135 + ratio * 270}deg`);
      knob.setAttribute('aria-valuenow', value);
    }
  }
}

function setupKnob(knob) {
  const field = state.fields.find(candidate => candidate.id === knob.dataset.knob);
  let originY = 0;
  let originValue = 0;
  const move = event => {
    const delta = (originY - event.clientY) / 140 * (field.soft_max - field.soft_min);
    const steps = Math.round(delta / field.step);
    setDraft(field.id, originValue + steps * field.step);
  };
  knob.addEventListener('pointerdown', event => {
    if (!state.controlled || field.read_only) return;
    originY = event.clientY;
    originValue = state.draft.get(field.id);
    knob.setPointerCapture(event.pointerId);
  });
  knob.addEventListener('pointermove', event => {
    if (knob.hasPointerCapture(event.pointerId)) move(event);
  });
  knob.addEventListener('keydown', event => {
    if (!state.controlled) return;
    if (event.key === 'ArrowUp' || event.key === 'ArrowRight') setDraft(field.id, state.draft.get(field.id) + field.step);
    if (event.key === 'ArrowDown' || event.key === 'ArrowLeft') setDraft(field.id, state.draft.get(field.id) - field.step);
  });
}

function changedEntries() {
  return [...state.draft.entries()].filter(([id, value]) => value !== state.original.get(id));
}

function updateDirtyState() {
  const count = changedEntries().length;
  elements.dirty.classList.toggle('dirty', count > 0);
  $('span:last-child', elements.dirty).textContent = count ? `${count} 项修改待保存` : '没有未保存修改';
  elements.save.disabled = !state.controlled || count === 0;
  elements.discard.disabled = !state.controlled || count === 0;
}

async function saveConfig() {
  const changes = Object.fromEntries(changedEntries());
  const risky = state.fields.some(field => changes[field.id] !== undefined &&
    (field.high_risk || field.advanced || changes[field.id] < field.soft_min || changes[field.id] > field.soft_max));
  if (risky && !elements.advanced.checked) {
    toast('高风险、折叠高级项或超出常规范围的修改需要勾选“高级确认”', true);
    return;
  }
  elements.save.disabled = true;
  try {
    const payload = await api('/api/v1/config', {method: 'PUT', body: JSON.stringify({
      base_revision: state.revision,
      advanced_confirmed: elements.advanced.checked ? 1 : 0,
      changes,
    })});
    state.fields = payload.fields;
    state.revision = payload.revision;
    state.original = new Map(payload.fields.map(field => [field.id, field.value]));
    state.draft = new Map(state.original);
    elements.restartPanel.hidden = false;
    elements.advanced.checked = false;
    renderParameters();
    updateDirtyState();
    toast('配置已原子保存，请热重启算法使参数生效');
  } catch (error) {
    toast(error.message, true);
    elements.save.disabled = false;
  }
}

async function restartAlgorithm() {
  if (!confirm('重启会立即解除自动开火，并短暂中断画面。确认继续？')) return;
  try {
    await api('/api/v1/restart', {method: 'POST'});
    toast('安全帧发送中，算法正在热重启');
    $('#algorithm-status').textContent = '重启中';
    $('#algorithm-status').className = 'warn';
    setTimeout(waitForRestart, 1000);
  } catch (error) { toast(error.message, true); }
}

async function waitForRestart() {
  try {
    await fetch('/api/v1/config', {cache: 'no-store'});
    location.reload();
  } catch { setTimeout(waitForRestart, 900); }
}

async function showHistory() {
  const list = $('#history-list');
  list.innerHTML = '<div class="panel-loading"><span class="spinner"></span>读取历史</div>';
  elements.history.showModal();
  try {
    const payload = await api('/api/v1/history');
    list.innerHTML = payload.items.length ? payload.items.map((item, index) => {
      const [stamp, revision] = item.id.split('-');
      return `<div class="history-item"><div><strong>${index === 0 ? '最近一次保存前' : `历史版本 ${index + 1}`}</strong><span>${stamp} · ${revision || ''}</span></div><button type="button" data-restore="${item.id}">恢复此版本</button></div>`;
    }).join('') : '<div class="panel-loading">暂无历史快照</div>';
    $$('[data-restore]', list).forEach(button => button.addEventListener('click', () => restoreHistory(button.dataset.restore)));
  } catch (error) { list.innerHTML = `<div class="panel-loading">${escapeHtml(error.message)}</div>`; }
}

async function restoreHistory(id) {
  if (!state.controlled) return toast('当前页面没有控制权', true);
  if (!confirm('恢复历史版本会覆盖当前配置，恢复后需要重启。确认继续？')) return;
  try {
    await api(`/api/v1/history/${encodeURIComponent(id)}/restore`, {method: 'POST'});
    elements.history.close();
    await loadConfig();
    toast('历史配置已恢复，重启算法后生效');
  } catch (error) { toast(error.message, true); }
}

function setupArmButton() {
  const cancelHold = () => {
    clearTimeout(state.holdTimer);
    state.holdTimer = null;
    elements.arm.classList.remove('holding');
  };
  elements.arm.addEventListener('pointerdown', async event => {
    if (!state.controlled) return;
    if (state.telemetry?.control?.armed) {
      try { await api('/api/v1/control/disarm', {method: 'POST'}); }
      catch (error) { toast(error.message, true); }
      return;
    }
    try {
      await api('/api/v1/control/arm/prepare', {method: 'POST'});
      elements.arm.setPointerCapture(event.pointerId);
      elements.arm.classList.add('holding');
      state.holdStarted = performance.now();
      state.holdTimer = setTimeout(async () => {
        try { await api('/api/v1/control/arm/commit', {method: 'POST'}); }
        catch (error) { toast(error.message, true); }
        cancelHold();
      }, 2050);
    } catch (error) { toast(error.message, true); }
  });
  elements.arm.addEventListener('pointerup', cancelHold);
  elements.arm.addEventListener('pointercancel', cancelHold);
  elements.arm.addEventListener('pointerleave', event => {
    if (event.buttons === 1) cancelHold();
  });
}

async function toggleGimbalControl() {
  if (!state.controlled) return toast('当前页面没有控制权', true);
  const enabled = state.telemetry?.control?.gimbal_enabled !== false;
  elements.gimbalControl.disabled = true;
  try {
    await api(`/api/v1/control/gimbal/${enabled ? 'disable' : 'enable'}`, {method: 'POST'});
    toast(enabled ? '云台介入已关闭：算法继续预测，但不再接管云台或开火' : '云台介入已开启，请按需重新武装自动开火');
  } catch (error) {
    toast(error.message, true);
  } finally {
    elements.gimbalControl.disabled = !state.controlled;
  }
}

function setupGimbalControl() {
  elements.gimbalControl.addEventListener('click', toggleGimbalControl);
  window.addEventListener('keydown', event => {
    const target = event.target;
    const editing = target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement ||
      target instanceof HTMLSelectElement || target?.isContentEditable;
    if (event.code !== 'KeyG' || event.repeat || editing || event.ctrlKey || event.metaKey || event.altKey) return;
    event.preventDefault();
    toggleGimbalControl();
  });
}

function connectTelemetry() {
  state.eventSource?.close();
  state.eventSource = new EventSource('/api/v1/events');
  state.eventSource.addEventListener('telemetry', event => {
    state.telemetry = JSON.parse(event.data);
    renderTelemetry();
  });
  state.eventSource.onopen = () => {
    $('#algorithm-status').textContent = '运行中';
    $('#algorithm-status').className = '';
  };
  state.eventSource.onerror = () => {
    $('#algorithm-status').textContent = '重连中';
    $('#algorithm-status').className = 'warn';
  };
}

function renderTelemetry() {
  const data = state.telemetry;
  pushTrendSample(data);
  $('#camera-fps').textContent = `${Math.round(data.camera.fps || 0)} FPS`;
  $('#latency').textContent = `${(data.camera.latency_ms || 0).toFixed(1)} ms`;
  $('#can-status').textContent = data.can.fresh ? '正常' : '失鲜';
  $('#can-status').className = data.can.fresh ? '' : 'bad';
  const runeMode = data.mode === 2 ? '小符' : data.mode === 3 ? '大符' : '非打符';
  $('#mode-status').textContent = data.target.aim_target_mode === 1 && (data.mode === 2 || data.mode === 3)
    ? `${runeMode} · R标` : runeMode;
  $('#mode-status').className = data.mode === 2 || data.mode === 3 ? '' : 'warn';
  $('#current-yaw').textContent = `${data.angles.current_yaw.toFixed(2)}°`;
  $('#current-pitch').textContent = `${data.angles.current_pitch.toFixed(2)}°`;
  $('#target-yaw').textContent = data.target.found ? `${data.angles.target_yaw.toFixed(2)}°` : '--';
  $('#target-pitch').textContent = data.target.found ? `${data.angles.target_pitch.toFixed(2)}°` : '--';
  $('#confidence').textContent = data.target.confidence ? data.target.confidence.toFixed(3) : '--';
  $('#target-state').textContent = data.target.found ? '跟踪中' : '未发现';
  $('#target-state').className = data.target.found ? 'accent' : '';
  elements.arm.classList.toggle('armed', data.control.armed);
  elements.arm.setAttribute('aria-pressed', data.control.armed);
  $('strong', elements.arm).textContent = data.control.armed ? '已武装' : '已解除';
  const gimbalEnabled = data.control.gimbal_enabled !== false;
  elements.gimbalControl.classList.toggle('enabled', gimbalEnabled);
  elements.gimbalControl.classList.toggle('disabled', !gimbalEnabled);
  elements.gimbalControl.setAttribute('aria-pressed', gimbalEnabled);
  elements.gimbalControl.disabled = !state.controlled;
  $('strong', elements.gimbalControl).textContent = gimbalEnabled ? '云台已接入' : '仅预测 · 未接入';
  elements.arm.disabled = !state.controlled || !gimbalEnabled;
  for (const [stage, active] of Object.entries({algorithm: data.fire.algorithm_request, armed: data.fire.armed, permit: data.fire.permit, final: data.fire.final_request})) {
    const item = $(`[data-stage="${stage}"]`);
    item.classList.toggle('active', active && stage !== 'final');
    item.classList.toggle('danger', active && stage === 'final');
  }
  const ballisticLabels = {not_run: '未执行', solved: '求解成功', failed: '求解失败'};
  const reasonLabels = {
    none: '算法条件已满足',
    no_target: '未获得有效目标',
    mode_mismatch: '请求模式与目标模式不一致',
    critical_timeout: '目标跟踪严重超时',
    target_data_stale: '目标数据已过期，正在回符心',
    target_data_expired: '目标数据超过恢复期限',
    ballistic_failed: '弹道求解失败',
    cooldown: '开火冷却中',
    initial_cooldown: '新目标初始冷却中',
    request_window_cooldown: '单次请求窗口结束，循环冷却中',
    not_rune_mode: '当前不在大小符模式',
    unknown: '未知算法阻断',
  };
  let blockReason = reasonLabels[data.fire.block_reason] || reasonLabels.unknown;
  let reasonState = 'blocked';
  if (data.fire.final_request) {
    blockReason = '允许开火：最终请求已形成';
    reasonState = 'ready';
  } else if (data.fire.algorithm_request) {
    if (!gimbalEnabled) blockReason = '云台介入已关闭：仅预测，不发送控制';
    else if (!data.can.fresh) blockReason = 'CAN 数据失鲜，安全解除自动开火';
    else if (!data.fire.armed) blockReason = '网页自动开火尚未武装';
    else if (!data.fire.permit) blockReason = '下位机未给出开火许可';
    else blockReason = '开火链路等待同步';
  }
  $('#fire-block-reason').textContent = blockReason;
  $('#fire-block-reason').className = reasonState;
  $('#ballistic-status').textContent = ballisticLabels[data.fire.ballistic_status] || '--';
  $('#ballistic-status').className = data.fire.ballistic_status === 'solved' ? 'ready' :
    data.fire.ballistic_status === 'failed' ? 'blocked' : '';
  const cooldown = Math.max(0, Number(data.fire.cooldown_remaining_s || 0));
  const targetAge = Math.max(0, Number(data.fire.target_data_age_s || 0));
  $('#cooldown-remaining').textContent = `${Math.round(cooldown * 1000)} ms`;
  $('#cooldown-remaining').className = cooldown > 0 ? 'warn' : '';
  $('#target-data-age').textContent = targetAge < 1
    ? `${Math.round(targetAge * 1000)} ms` : `${targetAge.toFixed(2)} s`;
  if (data.control.restart_required) elements.restartPanel.hidden = false;
  drawOverlay();
  drawTrend();
}

function sizeCanvas() {
  const rect = elements.stream.getBoundingClientRect();
  const frameRect = elements.stream.parentElement.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  elements.canvas.style.left = `${rect.left - frameRect.left}px`;
  elements.canvas.style.top = `${rect.top - frameRect.top}px`;
  elements.canvas.style.width = `${rect.width}px`;
  elements.canvas.style.height = `${rect.height}px`;
  elements.canvas.width = Math.max(1, Math.round(rect.width * dpr));
  elements.canvas.height = Math.max(1, Math.round(rect.height * dpr));
  return {width: rect.width, height: rect.height, dpr};
}

function drawOverlay() {
  if (!state.telemetry || !elements.stream.complete) return;
  const {width, height, dpr} = sizeCanvas();
  const ctx = elements.canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const sx = width / state.telemetry.camera.width;
  const sy = height / state.telemetry.camera.height;
  const point = p => ({x: p.x * sx, y: p.y * sy});
  if ($('#layer-keypoints').checked) {
    for (const detection of state.telemetry.detections || []) {
      const points = detection.points.map(point);
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = '#57d58a';
      ctx.beginPath();
      const blade = [points[0], points[3], points[4], points[1]];
      blade.forEach((p, index) => index ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y));
      ctx.closePath(); ctx.stroke();
      points.forEach((p, index) => {
        ctx.beginPath(); ctx.arc(p.x, p.y, index === 2 ? 5 : 3, 0, Math.PI * 2);
        ctx.fillStyle = index === 2 ? '#ff6a70' : '#12d7df'; ctx.fill();
      });
      ctx.font = '11px Inter, sans-serif';
      ctx.fillStyle = '#ffffff';
      ctx.fillText(`${detection.label} ${(detection.confidence * 100).toFixed(0)}%`, points[0].x + 7, points[0].y - 8);
    }
  }
  const current = state.telemetry.target.current_point;
  const runeCenter = state.telemetry.target.rune_center_point;
  const predicted = state.telemetry.target.predicted_point;
  const centerMode = state.telemetry.target.aim_target_mode === 1;
  const pnpCenters = Array.isArray(state.telemetry.pnp_centers) ? state.telemetry.pnp_centers : [];
  if ($('#layer-target').checked && pnpCenters.length) {
    for (const center of pnpCenters) {
      if (!center.pixel) continue;
      const isRuneCenter = center.label === '符心';
      const color = isRuneCenter ? '#ff6fae' : '#f2b632';
      const position = point(center.pixel);
      drawMarker(ctx, position, color, `${center.label} PnP`, isRuneCenter ? 'diamond' : 'circle');
      if (center.gimbal) {
        const {x, y, z} = center.gimbal;
        drawCoords(ctx, position, `(${x.toFixed(2)}, ${y.toFixed(2)}, ${z.toFixed(2)}) m`, color);
      }
    }
  } else if ($('#layer-target').checked) {
    if (current) drawMarker(ctx, point(current), '#f2b632', '符叶中心 PnP', 'circle');
    if (runeCenter) drawMarker(ctx, point(runeCenter), '#ff6fae', 'R标中心 PnP', 'diamond');
  }
  if ($('#layer-prediction').checked && predicted) {
    const target = point(predicted);
    if (current) {
      const origin = point(current);
      ctx.setLineDash([5, 5]); ctx.strokeStyle = 'rgba(18,215,223,.8)'; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(origin.x, origin.y); ctx.lineTo(target.x, target.y); ctx.stroke(); ctx.setLineDash([]);
    }
    drawMarker(ctx, target, '#12d7df', centerMode ? '弹道目标点 · R标' : '弹道目标点', 'cross');
  }
}

function drawMarker(ctx, point, color, label, style) {
  ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2;
  ctx.beginPath();
  if (style === 'diamond') {
    ctx.moveTo(point.x, point.y - 11); ctx.lineTo(point.x + 11, point.y);
    ctx.lineTo(point.x, point.y + 11); ctx.lineTo(point.x - 11, point.y); ctx.closePath();
  } else {
    ctx.arc(point.x, point.y, 10, 0, Math.PI * 2);
  }
  ctx.stroke();
  if (style === 'cross') {
    ctx.beginPath(); ctx.moveTo(point.x - 15, point.y); ctx.lineTo(point.x + 15, point.y);
    ctx.moveTo(point.x, point.y - 15); ctx.lineTo(point.x, point.y + 15); ctx.stroke();
  }
  ctx.font = '600 11px Inter, sans-serif'; ctx.fillText(label, point.x + 14, point.y - 12);
}

function drawCoords(ctx, point, text, color) {
  ctx.font = '600 11px Inter, sans-serif';
  const width = ctx.measureText(text).width;
  ctx.fillStyle = 'rgba(6, 8, 11, .68)';
  ctx.fillRect(point.x + 13, point.y + 2, width + 6, 14);
  ctx.fillStyle = color;
  ctx.fillText(text, point.x + 16, point.y + 13);
}

function pushTrendSample(data) {
  if (!data?.angles) return;
  const now = performance.now();
  const found = Boolean(data.target?.found);
  state.trend.push({
    t: now,
    currentYaw: -data.angles.current_yaw,
    targetYaw: found ? data.angles.target_yaw : null,
    currentPitch: data.angles.current_pitch,
    targetPitch: found ? data.angles.target_pitch : null,
    algorithm: data.fire?.algorithm_request ? 1 : 0,
    final: data.fire?.final_request ? 1 : 0,
  });
  const cutoff = now - TREND_WINDOW_MS;
  while (state.trend.length && state.trend[0].t < cutoff) state.trend.shift();
}

function trendRange(samples, keys) {
  let min = Infinity;
  let max = -Infinity;
  for (const sample of samples) {
    for (const key of keys) {
      const value = sample[key];
      if (value == null) continue;
      if (value < min) min = value;
      if (value > max) max = value;
    }
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) return {min: -1, max: 1};
  if (max - min < 1) {
    const center = (min + max) / 2;
    return {min: center - 0.5, max: center + 0.5};
  }
  const pad = (max - min) * 0.12;
  return {min: min - pad, max: max + pad};
}

function drawTrendSeries(ctx, samples, key, xOf, yOf) {
  let started = false;
  ctx.beginPath();
  for (const sample of samples) {
    const value = sample[key];
    if (value == null) { started = false; continue; }
    const x = xOf(sample.t);
    const y = yOf(value);
    if (started) ctx.lineTo(x, y);
    else { ctx.moveTo(x, y); started = true; }
  }
  ctx.stroke();
}

function drawTrendStep(ctx, samples, key, xOf, yOf) {
  let previousY = null;
  ctx.beginPath();
  for (const sample of samples) {
    const x = xOf(sample.t);
    const y = yOf(sample[key]);
    if (previousY === null) ctx.moveTo(x, y);
    else { ctx.lineTo(x, previousY); ctx.lineTo(x, y); }
    previousY = y;
  }
  ctx.stroke();
}

function drawTrendArea(ctx, samples, key, xOf, yOf, baseY) {
  if (!samples.length) return;
  ctx.beginPath();
  ctx.moveTo(xOf(samples[0].t), baseY);
  let previousY = baseY;
  for (const sample of samples) {
    const x = xOf(sample.t);
    const y = yOf(sample[key]);
    ctx.lineTo(x, previousY);
    ctx.lineTo(x, y);
    previousY = y;
  }
  ctx.lineTo(xOf(samples[samples.length - 1].t), baseY);
  ctx.closePath();
  ctx.fill();
}

function drawTrend() {
  const canvas = elements.trendCanvas;
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#0f1114';
  ctx.fillRect(0, 0, rect.width, rect.height);

  const now = performance.now();
  const minT = now - TREND_WINDOW_MS;
  const samples = state.trend.filter(sample => sample.t >= minT);
  if (!samples.length) return;

  const left = 46, right = 10, top = 6, bottom = 17;
  const plotW = Math.max(1, rect.width - left - right);
  const plotH = Math.max(1, rect.height - top - bottom);
  const gap = 7;
  const angleH = (plotH - gap * 2) * 0.4;
  const fireTop = top + angleH * 2 + gap * 2;
  const fireH = Math.max(6, plotH - angleH * 2 - gap * 2);
  const xOf = t => left + (Math.max(minT, Math.min(now, t)) - minT) / TREND_WINDOW_MS * plotW;

  ctx.font = '10px Inter, sans-serif';
  ctx.lineWidth = 1;
  ctx.strokeStyle = 'rgba(255,255,255,.07)';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let offset = 0; offset < TREND_WINDOW_MS; offset += 2000) {
    const x = left + plotW * offset / TREND_WINDOW_MS;
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, top + plotH);
    ctx.stroke();
  }
  ctx.fillStyle = 'rgba(198,202,211,.55)';
  ctx.fillText(`-${TREND_WINDOW_MS / 1000}s`, left, top + plotH + 4);
  ctx.fillText('now', left + plotW, top + plotH + 4);

  for (const spec of [
    {title: 'Yaw', top, height: angleH, current: 'currentYaw', target: 'targetYaw'},
    {title: 'Pitch', top: top + angleH + gap, height: angleH, current: 'currentPitch', target: 'targetPitch'},
  ]) {
    const {min, max} = trendRange(samples, [spec.current, spec.target]);
    const yOf = value => spec.top + (max - value) / (max - min || 1) * spec.height;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(198,202,211,.55)';
    for (let index = 0; index <= 2; index++) {
      const value = max - (max - min) * index / 2;
      ctx.fillText(value.toFixed(0), left - 6, spec.top + spec.height * index / 2);
    }
    ctx.fillStyle = 'rgba(223,227,229,.72)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(`${spec.title} °`, left + 6, spec.top + 2);
    ctx.lineWidth = 1.8;
    ctx.strokeStyle = TREND_COLORS.current;
    drawTrendSeries(ctx, samples, spec.current, xOf, yOf);
    ctx.strokeStyle = TREND_COLORS.target;
    drawTrendSeries(ctx, samples, spec.target, xOf, yOf);
  }

  const fireY = value => fireTop + (1 - value) * fireH;
  ctx.lineWidth = 1;
  ctx.strokeStyle = 'rgba(255,255,255,.07)';
  for (const level of [0, 1]) {
    ctx.beginPath();
    ctx.moveTo(left, fireY(level));
    ctx.lineTo(left + plotW, fireY(level));
    ctx.stroke();
  }
  ctx.fillStyle = 'rgba(198,202,211,.55)';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.fillText('1', left - 6, fireY(1));
  ctx.fillText('0', left - 6, fireY(0));
  ctx.fillStyle = 'rgba(223,227,229,.72)';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillText('开火', left + 6, fireTop + 1);
  ctx.fillStyle = 'rgba(230, 83, 90, .34)';
  drawTrendArea(ctx, samples, 'final', xOf, fireY, fireY(0));
  ctx.lineWidth = 1.6;
  ctx.strokeStyle = TREND_COLORS.final;
  drawTrendStep(ctx, samples, 'final', xOf, fireY);
  ctx.strokeStyle = TREND_COLORS.algorithm;
  drawTrendStep(ctx, samples, 'algorithm', xOf, fireY);
}

function animateTrend() {
  drawTrend();
  requestAnimationFrame(animateTrend);
}

function bindEvents() {
  $$('.tabs button').forEach(button => button.addEventListener('click', () => {
    state.activeTab = button.dataset.tab;
    $$('.tabs button').forEach(item => item.classList.toggle('active', item === button));
    renderParameters();
  }));
  elements.discard.addEventListener('click', () => {
    state.draft = new Map(state.original); renderParameters(); updateDirtyState();
  });
  elements.save.addEventListener('click', saveConfig);
  elements.restart.addEventListener('click', restartAlgorithm);
  $('#history-button').addEventListener('click', showHistory);
  elements.stream.addEventListener('load', () => {
    elements.empty.classList.add('hidden'); $('#mjpeg-status').textContent = '已连接'; drawOverlay();
  });
  elements.stream.addEventListener('error', () => {
    elements.empty.classList.remove('hidden'); $('#mjpeg-status').textContent = '重连中';
    setTimeout(() => { elements.stream.src = `/stream?t=${Date.now()}`; }, 1000);
  });
  window.addEventListener('resize', drawOverlay);
  ['#layer-keypoints', '#layer-target', '#layer-prediction'].forEach(selector => $(selector).addEventListener('change', drawOverlay));
  window.addEventListener('pagehide', () => {
    fetch('/api/v1/control/release', {
      method: 'POST', headers: {'X-Control-Session': state.session}, keepalive: true,
    }).catch(() => {});
  });
  setInterval(() => $('#clock').textContent = new Date().toLocaleTimeString('zh-CN', {hour12: false}), 1000);
}

async function init() {
  $('#host-address').textContent = location.host;
  bindEvents();
  setupGimbalControl();
  setupArmButton();
  await claimControl();
  await loadConfig();
  connectTelemetry();
  requestAnimationFrame(animateTrend);
}

init();
