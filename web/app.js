const $ = (id) => document.getElementById(id);
const TRACK_COLORS = ['#ffb450', '#78dc78', '#78a0f0', '#f078c8', '#e63c3c', '#3ce6e6', '#b469ff', '#e6c83c'];
const trackColor = (c) => TRACK_COLORS[Number(c ?? 0) % TRACK_COLORS.length];
let streamOn = false;
let addrInit = false;

async function api(path, body) {
  try {
    const res = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body || {})
    });
    return await res.json();
  } catch (e) {
    return { ok: false, msg: '请求失败：' + e };
  }
}

function setHint(text, isError) {
  const el = $('hint');
  el.textContent = text || '';
  el.className = 'hint' + (isError ? ' error' : '');
}

function showStream(on) {
  streamOn = on;
  const img = $('stream');
  const ph = $('placeholder');
  if (on) {
    img.src = '/stream?ts=' + Date.now();
    img.hidden = false;
    ph.hidden = true;
  } else {
    img.hidden = true;
    img.removeAttribute('src');
    ph.hidden = false;
  }
}

function renderObjs(objs) {
  const list = $('objList');
  if (objs && objs.length) {
    list.innerHTML = objs.map((o, i) =>
      '<div class="obj-item">' +
        '<span class="dot" style="background:' + trackColor(o.color) + '"></span>' +
        '<span class="idx">#' + Number(o.track_id ?? i+1) + '</span>' +
        '<span>(' + Number(o.fx ?? o.x).toFixed(2) + ', ' + Number(o.fy ?? o.y).toFixed(2) + ')</span>' +
        '<span class="muted">' + Number(o.conf).toFixed(2) + '</span>' +
      '</div>'
    ).join('');
  } else {
    list.innerHTML = '<div class="muted small">暂无目标</div>';
  }
}

async function refresh() {
  let s;
  try {
    const res = await fetch('/api/status');
    s = await res.json();
  } catch (e) {
    return;
  }

  const isHub = s.role === 'hub';
  $('roleBadge').textContent = isHub ? '中心站 + 设备' : '设备端';
  $('roleDot').style.background = s.device_running ? '#16a34a' : '#9ca3af';

  $('hubControls').hidden = !isHub;
  $('hubAddrField').hidden = isHub;
  $('hubBadge').hidden = !isHub;

  const hubUp = s.hub_running || s.hub_online;
  $('hubBadge').textContent = 'hub：' + (hubUp ? '运行中' : '已停止');
  $('hubBadge').className = 'badge ' + (hubUp ? 'ok' : 'off');

  $('devBadge').textContent = (s.dev || '') + '：' + (s.device_running ? '运行中' : '未启动');
  $('devBadge').className = 'badge ' + (s.device_running ? 'ok' : 'off');

  $('videoTitle').textContent = (s.dev || '') + ' 本机画面';
  $('videoSub').textContent = s.device_running ? '实时' : '未启动';

  $('mPersons').textContent = s.persons;
  $('mFps').textContent = Number(s.fps || 0).toFixed(1);
  const st = s.stats || {};
  $('mStats').textContent = '检出 ' + (st.raw || 0) +
    ' · 过矮 ' + (st.drop_height || 0) +
    ' · 区域外 ' + (st.drop_region || 0) +
    ' · 投影失败 ' + (st.drop_projection || 0) +
    ' · 有效 ' + s.persons;

  renderObjs(s.objs);
  window.dispatchEvent(new CustomEvent('device-status', {detail:s}));

  const err = s.error || '';
  $('errorCard').hidden = !err;
  $('errorText').textContent = err;

  if (!isHub) {
    if (!addrInit && s.hub_addr) {
      $('hubAddr').value = s.hub_addr;
      addrInit = true;
    }
    $('btnDevStart').textContent = '启动 ' + (s.dev || '设备');
  } else {
    $('btnDevStart').textContent = '启动 ' + (s.dev || 'cam-A');
  }

  if (s.device_running && !streamOn) {
    showStream(true);
  }
  if (!s.device_running && streamOn) {
    showStream(false);
  }

  if (isHub) {
    $('hubPanel').hidden = false;
    if ($('lab').hidden) refreshHub();
  } else {
    $('hubPanel').hidden = true;
  }
}

async function refreshHub() {
  let s;
  try {
    const res = await fetch('/api/hub/state');
    s = await res.json();
  } catch (e) {
    return;
  }

  const up = !!s.running;
  const ext = !up && !!s.external;
  $('hubSummaryText').textContent = up
    ? 'devices ' + s.devices.length + ' · objs ' + s.objects + ' · windows ' + s.windows
    : (ext ? 'hub 由外部进程启动' : 'hub 未运行');

  const fusion = s.fusion;
  $('fusedFile').hidden = !s.has_fused;
  const chips = $('globalTargets');
  chips.replaceChildren();
  const names = {single:'单路', dual:'双路', multi:'多路', predicted:'预测'};
  if (fusion) {
    const counts = fusion.counts;
    const measured = fusion.targets.filter(r => r.kind !== 'predicted').length;
    $('fusionInfo').textContent = fusion.reason || ('当前实测 ' + measured +
      ' 人 · 累计双路 ' + (counts.dual || 0) + ' 条 · 多路 ' + (counts.multi || 0) +
      ' 条 · 单路 ' + (counts.single || 0) + ' 条 · 预测 ' + (counts.predicted || 0) +
      ' 条 · 迟到帧 ' + (counts.late_frames || 0));
    for (const r of fusion.targets) {
      const chip = document.createElement('span');
      chip.className = 'badge ' + (r.kind === 'dual' ? 'ok' : r.kind);
      const dot = document.createElement('span');
      dot.className = 'dot';
      dot.style.cssText = 'display:inline-block;margin-right:5px;background:' + trackColor(r.color);
      chip.append(dot, 'G' + r.track_id + '  ' + names[r.kind] +
        '  (' + r.x.toFixed(2) + ', ' + r.y.toFixed(2) + ') m');
      chips.append(chip);
    }
  } else $('fusionInfo').textContent = ext ? '仅内置中心站提供实时轨迹' : '等待中心站';

  const hb = $('hashBadge');
  const vals = Object.values(s.world_hashes || {}).filter(Boolean);
  if (up && vals.length > 0) {
    const uniq = Array.from(new Set(vals));
    hb.hidden = false;
    if (uniq.length > 1 || fusion?.reason) {
      hb.textContent = fusion?.reason || '坐标系不一致';
      hb.className = 'badge err';
    } else if (vals.length > 1) {
      hb.textContent = '控制点一致 ' + uniq[0];
      hb.className = 'badge ok';
    } else {
      hb.textContent = 'world_hash ' + uniq[0];
      hb.className = 'badge';
    }
  } else {
    hb.hidden = true;
  }

  const hs = $('hubStream');
  const hp = $('hubPlaceholder');
  if (up) {
    if (hs.hidden) {
      hs.src = '/stream/hub?ts=' + Date.now();
      hs.hidden = false;
      hp.hidden = true;
    }
  } else if (!hs.hidden) {
    hs.hidden = true;
    hs.removeAttribute('src');
    hp.hidden = false;
  }
  hp.textContent = ext ? 'hub 由外部进程启动，页面无法显示汇总数据' : '启动 hub 后显示俯视图';

  const grid = $('deviceGrid');
  const devs = up ? (s.devices || []) : [];
  Array.from(grid.querySelectorAll('.dev-card')).forEach((el) => {
    if (!devs.includes(el.dataset.dev)) el.remove();
  });

  let empty = $('deviceEmpty');
  if (devs.length === 0) {
    if (!empty) {
      empty = document.createElement('div');
      empty.className = 'muted small';
      empty.id = 'deviceEmpty';
      grid.appendChild(empty);
    }
    empty.textContent = up ? '暂无设备连接' : (ext ? '外部 hub，无法读取设备列表' : 'hub 未运行');
  } else if (empty) {
    empty.remove();
  }

  devs.forEach((dev) => {
    let card = grid.querySelector('.dev-card[data-dev="' + dev + '"]');
    if (!card) {
      card = document.createElement('div');
      card.className = 'dev-card';
      card.dataset.dev = dev;
      const name = document.createElement('div');
      name.className = 'dev-name';
      const nm = document.createElement('span');
      nm.textContent = dev;
      const st = document.createElement('span');
      st.className = 'muted';
      st.dataset.role = 'state';
      name.appendChild(nm);
      name.appendChild(st);
      const img = document.createElement('img');
      img.alt = dev;
      img.src = '/stream/device/' + encodeURIComponent(dev) + '?ts=' + Date.now();
      card.appendChild(name);
      card.appendChild(img);
      grid.appendChild(card);
    }
    const rec = (s.recent || {})[dev];
    const stEl = card.querySelector('[data-role="state"]');
    if (stEl) {
      stEl.textContent = rec && rec.length
        ? '(' + Number(rec[rec.length - 1][1]).toFixed(2) + ', ' +
          Number(rec[rec.length - 1][2]).toFixed(2) + ')'
        : '无目标';
    }
  });
}

$('btnHubStart').onclick = async () => {
  const r = await api('/api/hub/start');
  setHint(r.msg, !r.ok);
  refresh();
};

$('btnHubStop').onclick = async () => {
  const r = await api('/api/hub/stop');
  setHint(r.msg, !r.ok);
  refresh();
};

$('btnDevStart').onclick = async () => {
  const body = {};
  if (!$('hubAddrField').hidden) {
    body.hub = $('hubAddr').value.trim();
  }
  const r = await api('/api/device/start', body);
  setHint(r.msg, !r.ok);
  refresh();
};

$('btnDevStop').onclick = async () => {
  const r = await api('/api/device/stop');
  setHint(r.msg, !r.ok);
  refresh();
};

let calibPts = [];
let calibNat = { w: 1920, h: 1080 };

function drawCalib() {
  const svg = $('calibSvg');
  const ns = 'http://www.w3.org/2000/svg';
  svg.innerHTML = '';
  if (calibPts.length > 1) {
    const pl = document.createElementNS(ns, 'polyline');
    pl.setAttribute('points', calibPts.map((p) => p[0] + ',' + p[1]).join(' '));
    pl.setAttribute('fill', 'none');
    pl.setAttribute('stroke', '#f59e0b');
    pl.setAttribute('stroke-width', Math.max(2, calibNat.w * 0.002));
    svg.appendChild(pl);
  }
  calibPts.forEach((p, i) => {
    const c = document.createElementNS(ns, 'circle');
    c.setAttribute('cx', p[0]);
    c.setAttribute('cy', p[1]);
    c.setAttribute('r', calibNat.w * 0.008);
    c.setAttribute('fill', '#dc2626');
    c.setAttribute('stroke', '#ffffff');
    c.setAttribute('stroke-width', Math.max(1, calibNat.w * 0.0015));
    svg.appendChild(c);
    const t = document.createElementNS(ns, 'text');
    t.setAttribute('x', p[0] + calibNat.w * 0.012);
    t.setAttribute('y', p[1] - calibNat.w * 0.01);
    t.setAttribute('fill', '#fca5a5');
    t.setAttribute('font-size', calibNat.w * 0.03);
    t.textContent = String(i + 1);
    svg.appendChild(t);
  });
  $('calibSave').disabled = calibPts.length !== 4;
  const names = ['左上角', '右上角', '右下角', '左下角'];
  const step = $('calibStep');
  if (calibPts.length >= 4) {
    step.textContent = '已点 4/4，点「保存标定」保存';
    step.className = 'calib-step ok';
  } else {
    step.textContent = '已点 ' + calibPts.length + '/4，请点击：' + names[calibPts.length];
    step.className = 'calib-step';
  }
}

async function openCalib() {
  $('calibModal').hidden = false;
  $('calibRoiFull').checked = false;
  let info = { shared: [], shared_file: 'common_ground.json' };
  try {
    info = await (await fetch('/api/calib/info')).json();
  } catch (e) {}
  const worlds = info.shared || [];
  $('calibWorlds').innerHTML = worlds.map((p, i) =>
    '<span>P' + (i + 1) + ' (' + Number(p[0]).toFixed(2) + ', ' + Number(p[1]).toFixed(2) + ')</span>'
  ).join('') +
    '<span class="muted">世界坐标来自 ' + (info.shared_file || 'common_ground.json') +
    (info.world_hash ? '，当前 world_hash ' + info.world_hash : '') + '</span>';
  loadCalibFrame();
}

function loadCalibFrame() {
  calibPts = [];
  drawCalib();
  $('calibStep').textContent = '正在抓取画面...';
  $('calibStep').className = 'calib-step';
  const img = $('calibImg');
  const svg = $('calibSvg');
  const canvas = $('calibCanvas');
  const loading = $('calibLoading');
  canvas.hidden = true;
  loading.hidden = false;
  loading.textContent = '正在抓取画面...';
  img.onload = () => {
    calibNat = { w: img.naturalWidth || 1920, h: img.naturalHeight || 1080 };
    svg.setAttribute('viewBox', '0 0 ' + calibNat.w + ' ' + calibNat.h);
    svg.setAttribute('preserveAspectRatio', 'none');
    loading.hidden = true;
    canvas.hidden = false;
    drawCalib();
  };
  img.onerror = () => {
    loading.textContent = '抓帧失败：摄像头不可用，或设备刚启动请稍候再试';
    $('calibStep').textContent = '抓帧失败';
    $('calibStep').className = 'calib-step err';
  };
  img.src = '/api/calib/frame?ts=' + Date.now();
}

$('calibImg').addEventListener('click', (e) => {
  if (calibPts.length >= 4) return;
  const img = $('calibImg');
  const rect = img.getBoundingClientRect();
  const u = (e.clientX - rect.left) / rect.width * calibNat.w;
  const v = (e.clientY - rect.top) / rect.height * calibNat.h;
  calibPts.push([Math.round(u * 10) / 10, Math.round(v * 10) / 10]);
  drawCalib();
});

$('btnCalib').onclick = openCalib;
$('calibRefresh').onclick = loadCalibFrame;
$('calibClose').onclick = () => {
  $('calibModal').hidden = true;
};
$('calibUndo').onclick = () => {
  calibPts.pop();
  drawCalib();
};
$('calibReset').onclick = () => {
  calibPts = [];
  drawCalib();
};
$('calibSave').onclick = async () => {
  if (calibPts.length !== 4) return;
  $('calibSave').disabled = true;
  const r = await api('/api/calib/save', { points: calibPts, roi_full: $('calibRoiFull').checked });
  const step = $('calibStep');
  if (r.ok) {
    step.className = 'calib-step ok';
    step.textContent = '标定已保存：world_hash ' + r.world_hash + '，有效区域：' +
      (r.roi_source === 'full' ? '整幅画面' : '标定四角') + '。' +
      (r.device_stopped ? '设备已停止，请重新启动。' : '请点击启动设备。') +
      ' 注：四点内样本残差恒近零，不构成精度依据；实际精度请用留出点、已知点校验或九点实验验证。';
    refresh();
  } else {
    step.className = 'calib-step err';
    step.textContent = r.msg || '保存失败';
    $('calibSave').disabled = false;
  }
};

refresh();
setInterval(refresh, 600);
