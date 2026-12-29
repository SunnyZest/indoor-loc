(() => {
  const base = '/api/experiment';
  let state, device, editing = false, selected = 1, lastVersion = '', pending = false;
  let generation = 0, dirty = false, historyLoaded = false, polling = false;
  const fields = [];
  const fmt = n => n == null ? '—' : n.toFixed(3);
  const ratio = (n, total) => total ? (100 * n / total).toFixed(1) + '%' : '—';
  const url = (id, kind) => base + '/' + encodeURIComponent(id) + '/' + kind;

  function notice(text, error = false) {
    $('labAlert').textContent = text;
    $('labAlert').className = error ? 'error' : '';
  }
  for (let i = 1; i <= 9; i++) {
    const row = document.createElement('div');
    row.innerHTML = '<b>P' + i + '</b>';
    fields.push(['X', 'Y'].map(axis => {
      const label = document.createElement('label');
      label.textContent = axis;
      const input = document.createElement('input');
      input.type = 'number';
      input.step = 'any';
      input.setAttribute('aria-label', 'P' + i + ' ' + axis);
      input.oninput = () => { dirty = true; $('verified').checked = false; };
      label.append(input);
      row.append(label);
      return input;
    }));
    $('truthGrid').append(row);
  }

  function fill(points) {
    fields.forEach((pair, i) => pair.forEach((input, j) => input.value = points[i][j]));
    $('verified').checked = false;
  }
  function generate() {
    const world = state?.world;
    if (!world || world.length !== 4) return notice('请先启动已标定的本机设备。', true);
    const pts = [];
    for (const v of [0.2, 0.5, 0.8]) for (const u of [0.2, 0.5, 0.8]) {
      const weights = [(1-u)*(1-v), u*(1-v), u*v, (1-u)*v];
      pts.push([0,1].map(j => Number(world.reduce((sum, p, k) => sum+p[j]*weights[k], 0).toFixed(3))));
    }
    fill(pts);
    dirty = true;
    notice('已在标定区域内部均匀布点，请核对实际位置。');
  }
  $('fillGrid').onclick = generate;
  $('loadTruth').onclick = () => $('truthFile').click();
  $('truthFile').onchange = async event => {
    const file = event.target.files[0];
    event.target.value = '';
    if (!file) return;
    try {
      const rows = (await file.text()).replace(/^\uFEFF/, '').trim().split(/\r?\n/).map(line =>
        line.split(',').map(c => c.trim().replace(/^"|"$/g,'')));
      if (rows.shift().join(',').toLowerCase() !== 'point_id,x,y' || rows.length !== 9) throw Error();
      rows.sort((a,b) => Number(a[0])-Number(b[0]));
      if (rows.some((r,i) => r.length !== 3 || Number(r[0]) !== i+1 ||
          r.some(c => !c || !Number.isFinite(Number(c))))) throw Error();
      fill(rows.map(r => r.slice(1).map(Number)));
      dirty = true;
      notice('已导入九个坐标，请核对。');
    } catch {
      notice('请导入表头为 point_id,X,Y 的 CSV，点号为 1 至 9。', true);
    }
  };
  async function history() {
    const res = await fetch(base + '/history');
    const {ids} = await res.json();
    const select = $('pastRuns');
    const previous = select.value;
    select.replaceChildren(new Option('历史实验（' + ids.length + '）', ''));
    for (const id of ids) select.add(new Option(id, id));
    if (ids.includes(previous)) select.value = previous;
    select.onchange();
    historyLoaded = true;
  }
  $('pastRuns').onchange = () => {
    const key = $('pastRuns').value;
    $('pastZip').hidden = !key;
    $('pastZip').href = url(key, 'zip');
  };

  function details(run) {
    $('smoothAvg').textContent = run.filtered_mean == null ? '—' : fmt(run.filtered_mean)+' m';
    $('compareText').textContent = '';
    $('compareFile').hidden = true;
    $('completed').textContent = run.complete + ' / 9';
    const sum = field => run.points.reduce((n,p) => n+p[field], 0);
    $('coverage').textContent = ratio(sum('valid'), sum('total'));
    $('average').textContent = run.mean == null ? '—' : fmt(run.mean) + ' m';
    $('verdict').textContent = run.verdict;
    $('verdict').style.color = run.mean == null ? '#64748b' : run.verdict === '通过' ? '#047857' : '#b91c1c';
    $('rule').textContent = '每点 ≥ ' + run.minimum + ' 帧 · 九点平均 ≤ ' + run.threshold.toFixed(2) + ' m';
    $('pointRows').replaceChildren();
    $('pointGrid').replaceChildren();
    for (const p of run.points) {
      const btn = document.createElement('button');
      btn.className = p.ready ? 'ready' : p.attempted ? 'short' : '';
      btn.innerHTML = '<b>P' + p.id + '</b>(' + p.truth.join(', ') + ')<span>' +
        (p.ready ? '已完成 · ' + p.valid + ' 帧' : p.attempted ? '需重采 · ' + p.valid + ' 帧' : '待采样') + '</span>';
      btn.onclick = () => { selected = p.id; render(); };
      $('pointGrid').append(btn);
      const tr = $('pointRows').insertRow();
      for (const value of ['P'+p.id, p.truth.join(', '), p.valid ? fmt(p.x)+', '+fmt(p.y) : '—',
        p.valid+' / '+p.total, ratio(p.valid,p.total), fmt(p.bias), fmt(p.mean), fmt(p.filtered?.mean), fmt(p.p95), fmt(p.max)]) {
        tr.insertCell().textContent = value;
      }
    }
    $('plots').hidden = !sum('valid');
    if (sum('valid')) for (const kind of ['errors', 'positions']) {
      $(kind).src = url(run.id, kind) + '?v=' + run.revision;
    }
  }

  function render() {
    if (!state) return;
    const {run, progress, online, compatible} = state;
    const setup = !run || editing;
    $('setup').hidden = !setup;
    $('workbench').hidden = setup;
    $('newRun').hidden = setup;
    $('backRun').hidden = !run;
    $('newRun').disabled = !!progress || pending;
    $('exportRun').hidden = !run || !!progress || setup;
    $('startRun').disabled = pending || !online;
    $('labDevice').textContent = (device?.dev || '本机') + ' · ' +
      (online ? '正在接收本机帧' : '请先启动中心站和本机设备，等待视频帧') +
      (run && !setup ? ' · ' + run.id : '');
    if (setup) {
      if (!dirty && online && state.world?.length === 4) generate();
      return;
    }
    $('compareRow').hidden = device?.role !== 'hub' || !run.revision || !!progress;
    const version = run.id + '/' + run.revision;
    if (version !== lastVersion) {
      lastVersion = version;
      details(run);
      selected = run.points.find(p => !p.ready)?.id || selected;
    }
    if (progress) selected = progress.pid;
    const p = run.points[selected-1];
    Array.from($('pointGrid').children).forEach((btn, i) => {
      btn.disabled = pending || !!progress;
      btn.setAttribute('aria-pressed', String(i+1 === selected));
    });
    $('exportRun').href = url(run.id, 'zip');
    $('target').textContent = 'P' + selected + ' 目标位置 (' + p.truth.join(', ') + ') m';
    $('timer').textContent = progress ? '剩余 ' + Math.max(0,run.seconds-progress.elapsed).toFixed(1)+' 秒' : run.seconds+' 秒 / 点';
    $('take').textContent = p.attempted ? '重新采样 P'+selected : '开始采样 P'+selected;
    $('take').disabled = !online || !compatible || pending;
    $('take').hidden = !!progress;
    $('cancelTake').hidden = !progress;
    $('cancelTake').disabled = pending;
    $('sampleTime').max = run.seconds;
    $('sampleTime').value = progress?.elapsed || 0;
    $('guidance').textContent = !online ? '等待本机设备上线。' : !compatible ? '标定或参数已变化，请新建实验。' :
      progress ? '请保持静止。有效帧 ' + progress.valid + ' / ' + progress.total :
      state.message + (run.complete === 9 ? ' 可导出本轮结果。' : ' 站稳后点击采样。');
    showLive();
  }

  function showLive() {
    const person = device?.objs?.[0];
    const stats = device?.stats || {};
    const reason = stats.drop_projection ? '投影失败' : stats.drop_region ? '落脚点在区域外' :
      stats.drop_height ? '检测框过矮' : '未检出人员';
    $('live').textContent = !state?.online ? '无实时数据' : device?.persons === 1 && person ?
      '当前 (' + fmt(person.x) + ', ' + fmt(person.y) + ') m' : device?.persons ? '区域内多人，仅采单人帧' : reason;
  }
  window.addEventListener('device-status', e => {
    device = e.detail;
    if (!$('lab').hidden) {
      showLive();
      if (device.error) notice(device.error, true);
    }
  });

  async function command(action, body) {
    if (pending) return;
    ++generation;
    pending = true;
    notice('');
    render();
    const result = await api(base+'/'+action, body);
    pending = false;
    if (result.ok) {
      state = result;
      editing = false;
      if (action === 'start') historyLoaded = false;
    } else notice(result.msg || '请求失败，请核对输入。', true);
    render();
  }
  $('compareBtn').onclick = async () => {
    const key = state.run.id;
    const version = lastVersion;
    try {
      const data = await (await fetch(url(key,'comparison'))).json();
      if (version !== lastVersion) return;
      $('compareText').textContent = data.mean ?
        '共同帧 · 本机原始 ' + fmt(data.mean.raw) + ' m · 本机滤波 ' +
        fmt(data.mean.filtered) + ' m · 双机 ' + fmt(data.mean.dual) + ' m' :
        '双机共同帧满足要求的点位 ' + data.complete + ' / 9。每点需至少 20 帧。';
      $('compareFile').href = url(key,'comparison.csv');
      $('compareFile').hidden = false;
    } catch {
      $('compareText').textContent = '未找到本轮融合记录，请确认两路已启动并使用本轮中心站数据。';
    }
  };
  $('startRun').onclick = () => {
    const truth = fields.map(pair => pair.map(input => input.valueAsNumber));
    const seconds = $('duration').valueAsNumber;
    if (!truth.flat().every(Number.isFinite) || !Number.isInteger(seconds) || seconds < 3 || seconds > 30)
      return notice('请填写全部坐标和 3 至 30 秒的整数时长。', true);
    if (!$('verified').checked) return notice('请核对真值并勾选确认。', true);
    command('start', {truth, seconds});
  };
  $('newRun').onclick = () => {
    editing = true;
    fill(state.run.points.map(p => p.truth));
    dirty = true;
    notice('创建新实验后，上一轮仍可在历史实验中下载。');
    render();
  };
  $('backRun').onclick = () => { editing = false; notice(''); render(); };
  $('take').onclick = () => {
    if (state.run.points[selected-1].ready && !confirm('成功重采后将替换此点数据，继续吗？')) return;
    command('sample', {key:state.run.id, pid:selected});
  };
  $('cancelTake').onclick = () => command('cancel', {key:state.run.id});

  async function poll() {
    if ($('lab').hidden || pending || polling) return;
    polling = true;
    const token = ++generation;
    try {
      const res = await fetch(base, {cache:'no-store'});
      const data = await res.json();
      if (token !== generation) return;
      if (state?.run?.id !== data.run?.id) historyLoaded = false;
      state = data;
      render();
      if (!historyLoaded) await history();
    } catch {
      notice('无法读取实验状态，请检查本机控制台连接。', true);
    } finally {
      polling = false;
    }
  }
  function tab(lab) {
    document.body.classList.toggle('measuring', lab);
    $('lab').hidden = !lab;
    $('labTab').setAttribute('aria-pressed', String(lab));
    $('monitorTab').setAttribute('aria-pressed', String(!lab));
    $(lab ? 'labVideo' : 'monitorVideo').append($('stream'), $('placeholder'));
    if (lab) poll();
  }
  $('monitorTab').onclick = () => tab(false);
  $('labTab').onclick = () => tab(true);
  setInterval(poll, 400);
})();
