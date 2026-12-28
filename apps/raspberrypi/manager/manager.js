'use strict';

const el = id => document.getElementById(id);
const form = el('settings');
const selected = new Set();
let device, dirty = false, busy = false, polling = false, preview, wanted, notice = '';
let items = [], cursor = '', current = 0, pageRequest;
let refreshOnClose = false;
let reserveDirty = false;

async function request(path, body, signal) {
  const options = {signal};
  if (body !== undefined) {
    options.method = 'POST';
    options.headers = {'X-Higgs-Action':'1', 'Content-Type':'application/json'};
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  if (!response.ok) throw Error((await response.text()).trim());
  return response.json();
}

function node(tag, text, className = '') {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

function showPage(id) {
  if (id !== 'monitor') stopPreview();
  for (const page of document.querySelectorAll('main')) page.hidden = page.id !== id;
  for (const tab of document.querySelectorAll('nav button')) {
    if (tab.dataset.page === id) tab.setAttribute('aria-current','page');
    else tab.removeAttribute('aria-current');
  }
  if (id === 'records') loadPage();
  refresh();
}

for (const tab of document.querySelectorAll('nav button')) tab.onclick = () => showPage(tab.dataset.page);
el('browse').onclick = () => showPage('records');

let liveSession, liveURL;

function expandPreview(expand) {
  el('viewfinder').classList.toggle('expanded',expand);
  el('expand').textContent = expand ? '缩小取景' : '放大取景';
  el('expand').setAttribute('aria-pressed',String(expand));
}

function clearFrame(message) {
  el('liveFrame').replaceChildren();
  el('liveFrame').hidden = true;
  el('liveMessage').textContent = message;
  if (liveURL) URL.revokeObjectURL(liveURL);
  liveURL = null;
}

function stopPreview() {
  if (!liveSession) return;
  clearTimeout(liveSession.timer);
  clearTimeout(liveSession.stale);
  liveSession.request?.abort();
  liveSession = null;
  clearFrame('');
  expandPreview(false);
  el('livePanel').hidden = true;
  el('liveToggle').setAttribute('aria-expanded','false');
  el('liveToggle').textContent = '开启预览';
}

// Only schedule the next request after download and decode. Large frames
// reduce the refresh rate, and late responses from a closed session are ignored.
async function nextFrame(session) {
  const started = performance.now();
  const controller = new AbortController();
  session.request = controller;
  const timeout = setTimeout(() => controller.abort(),2500);
  let interval = 250;
  let url;
  try {
    const response = await fetch('/live.jpg?after=' + session.stamp, {
      signal:controller.signal, cache:'no-store', headers:{'X-Higgs-Action':'1'}
    });
    if (response.status === 204) return;
    if (!response.ok) throw Error('相机预览暂不可用');
    const jpeg = await response.blob();
    const image = new Image();
    image.alt = '相机实时取景';
    image.src = url = URL.createObjectURL(jpeg);
    await image.decode();
    if (session !== liveSession) return;
    interval = Math.max(250,Math.min(1200,1000*jpeg.size/(2*1024*1024)));
    session.stamp = response.headers.get('X-Frame-ID') || '';
    clearTimeout(session.stale);
    clearFrame('');
    el('liveFrame').append(image);
    el('liveFrame').hidden = false;
    liveURL = url;
    url = null;
    session.stale = setTimeout(() => clearFrame('画面已中断，正在重连…'),2500);
  } catch {
    if (session === liveSession) {
      interval = 1000;
      clearFrame('预览连接中断，正在重试…');
    }
  } finally {
    if (url) URL.revokeObjectURL(url);
    clearTimeout(timeout);
    if (session === liveSession) {
      const delay = Math.max(0,interval-(performance.now()-started));
      session.timer = setTimeout(() => nextFrame(session),delay);
    }
  }
}

el('liveToggle').onclick = () => {
  if (liveSession) return stopPreview();
  el('liveToggle').textContent = '关闭预览';
  el('liveToggle').setAttribute('aria-expanded','true');
  el('livePanel').hidden = false;
  clearFrame('正在获取相机画面…');
  liveSession = {stamp:''};
  liveSession.stale = setTimeout(() => clearFrame('等待画面，请检查相机和采集程序版本'),5000);
  nextFrame(liveSession);
};
el('guides').onchange = () => el('liveFrame').classList.toggle('grid',el('guides').checked);
el('expand').onclick = () => expandPreview(!el('viewfinder').classList.contains('expanded'));
document.addEventListener('keydown',event => {
  if (event.key === 'Escape' && liveSession) expandPreview(false);
});
document.addEventListener('visibilitychange',() => { if (document.hidden) stopPreview(); });
window.addEventListener('pagehide',stopPreview);

function fileLink(name) {
  const link = node('a', name);
  link.href = '/downloads/' + encodeURIComponent(name);
  link.download = name;
  return link;
}

function controls() {
  const running = ['active','activating','reloading'].includes(device?.active);
  const locked = busy || !device?.mounted || device.job.Busy;
  el('start').disabled = busy || running || !device?.mounted;
  el('stop').disabled = busy || !running;
  el('liveToggle').disabled = !liveSession && device?.active !== 'active';
  el('save').disabled = busy || !device || !dirty;
  el('saveReserve').disabled = busy || !device?.mounted || !reserveDirty;
  el('exportBtn').disabled = locked || !device.pending;
  el('cleanup').disabled = locked || Boolean(wanted);
  el('exportSelection').disabled = locked || !selected.size || selected.size > 5000;
}

function updateRecording(s) {
  const free = s.free == null ? '—' : (s.free / 1e9).toFixed(1) + ' GB';
  el('free').textContent = free;
  el('rotationFree').textContent = '可用 ' + free;
  const input = el('reserveGB');
  const rotation = s.rotation;
  if (!reserveDirty) input.value = rotation.reserveGB || '';
  if (s.capacity) input.max = Math.ceil(s.capacity / 1e9) - 1;
  else input.removeAttribute('max');
  const status = el('recordingStatus');
  let warning = rotation.error;
  if (s.capacity && rotation.reserveGB * 1e9 >= s.capacity) warning = '录像预留空间过大，请在相机设置中调低阈值';
  else if (rotation.paused) warning = '原片录像暂停，车牌采集和识别继续。请检查 SSD 空间和写入状态。';
  else if (s.receiving && s.config.Record && !rotation.managed) warning = '等待录像分段，循环清理尚未启动';
  status.classList.toggle('warning', Boolean(warning));
  status.textContent = warning || (rotation.managed ? '循环录像中 · 预留 ' + rotation.reserveGB + ' GB' : '');
}

function updateJob(job) {
  const files = job.Files || [];
  el('job').textContent = job.Busy ? '正在打包…' : job.Error || (files.length ? '本次已生成 ' + files.length + ' 个分包' : '');
  if (!wanted || job.Busy) return;
  const {id, selection} = wanted;
  wanted = null;
  if (id !== job.ID) {
    notice = '导出任务已切换，请在采集监控中查看采集包';
    return;
  }
  if (!job.Error && selection) for (const key of selection) selected.delete(key);
  if (viewer.open) refreshOnClose = true;
  else if (!el('records').hidden) loadPage();
  if (!files.length || job.Error) return;
  const link = fileLink(files[0]);
  if (files.length > 1) {
    link.href = '/batch?id=' + id;
    link.download = 'higgs-export-' + id + '.tar';
  }
  document.body.append(link);
  link.click();
  link.remove();
}

for (const option of form.elements.Format.options) form.elements.NightFormat.add(option.cloneNode(true));
function cameraFields() {
  const {Source, RTSPURL} = form.elements;
  for (const label of form.querySelectorAll('[data-source]')) {
    label.hidden = !label.dataset.source.split(' ').includes(Source.value);
    for (const field of label.querySelectorAll('input,select')) field.disabled = label.hidden;
  }
  RTSPURL.required = !device?.rtspConfigured;
  RTSPURL.placeholder = RTSPURL.required ? 'rtsp://主机:端口/路径' : '已保存，留空沿用原地址';
  el('fpsLabel').textContent = Source.value === 'rtsp' ? '取帧上限（fps）' : '帧率（fps）';
  const hot = Source.value === 'dual' && device?.config.Source === 'dual';
  el('restartHint').textContent = hot
    ? '模式和阈值保存后在线生效。相机参数下次启用该镜头时生效。更改录像或漏检采集开关会重启采集。'
    : '更改设置会重启正在采集的相机。';
  el('sourceHint').textContent = {
    dual:'自动模式下，两条阈值之间保持当前镜头。请先确认两台相机的编号、节点和视频模式。',
    libcamera:'使用相机支持的分辨率和帧率。曝光填 0 时由相机自动调节。',
    v4l2:'请选择视频采集节点及其支持的格式和尺寸。优先选 MJPEG，减少转码开销。',
    rtsp:'分辨率由网络相机决定。优先用 TCP，断线后自动重连。地址保存后不回显。'
  }[Source.value];
}

function updateDual(s) {
  const d = s.dual;
  const names = {day:'白天 IMX296',night:'夜间 IMX462'};
  const info = [];
  if (d) {
    info.push(names[d.Active] || '等待画面', d.Lux == null ? '照度未知' : d.Lux.toFixed(1) + ' lx');
    if (d.Starting) info.push('正在启动' + names[d.Starting]);
    else if (d.Pending) info.push('等待转入' + names[d.Pending]);
    if (d.SensorError) info.push('BH1750 不可用');
    if (d.Failed) info.push(names[d.Failed] + '取流异常');
    if (d.Deferred) info.push('镜头参数待下次启用');
  } else info.push(s.config.Source === 'dual' ? '等待双摄状态' : '保存后启用双摄');
  el('dualStatus').hidden = s.config.Source !== 'dual';
  for (const id of ['dualStatus','dualState']) {
    el(id).textContent = info.join(' · ');
    el(id).classList.toggle('warning',Boolean(d?.SensorError || d?.Failed));
  }
}

function updateCamera(s) {
  updateDual(s);
  const c = s.config;
  el('sourceName').textContent = {
    dual:({auto:'自动昼夜',day:'固定白天',night:'固定夜间'})[c.Mode],
    libcamera:'libcamera · 相机 ' + c.Camera,
    v4l2:'V4L2 · ' + c.Device,
    rtsp:'RTSP · ' + c.Transport.toUpperCase()
  }[c.Source];
  if (dirty) return;
  for (const [key,value] of Object.entries(c)) {
    const input = form.elements[key];
    if (typeof value === 'boolean') input.checked = value;
    else input.value = value;
  }
  el('videoDevices').replaceChildren(...s.videoDevices.map(path => new Option(path,path)));
  cameraFields();
}

async function refresh() {
  if (polling) return;
  polling = true;
  try {
    const s = await request('/status');
    device = s;
    if (!['active','activating','reloading'].includes(s.active)) stopPreview();
    el('active').textContent = ({
      active:s.receiving ? '采集中' : (s.config.Source === 'rtsp' ? '等待网络视频' : '等待相机画面'), activating:'正在启动',
      deactivating:'正在停止', inactive:'已停止', failed:'采集失败'
    })[s.active] || '状态未知';
    el('active').classList.toggle('live', Boolean(s.receiving));
    el('pending').textContent = s.pending ?? '—';
    updateRecording(s);
    if (!el('monitor').hidden && preview !== s.preview) {
      preview = s.preview;
      el('photo').hidden = !preview;
      el('empty').hidden = !!preview;
      if (preview) el('photo').src = '/preview?t=' + preview;
    }
    updateCamera(s);
    updateJob(s.job);
    el('alert').textContent = [s.mounted ? '' : 'SSD 未挂载，采集不可用',notice].filter(Boolean).join(' · ');
    el('downloads').replaceChildren(...(s.files || []).map(name => {
      const li = document.createElement('li');
      li.append(fileLink(name));
      return li;
    }));
  } catch (error) {
    device = null;
    el('active').textContent = '连接失败';
    el('active').classList.remove('live');
    el('alert').textContent = error.message;
  } finally {
    polling = false;
    controls();
  }
}

async function act(path, body = {}) {
  if (busy) return;
  busy = true;
  controls();
  notice = '';
  try {
    const result = await request(path,body);
    if (path.startsWith('/export')) {
      wanted = {id:result.ID,selection:body.ids};
      if (device) device.job = result;
      el('job').textContent = '正在打包…';
    }
    if (path === '/config') {
      form.elements.RTSPURL.value = '';
      dirty = false;
      notice = '设置已保存';
    }
    if (path === '/rotation') {
      reserveDirty = false;
      el('rotationNotice').textContent = '已保存 · 预留 ' + result.reserveGB + ' GB';
    }
  } catch (error) {
    notice = error.message;
    if (path === '/rotation') el('rotationNotice').textContent = notice;
    el('alert').textContent = notice;
  } finally {
    busy = false;
    controls();
    await refresh();
  }
}

el('start').onclick = () => act('/start');
el('stop').onclick = () => act('/stop');
el('exportBtn').onclick = () => act('/export');
el('exportSelection').onclick = () => act('/export/selected',{ids:[...selected]});

el('cleanup').onclick = async () => {
  if (busy) return;
  busy = true;
  controls();
  const status = el('cleanupStatus');
  const dialog = el('cleanupDialog');
  status.textContent = '正在统计已导出内容…';
  try {
    const plan = await request('/cleanup/preview',{});
    if (!plan.records && !plan.packages) {
      status.textContent = '暂无已导出内容可清理';
      return;
    }
    const size = plan.bytes >= 2 ** 30 ? (plan.bytes / 2 ** 30).toFixed(2) + ' GiB' :
      (plan.bytes / 2 ** 20).toFixed(1) + ' MiB';
    const counts = plan.records + ' 条已导出记录、' + plan.packages + ' 个采集包';
    el('cleanupSummary').textContent = counts + '，合计约 ' + size;
    status.textContent = '';
    dialog.returnValue = 'cancel';
    dialog.showModal();
    await new Promise(resolve => dialog.addEventListener('close',resolve,{once:true}));
    if (dialog.returnValue !== 'delete') return;
    status.textContent = '正在清理…';
    await request('/cleanup',{token:plan.token});
    status.textContent = '已清理 ' + counts;
    selected.clear();
    selectionState();
    if (viewer.open) refreshOnClose = true;
    else if (!el('records').hidden) loadPage();
  } catch (error) {
    status.textContent = error.message;
  } finally {
    busy = false;
    controls();
    await refresh();
  }
};
el('reserveGB').oninput = () => {
  reserveDirty = true;
  el('rotationNotice').textContent = '单独保存，立即生效，不重启相机。';
  controls();
};
el('rotation').onsubmit = event => {
  event.preventDefault();
  const reserveGB = el('reserveGB').valueAsNumber;
  if (reserveGB > device.rotation.reserveGB && reserveGB * 1e9 > device.free &&
      !confirm('新阈值高于当前可用空间，循环录像将永久删除旧分段。确认保存？')) return;
  act('/rotation',{reserveGB});
};

form.oninput = () => {
  dirty = true;
  const {DarkLux,BrightLux,Source} = form.elements;
  BrightLux.setCustomValidity(Source.value==='dual' && DarkLux.valueAsNumber >= BrightLux.valueAsNumber ? '转白天的照度必须高于转夜间的照度' : '');
  controls();
};
form.elements.Source.onchange = cameraFields;
cameraFields();
form.onsubmit = event => {
  event.preventDefault();
  if (!device || busy) return;
  const values = {...device.config};
  for (const input of form.elements) {
    if (!input.name || input.disabled) continue;
    values[input.name] = input.type === 'checkbox' ? input.checked :
      input.type === 'number' || input.name === 'LightAddress' ? Number(input.value) : input.value;
  }
  act('/config',values);
};

function parameters() {
  const params = new URLSearchParams({q:el('query').value.trim(),state:el('state').value,result:el('result').value});
  if (el('date').value) {
    // A local calendar day can have 23 or 25 hours.
    const date = new Date(el('date').value + 'T00:00:00');
    params.set('from',date.getTime());
    date.setDate(date.getDate()+1);
    params.set('until',date.getTime());
  }
  return params;
}

function selectionState() {
  const checks = el('list').querySelectorAll('input');
  let count = 0;
  for (const check of checks) {
    check.checked = selected.has(check.value);
    if (check.checked) count++;
  }
  el('all').disabled = !checks.length;
  el('all').checked = count > 0 && count === checks.length;
  el('all').indeterminate = count > 0 && count < checks.length;
  el('bar').hidden = el('clear').hidden = !selected.size;
  el('count').textContent = selected.size > 5000 ? '单次最多 5000 条' : '已选 ' + selected.size + ' 条';
  controls();
}

function toggle(id, on) {
  if (on) selected.add(id);
  else selected.delete(id);
}

el('all').onchange = () => {
  for (const row of items) toggle(row.id,el('all').checked);
  selectionState();
};
el('clear').onclick = () => { selected.clear(); selectionState(); };
el('filterToggle').onclick = () => {
  el('options').hidden = !el('options').hidden;
  el('filterToggle').setAttribute('aria-expanded',String(!el('options').hidden));
};

function displayTime(row, full = false) {
  const d = new Date(row.capturedAt);
  const pad = n => String(n).padStart(2,'0');
  return (full ? d.getFullYear() + '-' : '') + pad(d.getMonth()+1) + '-' + pad(d.getDate()) +
    ' ' + [d.getHours(),d.getMinutes(),d.getSeconds()].map(pad).join(':');
}
function stateText(row) { return row.exported ? '已导出' : '待导出'; }

function entry(row, index) {
  const line = node('div','','entry');
  const label = node('label','');
  const check = document.createElement('input');
  check.type = 'checkbox';
  check.value = row.id;
  check.setAttribute('aria-label','选择 ' + displayTime(row));
  check.onchange = () => { toggle(row.id,check.checked); selectionState(); };
  label.append(check);
  const open = node('button','','open');
  const image = new Image();
  image.alt = '缩略图';
  image.loading = 'lazy';
  image.decoding = 'async';
  image.src = '/photo/' + row.id + '?thumb';
  const meta = node('span','','meta');
  const title = row.plates.map(p => p.number || '未读出').join(' · ') || '未定位';
  meta.append(node('b',title),node('time',displayTime(row)));
  const tag = node('span',stateText(row), 'tag ' + (row.exported ? 'exported' : 'pending'));
  if (row.result === 'review') tag.append(node('span','待核对','warning'));
  open.append(image,meta,tag);
  open.onclick = () => display(index);
  line.append(label,open);
  return line;
}

async function loadPage(append = false) {
  pageRequest?.abort();
  const controller = new AbortController();
  pageRequest = controller;
  const params = parameters();
  if (append) params.set('before',cursor);
  else {
    items = [];
    cursor = '';
    el('list').replaceChildren();
  }
  el('filterToggle').classList.toggle('applied',Boolean(el('date').value || params.get('state') || params.get('result')));
  el('more').hidden = true;
  el('loadState').textContent = '正在读取记录…';
  try {
    const data = await request('/records?' + params,undefined,controller.signal);
    if (controller.signal.aborted) return;
    cursor = data.next;
    for (const row of data.items) {
      el('list').append(entry(row,items.length));
      items.push(row);
    }
    const status = !items.length ? '没有匹配的采集记录' : cursor ? '' : '共 ' + items.length + ' 条记录';
    el('loadState').textContent = status + (data.skipped ? '  ·  ' + data.skipped + ' 条元数据读取失败' : '');
  } catch (error) {
    if (controller.signal.aborted) return;
    el('loadState').textContent = error.message;
    if (viewer.open) el('imageState').textContent = '加载失败，请重试';
  } finally {
    if (pageRequest === controller) {
      pageRequest = null;
      el('more').hidden = !cursor;
      selectionState();
    }
  }
}

let debounce;
function filter() {
  clearTimeout(debounce);
  selected.clear();
  selectionState();
  loadPage();
}
el('filters').onsubmit = event => {event.preventDefault(); filter();};
el('filters').onreset = () => setTimeout(filter,0);
el('query').oninput = () => {clearTimeout(debounce); debounce = setTimeout(filter,320);};
for (const id of ['date','state','result']) el(id).onchange = filter;
el('reload').onclick = () => { refresh(); loadPage(); };
el('more').onclick = () => loadPage(true);

const viewer = el('viewer'), stage = el('stage'), frame = el('frame'), scene = el('scene');
let scale = 1, x = 0, y = 0, width = 0, height = 0;
const clamp = (n,limit) => Math.max(-limit,Math.min(n,limit));

function transform(animate = false, swipe = 0) {
  x = clamp(x,Math.max(0,(width*scale - stage.clientWidth)/2));
  y = clamp(y,Math.max(0,(height*scale - stage.clientHeight)/2));
  frame.style.transition = animate ? 'transform 180ms ease-out' : 'none';
  frame.style.transform = 'translate(' + (x+swipe) + 'px,' + y + 'px) scale(' + scale + ')';
  el('zoom').textContent = scale === 1 ? '放大' : '还原';
}

function fit() {
  if (!viewer.open || !scene.naturalWidth) return;
  const ratio = Math.min(stage.clientWidth / scene.naturalWidth,stage.clientHeight / scene.naturalHeight);
  width = scene.naturalWidth * ratio;
  height = scene.naturalHeight * ratio;
  frame.style.width = width + 'px';
  frame.style.height = height + 'px';
  scale = 1;
  transform();
}
new ResizeObserver(fit).observe(stage);

function showPlate(p) {
  const polygon = document.createElementNS('http://www.w3.org/2000/svg','polygon');
  polygon.setAttribute('points',p.corners.map(([a,b]) => [a*1000,b*1000].join(',')).join(' '));
  el('boxes').append(polygon);
  const xs = p.corners.map(pt => pt[0]), ys = p.corners.map(pt => pt[1]);
  const left = Math.min(...xs), top = Math.min(...ys);
  const w = Math.max(...xs)-left, h = Math.max(...ys)-top;
  const card = node('button','','plate');
  if (w > 0 && h > 0) {
    const canvas = document.createElement('canvas');
    const factor = Math.min(scene.naturalWidth,512/w,256/h*scene.naturalWidth/scene.naturalHeight);
    canvas.width = Math.max(1,Math.round(w*factor));
    canvas.height = Math.max(1,Math.round(h*factor*scene.naturalHeight/scene.naturalWidth));
    canvas.getContext('2d').drawImage(scene,left*scene.naturalWidth,top*scene.naturalHeight,
      w*scene.naturalWidth,h*scene.naturalHeight,0,0,canvas.width,canvas.height);
    card.append(canvas);
    card.onclick = () => {
      scale = Math.min(8, Math.max(1,.78*stage.clientWidth/(w*width)));
      x = (.5-left-w/2)*width*scale;
      y = (.5-top-h/2)*height*scale;
      transform(true);
    };
  }
  const summary = node('span','','meta');
  const tags = [p.color && p.color+'牌',p.doubleRow?'双层':'单层',p.fallback && '补读',p.problem].filter(Boolean);
  summary.append(node('b',p.number || '未读出'),node('small',tags.join(' · '),p.problem?'warning':''));
  if (p.predicted && p.predicted !== p.number) summary.append(node('small','原始读数 ' + p.predicted));
  card.append(summary);
  el('plates').append(card);
}

function display(index) {
  const row = items[index];
  if (!row) return;
  clearTimeout(debounce);
  current = index;
  if (!viewer.open) viewer.showModal();
  viewer.scrollTop = 0;
  el('pick').checked = selected.has(row.id);
  el('position').textContent = (index+1) + ' / ' + items.length + (cursor ? '+' : '');
  el('prev').disabled = index === 0;
  el('next').disabled = index === items.length-1 && !cursor;
  el('when').textContent = displayTime(row,true);
  el('status').textContent = stateText(row);
  el('model').textContent = row.model;
  el('boxes').replaceChildren();
  el('plates').replaceChildren();
  el('imageState').textContent = '正在载入原图…';
  frame.style.visibility = 'hidden';
  scale = 1;
  transform();
  scene.onload = () => {
    fit();
    frame.style.visibility = 'visible';
    el('imageState').textContent = '';
    for (const plate of row.plates) showPlate(plate);
    if (!row.plates.length) el('plates').textContent = '这帧未定位到车牌';
  };
  scene.onerror = () => el('imageState').textContent = '原图读取失败';
  scene.src = '/photo/' + row.id;
}
async function move(delta) {
  const target = current + delta;
  if (target === items.length && cursor) {
    if (pageRequest) return;
    el('imageState').textContent = '正在加载下一页…';
    await loadPage(true);
    if (!viewer.open || current !== target-1) return;
    if (!items[target]) {
      el('next').disabled = !cursor;
      if (!cursor) el('imageState').textContent = '';
      return;
    }
  }
  if (items[target]) display(target);
}

el('prev').onclick = () => move(-1);
el('next').onclick = () => move(1);
el('zoom').onclick = () => {scale = scale === 1 ? 2.5 : 1; transform(true);};
el('pick').onchange = () => {toggle(items[current].id,el('pick').checked); selectionState();};
el('close').onclick = () => viewer.close();
viewer.onclose = () => {
  pointers.clear();
  scene.onload = scene.onerror = null;
  scene.removeAttribute('src');
  el('plates').replaceChildren();
  if (refreshOnClose) {
    refreshOnClose = false;
    loadPage();
    return;
  }
  if (items[current]) el('list').children[current]?.scrollIntoView({block:'nearest'});
};
viewer.onkeydown = event => {
  if (event.key === 'ArrowLeft') move(-1);
  if (event.key === 'ArrowRight') move(1);
};

// One finger switches records at fit size, or pans a zoomed image.
// After a pinch, lifting one finger must never turn into a swipe.
const pointers = new Map();
let gesture;
function touchPosition() {
  const [a,b] = pointers.values();
  const rect = stage.getBoundingClientRect();
  return {
    x:(a.clientX+(b||a).clientX)/2-rect.left-rect.width/2,
    y:(a.clientY+(b||a).clientY)/2-rect.top-rect.height/2,
    distance:b ? Math.max(1,Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY)) : 0
  };
}
function beginGesture(swipe) {
  gesture = {...touchPosition(),scale,x0:x,y0:y,swipe};
}
stage.onpointerdown = event => {
  if (pointers.size >= 2) return;
  stage.setPointerCapture(event.pointerId);
  pointers.set(event.pointerId,event);
  beginGesture(pointers.size === 1 && scale === 1);
};
stage.onpointermove = event => {
  if (!pointers.has(event.pointerId)) return;
  pointers.set(event.pointerId,event);
  const at = touchPosition();
  if (gesture.swipe) {
    transform(false,at.x-gesture.x);
    return;
  }
  if (gesture.distance) scale = Math.min(8,Math.max(1,gesture.scale*at.distance/gesture.distance));
  x = at.x-(gesture.x-gesture.x0)*scale/gesture.scale;
  y = at.y-(gesture.y-gesture.y0)*scale/gesture.scale;
  transform();
};
function release(event) {
  if (!pointers.delete(event.pointerId)) return;
  if (pointers.size) {beginGesture(false); return;}
  transform(true);
  if (!gesture.swipe || event.type !== 'pointerup') return;
  const rect = stage.getBoundingClientRect();
  const dx = event.clientX-rect.left-rect.width/2-gesture.x;
  const dy = event.clientY-rect.top-rect.height/2-gesture.y;
  if (Math.abs(dx)>Math.max(45,Math.abs(dy)*1.3)) move(dx<0 ? 1 : -1);
}
stage.onpointerup = stage.onpointercancel = stage.onlostpointercapture = release;
refresh();
setInterval(() => {
  if (!document.hidden && (!el('monitor').hidden || (!el('camera').hidden && device?.config.Source === 'dual') || wanted || !device?.mounted || device.job.Busy)) refresh();
},3000);
