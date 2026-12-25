
const $ = id => document.getElementById(id);
const plateNumber = text => String(text ?? '').normalize('NFC').trim();
const plateSearchKey = text => plateNumber(text).toUpperCase().replace(/\s+/gu, '');
let latest = 0;
let captureLine = null, drawing = false, firstPoint = null, savingLine = false;

function renderLine(line) {
  const svg = $('line-overlay');
  svg.replaceChildren();
  if (!line) return;
  const element = document.createElementNS('http://www.w3.org/2000/svg', 'line');
  for (const [key, value] of Object.entries({x1:line[0][0], y1:line[0][1], x2:line[1][0], y2:line[1][1], stroke:'#ffda00', 'stroke-width':4, 'vector-effect':'non-scaling-stroke'})) {
    element.setAttribute(key, value);
  }
  svg.append(element);
}

function stopDrawing() {
  drawing = false;
  firstPoint = null;
  $('camera-view').classList.remove('drawing');
  $('draw-line').textContent = 'Draw capture line';
  renderLine(captureLine);
}

function lineStatus() {
  $('line-status').textContent = captureLine
    ? 'Line active: captures when the plate center crosses in either direction.'
    : 'Automatic capture active. Draw a line to capture only at that position.';
}

async function saveLine(line) {
  savingLine = true;
  $('draw-line').disabled = $('clear-line').disabled = true;
  $('line-status').textContent = 'Saving capture line…';
  try {
    const res = await fetch('/api/capture-line', {method:'PUT', headers:{'Content-Type':'application/json'}, body:JSON.stringify({line})});
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Could not save line.');
    captureLine = data.line;
    lineStatus();
  } catch (e) {
    $('line-status').textContent = `${e.message} Reload the page to check the saved line.`;
  } finally {
    stopDrawing();
    savingLine = false;
    $('draw-line').disabled = $('clear-line').disabled = false;
  }
}

$('draw-line').onclick = () => {
  if (drawing) { stopDrawing(); lineStatus(); return; }
  if (!$('live-image').naturalWidth) {
    $('line-status').textContent = 'Wait for the live camera image before drawing.';
    return;
  }
  drawing = true;
  firstPoint = null;
  $('camera-view').classList.add('drawing');
  $('draw-line').textContent = 'Cancel drawing';
  $('line-status').textContent = 'Click or tap the two ends of the capture line on the camera image.';
};
$('clear-line').onclick = () => saveLine(null);
function imagePoint(e) {
  const rect = $('camera-view').getBoundingClientRect();
  return [Math.max(0, Math.min(1, (e.clientX-rect.left)/rect.width)), Math.max(0, Math.min(1, (e.clientY-rect.top)/rect.height))];
}
$('camera-view').onpointerdown = e => {
  if (!drawing || savingLine) return;
  e.preventDefault();
  const point = imagePoint(e);
  if (!firstPoint) {
    firstPoint = point;
    renderLine([point, point]);
    $('line-status').textContent = 'Now click or tap the other end of the line.';
  } else {
    saveLine([firstPoint, point]);
  }
};
$('camera-view').onpointermove = e => {
  if (drawing && firstPoint && !savingLine) renderLine([firstPoint, imagePoint(e)]);
};
async function loadLine() {
  try {
    const res = await fetch('/api/capture-line');
    if (!res.ok) throw new Error('Could not load capture line. Reload to retry.');
    captureLine = (await res.json()).line;
    renderLine(captureLine);
    lineStatus();
    $('draw-line').disabled = $('clear-line').disabled = false;
  } catch (e) { $('line-status').textContent = e.message; }
}

async function read(file) {
  if (!file) return;
  const run = ++latest;
  URL.revokeObjectURL($('preview').src);
  $('preview').src = URL.createObjectURL(file);
  $('preview').hidden = false;
  $('results').replaceChildren();
  $('status').textContent = 'Reading plate…';
  const body = new FormData();
  body.append('file', file);
  try {
    const res = await fetch('/api/recognize', { method: 'POST', body });
    const data = await res.json().catch(() => ({}));
    if (run !== latest) return;
    if (!res.ok) throw new Error(data.detail || 'The server failed. Check its terminal for the error.');
    const plates = data.plates.map(p => ({ ...p, text: plateNumber(p.text) })).filter(p => p.text || p.requires_review);
    $('status').textContent = !plates.length ? 'No plate numbers found. Try a sharper or closer image.'
      : data.full_image ? 'Read the uploaded image as a plate crop.' : '';
    for (const p of plates) {
      const box = document.createElement('div');
      box.className = 'plate';
      const text = document.createElement('strong');
      const registration = p.recognition?.registration_crop_read;
      const displayedText = registration?.text || p.text || 'Unreadable plate';
      text.textContent = displayedText;
      const conf = document.createElement('div');
      conf.textContent = p.recognition ? `${p.recognition.status.replaceAll('_', ' ')} · uncalibrated recognition` : p.confidence == null ? 'Confidence unavailable' : `Model score ${(p.confidence * 100).toFixed(1)}%`;
      if (p.engine === 'ethiopian-yolo') {
        const score = p.confidence == null ? 'Confidence unavailable' : `Model score ${(p.confidence * 100).toFixed(1)}%`;
        conf.textContent = p.requires_review ? `Manual review · ${p.review_reasons.join(' · ')} · ${score}` : score;
      }
      if (registration) {
        conf.textContent = 'Registration crop · check against the plate';
        if (p.recognition.normalized_text) conf.textContent += ` · Full crop read: ${p.recognition.normalized_text}`;
      }
      if (p.recognition?.candidates.length > 1) conf.textContent += ` · Alternatives: ${p.recognition.candidates.slice(1).map(c => c.text).join(', ')}`;
      const copy = document.createElement('button');
      copy.textContent = 'Copy';
      copy.onclick = () => navigator.clipboard.writeText(displayedText).then(() => copy.textContent = 'Copied');
      box.append(text, conf);
      if (p.text) box.append(copy);
      $('results').append(box);
    }
  } catch (e) {
    if (run === latest) $('status').textContent = e.message;
  }
}

$('file').onchange = e => { read(e.target.files[0]); e.target.value = ''; };
for (const type of ['dragover', 'dragleave', 'drop']) {
  $('drop').addEventListener(type, e => {
    e.preventDefault();
    $('drop').classList.toggle('over', type === 'dragover');
    if (type === 'drop') read(e.dataTransfer.files[0]);
  });
}


let data = {items:[], cameras:[]};
let visitData = {visits:[], recent_unmatched:[]};
let directionFilter = 'all', currentMode = null, selectedCamera = 'all';
let lastPayload = '', lastCameraPayload = '', lastVisitPayload = '', stale = false;
const rowsPerPage = 8;
const cameraIcon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M4 7h12v10H4zM16 10l5-3v10l-5-3M7 20h6M10 17v3" stroke-linejoin="round"/><circle cx="10" cy="12" r="2.5"/></svg>';
function element(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
}

function createPager(id, render) {
  const controls = $(id);
  const previous = controls.querySelector('[data-prev]');
  const next = controls.querySelector('[data-next]');
  const select = controls.querySelector('[data-page]');
  let page = 0;
  let pageCount = 0;

  function goTo(index) {
    page = index;
    render();
  }

  previous.onclick = () => goTo(page - 1);
  next.onclick = () => goTo(page + 1);
  select.onchange = () => goTo(Number(select.value));

  return {
    reset() { page = 0; },
    view(items) {
      const nextCount = Math.max(1, Math.ceil(items.length / rowsPerPage));
      if (pageCount !== nextCount) {
        pageCount = nextCount;
        select.replaceChildren(...Array.from({length: pageCount}, (_, index) => {
          const option = element('option', '', `Page ${index + 1} of ${pageCount}`);
          option.value = String(index);
          return option;
        }));
      }
      page = Math.min(Math.max(0, page), pageCount - 1);
      select.value = String(page);
      controls.hidden = pageCount === 1;
      previous.disabled = page === 0;
      next.disabled = page === pageCount - 1;
      const focused = document.activeElement;
      if (!controls.hidden && (focused === previous || focused === next) && focused.disabled) {
        select.focus({preventScroll: true});
      }
      const start = page * rowsPerPage;
      const end = Math.min(start + rowsPerPage, items.length);
      const span = end === start + 1 ? String(end) : `${start + 1}–${end}`;
      return { rows: items.slice(start, end), range: items.length ? `${span} of ${items.length}` : '' };
    }
  };
}

const activityPager = createPager('activity-pages', renderActivity);
const visitPager = createPager('visit-pages', renderVisits);
const unmatchedPager = createPager('unmatched-pages', renderUnmatched);

function cameraName(id, fallback) { return data.cameras.find(c => c.id === id)?.name || fallback || 'Previous camera'; }
function movement(c) { return c.direction || data.cameras.find(cam => cam.id === c.camera_id)?.direction || ''; }
function selectCamera(id) {
  if (selectedCamera !== id) activityPager.reset();
  selectedCamera = id;
  $('camera-filter').value = id;
  document.querySelectorAll('.camera-card').forEach(card => {
    const selected = card.dataset.cameraId === id;
    card.classList.toggle('selected', selected);
    card.setAttribute('aria-pressed', String(selected));
  });
  renderActivity();
}
function renderCameras() {
  const fingerprint = JSON.stringify([data.cameras, data.items.map(c => [c.id,c.camera_id]), stale]);
  if (fingerprint === lastCameraPayload) return;
  lastCameraPayload = fingerprint;
  const focusId = document.activeElement?.dataset.cameraId;
  $('camera-total').textContent = data.cameras.length;
  $('camera-status').replaceChildren(...data.cameras.map(c => {
    const card = element('button','camera-card');
    card.dataset.cameraId = c.id;
    card.classList.toggle('selected', selectedCamera === c.id);
    card.setAttribute('aria-pressed', String(selectedCamera === c.id));
    card.setAttribute('aria-label', `${c.name}, ${stale ? 'status unknown' : c.online ? 'connected' : 'offline'}. Filter captures`);
    const top = element('div','camera-top');
    const icon = element('span','camera-icon'); icon.innerHTML = cameraIcon;
    const title = element('div'); title.append(element('div','camera-name',c.name),element('div','camera-ip',c.host || 'Camera'));
    top.append(icon,title,element('span',`camera-state${stale ? ' stale' : c.online ? '' : ' offline'}`,stale ? 'Unknown' : c.online ? 'Online' : 'Offline'));
    const bottom = element('div','camera-bottom');
    bottom.append(element('span',c.direction === 'exit' ? 'exit-text' : 'entry-text',c.direction === 'exit' ? '↗ Exit' : c.direction === 'entry' ? '↙ Entrance' : 'Camera'));
    const count = data.items.filter(item => item.camera_id === c.id).length;
    bottom.append(element('span','',`${count} recent capture${count === 1 ? '' : 's'}`));
    card.append(top,bottom);
    if (!c.online && !stale) card.append(element('p','camera-message',c.message));
    card.onclick = () => selectCamera(selectedCamera === c.id ? 'all' : c.id);
    return card;
  }));
  if (!data.cameras.length) $('camera-status').append(element('p','muted',currentMode === 'rtsp' ? 'Live-video mode is active.' : 'No cameras configured.'));
  const options = [element('option','','All cameras')]; options[0].value = 'all';
  const cams = new Map(data.cameras.map(c => [c.id,c.name]));
  for (const row of data.items) if (row.camera_id && !cams.has(row.camera_id)) cams.set(row.camera_id,row.camera_name || row.camera_id);
  for (const [id,name] of cams) { const opt = element('option','',name); opt.value = id; options.push(opt); }
  $('camera-filter').replaceChildren(...options);
  if (selectedCamera !== 'all' && !cams.has(selectedCamera)) {
    selectedCamera = 'all';
    activityPager.reset();
  }
  $('camera-filter').value = selectedCamera;
  if (focusId) [...document.querySelectorAll('.camera-card')].find(c => c.dataset.cameraId === focusId)?.focus({preventScroll:true});
}
function capturePhotoUrl(filename, capture) {
  const path = `/captures/${encodeURIComponent(filename)}`;
  return capture.photo_revision == null ? path : `${path}?v=${encodeURIComponent(capture.photo_revision)}`;
}

function openPhoto(c, filename) {
  $('photo-title').textContent = plateNumber(c.plate) || 'Unreadable plate';
  $('photo-image').src = capturePhotoUrl(filename, c);
  $('photo-caption').textContent = `${cameraName(c.camera_id,c.camera_name)} · ${c.time}`;
  $('photo-original').onclick = () => { $('photo-image').src = capturePhotoUrl(`${c.id}-plate.jpg`, c); };
  $('photo-enhanced').onclick = () => { $('photo-image').src = `/api/plate-preview/${encodeURIComponent(c.id)}?variant=adaptive`; };
  for (const variant of ['rectified', 'serial']) {
    $(`photo-${variant}`).onclick = () => {
      const image = $('photo-image');
      image.onerror = () => {
        image.onerror = null;
        $('photo-caption').textContent = 'No reliable crop found. Showing original image.';
        image.src = capturePhotoUrl(filename, c);
      };
      image.src = `/api/plate-preview/${encodeURIComponent(c.id)}?variant=${variant}`;
    };
  }
  $('photo-dialog').showModal();
}
function renderActivity() {
  const query = plateSearchKey($('plate-search').value);
  const items = data.items.filter(c => (selectedCamera === 'all' || c.camera_id === selectedCamera)
    && (directionFilter === 'all' || movement(c) === directionFilter)
    && (!query || plateSearchKey(c.plate).includes(query)));
  const {rows, range} = activityPager.view(items);
  $('log').replaceChildren(...rows.map(c => {
    const row = element('tr');
    const digits = plateNumber(c.plate);
    const plate = element('td'); plate.append(element('span',`plate-number${digits ? '' : ' unreadable'}`,digits || 'Unreadable'));
    if (c.recognition === 'local_pending') {
      plate.firstElementChild.textContent = 'Waiting for local OCR';
    }
    if (c.local_recognition || c.visit_match_eligible || c.recognition === 'operator_verified') {
      const status = c.recognition === 'operator_verified' ? 'Operator verified'
        : c.visit_match_eligible ? 'Local serial · eligible for visit matching' : 'Local OCR · review required';
      plate.append(element('div', 'location-sub', status));
      const review = element('button', 'photo-button', 'Correct');
      review.onclick = async () => {
        const gate = ['entry', 'exit'].includes(c.direction);
        const text = window.prompt(gate ? 'Verify the plate serial against the original crop:' : 'Verify the plate text against the original crop:', c.plate || '');
        if (!text) return;
        const token = window.prompt('Operator review token:');
        if (!token) return;
        try {
          const response = await fetch('/api/recognition-review', {method:'POST', headers:{'Content-Type':'application/json', Authorization:`Bearer ${token}`}, body:JSON.stringify({capture_id:c.id,text,error_category:'other'})});
          const saved = await response.json();
          if (!response.ok) throw new Error(saved.detail || 'Could not save correction');
          review.textContent = saved.visit_updated ? 'Visit updated' : 'Correction saved';
        } catch (e) { window.alert(e.message); }
      };
      plate.append(review);
    }
    const photo = element('td');
    const filename = c.trigger === 'event' ? c.image_file : `${c.id}-plate.jpg`;
    if (filename) {
      const button = element('button','photo-button');
      button.setAttribute('aria-label', `View photo of plate ${digits || 'unreadable'}`);
      const img = element('img'); img.src = capturePhotoUrl(filename, c); img.alt = `Plate ${digits || 'unreadable'}`; img.loading = 'lazy';
      img.onerror = () => { button.replaceWith(element('span','photo-missing','Photo unavailable')); };
      button.append(img); button.onclick = () => openPhoto(c,c.trigger === 'event' ? filename : `${c.id}-full.jpg`); photo.append(button);
    } else photo.append(element('span','photo-missing','Photo pending or unavailable'));
    const location = element('td'); location.append(element('div','location-name',cameraName(c.camera_id,c.camera_name)),element('div','location-sub',c.lane ? `Lane ${c.lane}` : 'Local plate reader'));
    const dir = movement(c), move = element('td'); move.append(element('span',`movement ${['entry','exit'].includes(dir) ? dir : ''}`,dir === 'entry' ? '↙ Entry' : dir === 'exit' ? '↗ Exit' : '—'));
    if (dir === 'exit' && Number.isInteger(c.stay_seconds)) {
      if (c.matched_plate && c.matched_plate !== c.plate) {
        move.append(element('div', 'location-sub', `Matched entrance · ${c.matched_plate}`));
      }
      move.append(element('div', 'location-sub', `Parked ${stayDuration(c.stay_seconds)}`));
    }
    const time = element('td'); const match = String(c.time).match(/^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})(.*)$/);
    time.append(element('div','capture-time',match ? match[2] : c.time));
    if (match) time.append(element('div','capture-date',`${match[1]}${match[3]}`));
    row.append(plate,photo,location,move,time); return row;
  }));
  const filtered = selectedCamera !== 'all' || directionFilter !== 'all' || !!query;
  $('empty-state').hidden = !!items.length;
  $('empty-title').textContent = filtered ? 'No matching captures' : 'Waiting for the first vehicle';
  $('empty-text').textContent = filtered ? 'Try another camera, direction, or plate number.' : 'Captures will appear here when a camera detects a plate.';
  $('reset-filters').hidden = !filtered;
  $('result-count').textContent = range ? `Showing ${range} ${filtered ? 'matches' : 'recent captures'}` : '0 captures';
}
$('camera-filter').onchange = e => selectCamera(e.target.value);
$('plate-search').oninput = () => {
  activityPager.reset();
  renderActivity();
};
function selectDirection(direction) {
  if (directionFilter !== direction) activityPager.reset();
  directionFilter = direction;
  document.querySelectorAll('[data-direction]').forEach(button => {
    const selected = button.dataset.direction === direction;
    button.classList.toggle('selected',selected); button.setAttribute('aria-pressed',String(selected));
  });
  renderActivity();
}
document.querySelectorAll('[data-direction]').forEach(button => button.onclick = () => selectDirection(button.dataset.direction));
$('reset-filters').onclick = () => { $('plate-search').value = ''; activityPager.reset(); selectCamera('all'); selectDirection('all'); };
$('open-reader').onclick = () => $('reader-dialog').showModal();
$('close-reader').onclick = () => $('reader-dialog').close();
$('close-photo').onclick = () => $('photo-dialog').close();
$('photo-dialog').addEventListener('close', () => $('photo-image').removeAttribute('src'));
$('today').textContent = new Intl.DateTimeFormat(undefined,{month:'short',day:'numeric',year:'numeric'}).format(new Date());
const visitTime = new Intl.DateTimeFormat(undefined, {
  dateStyle: 'medium', timeStyle: 'medium', timeZone: 'Africa/Addis_Ababa'
});

function stayDuration(seconds) {
  if (seconds === null) return 'Still inside';
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor(seconds % 3600 / 60);
  return [hours && `${hours}h`, (hours || minutes) && `${minutes}m`, `${seconds % 60}s`].filter(Boolean).join(' ');
}

function visitGate(camera, time, filename, plate, captureId) {
  const cell = element('td');
  if (time) {
    cell.append(element('div', 'location-name', camera),
      element('div', 'location-sub', visitTime.format(new Date(time))));
    if (filename) {
      const button = element('button', 'photo-button', 'View plate crop');
      button.onclick = () => openPhoto({id:captureId, plate, camera_name:camera, time:visitTime.format(new Date(time))}, filename);
      cell.append(button);
    }
  } else cell.textContent = '—';
  return cell;
}

function renderVisits() {
  const {rows, range} = visitPager.view(visitData.visits);
  $('visit-log').replaceChildren(...rows.map(visit => {
    const row = element('tr');
    row.append(element('td', 'plate-number', visit.plate),
      visitGate(visit.entry_camera, visit.entry_at, visit.entry_photo, visit.plate, visit.entry_capture_id),
      visitGate(visit.exit_camera, visit.exit_at, visit.exit_photo, visit.plate, visit.exit_capture_id),
      element('td', '', stayDuration(visit.stay_seconds)));
    return row;
  }));
  $('visit-count').textContent = range ? `Showing ${range} visits · Open visits first` : 'No visits recorded yet.';
}

function renderUnmatched() {
  const {rows, range} = unmatchedPager.view(visitData.recent_unmatched);
  $('unmatched-log').replaceChildren(...rows.map(exit => {
    const row = element('tr');
    row.append(element('td', 'plate-number', exit.plate),
      visitGate(exit.camera, exit.seen_at, exit.photo, exit.plate, exit.capture_id));
    return row;
  }));
  $('unmatched-count').textContent = range ? `Showing ${range} recent unmatched exits` : 'No unmatched exits recorded.';
}

async function refreshVisits() {
  try {
    const response = await fetch('/api/visits', {signal: AbortSignal.timeout(5000)});
    if (!response.ok) throw new Error('Visit request failed');
    const visits = await response.json();
    if (!Array.isArray(visits.visits) || !Array.isArray(visits.recent_unmatched)) throw new Error('Invalid visits response');
    $('visit-summary').textContent = `${visits.open} inside · ${visits.matched_exits} matched exits · ${visits.unmatched_exits} unmatched exits`;
    const fingerprint = JSON.stringify([visits.visits, visits.recent_unmatched]);
    if (fingerprint !== lastVisitPayload) {
      lastVisitPayload = fingerprint;
      visitData = visits;
      renderVisits();
      renderUnmatched();
    }
  } catch {
    $('visit-summary').textContent = 'Visit data unavailable. Displayed visits may be out of date.';
  }
}

async function poll() {
  try {
    const response = await fetch('/api/captures', {signal:AbortSignal.timeout(10000)});
    if (!response.ok) throw new Error('Capture request failed');
    const next = await response.json();
    if (!Array.isArray(next.items) || !Array.isArray(next.cameras)) throw new Error('Invalid response');
    data = next; stale = false;
    $('network-error').hidden = true;
    if (currentMode !== data.mode) {
      currentMode = data.mode;
      $('rtsp-controls').hidden = data.mode === 'events'; $('event-info').hidden = data.mode !== 'events';
      if (data.mode === 'rtsp') { $('live-image').src = '/live'; loadLine(); } else $('live-image').removeAttribute('src');
    }
    $('visits').hidden = data.mode !== 'events';
    const connected = data.cameras.filter(c => c.online).length;
    const allConnected = data.cameras.length > 0 && connected === data.cameras.length;
    $('connection-text').textContent = allConnected ? 'System connected' : connected ? 'Some cameras offline' : 'Cameras offline';
    $('connection-badge').classList.toggle('offline',!allConnected);
    $('cam').textContent = `${connected} of ${data.cameras.length} cameras connected`;
    $('connected-count').replaceChildren(document.createTextNode(String(connected)),element('small','',` / ${data.cameras.length}`));
    $('connected-note').textContent = allConnected ? 'All gates are listening for vehicles' : `${data.cameras.length-connected} camera${data.cameras.length-connected === 1 ? '' : 's'} not connected`;
    $('capture-count').textContent = data.items.length;
    $('entry-count').textContent = data.items.filter(c => movement(c) === 'entry').length;
    $('exit-count').textContent = data.items.filter(c => movement(c) === 'exit').length;
    renderCameras();
    const fingerprint = JSON.stringify([data.items,data.cameras.map(c => [c.id,c.name,c.direction])]);
    if (fingerprint !== lastPayload) { lastPayload = fingerprint; renderActivity(); }
    $('updated').textContent = `Updated ${new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})}`;
    if (data.mode === 'events') await refreshVisits();
  } catch {
    stale = true; $('network-error').hidden = false;
    $('connection-text').textContent = 'Connection lost'; $('connection-badge').classList.add('offline');
    $('cam').textContent = 'Server not reachable. Retrying.';
    $('connected-count').textContent = '—'; $('connected-note').textContent = 'Camera status is unavailable';
    renderCameras();
  }
  setTimeout(poll,2000);
}
poll();
