// Hintergrund-Entferner – Oberfläche und Ablauf.
// Alles läuft lokal. Die KI-Berechnung passiert im Web Worker (js/worker.js).

const $ = (s, r = document) => r.querySelector(s);
const reduced = matchMedia('(prefers-reduced-motion: reduce)');

// Eingabegröße der KI (je nach Modell, kommt vom Worker).
const inputSize = () => engine.size || 1024;
const IS_MOBILE = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) ||
  (navigator.maxTouchPoints > 1 && /Mac/.test(navigator.platform));
const MAX_PIXELS = IS_MOBILE ? 12e6 : 24e6;
const MAX_SIDE = IS_MOBILE ? 6000 : 9000;
// Auf Handys kleinere Vorschau: schneller beim Zoomen und Malen (der Download nutzt weiter das Original)
const PREVIEW_SIDE = matchMedia("(pointer: coarse)").matches ? 1400 : 2048;
const MAX_FILE_BYTES = 80 * 1024 * 1024;
const MAX_ITEMS = 12;

// ---------- Elemente ----------
const app = $('#app');
const stage = $('#stage');
const cOrig = $('#cOrig');
const cGhost = $('#cGhost');
const cResult = $('#cResult');
const bgLayer = $('#bgLayer');
const handle = $('#handle');
const sheen = $('#sheen');
const hint = $('#hint');
const brushCursor = $('#brushCursor');
const strip = $('#strip');
const fileInput = $('#file');
const drop = $('#drop');
const modelMenu = $('#modelMenu');
const statusBtn = $('#status');

class UserError extends Error {
  constructor(title, text, hint) { super(text); this.title = title; this.text = text; this.hint = hint || ''; }
}

// ---------- Kleine Helfer ----------
let toastTimer = 0;
function toast(msg, ms = 4600) {
  const t = $('#toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('show'), ms);
}
const mb = (n) => Math.round(n / 1e6);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const nextFrame = () => new Promise((r) => requestAnimationFrame(() => r()));

let viewToken = 0;
function setView(name) {
  const cur = app.dataset.view;
  if (cur === name) return Promise.resolve();
  const curEl = $('#view-' + cur);
  const token = ++viewToken;
  if (reduced.matches) { app.dataset.view = name; return Promise.resolve(); }
  curEl.classList.add('leaving');
  return new Promise((resolve) => {
    setTimeout(() => {
      curEl.classList.remove('leaving');
      if (token === viewToken) app.dataset.view = name;
      resolve();
    }, 170);
  });
}

// ---------- Fehlertexte ----------
function explain(e) {
  if (e instanceof UserError) return { title: e.title, text: e.text, hint: e.hint };
  const code = e && e.code;
  const raw = String((e && e.message) || e || '');
  switch (code) {
    case 'lib':
      return { title: 'The AI could not start', text: 'Part of the page could not be loaded.', hint: 'Reload the page. If you uploaded the files to GitHub yourself, make sure the “vendor” folder is complete.' };
    case 'download':
      return { title: 'The AI model could not be loaded', text: 'The one-time download failed.', hint: 'Check your internet connection and try again. This is only needed on your first visit.' };
    case 'init':
      return { title: 'The AI does not run on this device', text: 'The model could not be started here.', hint: 'Try an up-to-date browser (Chrome, Edge, Safari or Firefox) or another device.' };
    case 'oom':
      return { title: 'Not enough memory', text: 'There is not enough memory for this image.', hint: 'Close other tabs or programs, or use a smaller image.' };
    case 'worker':
      return { title: 'Your browser is too old', text: 'This page needs modern browser features to run the AI.', hint: 'Update your browser or try Chrome, Edge, Safari or Firefox.' };
    case 'timeout':
      return { title: 'This is taking too long', text: 'The calculation did not respond.', hint: 'Try again, preferably with a smaller image.' };
    default:
      if (/memory|alloc|out of/i.test(raw)) return { title: 'Not enough memory', text: 'There is not enough memory for this image.', hint: 'Close other tabs or use a smaller image.' };
      return { title: 'Something went wrong', text: 'The image could not be processed.', hint: 'Try again or use a different image.' + (raw ? ' (Details: ' + raw.slice(0, 160) + ')' : '') };
  }
}
const ENGINE_CODES = new Set(['lib', 'download', 'init', 'worker']);

// ---------- KI-Motor (Worker) ----------
let worker = null;
let engineState = 'idle'; // idle | loading | ready | failed
const engine = { forced: null, backend: null, precision: null, loaded: 0, total: 0, cached: false, stage: '', err: null, lastInferMs: 0, nocacheNoticed: false };
let waiters = [];
const pendingRuns = new Map();
let runCounter = 0;


// ---------- Modellwahl ----------
const MODEL_LIST = [
  { id: 'rmbg', name: 'RMBG-1.4', desc: 'Best quality · can take longer', force: null },
  { id: 'fp32', name: 'IS-Net', desc: 'Good quality · balanced', force: 'isnet' },
  { id: 'small', name: 'Small', desc: 'Fastest · rougher edges', force: 'small' },
];
const lsGet = (k, d) => { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch (_) { return d; } };
const lsSet = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (_) { /* privater Modus */ } };
const modelState = () => lsGet('bgr.models2', {});
function markModel(id, st) {
  if (!id) return;
  const m = modelState();
  if (st) m[id] = st; else delete m[id];
  lsSet('bgr.models2', m);
}
const weakDevice = () => !navigator.gpu && (/Mobi|Android|iPhone|iPad/i.test(navigator.userAgent) || (navigator.deviceMemory && navigator.deviceMemory < 4));
// Empfohlen: das beste Modell, das auf diesem Gerät nicht gescheitert ist
function recommendedId() {
  const st = modelState();
  const order = weakDevice() && st.rmbg !== 'ok' ? ['fp32', 'rmbg', 'small'] : ['rmbg', 'fp32', 'small'];
  return order.find((id) => st[id] !== 'fail') || 'small';
}
function initialForce() {
  const choice = lsGet('bgr.choice', null);
  const id = MODEL_LIST.some((m) => m.id === choice) ? choice : recommendedId();
  return MODEL_LIST.find((m) => m.id === id).force;
}

// Normales Schließen/Neuladen ist kein Absturz
window.addEventListener('pagehide', () => lsSet('bgr.loading', null));
let crashChecked = false;
function startEngine() {
  if (engineState === 'loading' || engineState === 'ready') return;
  engineState = 'loading';
  Object.assign(engine, { loaded: 0, total: 0, cached: false, stage: '', err: null });
  updateStatus();
  try {
    worker = new Worker(new URL('./worker.js?v=32', import.meta.url), { type: 'module' });
  } catch (e) {
    failEngine({ code: 'worker', message: String(e) });
    return;
  }
  worker.onmessage = onWorkerMessage;
  worker.onerror = (ev) => failEngine({ code: 'worker', message: (ev && ev.message) || 'Worker error' });
  if (!crashChecked) {
    // Absturz-Schutz: Blieb die Markierung vom letzten Start stehen, wurde der Tab beim Laden vom Browser beendet (zu wenig Speicher).
    crashChecked = true;
    const dead = lsGet('bgr.loading', null);
    if (dead) {
      lsSet('bgr.loading', null);
      // Erst beim zweiten Absturz hintereinander als gescheitert merken (ein Neuladen mitten im Laden zählt nicht)
      const crashes = lsGet('bgr.crashes', {});
      crashes[dead] = (crashes[dead] || 0) + 1;
      lsSet('bgr.crashes', crashes);
      if (crashes[dead] >= 2) {
        markModel(dead, 'fail');
        if (lsGet('bgr.choice', null) === dead) lsSet('bgr.choice', null);
      }
    }
  }
  if (!engine.forcedSet) { engine.forced = initialForce(); engine.forcedSet = true; }
  const force = engine.forced || new URLSearchParams(location.search).get('force') || undefined;
  engine.loadingId = force === 'isnet' ? 'fp32' : force === 'small' ? 'small' : 'rmbg';
  worker.postMessage({ type: 'init', force });
}

function onWorkerMessage(ev) {
  const m = ev.data;
  if (m.type === 'progress') {
    if (m.stage === 'download') {
      engine.stage = 'download';
      engine.loaded = m.loaded; engine.total = m.total; engine.cached = !!m.cached;
    } else if (m.stage === 'init') {
      engine.stage = 'init';
      lsSet('bgr.loading', engine.loadingId); // ab jetzt ist der Speicher knapp: Markierung für den Absturz-Schutz
    }
    updateStatus();
  } else if (m.type === 'ready') {
    engineState = 'ready';
    lsSet('bgr.loading', null);
    lsSet('bgr.crashes', {});
    if (m.precision !== 'rmbg' && engine.forced !== 'isnet' && engine.forced !== 'small') markModel('rmbg', 'fail');
    markModel(m.precision, 'ok');
    engine.backend = m.backend; engine.precision = m.precision; engine.size = m.size; engine.std = m.std; engine.mean = m.mean; engine.stage = 'ready';
    updateStatus(true);
    const w = waiters; waiters = [];
    w.forEach((x) => x.resolve());
  } else if (m.type === 'notice') {
    if (m.code === 'nocache' && !engine.nocacheNoticed) {
      engine.nocacheNoticed = true;
      toast('Note: The model works, but your browser would not save it. It will be loaded again on your next visit.', 6500);
    }
  } else if (m.type === 'result') {
    const p = pendingRuns.get(m.id);
    if (p) { pendingRuns.delete(m.id); clearTimeout(p.timer); p.resolve(m); }
  } else if (m.type === 'error') {
    if (m.id != null) {
      const p = pendingRuns.get(m.id);
      if (p) { pendingRuns.delete(m.id); clearTimeout(p.timer); p.reject({ code: m.code, message: m.message }); }
    } else if (m.fatal && m.retryWasm && engine.forced !== 'wasm') {
      // WebGPU funktioniert nicht: mit einem frischen Worker im Kompatibilitätsmodus neu starten.
      console.warn('WebGPU failed, switching to compatibility mode:', m.message);
      try { if (worker) worker.terminate(); } catch (_) { /* egal */ }
      worker = null;
      engineState = 'idle';
      engine.forced = 'wasm';
      engine.forcedSet = true;
      startEngine();
    } else if (m.fatal && (m.code === 'init' || m.code === 'oom') && engine.forced !== 'small') {
      console.warn('Model failed to start, switching to a simpler one:', m.message);
      markModel(engine.forced === 'isnet' ? 'fp32' : 'rmbg', 'fail');
      try { if (worker) worker.terminate(); } catch (_) { /* egal */ }
      worker = null;
      engineState = 'idle';
      engine.forced = engine.forced === 'isnet' ? 'small' : 'isnet';
      engine.forcedSet = true;
      startEngine();
    } else if (m.fatal) {
      failEngine({ code: m.code, message: m.message });
    }
  }
}

function failEngine(err) {
  engineState = 'failed';
  engine.err = err;
  lsSet('bgr.loading', null);
  console.error('AI engine failed:', err);
  try { if (worker) worker.terminate(); } catch (_) { /* egal */ }
  worker = null;
  const w = waiters; waiters = [];
  w.forEach((x) => x.reject(err));
  pendingRuns.forEach((p) => { clearTimeout(p.timer); p.reject(err); });
  pendingRuns.clear();
  updateStatus();
}

function whenReady() {
  if (engineState === 'ready') return Promise.resolve();
  if (engineState === 'failed') return Promise.reject(engine.err);
  return new Promise((resolve, reject) => {
    waiters.push({ resolve, reject });
    if (engineState === 'idle') startEngine();
  });
}

function runInference(input) {
  return new Promise((resolve, reject) => {
    if (!worker || engineState !== 'ready') { reject({ code: 'init', message: 'The AI is not ready.' }); return; }
    const id = ++runCounter;
    const timer = setTimeout(() => {
      if (pendingRuns.delete(id)) reject({ code: 'timeout', message: 'Timeout' });
    }, (engine.backend === 'webgpu' ? 4 : 8) * 60 * 1000);
    pendingRuns.set(id, { resolve, reject, timer });
    worker.postMessage({ type: 'run', id, input }, [input.buffer]);
  });
}

let lastStatusKey = '';
function updateStatus(pop) {
  const el = $('#status');
  const txt = $('#statusText');
  let state = 'loading';
  let title = '';
  let text = 'Preparing AI …';
  if (engineState === 'ready') {
    state = 'ready';
    text = (engine.backend === 'webgpu' ? 'AI ready · WebGPU' : 'AI ready · Compatibility mode') + ({ rmbg: ' · RMBG', fp32: ' · IS-Net', small: ' · Small' }[engine.precision] || '');
  } else if (engineState === 'failed') {
    state = 'error';
    text = 'AI unavailable';
    const er = engine.err;
    if (er) {
      const d = String((er.code || 'error') + ': ' + (er.message || er)).slice(0, 140);
      text += ' (' + d + ')';
      title = d;
    }
  } else if (engineState === 'loading') {
    if (engine.stage === 'download' && !engine.cached && engine.total) {
      text = 'Loading AI · ' + Math.floor((engine.loaded / engine.total) * 100) + '%';
    } else if (engine.stage === 'download' && engine.cached) {
      text = 'Starting AI …';
    } else if (engine.stage === 'init') {
      text = 'Starting AI …';
    }
  } else if (engineState === 'idle' && saveDataMode) {
    text = 'AI starts with your first image';
  }
  const key = state + '|' + text + '|' + title;
  if (key !== lastStatusKey) {
    lastStatusKey = key;
    el.dataset.state = state;
    el.title = title;
    txt.textContent = text;
    if (!modelMenu.hidden) renderModelMenu();
  }
  if (pop && !reduced.matches) { el.classList.remove('pop'); void el.offsetWidth; el.classList.add('pop'); }
}

// ---------- Bilder ----------
const items = [];
let current = null;
let itemCounter = 0;

function validateFile(file) {
  const okType = /^image\//.test(file.type) || /\.(jpe?g|png|webp|avif|gif|bmp|heic|heif|tiff?|svg)$/i.test(file.name);
  if (!okType) {
    throw new UserError('That is not an image', '“' + file.name + '” is not an image file.', 'Use a photo in JPG, PNG or WebP format.');
  }
  if (file.size > MAX_FILE_BYTES) {
    throw new UserError('The file is too large', '“' + file.name + '” is over ' + Math.round(MAX_FILE_BYTES / 1048576) + ' MB.', 'Make the image smaller or save it as a JPG.');
  }
  if (file.size === 0) throw new UserError('The file is empty', '“' + file.name + '” contains no data.', 'Choose another file.');
}

async function decodeBitmap(file) {
  let bmp = null;
  try {
    bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
  } catch (_) {
    try { bmp = await createImageBitmap(file); } catch (_) { bmp = null; }
  }
  if (!bmp) {
    const url = URL.createObjectURL(file);
    try {
      const img = new Image();
      img.decoding = 'async';
      img.src = url;
      await img.decode();
      bmp = await createImageBitmap(img);
    } catch (e) {
      const heic = /heic|heif/i.test(file.type + file.name);
      throw new UserError(
        heic ? 'HEIC is not supported here' : 'The image cannot be read',
        heic ? 'Your browser cannot open this iPhone format.' : '“' + file.name + '” is damaged or has an unknown format.',
        heic ? 'Save the photo as a JPG or open the page in Safari.' : 'Use an image in JPG, PNG or WebP format.'
      );
    } finally { URL.revokeObjectURL(url); }
  }
  return bmp;
}

async function createItem(file) {
  validateFile(file);
  let bmp;
  try {
    bmp = await decodeBitmap(file);
  } catch (e) {
    if (e instanceof UserError) throw e;
    throw new UserError('Not enough memory', 'The image could not be opened.', 'Close other tabs or use a smaller image.');
  }
  let w = bmp.width;
  let h = bmp.height;
  if (w < 2 || h < 2) { bmp.close(); throw new UserError('The image is too small', '“' + file.name + '” has almost no pixels.', 'Use a larger image.'); }

  let downscaled = false;
  const scale = Math.min(1, Math.sqrt(MAX_PIXELS / (w * h)), MAX_SIDE / Math.max(w, h));
  if (scale < 1) {
    const nw = Math.max(2, Math.round(w * scale));
    const nh = Math.max(2, Math.round(h * scale));
    try {
      const c = document.createElement('canvas');
      c.width = nw; c.height = nh;
      const ctx = c.getContext('2d');
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(bmp, 0, 0, nw, nh);
      bmp.close();
      bmp = await createImageBitmap(c);
      c.width = 0;
      w = nw; h = nh; downscaled = true;
    } catch (e) {
      try { bmp.close(); } catch (_) { /* egal */ }
      throw new UserError('The image is too large', 'It is too large for this device’s memory.', 'Make the image smaller and try again.');
    }
  }

  const ps = Math.min(1, PREVIEW_SIDE / Math.max(w, h));
  const pw = Math.max(2, Math.round(w * ps));
  const ph = Math.max(2, Math.round(h * ps));
  const preview = document.createElement('canvas');
  preview.width = pw; preview.height = ph;
  const pctx = preview.getContext('2d');
  pctx.imageSmoothingQuality = 'high';
  pctx.drawImage(bmp, 0, 0, pw, ph);
  const mask = document.createElement('canvas');
  mask.width = pw; mask.height = ph;

  bmp.close(); // das Original wird nur zum Herunterladen noch einmal gelesen (spart viel Speicher)
  const item = {
    id: ++itemCounter,
    name: file.name || 'image',
    file, W: w, H: h, downscaled,
    preview, mask, base: null, strokes: [],
    status: 'queued', phase: 'prepare', thumb: makeThumb(preview),
    prog: { target: 0, shown: 0 }, error: null, engineFail: false, removed: false, wasModelLoad: false,
  };
  return item;
}

function makeThumb(src) {
  const s = 116;
  const c = document.createElement('canvas');
  c.width = s; c.height = s;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, s, s);
  const side = Math.min(src.width, src.height);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, (src.width - side) / 2, (src.height - side) / 2, side, side, 0, 0, s, s);
  const url = c.toDataURL('image/jpeg', 0.75);
  c.width = 0;
  return url;
}

function freeItem(item) {
  item.removed = true;
  item.preview.width = 0; item.mask.width = 0;
  if (item.base) item.base.width = 0;
  item.base = null; item.pdata = null; item.file = null; item.strokes = [];
}

async function addFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  if (editing) exitEdit();
  const room = MAX_ITEMS - items.length;
  if (room <= 0) { toast('Maximum ' + MAX_ITEMS + ' images at a time. Remove one first.'); return; }
  if (files.length > room) toast('Up to ' + MAX_ITEMS + ' images fit at a time. The first ' + room + ' will be processed.');
  const added = [];
  for (const f of files.slice(0, room)) {
    try {
      const it = await createItem(f);
      items.push(it);
      added.push(it);
      if (it.downscaled) toast('Very large image: the result will be created at ' + it.W + ' × ' + it.H + ' pixels.', 6000);
      if (added.length === 1) { current = it; showItem(it); }
      renderStrip();
    } catch (e) {
      const x = explain(e);
      toast(x.title + '. ' + x.hint, 6500);
    }
  }
  if (added.length) {
    if (engineState === 'idle') startEngine();
    pump();
  }
}

// ---------- Warteschlange ----------
let pumping = false;
async function pump() {
  if (pumping) return;
  pumping = true;
  try {
    for (;;) {
      const next = items.find((i) => i.status === 'queued');
      if (!next) break;
      await processItem(next);
    }
  } finally { pumping = false; }
}

function buildInput(item) {
  const SIZE = inputSize();
  const sd = engine.std || 1;
  const MEAN = engine.mean || [0.485, 0.456, 0.406];
  const c = document.createElement('canvas');
  c.width = SIZE; c.height = SIZE;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(item.preview, 0, 0, SIZE, SIZE);
  const d = ctx.getImageData(0, 0, SIZE, SIZE).data;
  c.width = 0;
  const N = SIZE * SIZE;
  const out = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) {
    const j = i * 4;
    out[i] = (d[j] / 255 - MEAN[0]) / sd;
    out[N + i] = (d[j + 1] / 255 - MEAN[1]) / sd;
    out[2 * N + i] = (d[j + 2] / 255 - MEAN[2]) / sd;
  }
  return out;
}

function applyMask(item, alpha, side) {
  const small = document.createElement('canvas');
  small.width = side; small.height = side;
  const sctx = small.getContext('2d');
  const img = sctx.createImageData(side, side);
  const px = img.data;
  // Leichte Kantenkorrektur: halbtransparente Randpixel werden etwas zurückgenommen,
  // damit keine dunklen oder hellen Säume vom alten Hintergrund stehen bleiben.
  const lut = new Uint8Array(256);
  for (let v = 0; v < 256; v++) lut[v] = Math.round(255 * Math.pow(v / 255, 1.3));
  for (let i = 0, n = side * side; i < n; i++) {
    const j = i * 4;
    px[j] = 255; px[j + 1] = 255; px[j + 2] = 255; px[j + 3] = lut[alpha[i]];
  }
  sctx.putImageData(img, 0, 0);
  const mctx = item.mask.getContext('2d');
  mctx.clearRect(0, 0, item.mask.width, item.mask.height);
  mctx.imageSmoothingEnabled = true;
  mctx.imageSmoothingQuality = 'high';
  mctx.drawImage(small, 0, 0, item.mask.width, item.mask.height);
  small.width = 0;
}

async function processItem(item) {
  item.status = 'working';
  item.phase = 'prepare';
  item.error = null;
  ensureTicker();
  renderStrip();
  if (current === item) renderWork(item);
  try {
    await nextFrame();
    if (engineState !== 'ready') {
      item.phase = 'model';
      item.wasModelLoad = true;
      await whenReady();
    }
    if (item.removed) return;
    // Erst jetzt, weil Größe und Normalisierung vom geladenen Modell abhängen
    const input = buildInput(item);
    item.phase = 'infer';
    item.inferStart = performance.now();
    let res;
    try { res = await runInference(input); } catch (err) { if (err && typeof err === 'object') err.fromRun = true; throw err; }
    if (item.removed) return;
    engine.lastInferMs = performance.now() - item.inferStart;
    item.phase = 'finish';
    await nextFrame();
    if (item.removed) return;
    applyMask(item, res.alpha, res.side);
    item.status = 'done';
    item.prog.target = 1;
    if (current === item) {
      await new Promise((r) => setTimeout(r, reduced.matches ? 0 : 260));
      if (current === item && !item.removed) showItem(item, { reveal: true });
    } else {
      toast('Done: ' + item.name);
    }
  } catch (e) {
    if (item.removed) return;
    const nextMode = e && e.fromRun && !ENGINE_CODES.has(e.code)
      ? (engine.backend === 'webgpu' && engine.forced !== 'wasm' ? 'wasm'
        : engine.precision === 'rmbg' ? 'isnet'
        : engine.precision === 'fp32' ? 'small' : null)
      : null;
    if (nextMode) {
      if (nextMode !== 'wasm') markModel(engine.precision, 'fail');
      console.warn('WebGPU run failed, retrying in compatibility mode:', e);
      // Die Grafikbeschleunigung hängt: automatisch in den Kompatibilitätsmodus wechseln und das Bild noch einmal rechnen.
      pendingRuns.forEach((p) => clearTimeout(p.timer));
      pendingRuns.clear();
      try { if (worker) worker.terminate(); } catch (_) { /* egal */ }
      worker = null;
      engineState = 'idle';
      engine.forced = nextMode;
      engine.forcedSet = true;
      engine.backend = null;
      item.status = 'queued';
      item.phase = 'prepare';
      item.wasModelLoad = false;
      item.prog = { target: 0, shown: 0 };
      toast(nextMode === 'wasm' ? 'Graphics acceleration failed. Switching to compatibility mode.' : nextMode === 'isnet' ? 'The best AI model does not run here. Switching to a simpler one.' : 'The AI model does not run here. Switching to the small model (rougher edges).', 6500);
      updateStatus();
      return;
    }
    item.status = 'error';
    item.error = explain(e);
    item.engineFail = !!(e && ENGINE_CODES.has(e.code));
    if (item.engineFail) {
      // Alle weiteren wartenden Bilder bekommen denselben Fehler, statt es immer wieder neu zu versuchen.
      items.forEach((o) => { if (o.status === 'queued') { o.status = 'error'; o.error = item.error; o.engineFail = true; } });
    }
    if (current === item) renderWork(item);
  } finally {
    renderStrip();
  }
}

// ---------- progress (Arbeitsansicht) ----------
let tickerOn = false;
let lastTick = 0;
function ensureTicker() {
  if (tickerOn) return;
  tickerOn = true;
  lastTick = performance.now();
  requestAnimationFrame(tick);
}

function targetFor(item) {
  const modelFrac = () => {
    if (engineState === 'ready') return 1;
    if (engine.stage === 'init') return 0.98;
    if (engine.total) return clamp(engine.loaded / engine.total, 0, 1) * 0.96;
    return 0.02;
  };
  switch (item.phase) {
    case 'prepare': return 0.04;
    case 'model': return 0.05 + 0.55 * modelFrac();
    case 'infer': {
      const base = item.wasModelLoad ? 0.62 : 0.1;
      const expected = engine.lastInferMs || (engine.backend === 'webgpu' ? 2500 : 30000);
      const t = performance.now() - item.inferStart;
      return base + (0.94 - base) * (1 - Math.exp(-t / (expected / 2.4)));
    }
    case 'finish': return 0.99;
    default: return item.prog.target;
  }
}

function tick(now) {
  const dt = Math.min(0.1, (now - lastTick) / 1000);
  lastTick = now;
  let busy = false;
  for (const it of items) {
    if (it.status === 'working') {
      busy = true;
      it.prog.target = Math.max(it.prog.target, targetFor(it));
    } else if (it.status === 'done') {
      it.prog.target = 1;
    }
    const k = 1 - Math.exp(-dt * (reduced.matches ? 60 : 5));
    it.prog.shown += (it.prog.target - it.prog.shown) * k;
    if (it === current && app.dataset.view === 'work' && it.status !== 'error') paintProgress(it);
  }
  updateStatus();
  if (busy || (current && current.status === 'working')) requestAnimationFrame(tick);
  else tickerOn = false;
}

function paintProgress(item) {
  const v = clamp(item.prog.shown, 0, 1);
  $('#barFill').style.transform = 'scaleX(' + v.toFixed(4) + ')';
  const pct = Math.min(100, Math.round(v * 100));
  $('#workPct').textContent = pct + ' %';
  $('#bar').setAttribute('aria-valuenow', String(pct));
  let step = 'One moment …';
  let note = '';
  let info = '';
  if (item.phase === 'prepare') step = 'Preparing image';
  else if (item.phase === 'model') {
    if (engine.cached) step = 'Loading AI from storage';
    else if (engine.stage === 'init') step = 'Starting AI';
    else step = 'Loading AI (first visit only)';
    if (engine.stage === 'download' && !engine.cached && engine.total) note = mb(engine.loaded) + ' of ' + mb(engine.total) + ' MB';
    info = engine.cached ? '' : 'This only happens once. Next time the AI is instantly ready and the page opens without waiting.';
  } else if (item.phase === 'infer') {
    step = 'The AI is finding the background';
    if (engine.backend === 'wasm') info = 'Compatibility mode (no WebGPU): this takes about half a minute per image or longer.';
  } else if (item.phase === 'finish') step = 'Final touches';
  $('#workStep').textContent = step;
  $('#workNote').textContent = note;
  $('#workInfo').textContent = info;
}

function renderWork(item) {
  const box = $('.work');
  const wc = $('#workCanvas');
  const maxS = 520;
  const s = Math.min(1, maxS / Math.max(item.preview.width, item.preview.height));
  wc.width = Math.max(1, Math.round(item.preview.width * s));
  wc.height = Math.max(1, Math.round(item.preview.height * s));
  wc.getContext('2d').drawImage(item.preview, 0, 0, wc.width, wc.height);
  if (item.status === 'error') {
    box.classList.add('failed');
    $('#workTitle').textContent = item.error.title;
    $('#workStep').textContent = item.error.text;
    $('#workInfo').textContent = item.error.hint;
    $('#workActions').hidden = false;
  } else {
    box.classList.remove('failed');
    $('#workTitle').textContent = 'Removing the background';
    $('#workActions').hidden = true;
    paintProgress(item);
  }
}

// ---------- Ansicht wechseln ----------
function showItem(item, opts = {}) {
  current = item;
  if (item.status === 'done') {
    setView('result');
    mountResult(item, opts);
  } else {
    renderWork(item);
    setView('work');
    ensureTicker();
  }
  renderStrip();
}

// ---------- Leiste mit mehreren Bildern ----------
function renderStrip() {
  strip.textContent = '';
  strip.hidden = items.length < 2;
  if (items.length < 2) return;
  for (const it of items) {
    const wrap = document.createElement('div');
    wrap.className = 'strip-item' + (it === current ? ' on' : '');
    wrap.dataset.status = it.status;
    const sel = document.createElement('button');
    sel.type = 'button'; sel.className = 'sel';
    sel.setAttribute('aria-label', it.name);
    const img = document.createElement('img');
    img.src = it.thumb; img.alt = '';
    sel.appendChild(img);
    sel.addEventListener('click', () => { if (editing) exitEdit(); showItem(it); });
    const st = document.createElement('span');
    st.className = 'st';
    st.textContent = it.status === 'done' ? '✓' : it.status === 'error' ? '!' : it.status === 'queued' ? '…' : '';
    const x = document.createElement('button');
    x.type = 'button'; x.className = 'x'; x.textContent = '×';
    x.setAttribute('aria-label', 'Remove image');
    x.addEventListener('click', (e) => { e.stopPropagation(); removeItem(it); });
    wrap.append(sel, st, x);
    strip.appendChild(wrap);
  }
}

function removeItem(item) {
  const idx = items.indexOf(item);
  if (idx < 0) return;
  if (editing && current === item) exitEdit();
  items.splice(idx, 1);
  freeItem(item);
  if (current === item) {
    current = items[Math.min(idx, items.length - 1)] || null;
    if (current) showItem(current);
    else { renderStrip(); setView('idle'); }
  }
  renderStrip();
}

// ---------- Ergebnis anzeigen ----------
let pValue = 0;
let sweepRaf = 0;
let bg = 'transparent';

function setP(v) {
  pValue = clamp(v, 0, 100);
  stage.style.setProperty('--p', pValue + '%');
  handle.setAttribute('aria-valuenow', String(Math.round(pValue)));
  stage.dataset.l = pValue > 16 ? '1' : '0';
  stage.dataset.r = pValue < 84 ? '1' : '0';
}
function cancelSweep() { cancelAnimationFrame(sweepRaf); }
function sweep(from, to, dur, delay) {
  cancelSweep();
  if (reduced.matches) { setP(to); return; }
  setP(from);
  const t0 = performance.now() + delay;
  const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  const step = (now) => {
    if (now < t0) { sweepRaf = requestAnimationFrame(step); return; }
    const t = Math.min(1, (now - t0) / dur);
    setP(from + (to - from) * ease(t));
    if (t < 1) sweepRaf = requestAnimationFrame(step);
  };
  sweepRaf = requestAnimationFrame(step);
}

function compose() {
  const it = current;
  if (!it || it.status !== 'done' || it.removed) return;
  const ctx = cResult.getContext('2d');
  ctx.globalCompositeOperation = 'source-over';
  ctx.clearRect(0, 0, cResult.width, cResult.height);
  ctx.drawImage(it.preview, 0, 0);
  ctx.globalCompositeOperation = 'destination-in';
  ctx.drawImage(it.mask, 0, 0);
  ctx.globalCompositeOperation = 'source-over';
}
let composeQueued = false;
function scheduleCompose() {
  if (composeQueued) return;
  composeQueued = true;
  requestAnimationFrame(() => { composeQueued = false; compose(); });
}

function mountResult(item, { reveal } = {}) {
  const pw = item.preview.width;
  const ph = item.preview.height;
  for (const c of [cOrig, cGhost, cResult]) { c.width = pw; c.height = ph; }
  cOrig.getContext('2d').drawImage(item.preview, 0, 0);
  stage.style.setProperty('--ar', (pw / ph).toFixed(5));
  stage.classList.remove('editing', 'hover');
  $('#ghostBtn').hidden = true;
  resetZoom();
  compose();
  applyBg();
  updateUndo();
  $('#toolbar').hidden = false;
  $('#toolbarEdit').hidden = true;
  editing = false;
  stage.classList.toggle('no-anim', !reveal);
  if (reveal && !reduced.matches) {
    stage.style.animation = 'none';
    void stage.offsetWidth;
    stage.style.animation = '';
    sheen.classList.remove('go'); void sheen.offsetWidth; sheen.classList.add('go');
    hint.classList.remove('show'); void hint.offsetWidth; hint.classList.add('show');
    sweep(100, 0, 1200, 420);
  } else {
    cancelSweep();
    setP(0);
  }
}

// ---------- Hintergrund ----------
const SWATCHES = [
  { id: 'transparent', label: 'Transparent' },
  { id: '#ffffff', label: 'White' },
  { id: '#1c1c1e', label: 'Black' },
  { id: '#ffd60a', label: 'Yellow' },
  { id: '#30d158', label: 'Green' },
  { id: '#0a84ff', label: 'Blue' },
  { id: '#bf5af2', label: 'Purple' },
  { id: '#ff6482', label: 'Pink' },
];
function buildSwatches() {
  const box = $('#swatches');
  for (const s of SWATCHES) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'swatch' + (s.id === 'transparent' ? ' checker' : '');
    b.setAttribute('role', 'radio');
    b.setAttribute('aria-label', s.label);
    b.setAttribute('aria-checked', s.id === bg ? 'true' : 'false');
    b.dataset.bg = s.id;
    if (s.id !== 'transparent') b.style.background = s.id;
    b.addEventListener('click', () => setBg(s.id));
    box.appendChild(b);
  }
  const custom = document.createElement('span');
  custom.className = 'swatch custom';
  custom.setAttribute('role', 'radio');
  custom.setAttribute('aria-checked', 'false');
  custom.setAttribute('aria-label', 'Custom color');
  custom.dataset.bg = 'custom';
  const inp = document.createElement('input');
  inp.type = 'color'; inp.value = '#ff9f0a';
  inp.setAttribute('aria-label', 'Choose custom color');
  const pickColor = () => { custom.style.background = inp.value; setBg(inp.value, true); };
  inp.addEventListener('input', pickColor);
  inp.addEventListener('change', pickColor);
  custom.appendChild(inp);
  custom.addEventListener('click', (ev) => { if (ev.target !== inp) { try { inp.showPicker(); } catch (_) { inp.click(); } } });
  box.appendChild(custom);
}
function setBg(v, fromCustom) {
  bg = v;
  document.querySelectorAll('#swatches .swatch').forEach((s) => {
    const on = fromCustom ? s.dataset.bg === 'custom' : s.dataset.bg === v;
    s.setAttribute('aria-checked', on ? 'true' : 'false');
  });
  applyBg();
}
function applyBg() {
  if (bg === 'transparent') {
    bgLayer.classList.add('checker');
    bgLayer.style.backgroundColor = '';
  } else {
    bgLayer.classList.remove('checker');
    bgLayer.style.backgroundColor = bg;
  }
}

// ---------- Vergleichsregler ----------
let dragging = false;
function pFromEvent(e) {
  const r = stage.getBoundingClientRect();
  return ((e.clientX - r.left) / r.width) * 100;
}

// ---------- Nachbessern (Pinsel) ----------
let editing = false;
let tool = 'erase';
let brushCss = 40;
let stroking = false;


// ---- Zoom & Verschieben beim Nachbessern ----
let zoom = 1, panX = 0, panY = 0;
const stageWrap = stage.parentElement;
function clampPan() {
  const W = stage.offsetWidth, H = stage.offsetHeight;
  panX = clamp(panX, W * (1 - zoom), 0);
  panY = clamp(panY, H * (1 - zoom), 0);
}
function applyZoom() {
  clampPan();
  const z = zoom > 1.001;
  stage.classList.toggle('zoomed', z);
  if (z) stage.classList.add('no-anim');
  stageWrap.classList.toggle('zoomed', z);
  stage.style.translate = z ? panX + 'px ' + panY + 'px' : '';
  stage.style.scale = z ? String(zoom) : '';
  stage.style.setProperty('--z', String(zoom));
  $('#zoomReset').textContent = Math.round(zoom * 100) + '%';
  const chip = $('#zoomChip');
  chip.hidden = !z || editing;
  chip.textContent = Math.round(zoom * 100) + '% · Reset';
  sizeCursor();
}
function resetZoom() { zoom = 1; panX = 0; panY = 0; applyZoom(); }
function zoomAt(cx, cy, nz) {
  nz = clamp(nz, 1, 16);
  const r = stage.getBoundingClientRect();
  const Lx = r.left - panX, Ly = r.top - panY; // Position ohne Verschiebung
  const ux = (cx - Lx - panX) / zoom, uy = (cy - Ly - panY) / zoom;
  zoom = nz;
  panX = cx - Lx - zoom * ux;
  panY = cy - Ly - zoom * uy;
  applyZoom();
}
function panBy(dx, dy) { panX += dx; panY += dy; applyZoom(); }

function updateUndo() { $('#btnUndo').disabled = !(current && current.strokes.length); }

let showGhost = lsGet('bgr.ghost', true) !== false;
function applyGhost() {
  stage.classList.toggle('noghost', !showGhost);
  $('#ghostBtn').setAttribute('aria-pressed', showGhost ? 'true' : 'false');
}
$('#ghostBtn').addEventListener('click', () => { showGhost = !showGhost; lsSet('bgr.ghost', showGhost); applyGhost(); });
$('#zoomChip').addEventListener('click', resetZoom);

function enterEdit() {
  if (!current || current.status !== 'done') return;
  editing = true;
  cancelSweep();
  setP(0);
  hint.classList.remove('show');
  cGhost.getContext('2d').drawImage(current.preview, 0, 0);
  stage.classList.add('editing');
  applyGhost();
  $('#ghostBtn').hidden = false;
  $('#zoomChip').hidden = true;
  document.body.classList.add('is-editing');
  $('#toolbar').hidden = true;
  $('#toolbarEdit').hidden = false;
  $('#btnHome').parentElement.hidden = true;
  sizeCursor();
  updateUndo();
}
function exitEdit() {
  editing = false;
  cancelPending();
  $('#ghostBtn').hidden = true;
  resetZoom();
  document.body.classList.remove('is-editing');
  stage.classList.remove('editing', 'hover', 'move', 'panning');
  $('#toolbar').hidden = false;
  $('#toolbarEdit').hidden = true;
  $('#btnHome').parentElement.hidden = false;
}
function sizeCursor() {
  brushCursor.style.width = brushCursor.style.height = (brushCss / zoom) + 'px';
  brushCursor.classList.toggle('restore', tool === 'restore');
}
function moveCursor(e) {
  const r = stage.getBoundingClientRect();
  const half = brushCss / zoom / 2;
  brushCursor.style.transform = 'translate3d(' + ((e.clientX - r.left) / zoom - half) + 'px,' + ((e.clientY - r.top) / zoom - half) + 'px,0)';
}
function paintSeg(ctx, s, a, b) {
  ctx.save();
  ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  ctx.lineWidth = s.r * 2;
  ctx.globalCompositeOperation = s.mode === 'erase' ? 'destination-out' : 'source-over';
  ctx.strokeStyle = '#fff'; ctx.fillStyle = '#fff';
  ctx.beginPath();
  if (!b) { ctx.arc(a[0], a[1], s.r, 0, Math.PI * 2); ctx.fill(); }
  else { ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }
  ctx.restore();
}

// ---- Smarter Pinsel: wirkt nur auf Pixel, die farblich zur Stelle passen, an der der Strich beginnt ----
let smart = true;
let smartTol = 'normal';
const SMART_RANGE = { low: [18, 40], normal: [30, 70], high: [50, 110] };
const _tmp = document.createElement('canvas');
function pixelData(item) {
  if (!item.pdata || item.pdata.width !== item.mask.width) {
    const c = document.createElement('canvas');
    c.width = item.mask.width; c.height = item.mask.height;
    const cx = c.getContext('2d', { willReadFrequently: true });
    cx.drawImage(item.preview, 0, 0, c.width, c.height);
    item.pdata = cx.getImageData(0, 0, c.width, c.height);
    c.width = 0;
  }
  return item.pdata;
}
// Magic brush: Der Strich markiert nur einen Bereich. Erst nach dem Loslassen wird berechnet,
// welche zusammenhängenden, farblich passenden Pixel darin verändert werden.
function rasterStroke(s, r, x0, y0, w, h) {
  _tmp.width = w; _tmp.height = h;
  const tc = _tmp.getContext('2d', { willReadFrequently: true });
  tc.clearRect(0, 0, w, h);
  tc.save();
  tc.translate(-x0, -y0);
  const seg = { mode: 'restore', r };
  if (s.pts.length === 1) paintSeg(tc, seg, s.pts[0], null);
  for (let i = 1; i < s.pts.length; i++) paintSeg(tc, seg, s.pts[i - 1], s.pts[i]);
  tc.restore();
  const d = tc.getImageData(0, 0, w, h).data;
  const out = new Uint8Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = d[i * 4 + 3];
  _tmp.width = 0;
  return out;
}
function applySmartStroke(item, s) {
  const mask = item.mask;
  const pd = pixelData(item);
  const r = s.r;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const q of s.pts) { minX = Math.min(minX, q[0]); minY = Math.min(minY, q[1]); maxX = Math.max(maxX, q[0]); maxY = Math.max(maxY, q[1]); }
  const x0 = Math.max(0, Math.floor(minX - r - 2)), y0 = Math.max(0, Math.floor(minY - r - 2));
  const w = Math.min(mask.width, Math.ceil(maxX + r + 2)) - x0, h = Math.min(mask.height, Math.ceil(maxY + r + 2)) - y0;
  if (w < 1 || h < 1) return;
  const area = rasterStroke(s, r, x0, y0, w, h);
  const core = rasterStroke(s, Math.max(1, r * 0.4), x0, y0, w, h);
  // Startfarbe: Mittelwert und Streuung unter dem Kern des Strichs
  let R = 0, G = 0, B = 0, n = 0;
  const pix = (x, y) => ((y0 + y) * pd.width + (x0 + x)) * 4;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (core[y * w + x] < 128) continue;
    const i = pix(x, y);
    R += pd.data[i]; G += pd.data[i + 1]; B += pd.data[i + 2]; n++;
  }
  if (!n) return;
  R /= n; G /= n; B /= n;
  let v = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (core[y * w + x] < 128) continue;
    const i = pix(x, y);
    v += (pd.data[i] - R) ** 2 + (pd.data[i + 1] - G) ** 2 + (pd.data[i + 2] - B) ** 2;
  }
  const sd = Math.sqrt(v / n / 3);
  const [blo, bhi] = SMART_RANGE[s.tol || 'normal'];
  const lo = Math.max(blo, sd * 1.5), hi = lo + (bhi - blo);
  const dist = (x, y) => {
    const i = pix(x, y);
    const dr = pd.data[i] - R, dg = pd.data[i + 1] - G, db = pd.data[i + 2] - B;
    return Math.sqrt(dr * dr + dg * dg + db * db);
  };
  // Zusammenhängende Fläche (Flood-Fill) ab dem Kern, nur innerhalb des markierten Bereichs
  const seen = new Uint8Array(w * h);
  const stack = new Int32Array(w * h);
  let sp = 0;
  for (let i = 0; i < w * h; i++) if (core[i] >= 128 && area[i]) { seen[i] = 1; stack[sp++] = i; }
  while (sp) {
    const i = stack[--sp];
    const x = i % w, y = (i / w) | 0;
    if (x > 0) { const j = i - 1; if (!seen[j] && area[j] && dist(x - 1, y) < hi) { seen[j] = 1; stack[sp++] = j; } }
    if (x < w - 1) { const j = i + 1; if (!seen[j] && area[j] && dist(x + 1, y) < hi) { seen[j] = 1; stack[sp++] = j; } }
    if (y > 0) { const j = i - w; if (!seen[j] && area[j] && dist(x, y - 1) < hi) { seen[j] = 1; stack[sp++] = j; } }
    if (y < h - 1) { const j = i + w; if (!seen[j] && area[j] && dist(x, y + 1) < hi) { seen[j] = 1; stack[sp++] = j; } }
  }
  const mc = mask.getContext('2d', { willReadFrequently: true });
  const md = mc.getImageData(x0, y0, w, h);
  const m = md.data;
  const erase = s.mode === 'erase';
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    if (!seen[i]) continue;
    const d = dist(x, y);
    const k = d <= lo ? 1 : d >= hi ? 0 : (hi - d) / (hi - lo);
    const amt = (area[i] / 255) * k;
    if (amt <= 0) continue;
    const mi = i * 4;
    if (erase) m[mi + 3] = Math.round(m[mi + 3] * (1 - amt));
    else { m[mi] = m[mi + 1] = m[mi + 2] = 255; m[mi + 3] = Math.round(m[mi + 3] + (255 - m[mi + 3]) * amt); }
  }
  mc.putImageData(md, x0, y0);
}
function strokeSeg(item, s, a, b) {
  paintSeg(item.mask.getContext('2d'), s, a, b);
}
// Markierung (Vorschau) während des Ziehens
let pending = null;
let markCanvas = null;
function markCtx() {
  if (!markCanvas) {
    markCanvas = document.createElement('canvas');
    markCanvas.className = 'c-mark';
    stage.appendChild(markCanvas);
  }
  const m = current.mask;
  if (markCanvas.width !== m.width || markCanvas.height !== m.height) { markCanvas.width = m.width; markCanvas.height = m.height; }
  return markCanvas.getContext('2d');
}
function drawMark(s, a, b) {
  const ctx = markCtx();
  ctx.save();
  ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  ctx.lineWidth = s.r * 2;
  ctx.strokeStyle = ctx.fillStyle = s.mode === 'erase' ? '#ff3b30' : '#30d158';
  ctx.beginPath();
  if (!b) { ctx.arc(a[0], a[1], s.r, 0, Math.PI * 2); ctx.fill(); }
  else { ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }
  ctx.restore();
}
function clearMark() { if (markCanvas) markCanvas.getContext('2d').clearRect(0, 0, markCanvas.width, markCanvas.height); }
function cancelPending() { pending = null; stroking = false; clearMark(); }
function finishPending() {
  const s = pending, it = current;
  pending = null;
  stroking = false;
  if (!s || !it) return;
  const badge = $('#calcBadge');
  badge.hidden = false;
  setTimeout(() => {
    try { applySmartStroke(it, s); it.strokes.push(s); } catch (err) { console.warn('magic brush failed', err); }
    clearMark();
    badge.hidden = true;
    if (current === it) { compose(); updateUndo(); }
  }, 30);
}
function replay(item) {
  const ctx = item.mask.getContext('2d');
  ctx.globalCompositeOperation = 'source-over';
  ctx.clearRect(0, 0, item.mask.width, item.mask.height);
  ctx.drawImage(item.base, 0, 0);
  for (const s of item.strokes) {
    if (s.smart) { applySmartStroke(item, s); continue; }
    if (s.pts.length === 1) strokeSeg(item, s, s.pts[0], null);
    for (let i = 1; i < s.pts.length; i++) strokeSeg(item, s, s.pts[i - 1], s.pts[i]);
  }
}
function maskPoint(e) {
  const r = stage.getBoundingClientRect();
  return { x: ((e.clientX - r.left) / r.width) * current.mask.width, y: ((e.clientY - r.top) / r.height) * current.mask.height, k: current.mask.width / r.width };
}
function startStroke(e) {
  const it = current;
  if (!it.base) {
    it.base = document.createElement('canvas');
    it.base.width = it.mask.width; it.base.height = it.mask.height;
    it.base.getContext('2d').drawImage(it.mask, 0, 0);
  }
  const p = maskPoint(e);
  const s = { mode: tool, r: Math.max(0.8, (brushCss / 2) * p.k), pts: [[p.x, p.y]] };
  if (smart) {
    s.smart = true; s.tol = smartTol;
    pending = s;
    drawMark(s, s.pts[0], null);
    stroking = true;
    stage.setPointerCapture(e.pointerId);
    return;
  }
  it.strokes.push(s);
  strokeSeg(it, s, s.pts[0], null);
  stroking = true;
  stage.setPointerCapture(e.pointerId);
  scheduleCompose();
  updateUndo();
}
function moveStroke(e) {
  const it = current;
  const s = pending || it.strokes[it.strokes.length - 1];
  const list = e.getCoalescedEvents ? e.getCoalescedEvents() : [e];
  for (const ev of list.length ? list : [e]) {
    const p = maskPoint(ev);
    const prev = s.pts[s.pts.length - 1];
    if (Math.abs(prev[0] - p.x) < 0.3 && Math.abs(prev[1] - p.y) < 0.3) continue;
    s.pts.push([p.x, p.y]);
    if (pending) drawMark(s, prev, [p.x, p.y]);
    else strokeSeg(it, s, prev, [p.x, p.y]);
  }
  if (!pending) scheduleCompose();
}
function undo() {
  const it = current;
  if (!it || !it.strokes.length) return;
  it.strokes.pop();
  replay(it);
  compose();
  updateUndo();
}

const ptrs = new Map();
let panning = null; // { id, x, y }
let gesture = null; // { d, cx, cy }
let spaceDown = false;
function gestureState() {
  const [a, b] = Array.from(ptrs.values());
  return { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, cx: (a.x + b.x) / 2, cy: (a.y + b.y) / 2 };
}
stage.addEventListener('contextmenu', (e) => { if (editing || zoom > 1.001) e.preventDefault(); });
stage.addEventListener('pointerdown', (e) => {
  if (!current || current.status !== 'done') return;
  if (editing) {
    e.preventDefault();
    ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (e.pointerType === 'touch' && ptrs.size >= 2) {
      if (pending) cancelPending();
      else if (stroking) { stroking = false; undo(); }
      panning = null;
      gesture = gestureState();
      return;
    }
    const wantsPan = e.button === 1 || e.button === 2 || spaceDown;
    if (wantsPan) {
      panning = { id: e.pointerId, x: e.clientX, y: e.clientY };
      stage.classList.add('panning');
      stage.setPointerCapture(e.pointerId);
      return;
    }
    if (e.button !== undefined && e.button > 0) return;
    moveCursor(e); stage.classList.add('hover'); startStroke(e);
    return;
  }
  const rightOrMiddle = e.button === 1 || e.button === 2;
  if (e.button !== undefined && e.button > 0 && !(rightOrMiddle && zoom > 1.001)) return;
  ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (e.pointerType === 'touch' && ptrs.size >= 2) { dragging = false; panning = null; gesture = gestureState(); return; }
  if (zoom > 1.001) {
    panning = { id: e.pointerId, x: e.clientX, y: e.clientY };
    stage.classList.add('panning');
    stage.setPointerCapture(e.pointerId);
    return;
  }
  dragging = true;
  cancelSweep();
  hint.classList.remove('show');
  stage.setPointerCapture(e.pointerId);
  setP(pFromEvent(e));
});
stage.addEventListener('pointermove', (e) => {
  if (ptrs.has(e.pointerId)) ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (gesture && ptrs.size >= 2) {
    const g = gestureState();
    panBy(g.cx - gesture.cx, g.cy - gesture.cy);
    zoomAt(g.cx, g.cy, zoom * (g.d / gesture.d));
    gesture = g;
    return;
  }
  if (panning && panning.id === e.pointerId) {
    panBy(e.clientX - panning.x, e.clientY - panning.y);
    panning.x = e.clientX; panning.y = e.clientY;
    return;
  }
  if (editing) {
    moveCursor(e);
    if (e.pointerType !== 'touch') stage.classList.add('hover');
    if (stroking) moveStroke(e);
    return;
  }
  if (dragging) setP(pFromEvent(e));
});
const endPointer = (e) => {
  if (e && e.pointerId != null) {
    ptrs.delete(e.pointerId);
    if (panning && panning.id === e.pointerId) { panning = null; stage.classList.remove('panning'); }
    if (ptrs.size < 2) gesture = null;
  }
  if (pending && e && e.type === 'pointerup') finishPending();
  else if (pending) cancelPending();
  dragging = false; stroking = false;
};
stage.addEventListener('pointerup', endPointer);
stage.addEventListener('pointercancel', endPointer);
stage.addEventListener('pointerleave', () => stage.classList.remove('hover'));
stage.addEventListener('pointerenter', () => { if (editing) stage.classList.add('hover'); });
stage.addEventListener('dblclick', (e) => {
  if (editing) return;
  if (zoom > 1.001) resetZoom(); else zoomAt(e.clientX, e.clientY, 2.5);
});
stage.addEventListener('wheel', (e) => {
  if (!current || current.status !== 'done') return;
  e.preventDefault();
  zoomAt(e.clientX, e.clientY, zoom * Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015)));
}, { passive: false });
window.addEventListener('keydown', (e) => {
  if (!editing) return;
  const t = e.target && e.target.tagName;
  if (e.code === 'Space' && !/INPUT|SELECT|BUTTON|TEXTAREA/.test(t || '')) {
    e.preventDefault(); spaceDown = true; stage.classList.add('move');
  } else if (e.key === '+' || e.key === '=') { const r = stage.getBoundingClientRect(); zoomAt(r.left + r.width / 2, r.top + r.height / 2, zoom * 1.4); }
  else if (e.key === '-') { const r = stage.getBoundingClientRect(); zoomAt(r.left + r.width / 2, r.top + r.height / 2, zoom / 1.4); }
  else if (e.key === '0') resetZoom();
});
window.addEventListener('keyup', (e) => {
  if (e.code === 'Space' && spaceDown) { spaceDown = false; stage.classList.remove('move'); }
});
window.addEventListener('resize', () => { if (zoom > 1.001) applyZoom(); });

handle.addEventListener('keydown', (e) => {
  const step = e.shiftKey ? 10 : 3;
  if (e.key === 'ArrowLeft') { setP(pValue - step); e.preventDefault(); }
  else if (e.key === 'ArrowRight') { setP(pValue + step); e.preventDefault(); }
  else if (e.key === 'Home') { setP(0); e.preventDefault(); }
  else if (e.key === 'End') { setP(100); e.preventDefault(); }
  cancelSweep();
});

// ---------- Herunterladen ----------
async function download() {
  const it = current;
  if (!it || it.status !== 'done') return;
  const btn = $('#btnDownload');
  const label = $('#dlLabel');
  btn.disabled = true;
  label.textContent = 'Preparing …';
  let c = null;
  let bmp = null;
  try {
    await nextFrame();
    bmp = await decodeBitmap(it.file);
    c = document.createElement('canvas');
    c.width = it.W; c.height = it.H;
    const ctx = c.getContext('2d');
    if (!ctx) throw new Error('canvas');
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bmp, 0, 0, it.W, it.H);
    bmp.close(); bmp = null;
    ctx.globalCompositeOperation = 'destination-in';
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(it.mask, 0, 0, it.W, it.H);
    if (bg !== 'transparent') {
      ctx.globalCompositeOperation = 'destination-over';
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, it.W, it.H);
    }
    const blob = await new Promise((r) => c.toBlob(r, 'image/png'));
    if (!blob) throw new Error('blob');
    let base = it.name.replace(/\.[^.]+$/, '').replace(/[^\p{L}\p{N} ._-]+/gu, '').trim() || 'image';
    const a = document.createElement('a');
    const url = URL.createObjectURL(blob);
    a.href = url;
    a.download = base + '-no-background.png';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  } catch (e) {
    toast('The image could not be saved. It is probably too large for this device’s memory.', 6500);
  } finally {
    if (bmp) bmp.close();
    if (c) c.width = 0;
    btn.disabled = false;
    label.textContent = 'Download';
  }
}


// ---------- Modell-Menü ----------
function renderModelMenu() {
  const st = modelState();
  const rec = recommendedId();
  modelMenu.innerHTML = '';
  for (const m of MODEL_LIST) {
    const active = engineState === 'ready' && engine.precision === m.id;
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'mm-item' + (active ? ' on' : ''); b.setAttribute('role', 'menuitemradio'); b.setAttribute('aria-checked', active ? 'true' : 'false');
    const name = document.createElement('span'); name.className = 'mm-name'; name.textContent = m.name;
    if (m.id === rec) { const g = document.createElement('span'); g.className = 'mm-badge'; g.textContent = 'Recommended'; name.appendChild(g); }
    const desc = document.createElement('span'); desc.className = 'mm-desc'; desc.textContent = m.desc;
    const state = document.createElement('span'); state.className = 'mm-state';
    if (active) state.textContent = '✓ Active';
    else if (st[m.id] === 'fail') { state.textContent = 'Did not work here'; state.classList.add('mm-warn'); }
    b.append(name, desc, state);
    b.addEventListener('click', () => chooseModel(m.id));
    modelMenu.appendChild(b);
  }
}
function openModelMenu(open) {
  modelMenu.hidden = !open;
  statusBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  if (open) renderModelMenu();
}
function chooseModel(id) {
  const m = MODEL_LIST.find((x) => x.id === id);
  openModelMenu(false);
  if (engineState === 'ready' && engine.precision === id) return;
  if (items.some((i) => i.status === 'working')) { toast('Please wait until the current image is finished.', 4500); return; }
  lsSet('bgr.choice', id);
  markModel(id, null);
  try { if (worker) worker.terminate(); } catch (_) { /* egal */ }
  worker = null;
  engineState = 'idle';
  engine.forced = m.force; engine.forcedSet = true; engine.backend = null; engine.precision = null;
  startEngine();
  const it = current;
  if (it && it.status === 'done' && !it.strokes.length && !editing) {
    it.status = 'queued'; it.base = null; it.pdata = null; it.prog = { target: 0, shown: 0 }; it.wasModelLoad = false;
    showItem(it);
    ensureTicker();
    pump();
    toast('Processing again with ' + m.name + ' …', 4000);
  } else {
    toast(m.name + ' will be used for the next image.', 4000);
  }
}
statusBtn.addEventListener('click', (e) => { e.stopPropagation(); openModelMenu(modelMenu.hidden); });
document.addEventListener('click', (e) => { if (!modelMenu.hidden && !modelMenu.contains(e.target)) openModelMenu(false); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !modelMenu.hidden) { openModelMenu(false); statusBtn.focus(); } });

// ---------- Ereignisse ----------
$('#pick').addEventListener('click', (e) => { e.stopPropagation(); fileInput.click(); });
drop.addEventListener('click', () => fileInput.click());
drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });
fileInput.addEventListener('change', () => { const f = Array.from(fileInput.files || []); fileInput.value = ''; addFiles(f); });
$('#btnAdd').addEventListener('click', () => fileInput.click());
$('#btnDownload').addEventListener('click', download);
$('#btnEdit').addEventListener('click', enterEdit);
$('#btnHome').addEventListener('click', () => {
  if (editing) exitEdit();
  for (const it of items) freeItem(it);
  items.length = 0;
  current = null;
  renderStrip();
  setView('idle');
});
$('#btnDone').addEventListener('click', () => { exitEdit(); compose(); });
$('#btnUndo').addEventListener('click', undo);
const zoomCenter = (f) => { const r = stage.getBoundingClientRect(); zoomAt(r.left + r.width / 2, r.top + r.height / 2, zoom * f); };
$('#zoomIn').addEventListener('click', () => zoomCenter(1.5));
$('#zoomOut').addEventListener('click', () => zoomCenter(1 / 1.5));
$('#zoomReset').addEventListener('click', resetZoom);
$('#smart').addEventListener('change', (e) => { smart = e.target.checked; $('#smartTol').hidden = !smart; });
$('#smartTol').addEventListener('change', (e) => { smartTol = e.target.value; });
$('#brushSize').addEventListener('input', (e) => { brushCss = Number(e.target.value); sizeCursor(); });
document.querySelectorAll('.seg button').forEach((b) => b.addEventListener('click', () => {
  tool = b.dataset.tool;
    document.querySelectorAll('.seg button').forEach((x) => { const on = x === b; x.classList.toggle('on', on); x.setAttribute('aria-checked', on ? 'true' : 'false'); });
  sizeCursor();
}));

$('#retry').addEventListener('click', () => {
  const it = current;
  if (!it) return;
  if (engineState === 'failed') { engineState = 'idle'; }
  items.forEach((o) => { if (o.status === 'error' && (o === it || o.engineFail)) { o.status = 'queued'; o.error = null; o.prog = { target: 0, shown: 0 }; o.wasModelLoad = false; } });
  renderWork(it);
  if (engineState === 'idle') startEngine();
  ensureTicker();
  renderStrip();
  pump();
});
$('#workBack').addEventListener('click', () => { if (current) removeItem(current); else setView('idle'); });

let dragDepth = 0;
const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files');
window.addEventListener('dragenter', (e) => { if (!hasFiles(e)) return; e.preventDefault(); dragDepth++; drop.classList.add('over'); });
window.addEventListener('dragover', (e) => { if (!hasFiles(e)) return; e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; });
window.addEventListener('dragleave', (e) => { if (!hasFiles(e)) return; dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) drop.classList.remove('over'); });
window.addEventListener('drop', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0; drop.classList.remove('over');
  addFiles(e.dataTransfer.files);
});
window.addEventListener('paste', (e) => {
  const files = Array.from((e.clipboardData && e.clipboardData.files) || []).filter((f) => /^image\//.test(f.type));
  if (files.length) { e.preventDefault(); addFiles(files); }
});
window.addEventListener('keydown', (e) => {
  if (editing && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); }
  else if (editing && e.key === 'Escape') { exitEdit(); compose(); }
});

// ---------- Start ----------
const saveDataMode = !!(navigator.connection && navigator.connection.saveData);
buildSwatches();
applyBg();
setP(0);
updateStatus();
if (!saveDataMode) setTimeout(startEngine, 350);
// Hilft, dass der Browser das Modell nicht wieder löscht (Firefox würde dafür nachfragen, deshalb dort nicht)
if (!/Firefox/i.test(navigator.userAgent)) { try { navigator.storage.persist(); } catch (_) { /* egal */ } }
