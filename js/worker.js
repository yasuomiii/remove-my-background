// Web Worker: lädt das KI-Modell (ONNX) und rechnet die Maske aus.
// Alles läuft lokal im Browser. Bilder werden nirgendwohin gesendet.

const CACHE_PREFIX = 'hintergrund-entferner-modell';
const CACHE_NAME = CACHE_PREFIX + '-v3';
const part = (name) => new URL('../models/' + name, import.meta.url).href;

// rmbg: BRIA RMBG-1.4 (nicht-kommerzielle Lizenz), wird einmalig von Hugging Face geladen.
// fp32: IS-Net general use (Apache-2.0), liegt in Teilen im Repository (GitHub erlaubt max. 100 MB pro Datei).
// small: U²-Netp (Apache-2.0), Notlösung für schwache Geräte.
const MODELS = {
  rmbg: {
    url: 'https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model.onnx',
    approx: 176e6, size: 1024, mean: [0.5, 0.5, 0.5], std: 1,
  },
  fp32: {
    url: 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx',
    localParts: [0, 1, 2, 3].map((i) => part('isnet-general-use.onnx.part0' + i)),
    approx: 178.6e6, size: 1024, mean: [0.485, 0.456, 0.406], std: 1,
  },
  small: {
    url: 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx',
    localParts: [part('u2netp.onnx')],
    approx: 4.6e6, size: 320, mean: [0.485, 0.456, 0.406], std: 0.229,
  },
};

let ort = null;
let session = null;
let inName = null;
let outName = null;
let backend = null;
let initPromise = null;
let gpuErrors = 0;
let gpuMsg = '';

const post = (msg, transfer) => self.postMessage(msg, transfer || []);

class AppError extends Error {
  constructor(code, message) { super(message); this.code = code; }
}

// Bricht eine hängende Aufgabe nach einer Zeit ab (manche Grafiktreiber bleiben stehen).
function withTimeout(promise, ms, code, message) {
  let timer;
  const limit = new Promise((_, reject) => { timer = setTimeout(() => reject(new AppError(code, message)), ms); });
  return Promise.race([promise, limit]).finally(() => clearTimeout(timer));
}

// ---------- Bibliothek laden ----------
async function loadOrt() {
  if (ort) return ort;
  try {
    const mod = await import(new URL('../vendor/ort.webgpu.min.mjs', import.meta.url).href);
    const env = mod.env || (mod.default && mod.default.env);
    env.wasm.wasmPaths = new URL('../vendor/', import.meta.url).href;
    env.wasm.proxy = false;
    env.wasm.numThreads = self.crossOriginIsolated
      ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1))
      : 1;
    env.logLevel = 'error';
    ort = mod.InferenceSession ? mod : mod.default;
    return ort;
  } catch (e) {
    throw new AppError('lib', 'Die KI-Bibliothek konnte nicht geladen werden: ' + (e && e.message));
  }
}

// ---------- Modell laden (mit Cache) ----------
// Alte Modell-Caches früherer Versionen löschen, damit kein Speicher verschwendet wird.
async function dropOldCaches() {
  try {
    for (const k of await caches.keys()) if (k.startsWith(CACHE_PREFIX) && k !== CACHE_NAME) await caches.delete(k);
  } catch (_) { /* egal */ }
}

// Teile aus dem Repository parallel laden
async function fetchParts(urls, approx) {
  const sizes = urls.map(() => 0);
  let lastPost = 0;
  const report = (force) => {
    const now = performance.now();
    if (!force && now - lastPost < 80) return;
    lastPost = now;
    const loaded = sizes.reduce((a, b) => a + b, 0);
    post({ type: 'progress', stage: 'download', loaded, total: Math.max(approx, loaded), cached: false });
  };
  const chunks = await Promise.all(urls.map(async (u, i) => {
    const r = await fetch(u);
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const list = [];
    const reader = r.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      list.push(value);
      sizes[i] += value.byteLength;
      report(false);
    }
    return list;
  }));
  report(true);
  return new Blob(chunks.flat(), { type: 'application/octet-stream' });
}

// Datei von einem Server laden (mit Fortschritt und Abbruch bei Stillstand)
async function fetchRemote(url, approx) {
  const ctrl = new AbortController();
  let stall = null;
  const arm = () => { clearTimeout(stall); stall = setTimeout(() => ctrl.abort(), 45000); };
  arm();
  try {
    let res;
    try { res = await fetch(url, { mode: 'cors', signal: ctrl.signal }); }
    catch (_) { throw new AppError('download', 'Das Modell konnte nicht geladen werden.'); }
    if (!res.ok) throw new AppError('download', 'Das Modell konnte nicht geladen werden (HTTP ' + res.status + ').');
    const total = Number(res.headers.get('content-length')) || approx;
    const chunks = [];
    let loaded = 0;
    let lastPost = 0;
    try {
      const reader = res.body.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        arm();
        chunks.push(value);
        loaded += value.byteLength;
        const now = performance.now();
        if (now - lastPost > 80) {
          lastPost = now;
          post({ type: 'progress', stage: 'download', loaded, total: Math.max(total, loaded), cached: false });
        }
      }
    } catch (_) {
      throw new AppError('download', 'Der Download des Modells wurde unterbrochen.');
    }
    if (loaded < 1e6) throw new AppError('download', 'Das Modell wurde unvollständig geladen.');
    return new Blob(chunks, { type: 'application/octet-stream' });
  } finally {
    clearTimeout(stall);
  }
}

async function getModelBuffer(key) {
  const { url, localParts, approx } = MODELS[key];
  let cache = null;
  try { cache = await caches.open(CACHE_NAME); } catch (_) { /* z. B. privater Modus */ }

  if (cache) {
    try {
      const hit = await cache.match(url);
      if (hit) {
        const buf = await hit.arrayBuffer();
        if (buf.byteLength > 1e6) {
          post({ type: 'progress', stage: 'download', loaded: buf.byteLength, total: buf.byteLength, cached: true });
          return buf;
        }
        await cache.delete(url);
      }
    } catch (_) { /* Cache kaputt, neu laden */ }
  }

  let blob = null;
  if (localParts) {
    try { blob = await fetchParts(localParts, approx); } catch (_) { /* nicht erreichbar, weiter mit dem Server */ }
  }
  if (!blob) blob = await fetchRemote(url, approx);
  post({ type: 'progress', stage: 'download', loaded: blob.size, total: blob.size, cached: false });

  if (cache) {
    try { await cache.put(url, new Response(blob, { headers: { 'content-type': 'application/octet-stream' } })); }
    catch (_) { post({ type: 'notice', code: 'nocache' }); }
  }
  return await blob.arrayBuffer();
}

// ---------- Sitzung erstellen ----------
async function detectPlans(force) {
  if (force === 'small') return [{ ep: 'wasm', key: 'small' }];
  if (force === 'isnet') return [{ ep: 'wasm', key: 'fp32' }];
  let gpu = false;
  try { gpu = !!(navigator.gpu && await navigator.gpu.requestAdapter()); } catch (_) { /* kein WebGPU */ }
  const plans = [];
  if (gpu && force !== 'wasm') plans.push({ ep: 'webgpu', key: 'rmbg' });
  plans.push({ ep: 'wasm', key: 'rmbg' }, { ep: 'wasm', key: 'fp32' });
  return plans;
}

async function createSession(plan) {
  const buf = await getModelBuffer(plan.key);
  post({ type: 'progress', stage: 'init' });
  const s = await ort.InferenceSession.create(new Uint8Array(buf), {
    executionProviders: [plan.ep],
    graphOptimizationLevel: 'all',
    enableCpuMemArena: false,
    enableMemPattern: false,
  });
  inName = s.inputNames[0];
  outName = s.outputNames[0];
  return s;
}

async function runRaw(input) {
  const side = Math.round(Math.sqrt(input.length / 3));
  const tensor = new ort.Tensor('float32', input, [1, 3, side, side]);
  const out = await session.run({ [inName]: tensor }, [outName]);
  return out[outName];
}

async function init(force) {
  await loadOrt();
  dropOldCaches();
  const plans = await detectPlans(force);
  let lastErr = null;
  let skipRmbg = false;
  for (const plan of plans) {
    if (skipRmbg && plan.key === 'rmbg') continue;
    const model = MODELS[plan.key];
    try {
      session = await createSession(plan);
      if (plan.ep === 'webgpu') {
        // GPU-Fehler (z. B. zu viele Speicherpuffer) werden vom Browser nur gemeldet, nicht geworfen. Hier mitzählen.
        gpuErrors = 0;
        try {
          const dev = ort.env.webgpu.device;
          if (dev && dev.addEventListener) dev.addEventListener('uncapturederror', (ev) => { gpuErrors++; if (!gpuMsg) gpuMsg = ev.error && ev.error.message; });
        } catch (_) { /* egal */ }
        // Aufwärmen: prüft, ob das Modell auf der Grafikkarte wirklich läuft, und baut die Shader vor.
        const t = await withTimeout(runRaw(new Float32Array(3 * model.size * model.size)), 150000, 'init', 'Die Grafikkarte antwortet nicht.');
        await withTimeout(t.getData(), 30000, 'init', 'Die Grafikkarte liefert keine Ergebnisse.');
        if (t.dispose) t.dispose();
        await new Promise((r) => setTimeout(r, 300));
        if (gpuErrors > 0) throw new AppError('init', 'GPU-Fehler: ' + String(gpuMsg || '').slice(0, 120));
      }
      backend = plan.ep;
      post({ type: 'ready', backend: plan.ep, precision: plan.key, size: model.size, std: model.std, mean: model.mean });
      return;
    } catch (e) {
      lastErr = e;
      try { if (session && session.release) session.release().catch(() => {}); } catch (_) { /* egal */ }
      session = null;
      if (e instanceof AppError && e.code === 'download') {
        if (plan.key === 'rmbg') { skipRmbg = true; continue; } // Hugging Face nicht erreichbar: gebündeltes Modell nehmen
        throw e; // Netzwerkproblem: nicht weiter probieren
      }
      if (plan.ep === 'webgpu' && force !== 'wasm') {
        // GPU hat versagt: der Speicher dieses Workers ist belegt. Die Seite startet einen frischen Worker im Kompatibilitätsmodus.
        const er = new AppError('init', 'GPU: ' + String((e && e.message) || e).slice(0, 120));
        er.retryWasm = true;
        throw er;
      }
    }
  }
  throw new AppError('init', 'Die KI konnte auf diesem Gerät nicht gestartet werden. ' + (lastErr && lastErr.message ? '(' + lastErr.message + ')' : ''));
}

// ---------- Berechnung ----------
async function infer(input) {
  const gpu = backend === 'webgpu';
  const t = gpu
    ? await withTimeout(runRaw(input), 60000, 'stall', 'Die Grafikkarte antwortet nicht.')
    : await runRaw(input);
  const data = gpu
    ? await withTimeout(t.getData(), 30000, 'stall', 'Die Grafikkarte liefert keine Ergebnisse.')
    : await t.getData();
  const n = data.length;
  const side = Math.round(Math.sqrt(n));
  if (side * side !== n) throw new AppError('infer', 'Unerwartete Ausgabe des Modells.');

  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = data[i];
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const out = new Uint8Array(n);
  if (min >= 0 && max <= 1.0001) {
    // Ausgabe auf 0..1 strecken. Schwächere Modelle (oder der CPU-Modus) liefern sonst blasse, nicht gesättigte Masken.
    // Perzentile statt Min/Max: einzelne Ausreißer-Pixel dürfen die Streckung nicht verhindern.
    const BINS = 1024;
    const hist = new Uint32Array(BINS);
    const span = max - min || 1;
    for (let i = 0; i < n; i++) hist[Math.min(BINS - 1, ((data[i] - min) / span * BINS) | 0)]++;
    const cut = n * 0.003;
    let acc = 0, loBin = 0, hiBin = BINS - 1;
    for (let b = 0; b < BINS; b++) { acc += hist[b]; if (acc > cut) { loBin = b; break; } }
    acc = 0;
    for (let b = BINS - 1; b >= 0; b--) { acc += hist[b]; if (acc > cut) { hiBin = b; break; } }
    const lo = min + span * loBin / BINS;
    const hi = min + span * (hiBin + 1) / BINS;
    const range = hi - lo;
    const scale = range > 0.05 ? 255 / range : 255;
    for (let i = 0; i < n; i++) {
      const v = (data[i] - lo) * scale;
      out[i] = v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v);
    }
  } else {
    for (let i = 0; i < n; i++) out[i] = Math.round(255 / (1 + Math.exp(-data[i])));
  }
  decide(out);
  if (t.dispose) t.dispose();
  return { alpha: out, side };
}

// Unentschlossene Masken (viele Zwischenwerte, wirkt blass/halbtransparent) klar trennen:
// Schwelle nach Otsu, danach eine steile S-Kurve um diese Schwelle. Gute Masken bleiben unverändert.
function decide(a) {
  const n = a.length;
  const h = new Uint32Array(256);
  for (let i = 0; i < n; i++) h[a[i]]++;
  let mid = 0;
  for (let v = 40; v <= 215; v++) mid += h[v];
  if (mid / n < 0.12) return;
  let sum = 0;
  for (let v = 0; v < 256; v++) sum += v * h[v];
  let wB = 0, sB = 0, best = -1, thr = 128;
  for (let v = 0; v < 256; v++) {
    wB += h[v];
    if (!wB) continue;
    const wF = n - wB;
    if (!wF) break;
    sB += v * h[v];
    const d = sB / wB - (sum - sB) / wF;
    const s = wB * wF * d * d;
    if (s > best) { best = s; thr = v; }
  }
  const lut = new Uint8Array(256);
  for (let v = 0; v < 256; v++) lut[v] = Math.round(255 / (1 + Math.exp(-(v - thr) / 14)));
  for (let i = 0; i < n; i++) a[i] = lut[a[i]];
}

function classify(e) {
  if (e instanceof AppError) return { code: e.code, message: e.message };
  if (typeof e === 'number') return { code: 'oom', message: 'Out of memory in the AI engine (' + e + ')' };
  const msg = String((e && e.message) || e);
  if (/memory|alloc|out of|OOM|RangeError/i.test(msg)) return { code: 'oom', message: msg };
  return { code: 'infer', message: msg };
}

let queue = Promise.resolve();

self.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === 'init') {
    if (!initPromise) {
      initPromise = init(m.force).catch((e) => {
        initPromise = null;
        const c = classify(e);
        post({ type: 'error', code: c.code, message: c.message, fatal: true, retryWasm: !!e.retryWasm });
      });
    }
  } else if (m.type === 'run') {
    queue = queue.then(async () => {
      try {
        if (!session) throw new AppError('init', 'Die KI ist noch nicht bereit.');
        const { alpha, side } = await infer(m.input);
        post({ type: 'result', id: m.id, alpha, side, backend }, [alpha.buffer]);
      } catch (e) {
        const c = classify(e);
        post({ type: 'error', id: m.id, code: c.code, message: c.message });
      }
    });
  }
};
