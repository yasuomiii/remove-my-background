// Web Worker: lädt das KI-Modell (IS-Net, ONNX) und rechnet die Maske aus.
// Alles läuft lokal im Browser. Bilder werden nirgendwohin gesendet.

const SIZE = 1024; // Eingabegröße des Modells
const CACHE_NAME = 'hintergrund-entferner-modell-isnet-v1';
// Modell: IS-Net (general use, Apache-2.0). Es liegt in Teilen im Repository (models/), weil GitHub max. 100 MB pro Datei erlaubt.
const MODELS = {
  // Bestes Modell: BRIA RMBG-1.4 (gleiche Architektur wie IS-Net, aber auf hochwertigen Daten trainiert). Wird von Hugging Face geladen.
  rmbg: {
    url: 'https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model.onnx',
    approx: 176e6,
    size: 1024,
    mean: [0.5, 0.5, 0.5],
    std: 1,
  },
  fp32: {
    url: 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx',
    localParts: [0, 1, 2, 3].map((i) => new URL('../models/isnet-general-use.onnx.part0' + i, import.meta.url).href),
    approx: 178.6e6,
    size: 1024,
    mean: [0.485, 0.456, 0.406],
    std: 1,
  },
  // Kleines Notfall-Modell (U²-Netp, Apache-2.0): läuft auch auf schwachen Geräten, aber mit gröberen Kanten.
  small: {
    url: 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx',
    localParts: [new URL('../models/u2netp.onnx', import.meta.url).href],
    approx: 4.6e6,
    size: 320,
    mean: [0.485, 0.456, 0.406],
    std: 0.229,
  },
};

let ort = null;
let session = null;
let inName = null;
let outName = null;
let inType = null; // 'float32' | 'float16' | null (unbekannt)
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

// ---------- Float16 Helfer ----------
const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);
function f32ToF16Bits(v) {
  _f32[0] = v;
  const x = _u32[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >> (1 - exp);
    return sign | ((mant + 0x1000) >> 13);
  }
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | ((mant + 0x1000) >> 13);
}
function f16BitsToF32(h) {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * m * 5.960464477539063e-8;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + m / 1024);
}
function toF16(arr) {
  const out = new Uint16Array(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = f32ToF16Bits(arr[i]);
  return out;
}

// ---------- Bibliothek laden ----------
async function loadOrt() {
  if (ort) return ort;
  try {
    const url = new URL('../vendor/ort.webgpu.min.mjs', import.meta.url).href;
    const mod = await import(url);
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
async function fetchParts(urls, approx) {
  const chunks = [];
  let loaded = 0;
  let lastPost = 0;
  for (const u of urls) {
    const r = await fetch(u);
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const b = new Uint8Array(await r.arrayBuffer());
    chunks.push(b);
    loaded += b.byteLength;
    post({ type: 'progress', stage: 'download', loaded, total: Math.max(approx, loaded), cached: false });
  }
  if (loaded < 1e6) throw new Error('incomplete');
  post({ type: 'progress', stage: 'download', loaded, total: loaded, cached: false });
  return new Blob(chunks, { type: 'application/octet-stream' });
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

  if (localParts) {
    try {
      const blob = await fetchParts(localParts, approx);
      if (cache) {
        try { await cache.put(url, new Response(blob, { headers: { 'content-type': 'application/octet-stream' } })); }
        catch (_) { post({ type: 'notice', code: 'nocache' }); }
      }
      return await blob.arrayBuffer();
    } catch (_) { /* lokal nicht verfügbar, weiter mit Hugging Face */ }
  }

  const ctrl = new AbortController();
  let stall = null;
  const arm = () => { clearTimeout(stall); stall = setTimeout(() => ctrl.abort(), 45000); };
  arm();
  let res;
  try {
    res = await fetch(url, { mode: 'cors', signal: ctrl.signal });
  } catch (e) {
    clearTimeout(stall);
    throw new AppError('download', 'Das Modell konnte nicht geladen werden.');
  }
  if (!res.ok) {
    clearTimeout(stall);
    throw new AppError('download', 'Das Modell konnte nicht geladen werden (HTTP ' + res.status + ').');
  }
  const total = Number(res.headers.get('content-length')) || approx;
  const chunks = [];
  let loaded = 0;
  let lastPost = 0;
  try {
    if (res.body && res.body.getReader) {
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
    } else {
      const b = await res.arrayBuffer();
      chunks.push(new Uint8Array(b));
      loaded = b.byteLength;
    }
  } catch (e) {
    throw new AppError('download', 'Der Download des Modells wurde unterbrochen.');
  } finally {
    clearTimeout(stall);
  }
  if (loaded < 1e6) throw new AppError('download', 'Das Modell wurde unvollständig geladen.');
  post({ type: 'progress', stage: 'download', loaded, total: loaded, cached: false });

  const blob = new Blob(chunks, { type: 'application/octet-stream' });
  chunks.length = 0;
  if (cache) {
    try {
      await cache.put(url, new Response(blob, { headers: { 'content-type': 'application/octet-stream' } }));
    } catch (_) {
      post({ type: 'notice', code: 'nocache' });
    }
  }
  return await blob.arrayBuffer();
}

// ---------- Sitzung erstellen ----------
async function detectPlans(force) {
  let gpu = false;
  let f16 = false;
  try {
    if (navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) { gpu = true; f16 = adapter.features.has('shader-f16'); }
    }
  } catch (_) { /* kein WebGPU */ }
  const plans = [];
  if (force === 'small') return [{ ep: 'wasm', key: 'small' }];
  if (force === 'isnet') return [{ ep: 'wasm', key: 'fp32' }];
  if (gpu && force !== 'wasm') plans.push({ ep: 'webgpu', key: 'rmbg' });
  plans.push({ ep: 'wasm', key: 'rmbg' });
  plans.push({ ep: 'wasm', key: 'fp32' });
  return plans;
}

function readMeta(s) {
  inName = s.inputNames[0];
  outName = s.outputNames[0];
  inType = null;
  try {
    const m = s.inputMetadata;
    const entry = Array.isArray(m) ? m[0] : m && m[inName];
    if (entry && entry.type) inType = String(entry.type);
  } catch (_) { /* unbekannt */ }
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
  readMeta(s);
  return s;
}

async function runRaw(input) {
  const side = Math.round(Math.sqrt(input.length / 3));
  const dims = [1, 3, side, side];
  const tryTypes = inType === 'float16' ? ['float16'] : inType === 'float32' ? ['float32'] : ['float32', 'float16'];
  let lastErr;
  for (const t of tryTypes) {
    try {
      const tensor = t === 'float16'
        ? new ort.Tensor('float16', toF16(input), dims)
        : new ort.Tensor('float32', input, dims);
      const out = await session.run({ [inName]: tensor }, [outName]);
      inType = t;
      return out[outName];
    } catch (e) {
      lastErr = e;
      if (tryTypes.length === 1) break;
    }
  }
  throw lastErr;
}

async function init(force) {
  await loadOrt();
  const plans = await detectPlans(force);
  let lastErr = null;
  let skipRmbg = false;
  for (const plan of plans) {
    if (skipRmbg && plan.key === 'rmbg') continue;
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
        const t = await withTimeout(runRaw(new Float32Array(3 * SIZE * SIZE)), 150000, 'init', 'Die Grafikkarte antwortet nicht.');
        await withTimeout(t.getData(), 30000, 'init', 'Die Grafikkarte liefert keine Ergebnisse.');
        if (t.dispose) t.dispose();
        await new Promise((r) => setTimeout(r, 300));
        if (gpuErrors > 0) throw new AppError('init', 'GPU-Fehler: ' + String(gpuMsg || '').slice(0, 120));
      }
      backend = plan.ep;
      post({ type: 'ready', backend: plan.ep, precision: plan.key, size: MODELS[plan.key].size, std: MODELS[plan.key].std, mean: MODELS[plan.key].mean });
      return;
    } catch (e) {
      lastErr = e;
      try { if (session && session.release) session.release().catch(() => {}); } catch (_) { /* egal */ }
      session = null;
      if (e instanceof AppError && e.code === 'download') {
        if (plan.key === 'rmbg') { skipRmbg = true; continue; } // Hugging Face nicht erreichbar: gebündeltes Modell nehmen
        throw e; // Netzwerkproblem: nicht weiter probieren
      }
      if (plan.ep === 'webgpu' && force !== 'wasm' && force !== 'small' && force !== 'isnet') {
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
  let data = gpu
    ? await withTimeout(t.getData(), 30000, 'stall', 'Die Grafikkarte liefert keine Ergebnisse.')
    : await t.getData();
  const n = data.length;
  const side = Math.round(Math.sqrt(n));
  if (side * side !== n) throw new AppError('infer', 'Unerwartete Ausgabe des Modells.');
  const isBits = data instanceof Uint16Array && t.type === 'float16';
  const get = isBits ? (i) => f16BitsToF32(data[i]) : (i) => data[i];

  let min = Infinity;
  let max = -Infinity;
  const vals = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = get(i);
    vals[i] = v;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const alreadyProb = min >= 0 && max <= 1.0001;
  const out = new Uint8Array(n);
  if (alreadyProb) {
    // Wie bei rembg: Ausgabe auf 0..1 strecken. Schwächere Modelle (oder der CPU-Modus) liefern sonst blasse, nicht gesättigte Masken.
    const range = max - min;
    const scale = range > 0.05 ? 1 / range : 1;
    for (let i = 0; i < n; i++) out[i] = Math.max(0, Math.min(255, Math.round((vals[i] - min) * scale * 255)));
  } else {
    for (let i = 0; i < n; i++) out[i] = Math.max(0, Math.min(255, Math.round((1 / (1 + Math.exp(-vals[i]))) * 255)));
  }
  if (t.dispose) t.dispose();
  return { alpha: out, side };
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
