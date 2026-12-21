// Worker de separação de faixas: Demucs htdemucs (4 stems) rodando com ONNX Runtime Web.
// Código de separação: demucs-js (MIT, Kevin Gibbons). Pesos derivados do Demucs da Meta.
import * as ort from './ort/ort.webgpu.bundle.min.js';
import { applyInference, TensorChunk } from './demucs/apply.js';

ort.env.wasm.wasmPaths = new URL('./ort/', import.meta.url).href;
// o motor (.wasm) vem em 3 pedaços para caber no limite de 25 MB do GitHub
const ENGINE_BYTES = 25372571;
async function loadEngine() {
  if (ort.env.wasm.wasmBinary) return;
  const out = new Uint8Array(ENGINE_BYTES); let pos = 0;
  for (let i = 0; i < 3; i++) {
    const r = await fetch(new URL(`./ort/engine.part${i}.wav`, import.meta.url));
    if (!r.ok) throw new Error('Não consegui baixar o motor de IA (parte ' + (i + 1) + ').');
    const b = new Uint8Array(await r.arrayBuffer());
    const take = Math.min(b.length - 44, ENGINE_BYTES - pos);
    out.set(b.subarray(44, 44 + take), pos); pos += take;
  }
  if (pos !== ENGINE_BYTES) throw new Error('Motor de IA incompleto. Recarregue a página.');
  ort.env.wasm.wasmBinary = out.buffer;
}
// vários núcleos: precisa de SharedArrayBuffer (servidor com isolamento ou navegador aberto pelo .bat)
const CORES = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 2) - 1));
ort.env.wasm.numThreads = (typeof SharedArrayBuffer !== 'undefined') ? CORES : 1;

const PARTS = 18;
const MODEL_BYTES = 174263526;
const SOURCES = ['drums', 'bass', 'other', 'vocals'];


// ---- Voz principal x backing vocals ----
// Divide a faixa de voz por bin de frequência: o que está igual nos dois lados (centro) vai para a
// voz principal; o que está aberto nas laterais vai para os backs. As duas somadas devolvem a voz original.
function fftIn(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const a = -2 * Math.PI / len, wr = Math.cos(a), wi = Math.sin(a), h = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < h; k++) {
        const ur = re[i + k], ui = im[i + k];
        const vr = re[i + k + h] * cr - im[i + k + h] * ci, vi = re[i + k + h] * ci + im[i + k + h] * cr;
        re[i + k] = ur + vr; im[i + k] = ui + vi; re[i + k + h] = ur - vr; im[i + k + h] = ui - vi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}
function splitVocals(L, R, onProg) {
  const N = 4096, H = 1024, n = L.length;
  const win = new Float32Array(N); for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N);
  const lead = [new Float32Array(n), new Float32Array(n)], back = [new Float32Array(n), new Float32Array(n)];
  const norm = new Float32Array(n + N);
  const lr = new Float64Array(N), li = new Float64Array(N), rr = new Float64Array(N), ri = new Float64Array(N);
  const frames = Math.ceil((n + N) / H);
  for (let f = 0; f < frames; f++) {
    const st = f * H - N;
    for (let i = 0; i < N; i++) { const k = st + i, w = win[i]; const ok = k >= 0 && k < n; lr[i] = ok ? L[k] * w : 0; rr[i] = ok ? R[k] * w : 0; li[i] = 0; ri[i] = 0; }
    fftIn(lr, li); fftIn(rr, ri);
    for (let b = 0; b <= N / 2; b++) {
      const pl = lr[b] * lr[b] + li[b] * li[b], pr = rr[b] * rr[b] + ri[b] * ri[b];
      const cross = lr[b] * rr[b] + li[b] * ri[b];
      let s = pl + pr > 1e-12 ? 2 * cross / (pl + pr) : 1;
      s = s < 0 ? 0 : s > 1 ? 1 : s;
      const m = s * s * s * s;
      const apply = (idx) => { lr[idx] *= m; li[idx] *= m; rr[idx] *= m; ri[idx] *= m; };
      apply(b); if (b > 0 && b < N / 2) apply(N - b);
    }
    for (let i = 0; i < N; i++) { li[i] = -li[i]; ri[i] = -ri[i]; }
    fftIn(lr, li); fftIn(rr, ri);
    for (let i = 0; i < N; i++) {
      const k = st + i; if (k < 0 || k >= n) continue; const w = win[i];
      lead[0][k] += lr[i] / N * w; lead[1][k] += rr[i] / N * w; norm[k] += w * w;
    }
    if (onProg && (f & 255) === 0) onProg(f / frames);
  }
  for (let k = 0; k < n; k++) {
    const z = norm[k] > 1e-8 ? 1 / norm[k] : 0;
    lead[0][k] *= z; lead[1][k] *= z;
    back[0][k] = L[k] - lead[0][k]; back[1][k] = R[k] - lead[1][k];
  }
  return { lead, back };
}

let model = null;
let backend = '';

const post = (m, t) => self.postMessage(m, t || []);

function openDB() {
  return new Promise((res, rej) => {
    const r = indexedDB.open('mt-model4', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('parts');
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
}
function idb(db, mode, fn) {
  return new Promise((res, rej) => {
    const tx = db.transaction('parts', mode);
    const req = fn(tx.objectStore('parts'));
    tx.oncomplete = () => res(req && req.result);
    tx.onerror = () => rej(tx.error);
    tx.onabort = () => rej(tx.error);
  });
}

async function loadBytes() {
  let db = null;
  try { db = await openDB(); } catch (e) { db = null; }
  const out = new Uint8Array(MODEL_BYTES);
  let pos = 0;
  for (let i = 0; i < PARTS; i++) {
    let buf = null;
    if (db) { try { buf = await idb(db, 'readonly', s => s.get(i)); } catch (e) { buf = null; } }
    if (!buf) {
      const r = await fetch(new URL(`./model/htdemucs.part${i}.wav`, import.meta.url));
      if (!r.ok) throw new Error('Não consegui baixar o modelo (parte ' + (i + 1) + ').');
      const reader = r.body.getReader();
      const chunks = []; let got = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value); got += value.length;
        post({ type: 'progress', phase: 'model', done: Math.min(MODEL_BYTES, pos + got), total: MODEL_BYTES });
      }
      // cada parte vem num contêiner WAV: 44 bytes de cabeçalho + os bytes do modelo
      const all = new Uint8Array(got); let o = 0;
      for (const c of chunks) { all.set(c, o); o += c.length; }
      buf = all.slice(44, 44 + Math.min(all.length - 44, MODEL_BYTES - pos));
      if (db) { try { await idb(db, 'readwrite', s => s.put(buf, i)); } catch (e) { /* sem espaço: segue sem cache */ } }
    } else {
      buf = new Uint8Array(buf);
    }
    out.set(buf, pos); pos += buf.length;
    post({ type: 'progress', phase: 'model', done: pos, total: MODEL_BYTES });
  }
  if (pos !== MODEL_BYTES) throw new Error('Modelo incompleto. Recarregue a página e tente de novo.');
  return out;
}

class Model {
  sources = SOURCES; audioChannels = 2; samplerate = 44100; segment = 7.8;
  validLength(length) {
    const t = Math.floor(this.segment * this.samplerate);
    if (t < length) throw new Error('trecho maior que o segmento');
    return t;
  }
  async forward(mix, magspec) {
    const feeds = {};
    feeds[this.inputNames[0]] = new ort.Tensor('float32', mix.data, mix.shape);
    feeds[this.inputNames[1]] = new ort.Tensor('float32', magspec.data, magspec.shape);
    const r = await this.session.run(feeds);
    const a = r[this.outputNames[0]], b = r[this.outputNames[1]];
    return { outX: { data: a.data, shape: a.dims }, outXt: { data: b.data, shape: b.dims } };
  }
}

async function getModel() {
  if (model) return model;
  post({ type: 'status', text: 'Carregando o modelo de IA…' });
  const bytes = await loadBytes();
  post({ type: 'status', text: 'Preparando o motor de separação…' });
  const m = new Model();
  let session = null;
  if (self.navigator && navigator.gpu) {
    try {
      session = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
      backend = 'gpu';
    } catch (e) { session = null; }
  }
  if (!session) {
    session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    backend = 'cpu';
  }
  m.session = session; m.inputNames = session.inputNames; m.outputNames = session.outputNames;
  model = m;
  post({ type: 'backend', backend });
  return model;
}

let mix = null;
async function makeSession(bytes, ep) {
  const m = new Model();
  const session = await ort.InferenceSession.create(bytes, { executionProviders: [ep] });
  m.session = session; m.inputNames = session.inputNames; m.outputNames = session.outputNames;
  return m;
}
let modelBytes = null;
async function initModel(allowGpu) {
  if (model) return;
  post({ type: 'status', text: 'Carregando o modelo de IA…' });
  await loadEngine();
  modelBytes = await loadBytes();
  post({ type: 'status', text: 'Preparando o motor de separação…' });
  if (allowGpu && self.navigator && navigator.gpu) {
    try { model = await makeSession(modelBytes, 'webgpu'); backend = 'gpu'; } catch (e) { model = null; }
  }
  if (!model) { model = await makeSession(modelBytes, 'wasm'); backend = 'cpu'; modelBytes = null; } // no processador não precisa guardar a cópia
}
async function runChunk(offset) {
  const segment = Math.floor(model.segment * model.samplerate);
  const chunk = new TensorChunk(mix, offset, segment);
  try { return await applyInference(model, chunk); }
  catch (e) {
    if (backend !== 'gpu') throw e;
    // a placa de vídeo falhou: volta para o processador e tenta de novo
    model = await makeSession(modelBytes, 'wasm'); backend = 'cpu'; modelBytes = null;
    post({ type: 'backend', backend });
    return await applyInference(model, chunk);
  }
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'init') {
      await initModel(msg.allowGpu !== false);
      post({ type: 'ready', backend, threads: ort.env.wasm.numThreads });
    } else if (msg.type === 'mix') {
      const [L, R] = msg.channels, n = L.length, d = new Float32Array(2 * n);
      d.set(L, 0); d.set(R, n);
      mix = { data: d, shape: [1, 2, n] };
      post({ type: 'mixok' });
    } else if (msg.type === 'chunk') {
      const out = await runChunk(msg.offset);
      post({ type: 'chunk', offset: msg.offset, data: out.data, len: out.shape[out.shape.length - 1] }, [out.data.buffer]);
    } else if (msg.type === 'split') {
      const sp = splitVocals(msg.channels[0], msg.channels[1], p => post({ type: 'progress', phase: 'bv', done: p, total: 1 }));
      post({ type: 'split', lead: sp.lead, back: sp.back }, [sp.lead[0].buffer, sp.lead[1].buffer, sp.back[0].buffer, sp.back[1].buffer]);
    } else if (msg.type === 'free') { mix = null; }
  } catch (err) {
    post({ type: 'error', text: String(err && err.message || err) });
  }
};
