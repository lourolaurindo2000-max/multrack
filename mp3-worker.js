// Ajudante do Multitrack: transforma uma faixa (áudio cru) em MP3 para enviar à nuvem,
// sem travar a tela. Usa o lamejs (lame.min.js, licença LGPL).
importScripts('lame.min.js');
self.onmessage = e => {
  const { id, ch, sr, kbps } = e.data;
  try {
    const L = ch[0], R = ch[1] || ch[0], n = L.length;
    const enc = new lamejs.Mp3Encoder(2, sr, kbps);
    const B = 1152 * 32, l16 = new Int16Array(B), r16 = new Int16Array(B), out = [];
    const s16 = v => v < 0 ? Math.max(-1, v) * 32768 : Math.min(1, v) * 32767;
    for (let o = 0; o < n; o += B) {
      const m = Math.min(B, n - o);
      for (let i = 0; i < m; i++) { l16[i] = s16(L[o + i]); r16[i] = s16(R[o + i]); }
      const b = enc.encodeBuffer(l16.subarray(0, m), r16.subarray(0, m));
      if (b.length) out.push(new Uint8Array(b));
    }
    const f = enc.flush(); if (f.length) out.push(new Uint8Array(f));
    self.postMessage({ id, blob: new Blob(out, { type: 'audio/mpeg' }) });
  } catch (err) {
    self.postMessage({ id, error: String((err && err.message) || err) });
  }
};
