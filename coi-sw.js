// Ajudante do Multitrack: acrescenta os cabeçalhos de isolamento (COOP/COEP) às respostas,
// para o navegador liberar vários núcleos do processador em hospedagens como o GitHub Pages.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => {
  const r = e.request;
  if (r.cache === 'only-if-cached' && r.mode !== 'same-origin') return;
  e.respondWith(fetch(r).then(res => {
    // respostas sem corpo (ex.: 204 ao apagar na nuvem) não podem ser recriadas: passam direto
    if (res.status === 0 || [101, 204, 205, 304].includes(res.status)) return res;
    const h = new Headers(res.headers);
    h.set('Cross-Origin-Embedder-Policy', 'require-corp');
    h.set('Cross-Origin-Opener-Policy', 'same-origin');
    if (new URL(r.url).origin === self.location.origin) h.set('Cross-Origin-Resource-Policy', 'same-origin');
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
  }).catch(err => { console.error(err); return Response.error(); }));
});
