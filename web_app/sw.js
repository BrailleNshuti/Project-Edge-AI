// A release is an immutable bundle. Bump v28 in this file, app.js, and index.html
// together for every asset/model change. Serve one complete release per worker.
const CACHE_VERSION = "v28";
const CACHE_NAME = `edge-ai-${CACHE_VERSION}`;
const ASSETS = [
  "./", "index.html", "style.css?v=28", "app.js?v=28", "manifest.json",
  "icon-180.png", "icon-192.png", "icon-512.png",
  "lib/tf.min.js", "lib/blazeface.min.js",
  "models/blazeface/model.json", "models/blazeface/group1-shard1of1.bin",
  "models/age_gender/model.json", "models/age_gender/group1-shard1of1.bin",
  "models/emotion_labels.json",
  "models/expression_wide/model.json", "models/expression_wide/group1-shard1of3.bin",
  "models/expression_wide/group1-shard2of3.bin", "models/expression_wide/group1-shard3of3.bin",
  "models/expression_scratch/model.json", "models/expression_scratch/group1-shard1of2.bin",
  "models/expression_scratch/group1-shard2of2.bin",
];
const scope = self.registration.scope;
const assetUrls = new Set(ASSETS.map(path => new URL(path, scope).href));

self.addEventListener("install", event => {
  // addAll is atomic: 404/500/network failure rejects instead of caching an error page.
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE_NAME);
    try {
      await cache.addAll(ASSETS.map(path => new Request(new URL(path, scope), {cache: "reload"})));
    } catch (error) {
      await caches.delete(CACHE_NAME);
      throw error;
    }
  })());
  // Do not skipWaiting: existing tabs retain their coherent old release.
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter(key => /^edge-ai-v\d+$/.test(key) && key !== CACHE_NAME)
      .map(key => caches.delete(key)));
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  const root = new URL(scope);
  const navigation = request.mode === "navigate" && url.origin === root.origin &&
    (url.pathname === root.pathname || url.pathname === new URL("index.html", scope).pathname);
  if (!navigation && !assetUrls.has(url.href)) return;
  // Never update a release from live responses. Failed navigation or a partly deployed
  // newer release cannot replace the last complete bundle; the next worker installs it.
  event.respondWith((async () => {
    const cache = await caches.open(CACHE_NAME);
    return (await cache.match(navigation ? new URL("index.html", scope).href : request)) || fetch(request);
  })());
});
