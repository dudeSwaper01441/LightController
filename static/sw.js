/* Offline shell for the lighting UI. VERSION is injected by app.py. */
const VERSION = "__BUILD_ID__";
const CACHE_NAME = "lighting-" + VERSION;

const OFFLINE_HTML = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="dark">
  <title>Lighting UI - Offline</title>
  <style>
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: #09090b; color: #f4f4f5; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
    main { max-width: 420px; padding: 28px; text-align: center; }
    h1 { margin: 0 0 10px; font-size: 1.2rem; }
    p { margin: 0; color: #a1a1aa; font-size: 0.9rem; line-height: 1.5; }
    .dot { display: inline-block; width: 8px; height: 8px; margin-right: 7px; border-radius: 50%; background: #f43f5e; }
  </style>
</head>
<body>
  <main>
    <h1><span class="dot"></span>Offline</h1>
    <p>The lighting server is not running. This page will reload automatically when it comes back.</p>
  </main>
  <script>
    setInterval(async () => {
      try {
        const res = await fetch("/", { cache: "no-store" });
        if (res.ok) location.reload();
      } catch (err) {}
    }, 3000);
  </script>
</body>
</html>`;

const STATIC_EXT = /\.(?:css|js|mjs|png|jpe?g|gif|svg|webp|ico|woff2?|ttf|otf|map)$/i;

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE_NAME);
    await cache.add(new Request("/", { cache: "reload" }));
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(
      keys
        .filter((key) => key.startsWith("lighting-") && key !== CACHE_NAME)
        .map((key) => caches.delete(key))
    );
    await self.clients.claim();
  })());
});

async function fetchWithTimeout(request, ms) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ms);
  try {
    return await fetch(request, { cache: "no-cache", signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

function offlineResponse() {
  return new Response(OFFLINE_HTML, {
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

async function handleNavigation(request) {
  const cache = await caches.open(CACHE_NAME);
  try {
    const response = await fetchWithTimeout(request, 3000);
    if (response.status === 200 && response.type === "basic") {
      try {
        await cache.put("/", response.clone());
      } catch (err) {}
      return response;
    }
    return (await cache.match("/", { ignoreSearch: true })) || response;
  } catch (err) {
    return (await cache.match("/", { ignoreSearch: true })) || offlineResponse();
  }
}

function handleStatic(event) {
  const request = event.request;
  const update = fetch(request)
    .then((response) => {
      if (response.status === 200 && response.type === "basic") {
        return caches
          .open(CACHE_NAME)
          .then((cache) => cache.put(request, response.clone()))
          .then(() => response);
      }
      return response;
    })
    .catch(() => null);

  event.waitUntil(update.catch(() => {}));
  event.respondWith((async () => {
    const cache = await caches.open(CACHE_NAME);
    const cached = await cache.match(request, { ignoreSearch: true });
    if (cached) return cached;
    return (await update) || new Response("", { status: 504 });
  })());
}

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET") return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname === "/sw.js") return;
  if (url.pathname.startsWith("/api/") || url.pathname === "/ws") return;
  if (request.headers.has("range")) return;
  if (request.headers.get("accept")?.includes("text/event-stream")) return;

  if (request.mode === "navigate") {
    event.respondWith(handleNavigation(request).catch(() => offlineResponse()));
    return;
  }
  if (STATIC_EXT.test(url.pathname)) handleStatic(event);
});
