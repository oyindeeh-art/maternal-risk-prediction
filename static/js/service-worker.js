// Maternal Risk Prediction System — Service Worker
// Enables PWA offline capability
const CACHE_NAME = 'maternal-risk-v1';
const STATIC_ASSETS = [
    '/',
    '/static/manifest.json',
    '/static/offline-result.html',
];
// Install — cache static assets
self.addEventListener('install', event => {
    event.waitUntil(
        caches.open(CACHE_NAME).then(cache => {
            console.log('Service Worker: Caching static assets');
            return Promise.all(
                STATIC_ASSETS.map(url =>
                    cache.add(url).catch(err => {
                        console.warn(`Service Worker: Failed to cache ${url}`, err);
                    })
                )
            );
        })
    );
    self.skipWaiting();
});
// Activate — clean up old caches
self.addEventListener('activate', event => {
    event.waitUntil(
        caches.keys().then(cacheNames => {
            return Promise.all(
                cacheNames
                    .filter(name => name !== CACHE_NAME)
                    .map(name => caches.delete(name))
            );
        })
    );
    self.clients.claim();
});
// Fetch — serve from cache when offline
self.addEventListener('fetch', event => {
    // Only cache GET requests
    if (event.request.method !== 'GET') return;
    event.respondWith(
        caches.match(event.request).then(cachedResponse => {
            if (cachedResponse) {
                return cachedResponse;
            }
            return fetch(event.request).then(response => {
                // Cache new responses
                if (response && response.status === 200) {
                    const responseClone = response.clone();
                    caches.open(CACHE_NAME).then(cache => {
                        cache.put(event.request, responseClone);
                    });
                }
                return response;
            }).catch(() => {
                // Offline fallback
                return caches.match('/');
            });
        })
    );
});