import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DIST_DIR = path.resolve(__dirname, '..', 'dist');
const ROOT_ENV_PATH = path.resolve(__dirname, '..', '..', '.env');

function loadDotEnvIfPresent(envPath) {
  if (!fs.existsSync(envPath)) return;
  const content = fs.readFileSync(envPath, 'utf8');
  for (const rawLine of content.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const eqIdx = line.indexOf('=');
    if (eqIdx <= 0) continue;
    const key = line.slice(0, eqIdx).trim();
    const val = line.slice(eqIdx + 1).trim().replace(/^["']|["']$/g, '');
    if (!(key in process.env)) {
      process.env[key] = val;
    }
  }
}

loadDotEnvIfPresent(ROOT_ENV_PATH);

const PORT = Number(process.env.PORT || 4173);
const HOST = process.env.HOST || '0.0.0.0';
const BACKEND_URL = (process.env.BACKEND_URL || 'http://127.0.0.1:8003').replace(/\/+$/, '');
const CARDIO_API_KEY = process.env.CARDIO_API_KEY || '';
const PROXY_TIMEOUT_MS = Number(process.env.PROXY_TIMEOUT_MS || 180_000);

const ALLOWED_API_ROUTES = new Map([
  ['GET /api/health', { targetPath: '/health', auth: false }],
  ['POST /api/ml/predict', { targetPath: '/ml/predict', auth: true }],
  ['GET /api/ml/metrics', { targetPath: '/ml/metrics', auth: true }],
  ['POST /api/chat/ask', { targetPath: '/chat/ask', auth: true }],
]);

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
};

function readRequestBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    const maxBytes = 1024 * 1024;
    req.on('data', (chunk) => {
      total += chunk.length;
      if (total > maxBytes) {
        reject(new Error('Payload too large'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

async function handleApiProxy(req, res, pathname) {
  const routeKey = `${req.method || 'GET'} ${pathname}`;
  const routeConfig = ALLOWED_API_ROUTES.get(routeKey);

  if (!routeConfig) {
    res.writeHead(404, { 'Content-Type': 'application/json; charset=utf-8' });
    res.end(JSON.stringify({ detail: 'Route API non autorisée par le proxy.' }));
    return;
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), PROXY_TIMEOUT_MS);

  try {
    const headers = {
      Accept: 'application/json',
    };

    if (req.headers['content-type']) {
      headers['Content-Type'] = req.headers['content-type'];
    }

    if (routeConfig.auth && CARDIO_API_KEY) {
      headers['X-API-Key'] = CARDIO_API_KEY;
    }

    const body =
      req.method === 'POST' || req.method === 'PUT' || req.method === 'PATCH'
        ? await readRequestBody(req)
        : undefined;

    const upstream = await fetch(`${BACKEND_URL}${routeConfig.targetPath}`, {
      method: req.method,
      headers,
      body,
      signal: controller.signal,
    });

    const responseText = await upstream.text();
    const contentType = upstream.headers.get('content-type') || 'application/json; charset=utf-8';
    res.writeHead(upstream.status, {
      'Content-Type': contentType,
      'Cache-Control': 'no-store',
    });
    res.end(responseText);
  } catch (err) {
    const isAbort = err instanceof Error && err.name === 'AbortError';
    res.writeHead(isAbort ? 504 : 503, { 'Content-Type': 'application/json; charset=utf-8' });
    res.end(
      JSON.stringify({
        detail: isAbort
          ? 'Délai d’attente dépassé lors de la communication avec le backend.'
          : 'Backend CardioAI inaccessible depuis le serveur proxy.',
      })
    );
  } finally {
    clearTimeout(timer);
  }
}

function serveStatic(req, res, pathname) {
  const safePath = path.normalize(pathname).replace(/^(\.\.[/\\])+/, '');
  let filePath = path.join(DIST_DIR, safePath === '/' ? 'index.html' : safePath);

  if (!filePath.startsWith(DIST_DIR) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    filePath = path.join(DIST_DIR, 'index.html');
  }

  if (!fs.existsSync(filePath)) {
    res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Frontend build missing. Run `npm run build` first.');
    return;
  }

  const ext = path.extname(filePath).toLowerCase();
  const mime = MIME_TYPES[ext] || 'application/octet-stream';
  res.writeHead(200, {
    'Content-Type': mime,
    'X-Content-Type-Options': 'nosniff',
    'Referrer-Policy': 'strict-origin-when-cross-origin',
  });
  fs.createReadStream(filePath).pipe(res);
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);
  if (url.pathname.startsWith('/api/')) {
    await handleApiProxy(req, res, url.pathname);
    return;
  }
  serveStatic(req, res, url.pathname);
});

server.listen(PORT, HOST, () => {
  console.log(`CardioAI frontend server listening on http://${HOST}:${PORT}`);
  console.log(`Proxying allowed /api/* routes to ${BACKEND_URL}`);
});
