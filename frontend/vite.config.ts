import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, loadEnv, type ProxyOptions } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const CONFIG_DIR = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(CONFIG_DIR, '..');

function readRootEnvKey(key: string): string {
  const envPath = path.join(ROOT_DIR, '.env');
  if (!fs.existsSync(envPath)) return '';
  const content = fs.readFileSync(envPath, 'utf8');
  for (const rawLine of content.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const eqIdx = line.indexOf('=');
    if (eqIdx <= 0) continue;
    if (line.slice(0, eqIdx).trim() === key) {
      return line.slice(eqIdx + 1).trim().replace(/^["']|["']$/g, '');
    }
  }
  return '';
}

const ALLOWED_PROXY_ROUTES = [
  '/api/health',
  '/api/ml/predict',
  '/api/ml/metrics',
  '/api/chat/ask',
];

export default defineConfig(({ mode }) => {
  const rootEnv = loadEnv(mode, ROOT_DIR, '');
  const apiKey = (
    process.env.CARDIO_API_KEY ||
    rootEnv.CARDIO_API_KEY ||
    readRootEnvKey('CARDIO_API_KEY')
  ).trim();
  const backendUrl = (
    process.env.BACKEND_URL ||
    rootEnv.BACKEND_URL ||
    readRootEnvKey('BACKEND_URL') ||
    'http://127.0.0.1:8003'
  ).replace(/\/+$/, '');

  if (!apiKey && mode !== 'test') {
    console.warn(
      '[CardioAI Vite Proxy] CARDIO_API_KEY est vide. Les endpoints protégés (/ml/predict, /ml/metrics, /chat/ask) renverront HTTP 401.'
    );
  }

  const createProxyEntry = (requiresAuth: boolean): ProxyOptions => ({
    target: backendUrl,
    changeOrigin: true,
    timeout: 180_000,
    proxyTimeout: 180_000,
    headers: requiresAuth && apiKey ? { 'X-API-Key': apiKey } : undefined,
    rewrite: (reqPath: string) => reqPath.replace(/^\/api/, ''),
    configure: (proxy) => {
      proxy.on('proxyReq', (proxyReq) => {
        if (requiresAuth && apiKey) {
          proxyReq.setHeader('X-API-Key', apiKey);
        }
      });
    },
  });

  return {
    plugins: [react(), tailwindcss()],
    server: {
      host: '127.0.0.1',
      port: 5173,
      strictPort: true,
      proxy: Object.fromEntries(
        ALLOWED_PROXY_ROUTES.map((route) => [
          route,
          createProxyEntry(route !== '/api/health'),
        ])
      ),
    },
    test: {
      environment: 'jsdom',
      globals: true,
      setupFiles: './src/test/setup.ts',
    },
  } as Record<string, unknown>;
});
