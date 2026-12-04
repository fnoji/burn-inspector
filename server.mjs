import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  normalizeVideoBufferForBrowser,
  probeVideoFpsBuffer,
  remuxOriginalAudioBuffers,
} from './media-helpers.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.join(__dirname, 'public');
const PORT = Number(process.env.PORT || 4187);

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.mov': 'video/quicktime',
  '.m4v': 'video/mp4',
  '.mkv': 'video/x-matroska',
  '.avi': 'video/x-msvideo',
  '.svg': 'image/svg+xml',
};

function readRequestBody(req, maxBytes = 512 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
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

const server = http.createServer(async (req, res) => {
  try {
    const reqUrl = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);
    let relPath = decodeURIComponent(reqUrl.pathname);

    if (req.method === 'POST' && relPath === '/api/probe-fps') {
      const body = await readRequestBody(req);
      const fps = await probeVideoFpsBuffer(body);
      res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
      res.end(JSON.stringify({ fps }));
      return;
    }

    if (req.method === 'POST' && relPath === '/api/normalize-video') {
      const body = await readRequestBody(req);
      const normalized = await normalizeVideoBufferForBrowser(body);
      if (!normalized) {
        res.writeHead(204);
        res.end();
        return;
      }
      res.writeHead(200, { 'Content-Type': 'video/mp4' });
      res.end(normalized);
      return;
    }

    if (req.method === 'POST' && relPath === '/api/remux-audio') {
      const body = await readRequestBody(req);
      if (body.length < 8) {
        res.writeHead(204);
        res.end();
        return;
      }
      const cleanLen = body.readUInt32BE(0);
      if (4 + cleanLen > body.length) {
        res.writeHead(204);
        res.end();
        return;
      }
      const cleanBytes = body.subarray(4, 4 + cleanLen);
      const origBytes = body.subarray(4 + cleanLen);
      const remuxed = await remuxOriginalAudioBuffers(cleanBytes, origBytes);
      if (!remuxed) {
        res.writeHead(204);
        res.end();
        return;
      }
      res.writeHead(200, { 'Content-Type': 'video/mp4' });
      res.end(remuxed);
      return;
    }

    if (relPath === '/') relPath = '/index.html';

    const safePath = path.normalize(path.join(PUBLIC_DIR, relPath));
    if (!safePath.startsWith(PUBLIC_DIR)) {
      res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Forbidden');
      return;
    }

    const data = await fs.readFile(safePath);
    const ext = path.extname(safePath).toLowerCase();
    res.writeHead(200, {
      'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
      'Cache-Control': 'no-cache',
    });
    res.end(data);
  } catch (err) {
    if (err && err.code === 'ENOENT') {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Not Found');
      return;
    }
    res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Internal Server Error');
  }
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`Burn Inspector running locally at http://127.0.0.1:${PORT}`);
});
