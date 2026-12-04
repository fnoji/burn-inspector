import { app, BrowserWindow, Menu, dialog, ipcMain, nativeTheme, protocol } from 'electron';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  normalizeVideoBufferForBrowser,
  probeVideoFpsBuffer,
  remuxOriginalAudioBuffers,
} from '../media-helpers.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.join(__dirname, '..', 'public');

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

protocol.registerSchemesAsPrivileged([
  {
    scheme: 'app',
    privileges: {
      standard: true,
      secure: true,
      supportFetchAPI: true,
      corsEnabled: true,
      stream: true,
    },
  },
]);

let mainWindow = null;
let pendingOpenFilePath = null;

async function sendLocalFileToRenderer(win, filePath) {
  if (!win || win.isDestroyed()) return;
  try {
    const buf = await fs.readFile(filePath);
    const ext = path.extname(filePath).toLowerCase();
    const mime = MIME_TYPES[ext] || 'application/octet-stream';
    const name = path.basename(filePath);
    win.webContents.send('app:open-image', {
      name,
      mime,
      bytes: Uint8Array.from(buf),
    });
  } catch (err) {
    console.error('Failed to read dropped/selected file:', err);
  }
}

function buildAppMenu() {
  const isMac = process.platform === 'darwin';
  const template = [
    ...(isMac
      ? [
          {
            label: app.name,
            submenu: [
              { role: 'about' },
              { type: 'separator' },
              { role: 'services' },
              { type: 'separator' },
              { role: 'hide' },
              { role: 'hideOthers' },
              { role: 'unhide' },
              { type: 'separator' },
              { role: 'quit' },
            ],
          },
        ]
      : []),
    {
      label: 'ファイル',
      submenu: [
        {
          label: '画像 / 動画を開く…',
          accelerator: 'CmdOrCtrl+O',
          click: async () => {
            if (!mainWindow) return;
            const res = await dialog.showOpenDialog(mainWindow, {
              properties: ['openFile'],
              filters: [
                {
                  name: 'Images & Videos',
                  extensions: ['png', 'jpg', 'jpeg', 'webp', 'mp4', 'webm', 'mov', 'm4v', 'mkv', 'avi'],
                },
              ],
            });
            if (!res.canceled && res.filePaths[0]) {
              await sendLocalFileToRenderer(mainWindow, res.filePaths[0]);
            }
          },
        },
        { type: 'separator' },
        isMac ? { role: 'close' } : { role: 'quit' },
      ],
    },
    {
      label: '編集',
      submenu: [
        { role: 'undo' },
        { role: 'redo' },
        { type: 'separator' },
        { role: 'cut' },
        { role: 'copy' },
        { role: 'paste' },
        { role: 'selectAll' },
      ],
    },
    {
      label: '表示',
      submenu: [
        { role: 'reload' },
        { role: 'toggleDevTools' },
        { type: 'separator' },
        { role: 'resetZoom' },
        { role: 'zoomIn' },
        { role: 'zoomOut' },
        { type: 'separator' },
        { role: 'togglefullscreen' },
      ],
    },
    {
      label: 'ウインドウ',
      submenu: [
        { role: 'minimize' },
        { role: 'zoom' },
        ...(isMac ? [{ type: 'separator' }, { role: 'front' }] : [{ role: 'close' }]),
      ],
    },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 960,
    minHeight: 640,
    title: 'Burn Inspector — AI 生成焼け・色滲みインスペクター',
    backgroundColor: nativeTheme.shouldUseDarkColors ? '#0f1218' : '#f4f6fa',
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  mainWindow.loadURL('app://bundle/index.html');

  // Prevent accidental file-drop navigation away from the app window
  mainWindow.webContents.on('will-navigate', (event, targetUrl) => {
    if (!targetUrl.startsWith('app://bundle/')) {
      event.preventDefault();
    }
  });

  mainWindow.webContents.on('did-finish-load', async () => {
    if (pendingOpenFilePath) {
      const target = pendingOpenFilePath;
      pendingOpenFilePath = null;
      sendLocalFileToRenderer(mainWindow, target);
    }
    if (process.env.BURN_INSPECTOR_SMOKE_TEST === '1' || process.argv.includes('--smoke-test')) {
      const info = await mainWindow.webContents.executeJavaScript(
        '({ title: document.title, origin: location.origin, isSecureContext: window.isSecureContext, hasWebGpu: "gpu" in navigator, hasVideoEncoder: typeof VideoEncoder !== "undefined" })'
      );
      console.log('SMOKE_TEST_OK:', JSON.stringify(info));
      app.quit();
    }
  });

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

app.on('open-file', (event, filePath) => {
  event.preventDefault();
  if (mainWindow && !mainWindow.webContents.isLoading()) {
    sendLocalFileToRenderer(mainWindow, filePath);
  } else {
    pendingOpenFilePath = filePath;
  }
});

ipcMain.handle('app:probe-fps', async (_event, videoUint8) => {
  return probeVideoFpsBuffer(Buffer.from(videoUint8));
});

ipcMain.handle('app:normalize-video', async (_event, videoUint8) => {
  const res = await normalizeVideoBufferForBrowser(Buffer.from(videoUint8));
  return res ? Uint8Array.from(res) : null;
});

ipcMain.handle('app:remux-audio', async (_event, cleanedUint8, origUint8) => {
  const res = await remuxOriginalAudioBuffers(Buffer.from(cleanedUint8), Buffer.from(origUint8));
  return res ? Uint8Array.from(res) : null;
});

app.whenReady().then(() => {
  protocol.handle('app', async (request) => {
    try {
      const url = new URL(request.url);
      let relPath = decodeURIComponent(url.pathname);
      if (!relPath || relPath === '/') relPath = '/index.html';

      const safePath = path.normalize(path.join(PUBLIC_DIR, relPath));
      if (!safePath.startsWith(PUBLIC_DIR)) {
        return new Response('Forbidden', { status: 403 });
      }

      const data = await fs.readFile(safePath);
      const ext = path.extname(safePath).toLowerCase();
      return new Response(data, {
        status: 200,
        headers: {
          'content-type': MIME_TYPES[ext] || 'application/octet-stream',
          'cache-control': 'no-cache',
        },
      });
    } catch {
      return new Response('Not Found', { status: 404 });
    }
  });

  buildAppMenu();
  createWindow();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});
