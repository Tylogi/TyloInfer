import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import fs from 'node:fs';
import net from 'node:net';
import { delimiter, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { app, BrowserWindow, dialog } from 'electron';
import { startHost } from './host.mjs';
import { coreDataDir, createStudioState, startLocal, stopOwnedServer } from '../studio-core.mjs';

const appId = 'com.tylogi.tyloinfer.agent';
const startingPage = pathToFileURL(join(import.meta.dirname, 'ui', 'index.html')).href;
const coreState = createStudioState();
const coreStartup = new AbortController();
let host;
let quitting = false;
let stopped = false;

if (process.platform === 'win32') app.setAppUserModelId(appId);
app.on('window-all-closed', () => app.quit());
app.on('before-quit', event => {
  if (!host || stopped) return;
  event.preventDefault();
  if (quitting) return;
  quitting = true;
  coreStartup.abort();
  const child = coreState.serverChild;
  const stopCore = stopOwnedServer(coreState, { timeoutMs: 6000 }).catch(() => child?.kill());
  void Promise.allSettled([host.stop(), stopCore]).then(() => {
    stopped = true;
    app.quit();
  });
});

await app.whenReady();
const window = new BrowserWindow({
  title: 'TyloInfer Agent',
  width: 1280,
  height: 820,
  webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false },
});
let origin;
function guardNavigation(event) {
  const allowed = origin ? URL.parse(event.url)?.origin === origin :
    event.url === 'about:blank' || event.url === startingPage;
  if (!allowed) event.preventDefault();
}
const contents = window.webContents;
const home = join(app.getPath('appData'), appId, 'dsh');
contents.on('will-frame-navigate', guardNavigation);
contents.on('will-redirect', guardNavigation);
contents.on('will-attach-webview', event => event.preventDefault());
contents.setWindowOpenHandler(() => ({ action: 'deny' }));

try {
  if (!window.isDestroyed() && !quitting) {
    const runtime = app.isPackaged ? join(process.resourcesPath, 'agent-runtime') : join(import.meta.dirname, 'runtime');
    host = startHost(runtime, home, app.getPath('home'));
    const { url, corePort } = await host.ready;
    if (corePort !== null && !quitting) {
      try {
        const dataDir = coreDataDir(app);
        fs.mkdirSync(dataDir, { recursive: true });
        const expectedVersion = JSON.parse(fs.readFileSync(join(app.getAppPath(), 'package.json'), 'utf8')).serverVersion;
        await startLocal({
          fs, net, spawn, randomUUID, expectedVersion, state: coreState,
          fetchImpl: (url, init) => fetch(url, {
            ...init, redirect: 'error', signal: AbortSignal.any([init.signal, coreStartup.signal]),
          }),
          paths: { dataDir, execPath: process.execPath, resourceDir: process.resourcesPath },
          env: process.env, platform: process.platform, pathSeparator: delimiter,
          startupPollMs: 250,
        }, { local_service_port: corePort }, { agent: true, signal: coreStartup.signal });
      } catch (error) {
        if (!window.isDestroyed() && !quitting) {
          void dialog.showMessageBox(window, { type: 'error', title: 'TyloInfer Agent', message: error.message });
        }
      }
    }
    if (!window.isDestroyed() && !quitting) {
      origin = url.origin;
      try {
        await window.loadURL(url.href);
      } catch {
        throw new Error('Could not open the local DSH window.');
      }
    }
  }
} catch (error) {
  await host?.stop();
  if (!window.isDestroyed() && !quitting) {
    origin = undefined;
    await window.loadURL(startingPage);
    const message = `${error.message}\nStartup log: ${join(home, 'agent-startup.log')}`;
    await contents.executeJavaScript(`document.getElementById('status').textContent = ${JSON.stringify(message)}`);
  }
}
