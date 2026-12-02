import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import fs from 'node:fs';
import net from 'node:net';
import { delimiter, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { app, BrowserWindow, dialog } from 'electron';
import { startHost } from './host.mts';
import { coreDataDir, createStudioState, defaultConfig, startLocal, stopOwnedServer } from '../studio-core.mts';

const appId = 'com.tylogi.tyloinfer.agent';
const agentDirectory = app.isPackaged ? import.meta.dirname : join(import.meta.dirname, '../../../electron/agent');
const startingPage = pathToFileURL(join(agentDirectory, 'ui', 'index.html')).href;
const resourceDir = app.isPackaged ? process.resourcesPath : join(agentDirectory, '../..');
const coreState = createStudioState();
const coreStartup = new AbortController();
let host: ReturnType<typeof startHost> | undefined;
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
let origin: string | undefined;
function guardNavigation(event: { url: string; preventDefault(): void }) {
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
    const runtime = app.isPackaged ? join(resourceDir, 'agent-runtime') : join(agentDirectory, 'runtime');
    host = startHost(runtime, home, app.getPath('home'));
    const { url, corePort } = await host.ready;
    if (corePort !== null && !quitting) {
      try {
        const dataDir = coreDataDir(app);
        fs.mkdirSync(dataDir, { recursive: true });
        const manifest = JSON.parse(fs.readFileSync(join(app.isPackaged ? app.getAppPath() : resourceDir, 'package.json'), 'utf8')) as {
          version?: string; serverVersion?: string;
        };
        const expectedVersion = app.isPackaged ? manifest.serverVersion : manifest.version;
        if (!expectedVersion) throw new Error('The TyloInfer Core version is missing');
        await startLocal({
          fs, net, spawn, randomUUID, expectedVersion, state: coreState,
          fetchImpl: (url, init) => fetch(url, {
            ...init, redirect: 'error', signal: AbortSignal.any([init.signal, coreStartup.signal]),
          }),
          paths: { dataDir, execPath: process.execPath, resourceDir },
          env: process.env, platform: process.platform, pathSeparator: delimiter,
          development: !app.isPackaged,
          startupPollMs: 250,
        }, { ...defaultConfig(), local_service_port: corePort }, { agent: true, signal: coreStartup.signal });
      } catch (error) {
        if (!window.isDestroyed() && !quitting) {
          void dialog.showMessageBox(window, { type: 'error', title: 'TyloInfer Agent', message: error instanceof Error ? error.message : String(error) });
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
    const message = `${error instanceof Error ? error.message : String(error)}\nStartup log: ${join(home, 'agent-startup.log')}`;
    await contents.executeJavaScript(`document.getElementById('status').textContent = ${JSON.stringify(message)}`);
  }
}
