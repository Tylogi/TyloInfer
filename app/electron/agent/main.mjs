import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { app, BrowserWindow } from 'electron';
import { startHost } from './host.mjs';

const appId = 'com.tylogi.tyloinfer.agent';
const startingPage = pathToFileURL(join(import.meta.dirname, 'ui', 'index.html')).href;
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
  void host.stop().finally(() => {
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
  const allowed = origin ? URL.parse(event.url)?.origin === origin : event.url === startingPage;
  if (!allowed) event.preventDefault();
}
const contents = window.webContents;
contents.on('will-frame-navigate', guardNavigation);
contents.on('will-redirect', guardNavigation);
contents.on('will-attach-webview', event => event.preventDefault());
contents.setWindowOpenHandler(() => ({ action: 'deny' }));

try {
  await window.loadURL(startingPage);
  if (!window.isDestroyed() && !quitting) {
    const runtime = app.isPackaged ? join(process.resourcesPath, 'agent-runtime') : join(import.meta.dirname, 'runtime');
    const home = join(app.getPath('appData'), appId, 'dsh');
    host = startHost(runtime, home, app.getPath('home'));
    const url = await host.ready;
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
    await contents.executeJavaScript(`document.getElementById('status').textContent = ${JSON.stringify(error.message)}`);
  }
}
