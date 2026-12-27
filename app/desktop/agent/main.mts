import fs from 'node:fs';
import { delimiter, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { app, BrowserWindow, dialog } from 'electron';
import { startHost } from './host.mts';
import { dataPaths } from '../../shared/inference/data-dir.ts';
import { configureDesktopData, packagedRuntime, engineEnvironment } from '../../shared/desktop.ts';

const appId = 'com.tylogi.tyloinfer.agent';
const agentDirectory = app.isPackaged
  ? import.meta.dirname
  : join(import.meta.dirname, '../../../app/desktop/agent');
const startingPage = pathToFileURL(join(agentDirectory, 'ui', 'index.html')).href;
const resourceDir = app.isPackaged ? process.resourcesPath : join(agentDirectory, '../..');
let host: ReturnType<typeof startHost> | undefined;
let quitting = false;
let stopped = false;

configureDesktopData(app, 'agent');
if (process.platform === 'win32') app.setAppUserModelId(appId);
app.on('window-all-closed', () => {
  app.quit();
});
app.on('before-quit', (event) => {
  if (!host || stopped) return;
  event.preventDefault();
  if (quitting) return;
  quitting = true;
  void host.stop().finally(() => {
    stopped = true;
    app.quit();
  });
});

async function main() {
  const window = new BrowserWindow({
    title: 'TyloInfer Agent',
    width: 1280,
    height: 820,
    webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false },
  });
  let origin: string | undefined;
  function guardNavigation(
    event: Electron.Event<Electron.WebContentsWillFrameNavigateEventParams>,
  ) {
    const allowed = origin
      ? URL.parse(event.url)?.origin === origin
      : event.url === 'about:blank' || event.url === startingPage;
    if (!allowed) event.preventDefault();
  }
  const contents = window.webContents;
  const { dshDir: home, serverDir } = dataPaths();
  contents.on('will-frame-navigate', guardNavigation);
  contents.on('will-redirect', guardNavigation);
  contents.on('will-attach-webview', (event) => {
    event.preventDefault();
  });
  contents.setWindowOpenHandler(() => ({ action: 'deny' }));

  try {
    await window.loadURL(startingPage);
    if (window.isDestroyed() || quitting) return;
    const runtime = app.isPackaged
      ? join(resourceDir, 'agent-runtime')
      : join(resourceDir, '../packaging/build/agent/runtime');
    const engine = packagedRuntime({
      fs,
      platform: process.platform,
      execPath: process.execPath,
      resourceDir,
      development: !app.isPackaged,
    });
    if (app.isPackaged && !engine) throw new Error('The package is missing the TyloInfer engine.');
    const env = engineEnvironment({
      fs,
      platform: process.platform,
      execPath: process.execPath,
      resourceDir,
      pathSeparator: delimiter,
      baseEnv: process.env,
      runtimePath: engine,
    });
    env.TYLOINFER_DATA_DIR = serverDir;
    if (engine) env.TYLOINFER_RUNTIME = engine;
    host = startHost(runtime, home, app.getPath('home'), env);
    const { url } = await host.ready;
    if (window.isDestroyed() || quitting) return;
    origin = url.origin;
    try {
      await window.loadURL(url.href);
    } catch {
      throw new Error('Could not open the local DSH window.');
    }
  } catch (error) {
    await host?.stop();
    if (!window.isDestroyed() && !quitting) {
      origin = undefined;
      await window.loadURL(startingPage);
      const message = `${error instanceof Error ? error.message : String(error)}\nStartup log: ${join(home, 'agent-startup.log')}`;
      await contents.executeJavaScript(
        `document.getElementById('status').textContent = ${JSON.stringify(message)}`,
      );
    }
  }
}

// Electron finishes importing this module before it signals ready.
app
  .whenReady()
  .then(main)
  .catch((error: unknown) => {
    dialog.showErrorBox('TyloInfer Agent', error instanceof Error ? error.message : String(error));
    app.quit();
  });
