import { dataPaths } from '../../shared/inference/data-dir.ts';
import { configureDesktopData } from '../../shared/desktop.ts';
import {
  app,
  BrowserWindow,
  dialog,
  ipcMain,
  Menu,
  nativeTheme,
  net,
  protocol,
  safeStorage,
  shell,
} from 'electron';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { spawn } from 'node:child_process';

import {
  configure,
  connectExisting,
  createStudioState,
  loadConfig,
  releaseServer,
  saveLocalPort,
  startLocal,
  statusFor,
  stopOwnedServer,
  studioFetchJson,
  trustedExternalUrl,
  type CoreDependencies,
} from './studio-core.mts';
import { studioUpdateHandlers } from './updates.mts';
import type {
  ConfigureStudioArgs,
  ConnectStudioArgs,
  SelectDirectoryArgs,
  ConfirmArgs,
  CredentialArgs,
  OpenExternalArgs,
  StudioConfig,
} from '../../contracts/desktop/studio.ts';

const APP_IDENTIFIER = 'com.tylogi.tyloinfer';
const STUDIO_PAGE = 'tyloinfer://studio/';
const DEV_PAGE = 'http://127.0.0.1:5173/';
const CREDENTIAL_FILE = 'credential.enc';
const CSP = [
  "default-src 'self'; img-src 'self' data: blob: https: tyloinfer:;",
  "media-src 'self' data: blob: tyloinfer:; style-src 'self' 'unsafe-inline';",
  "script-src 'self'; connect-src 'self' tyloinfer: http: https: ws: wss:",
].join(' ');

const appDir = import.meta.dirname;
const isWindows = process.platform === 'win32';
const page = !app.isPackaged && process.argv.includes('--dev') ? DEV_PAGE : STUDIO_PAGE;
const pageUrl = new URL(page);

const resourceDir = app.isPackaged ? process.resourcesPath : path.join(appDir, '../../../app');
const webUiDir = app.isPackaged
  ? path.join(resourceDir, 'web-ui')
  : path.join(resourceDir, 'web', 'dist');

function getServerVersion() {
  const manifest = JSON.parse(
    fs.readFileSync(
      path.join(app.isPackaged ? app.getAppPath() : path.dirname(resourceDir), 'package.json'),
      'utf8',
    ),
  ) as {
    version?: string;
    serverVersion?: string;
  };
  const version = app.isPackaged ? manifest.serverVersion : manifest.version;
  if (typeof version !== 'string' || !version)
    throw new Error('The TyloInfer Core version is missing');
  return version;
}

const state = createStudioState();
let mainWindow: BrowserWindow | null = null;
let sessionCredential = '';

const { settingsDir, serverDir } = dataPaths();
const deps = {
  fs,
  spawn,
  state,
  env: process.env,
  randomUUID: () => crypto.randomUUID(),
  expectedVersion: '',
  paths: { dataDir: settingsDir, serverDir, execPath: '', resourceDir },
  development: !app.isPackaged,
  origin: `${pageUrl.protocol}//${pageUrl.host}`,
  platform: process.platform,
  pathSeparator: path.delimiter,
  fetchImpl: fetch,
} satisfies CoreDependencies;

function configStore() {
  return { fs, dataDir: deps.paths.dataDir };
}

function canEncryptCredentials() {
  return (
    safeStorage.isEncryptionAvailable() &&
    (process.platform !== 'linux' || safeStorage.getSelectedStorageBackend() !== 'basic_text')
  );
}

function readCredentialToken() {
  if (!canEncryptCredentials()) return sessionCredential;
  const file = path.join(deps.paths.dataDir, CREDENTIAL_FILE);
  if (!fs.existsSync(file)) return '';
  return safeStorage.decryptString(fs.readFileSync(file));
}

function writeCredentialToken(token: string) {
  const file = path.join(deps.paths.dataDir, CREDENTIAL_FILE);
  if (!token) fs.rmSync(file, { force: true });
  else if (canEncryptCredentials())
    fs.writeFileSync(file, safeStorage.encryptString(token), { mode: 0o600 });
  sessionCredential = token;
}

function isStudioPage(value: string) {
  const url = URL.parse(value);
  return (
    url?.protocol === pageUrl.protocol &&
    url.host === pageUrl.host &&
    !url.username &&
    !url.password
  );
}

function handle<T>(name: string, handler: (args: T, window: BrowserWindow) => unknown) {
  ipcMain.handle(name, (event, args: unknown) => {
    const window = mainWindow;
    const contents = window?.webContents;
    const frame = event.senderFrame;
    if (
      !window ||
      !contents ||
      event.sender !== contents ||
      !frame ||
      frame !== contents.mainFrame ||
      !isStudioPage(frame.url)
    ) {
      throw new Error('untrusted IPC sender');
    }
    return handler((args ?? {}) as T, window);
  });
}

function createWindow() {
  const window = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 900,
    minHeight: 640,
    title: 'TyloInfer',
    frame: !isWindows,
    autoHideMenuBar: true,
    show: false,
    webPreferences: {
      preload: path.join(appDir, 'studio-preload.cjs'),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
    },
  });
  mainWindow = window;
  const contents = window.webContents;
  const guardNavigation = (
    event: Electron.Event<Electron.WebContentsWillFrameNavigateEventParams>,
  ) => {
    if (!isStudioPage(event.url)) event.preventDefault();
  };
  contents.on('will-frame-navigate', guardNavigation);
  contents.on('will-redirect', guardNavigation);
  contents.on('will-attach-webview', (event) => {
    event.preventDefault();
  });
  contents.setWindowOpenHandler(() => ({ action: 'deny' }));
  window.once('ready-to-show', () => {
    window.show();
  });
  const pushMaximized = () => {
    contents.send('window-maximized-changed', window.isMaximized());
  };
  window.on('maximize', pushMaximized);
  window.on('unmaximize', pushMaximized);
  window.on('closed', () => {
    mainWindow = null;
  });
  return window;
}

function registerStudioProtocol() {
  protocol.handle('tyloinfer', async (request) => {
    const url = new URL(request.url);
    if (url.host !== 'studio' || url.username || url.password)
      return new Response('not found', { status: 404 });
    let relative;
    try {
      relative = decodeURIComponent(url.pathname).replace(/^\/+/, '') || 'index.html';
    } catch {
      return new Response('invalid path', { status: 400 });
    }
    const target = path.resolve(webUiDir, relative);
    if (!target.startsWith(webUiDir + path.sep)) return new Response('forbidden', { status: 403 });
    if (!fs.statSync(target, { throwIfNoEntry: false })?.isFile())
      return new Response('not found', { status: 404 });
    const served = await net.fetch(pathToFileURL(target).href);
    const headers = new Headers(served.headers);
    headers.set('Content-Security-Policy', CSP);
    return new Response(served.body, { status: served.status, headers });
  });
}

function registerIpcHandlers() {
  handle('studio_custom_titlebar', () => isWindows);
  handle('studio_status', () => statusFor(deps, loadConfig(configStore())));
  handle('studio_configure', ({ config }: ConfigureStudioArgs) => configure(deps, config));
  handle('studio_start_local', () =>
    state.lock.use(async () => {
      const config: StudioConfig = { ...loadConfig(configStore()), mode: 'local' };
      const status = await startLocal(deps, config);
      saveLocalPort(deps, config, status.service_url);
      return status;
    }),
  );
  handle('studio_connect_existing', async ({ serverId, pid }: ConnectStudioArgs) => {
    await connectExisting(deps, serverId, pid);
    return statusFor(deps, loadConfig(configStore()));
  });
  handle(
    'studio_select_model_directory',
    async ({ initialDirectory }: SelectDirectoryArgs, window) => {
      const config = loadConfig(configStore());
      if (config.mode !== 'local')
        throw new Error('the native directory picker is available only for the local server');
      const choice = await dialog.showOpenDialog(window, {
        title: 'Select a folder containing TQ models',
        defaultPath: initialDirectory || deps.paths.dataDir,
        properties: ['openDirectory'],
      });
      if (choice.canceled || !choice.filePaths[0]) return null;
      const selected = choice.filePaths[0];
      const status = await statusFor(deps, config);
      if (!status.reachable || !status.server)
        throw new Error('Connect to and confirm the server before registering a model directory.');
      const response = await studioFetchJson(deps, {
        method: 'POST',
        url: `${status.service_url}/api/models/discover`,
        token: readCredentialToken(),
        serverId: status.server.server,
        body: { directory: selected },
        timeoutMs: 300000,
      });
      if (!response.ok) {
        throw new Error(
          `model directory registration failed (${response.status}): ${await response.text()}`,
        );
      }
      const registered = (await response.json()) as { models: { name: string }[] };
      return { path: selected, names: registered.models.map((model) => model.name) };
    },
  );
  handle('studio_confirm', async ({ message }: ConfirmArgs, window) => {
    const choice = await dialog.showMessageBox(window, {
      type: 'question',
      title: 'TyloInfer',
      message: String(message),
      buttons: ['Yes', 'No'],
      defaultId: 0,
      cancelId: 1,
      noLink: true,
    });
    return choice.response === 0;
  });
  handle('studio_credential_get', () => readCredentialToken());
  handle('studio_credential_set', ({ token }: CredentialArgs) => {
    writeCredentialToken(String(token || '').trim());
  });
  handle('studio_open_external', ({ url }: OpenExternalArgs) =>
    shell.openExternal(trustedExternalUrl(String(url))),
  );

  handle('window_minimize', () => mainWindow?.minimize());
  handle('window_toggle_maximize', () => {
    if (!mainWindow) return;
    if (mainWindow.isMaximized()) mainWindow.unmaximize();
    else mainWindow.maximize();
  });
  handle('window_is_maximized', () => Boolean(mainWindow && mainWindow.isMaximized()));
  handle('window_close', () => mainWindow?.close());
  handle('window_set_theme', (theme: unknown) => {
    nativeTheme.themeSource = theme === 'light' || theme === 'dark' ? theme : 'system';
  });

  const updates = studioUpdateHandlers(
    app,
    deps.paths.dataDir,
    () => state.lock.use(() => stopOwnedServer(state)),
    deps.expectedVersion,
  );
  for (const [name, handler] of Object.entries(updates))
    handle(name, (args: never) => handler(args));
}

async function main() {
  deps.paths.execPath = process.execPath;
  deps.expectedVersion = getServerVersion();

  if (page === STUDIO_PAGE && !fs.existsSync(path.join(webUiDir, 'index.html'))) {
    dialog.showErrorBox(
      'TyloInfer',
      `Studio web files are missing under ${webUiDir}.\nStart Vite and run: pnpm electron:studio`,
    );
    app.exit(1);
    return;
  }

  const window = createWindow();
  registerStudioProtocol();
  registerIpcHandlers();

  await window.loadURL(page);
}

configureDesktopData(app, 'studio');
protocol.registerSchemesAsPrivileged([
  {
    scheme: 'tyloinfer',
    privileges: {
      standard: true,
      secure: true,
      corsEnabled: true,
      supportFetchAPI: true,
      stream: true,
    },
  },
]);

if (isWindows) app.setAppUserModelId(APP_IDENTIFIER);
if (process.platform !== 'darwin') Menu.setApplicationMenu(null);

app
  .whenReady()
  .then(main)
  .catch((error: unknown) => {
    dialog.showErrorBox(
      'TyloInfer',
      error instanceof Error ? (error.stack ?? error.message) : String(error),
    );
    app.exit(1);
  });

app.on('window-all-closed', () => {
  app.quit();
});
app.on('before-quit', () => {
  if (state.serverInput) releaseServer(state, state.serverInput.pid);
});
