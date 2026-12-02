import { app, BrowserWindow, dialog, ipcMain, Menu, nativeTheme, net, protocol, safeStorage, shell } from 'electron';
import crypto from 'node:crypto';
import fs from 'node:fs';
import netModule from 'node:net';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { spawn } from 'node:child_process';

import {
  configure, connectExisting, createStudioState, loadConfig, releaseServer, saveConfig, serviceUrl,
  startLocal, statusFor, stopOwnedServer, studioFetchJson, trustedExternalUrl,
} from './studio-core.mjs';
import { studioUpdateHandlers } from './updates.mjs';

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

function localDataDir() {
  if (isWindows) {
    return path.join(process.env.LOCALAPPDATA || path.join(path.dirname(app.getPath('appData')), 'Local'), APP_IDENTIFIER);
  }
  if (process.platform === 'darwin') {
    return path.join(app.getPath('appData'), APP_IDENTIFIER);
  }
  return path.join(process.env.XDG_DATA_HOME || path.join(app.getPath('home'), '.local', 'share'), APP_IDENTIFIER);
}

const resourceDir = app.isPackaged ? process.resourcesPath : path.join(appDir, '..');
const webUiDir = app.isPackaged ? path.join(resourceDir, 'web-ui') : path.join(resourceDir, 'web', 'dist');

function getServerVersion() {
  const version = app.isPackaged
    ? JSON.parse(fs.readFileSync(path.join(app.getAppPath(), 'package.json'), 'utf8')).serverVersion
    : fs.readFileSync(path.join(resourceDir, 'server', '_version.py'), 'utf8').match(/^__version__\s*=\s*["']([^"']+)["']/m)?.[1];
  if (typeof version !== 'string' || !version) throw new Error('The TyloInfer Core version is missing');
  return version;
}

const state = createStudioState();
let mainWindow = null;
let sessionCredential = '';

const deps = {
  fs, net: netModule, spawn, state,
  env: process.env,
  randomUUID: () => crypto.randomUUID(),
  expectedVersion: '',
  paths: { dataDir: '', execPath: '', resourceDir },
  platform: process.platform,
  pathSeparator: path.delimiter,
  credentialGet: readCredentialToken,
  fetchImpl: fetch,
};

function configStore() {
  return { fs, dataDir: deps.paths.dataDir };
}

function canEncryptCredentials() {
  return safeStorage.isEncryptionAvailable() &&
    (process.platform !== 'linux' || safeStorage.getSelectedStorageBackend() !== 'basic_text');
}

function readCredentialToken() {
  if (!canEncryptCredentials()) return sessionCredential;
  const file = path.join(deps.paths.dataDir, CREDENTIAL_FILE);
  if (!fs.existsSync(file)) return '';
  return safeStorage.decryptString(fs.readFileSync(file));
}

function writeCredentialToken(token) {
  const file = path.join(deps.paths.dataDir, CREDENTIAL_FILE);
  if (!token) fs.rmSync(file, { force: true });
  else if (canEncryptCredentials()) fs.writeFileSync(file, safeStorage.encryptString(token), { mode: 0o600 });
  sessionCredential = token;
}

function isStudioPage(value) {
  const url = URL.parse(value);
  return url?.protocol === pageUrl.protocol && url.host === pageUrl.host && !url.username && !url.password;
}

function handle(name, handler) {
  ipcMain.handle(name, async (event, args) => {
    const contents = mainWindow?.webContents;
    const frame = event.senderFrame;
    if (!contents || event.sender !== contents || !frame || frame !== contents.mainFrame || !isStudioPage(frame.url)) {
      throw new Error('untrusted IPC sender');
    }
    return handler(args ?? {});
  });
}

function createWindow() {
  mainWindow = new BrowserWindow({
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
  const contents = mainWindow.webContents;
  const guardNavigation = event => { if (!isStudioPage(event.url)) event.preventDefault(); };
  contents.on('will-frame-navigate', guardNavigation);
  contents.on('will-redirect', guardNavigation);
  contents.on('will-attach-webview', event => event.preventDefault());
  contents.setWindowOpenHandler(() => ({ action: 'deny' }));
  mainWindow.once('ready-to-show', () => mainWindow.show());
  const pushMaximized = () => mainWindow.webContents.send('window-maximized-changed', mainWindow.isMaximized());
  mainWindow.on('maximize', pushMaximized);
  mainWindow.on('unmaximize', pushMaximized);
  mainWindow.on('closed', () => { mainWindow = null; });
}

function registerStudioProtocol() {
  protocol.handle('tyloinfer', async request => {
    const url = new URL(request.url);
    if (url.host !== 'studio' || url.username || url.password) return new Response('not found', { status: 404 });
    let relative;
    try { relative = decodeURIComponent(url.pathname).replace(/^\/+/, '') || 'index.html'; }
    catch { return new Response('invalid path', { status: 400 }); }
    const target = path.resolve(webUiDir, relative);
    if (!target.startsWith(webUiDir + path.sep)) return new Response('forbidden', { status: 403 });
    if (!fs.statSync(target, { throwIfNoEntry: false })?.isFile()) return new Response('not found', { status: 404 });
    const served = await net.fetch(pathToFileURL(target).href);
    const headers = new Headers(served.headers);
    headers.set('Content-Security-Policy', CSP);
    return new Response(served.body, { status: served.status, headers });
  });
}

function registerIpcHandlers() {
  handle('studio_custom_titlebar', () => isWindows);
  handle('studio_status', () => statusFor(deps, loadConfig(configStore())));
  handle('studio_configure', ({ config }) => configure(deps, config));
  handle('studio_start_local', () => state.lock.use(async () => {
    const config = { ...loadConfig(configStore()), mode: 'local' };
    const status = await startLocal(deps, config);
    saveConfig(configStore(), config);
    return status;
  }));
  handle('studio_connect_existing', async ({ instanceId, workspaceId }) => {
    await connectExisting(deps, instanceId, workspaceId);
    return statusFor(deps, loadConfig(configStore()));
  });
  handle('studio_select_model_directory', async ({ initialDirectory }) => {
    const config = loadConfig(configStore());
    if (config.mode !== 'local') throw new Error('the native directory picker is available only for the local server');
    const choice = await dialog.showOpenDialog(mainWindow, {
      title: 'Select a folder containing TQ models',
      defaultPath: initialDirectory || deps.paths.dataDir,
      properties: ['openDirectory'],
    });
    if (choice.canceled || !choice.filePaths[0]) return null;
    const selected = choice.filePaths[0];
    const status = await statusFor(deps, config);
    if (!status.reachable) throw new Error('Connect to and confirm the server before registering a model directory.');
    const response = await studioFetchJson(deps, {
      method: 'POST',
      url: `${serviceUrl(config)}/api/v1/models/directories/register`,
      token: readCredentialToken(),
      instanceId: status.server.instance_id,
      body: { path: selected },
      timeoutMs: 300000,
    });
    if (!response.ok) {
      throw new Error(`model directory registration failed (${response.status}): ${await response.text()}`);
    }
    const registered = await response.json();
    return { path: selected, names: (registered.data || []).map(model => model.name) };
  });
  handle('studio_confirm', async ({ message }) => {
    const choice = await dialog.showMessageBox(mainWindow, {
      type: 'question', title: 'TyloInfer', message: String(message),
      buttons: ['Yes', 'No'], defaultId: 0, cancelId: 1, noLink: true,
    });
    return choice.response === 0;
  });
  handle('studio_credential_get', () => readCredentialToken());
  handle('studio_credential_set', ({ token }) => writeCredentialToken(String(token || '').trim()));
  handle('studio_open_external', ({ url }) => shell.openExternal(trustedExternalUrl(String(url))));

  handle('window_minimize', () => mainWindow?.minimize());
  handle('window_toggle_maximize', () => {
    if (!mainWindow) return;
    if (mainWindow.isMaximized()) mainWindow.unmaximize();
    else mainWindow.maximize();
  });
  handle('window_is_maximized', () => Boolean(mainWindow && mainWindow.isMaximized()));
  handle('window_close', () => mainWindow?.close());
  handle('window_set_theme', theme => {
    nativeTheme.themeSource = ['light', 'dark'].includes(theme) ? theme : 'system';
  });

  const updates = studioUpdateHandlers(app, () => state.lock.use(() => stopOwnedServer(state)));
  for (const [name, handler] of Object.entries(updates)) handle(name, handler);
}

async function main() {
  deps.paths.dataDir = localDataDir();
  fs.mkdirSync(deps.paths.dataDir, { recursive: true });
  deps.paths.execPath = process.execPath;
  deps.expectedVersion = getServerVersion();

  if (page === STUDIO_PAGE && !fs.existsSync(path.join(webUiDir, 'index.html'))) {
    dialog.showErrorBox('TyloInfer', `Studio web files are missing under ${webUiDir}.\nStart Vite and run: electron electron/studio.mjs --dev`);
    app.exit(1);
    return;
  }

  createWindow();
  registerStudioProtocol();
  registerIpcHandlers();

  await mainWindow.loadURL(page);
}

protocol.registerSchemesAsPrivileged([
  { scheme: 'tyloinfer', privileges: { standard: true, secure: true, corsEnabled: true, supportFetchAPI: true, stream: true } },
]);

if (isWindows) app.setAppUserModelId(APP_IDENTIFIER);
if (process.platform !== 'darwin') Menu.setApplicationMenu(null);

app.whenReady().then(main).catch(error => {
  dialog.showErrorBox('TyloInfer', String(error?.stack || error));
  app.exit(1);
});

app.on('window-all-closed', () => app.quit());
app.on('before-quit', () => {
  if (state.serverInput) releaseServer(state, state.serverInput.pid);
});
