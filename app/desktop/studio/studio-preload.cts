// Sandboxed renderer bridge: one named function per studio_* IPC command.
// The main process verifies the sender frame before handling each command.
type StudioBridge = import('../../web/shared/platform/studio.ts').StudioBridge;
const { contextBridge, ipcRenderer } = require('electron') as typeof import('electron');

function call<Args, Result>(channel: string): (args?: Args) => Promise<Result> {
  return args => ipcRenderer.invoke(channel, args ?? {}) as Promise<Result>;
}

contextBridge.exposeInMainWorld('tyloinferStudio', {
  studioCustomTitlebar: call('studio_custom_titlebar'),
  studioStatus: call('studio_status'),
  studioConfigure: call('studio_configure'),
  studioStartLocal: call('studio_start_local'),
  studioConnectExisting: call('studio_connect_existing'),
  studioSelectModelDirectory: call('studio_select_model_directory'),
  studioConfirm: call('studio_confirm'),
  studioCredentialGet: call('studio_credential_get'),
  studioCredentialSet: call('studio_credential_set'),
  studioOpenExternal: call('studio_open_external'),
  studioUpdateStatus: call('studio_update_status'),
  studioUpdateProgress: call('studio_update_progress'),
  studioUpdateSetAutomatic: call('studio_update_set_automatic'),
  studioUpdateSetDownload: call('studio_update_set_download'),
  studioUpdateDownload: call('studio_update_download'),
  studioUpdateInstall: call('studio_update_install'),
  studioUpdateDelete: call('studio_update_delete'),
  windowMinimize: call('window_minimize'),
  windowToggleMaximize: call('window_toggle_maximize'),
  windowIsMaximized: call('window_is_maximized'),
  windowClose: call('window_close'),
  windowSetTheme: call('window_set_theme'),
  onWindowMaximizedChanged(listener) {
    const handler = (_event: import('electron').IpcRendererEvent, maximized: boolean) => { listener(maximized); };
    ipcRenderer.on('window-maximized-changed', handler);
    return () => ipcRenderer.removeListener('window-maximized-changed', handler);
  },
} satisfies StudioBridge);
