
export type StudioRuntimeMode = 'local' | 'remote';


export interface StudioConfig {
  mode: StudioRuntimeMode;
  remote_url: string;
  local_service_port: number;
}


export interface StudioStatus {
  config: StudioConfig;
  service_url: string;
  reachable: boolean;
  managed_pid: number | null;
  connection?: 'managed' | 'external' | 'confirmation_required' | 'incompatible' | 'offline';
  server?: {
    version: string;
    status: 'ok';
    server: string;
    pid: number;
  } | null;
  connection_error?: string | null;
}


export interface StudioReleaseAsset {
  name: string;
  byte_size: number;
  sha256?: string | null;
  download_url: string;
}


export interface StudioRelease {
  version: string;
  tag: string;
  name: string;
  notes: string;
  published_at?: string | null;
  page_url: string;
  prerelease: boolean;
  asset: StudioReleaseAsset | null;
}


export interface InstalledStudioVersion {
  version: string;
  tag: string;
  current: boolean;
  ready: boolean;
  byte_size: number;
  installed_at_epoch_seconds: number;
  notes?: string;
  prerelease?: boolean;
}


export interface StudioUpdateStatus {
  current_version: string;
  current_release: boolean;
  automatic_check: boolean;
  automatic_download: boolean;
  checked_at_epoch_seconds?: number | null;
  update_available: boolean;
  platform_supported: boolean;
  releases_page: string;
  latest?: StudioRelease | null;
  releases: StudioRelease[];
  installed_versions: InstalledStudioVersion[];
  error?: string | null;
}


export interface StudioUpdateProgress {
  tag: string;
  stage: 'downloading' | 'preparing' | string;
  received_bytes: number;
  total_bytes: number;
}

export interface ConfigureStudioArgs { config: StudioConfig }
export interface ConnectStudioArgs { serverId: string; pid: number }
export interface SelectDirectoryArgs { initialDirectory: string }
export interface ConfirmArgs { message: string }
export interface CredentialArgs { token: string }
export interface OpenExternalArgs { url: string }
export interface UpdateStatusArgs { force: boolean }
export interface UpdatePreferenceArgs { enabled: boolean }
export interface DownloadVersionArgs { tag: string }
export interface InstalledVersionArgs { version: string }

export interface StudioBridge {
  studioCustomTitlebar(): Promise<boolean>;
  studioStatus(): Promise<StudioStatus>;
  studioConfigure(args: ConfigureStudioArgs): Promise<StudioStatus>;
  studioStartLocal(): Promise<StudioStatus>;
  studioConnectExisting(args: ConnectStudioArgs): Promise<StudioStatus>;
  studioSelectModelDirectory(
    args: SelectDirectoryArgs,
  ): Promise<{ path: string; names: string[] } | null>;
  studioConfirm(args: ConfirmArgs): Promise<boolean>;
  studioCredentialGet(): Promise<string>;
  studioCredentialSet(args: CredentialArgs): Promise<void>;
  studioOpenExternal(args: OpenExternalArgs): Promise<void>;
  studioUpdateStatus(args: UpdateStatusArgs): Promise<StudioUpdateStatus>;
  studioUpdateProgress(): Promise<StudioUpdateProgress | null>;
  studioUpdateSetAutomatic(args: UpdatePreferenceArgs): Promise<StudioUpdateStatus>;
  studioUpdateSetDownload(args: UpdatePreferenceArgs): Promise<StudioUpdateStatus>;
  studioUpdateDownload(args: DownloadVersionArgs): Promise<InstalledStudioVersion>;
  studioUpdateInstall(args: InstalledVersionArgs): Promise<void>;
  studioUpdateDelete(args: InstalledVersionArgs): Promise<StudioUpdateStatus>;
  windowMinimize(): Promise<void>;
  windowToggleMaximize(): Promise<void>;
  windowIsMaximized(): Promise<boolean>;
  windowClose(): Promise<void>;
  windowSetTheme(theme: 'system' | 'light' | 'dark'): Promise<void>;
  onWindowMaximizedChanged(listener: (maximized: boolean) => void): () => void;
}

declare global {
  interface Window {
    tyloinferStudio?: StudioBridge;
  }
}

function requireStudio(): StudioBridge {
  if (!window.tyloinferStudio) throw new Error('TyloInfer runtime is unavailable');
  return window.tyloinferStudio;
}


export function isStudio(): boolean {
  return window.tyloinferStudio !== undefined;
}


export async function studioCustomTitlebar(): Promise<boolean> {
  const bridge = window.tyloinferStudio;
  return bridge ? bridge.studioCustomTitlebar() : false;
}


export async function studioStatus(): Promise<StudioStatus | null> {
  const bridge = window.tyloinferStudio;
  return bridge ? bridge.studioStatus() : null;
}


export async function configureStudio(config: StudioConfig): Promise<StudioStatus> {
  return requireStudio().studioConfigure({ config });
}


export async function startLocalStudio(): Promise<StudioStatus> {
  return requireStudio().studioStartLocal();
}

export async function connectExistingStudio(serverId: string, pid: number): Promise<StudioStatus> {
  return requireStudio().studioConnectExisting({ serverId, pid });
}


export async function selectLocalModelDirectory(initialDirectory: string): Promise<{ path: string; names: string[] } | null> {
  return requireStudio().studioSelectModelDirectory({ initialDirectory });
}


export async function studioConfirm(message: string): Promise<boolean> {
  const bridge = window.tyloinferStudio;
  return bridge
    ? bridge.studioConfirm({ message })
    : window.confirm(message);
}


export async function studioCredential(): Promise<string> {
  const bridge = window.tyloinferStudio;
  return bridge ? bridge.studioCredentialGet() : '';
}


export async function saveStudioCredential(token: string): Promise<void> {
  const bridge = window.tyloinferStudio;
  if (!bridge) return;
  await bridge.studioCredentialSet({ token });
}

function trustedExternalUrl(value: string): string {
  const parsed = new URL(value);
  const trustedHosts = new Set([
    'github.com',
    'www.github.com',
    'huggingface.co',
    'www.huggingface.co',
    'modelscope.cn',
    'www.modelscope.cn',
    'www.deepseek.com',
    'opencode.ai',
    'code.claude.com',
    'openclaw.ai',
  ]);
  if (
    parsed.protocol !== 'https:' ||
    parsed.username ||
    parsed.password ||
    (parsed.port && parsed.port !== '443') ||
    !trustedHosts.has(parsed.hostname.toLowerCase())
  ) {
    throw new Error('External links are limited to trusted TyloInfer model and release hosts');
  }
  return parsed.toString();
}


export async function openStudioExternal(url: string): Promise<void> {
  const trusted = trustedExternalUrl(url);
  const bridge = window.tyloinferStudio;
  if (bridge) {
    await bridge.studioOpenExternal({ url: trusted });
    return;
  }
  window.open(trusted, '_blank', 'noopener,noreferrer');
}


export async function studioUpdateStatus(force = false): Promise<StudioUpdateStatus | null> {
  const bridge = window.tyloinferStudio;
  return bridge ? bridge.studioUpdateStatus({ force }) : null;
}


export async function studioUpdateProgress(): Promise<StudioUpdateProgress | null> {
  const bridge = window.tyloinferStudio;
  return bridge
    ? bridge.studioUpdateProgress()
    : null;
}


export async function setAutomaticStudioUpdates(
  enabled: boolean,
): Promise<StudioUpdateStatus> {
  return requireStudio().studioUpdateSetAutomatic({ enabled });
}

export async function setAutomaticStudioDownloads(enabled: boolean): Promise<StudioUpdateStatus> {
  return requireStudio().studioUpdateSetDownload({ enabled });
}


export async function downloadStudioVersion(tag: string): Promise<InstalledStudioVersion> {
  return requireStudio().studioUpdateDownload({ tag });
}


export async function installStudioVersion(version: string): Promise<void> {
  await requireStudio().studioUpdateInstall({ version });
}


export async function deleteStudioVersion(version: string): Promise<StudioUpdateStatus> {
  return requireStudio().studioUpdateDelete({ version });
}
