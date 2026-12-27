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
  stage: 'downloading' | 'preparing';
  received_bytes: number;
  total_bytes: number;
}

export interface ConfigureStudioArgs {
  config: StudioConfig;
}
export interface ConnectStudioArgs {
  serverId: string;
  pid: number;
}
export interface SelectDirectoryArgs {
  initialDirectory: string;
}
export interface ConfirmArgs {
  message: string;
}
export interface CredentialArgs {
  token: string;
}
export interface OpenExternalArgs {
  url: string;
}
export interface UpdateStatusArgs {
  force: boolean;
}
export interface UpdatePreferenceArgs {
  enabled: boolean;
}
export interface DownloadVersionArgs {
  tag: string;
}
export interface InstalledVersionArgs {
  version: string;
}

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
