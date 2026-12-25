import type {
  StudioConfig,
  StudioStatus,
  InstalledStudioVersion,
  StudioUpdateStatus,
  StudioUpdateProgress,
  StudioBridge,
} from '../../../shared/studio.ts';

export type {
  StudioRuntimeMode,
  StudioConfig,
  StudioStatus,
  StudioReleaseAsset,
  StudioRelease,
  InstalledStudioVersion,
  StudioUpdateStatus,
  StudioUpdateProgress,
  ConfigureStudioArgs,
  ConnectStudioArgs,
  SelectDirectoryArgs,
  ConfirmArgs,
  CredentialArgs,
  OpenExternalArgs,
  UpdateStatusArgs,
  UpdatePreferenceArgs,
  DownloadVersionArgs,
  InstalledVersionArgs,
  StudioBridge,
} from '../../../shared/studio.ts';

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
