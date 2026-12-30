import { execFile, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import {
  access,
  copyFile,
  lstat,
  mkdir,
  mkdtemp,
  open,
  readFile,
  readdir,
  rename,
  rm,
  rmdir,
  writeFile,
} from 'node:fs/promises';
import { dirname, extname, isAbsolute, join, resolve } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { promisify } from 'node:util';
import type { App } from 'electron';
import type {
  UpdateStatusArgs,
  UpdatePreferenceArgs,
  DownloadVersionArgs,
  InstalledVersionArgs,
  InstalledStudioVersion,
  StudioRelease,
  StudioReleaseAsset,
  StudioUpdateProgress,
  StudioUpdateStatus,
} from '../../shared/contracts/desktop/studio.ts';

type GitHubRelease = {
  tag_name: string;
  draft?: boolean;
  prerelease?: boolean;
  name?: string | null;
  body?: string | null;
  published_at?: string | null;
  assets?: { name: string; size: number; digest?: unknown; browser_download_url: string }[];
};

type UpdatePreferences = Pick<StudioUpdateStatus, 'automatic_check' | 'automatic_download'>;
type ReleaseCatalog = { checked_at_epoch_seconds?: number; releases: StudioRelease[] };
type InstalledRelease = Pick<StudioRelease, 'version' | 'tag' | 'notes' | 'prerelease'> & {
  asset?: StudioReleaseAsset | null;
};
type InstallMetadata = {
  release: InstalledRelease;
  installed_at_epoch_seconds: number;
  staged_sha256?: string;
};

const command = promisify(execFile);
const releasesPage = 'https://github.com/Tylogi/TyloInfer/releases';
const releasesApi = 'https://api.github.com/repos/Tylogi/TyloInfer/releases?per_page=100';
const versionPattern = /^(\d+\.\d+\.\d+)(?:\+dev\.[a-z0-9.]+)?$/i;
const releaseTag = /^(?:v?(\d+\.\d+\.\d+)|studio-v(\d+\.\d+\.\d+)-multimodal-\d{8})$/i;
const digestPattern = /^[a-f0-9]{64}$/i;
const timestamp = () => Math.floor(Date.now() / 1000);

function hasErrorCode(error: unknown, code: string): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && error.code === code;
}

async function readJson<T>(path: string) {
  try {
    return JSON.parse(await readFile(path, 'utf8')) as T;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT' || error instanceof SyntaxError)
      return null;
    throw error;
  }
}

async function writeJson(path: string, value: unknown) {
  await mkdir(dirname(path), { recursive: true });
  const temporary = `${path}.partial`;
  await writeFile(temporary, JSON.stringify(value));
  await rename(temporary, path);
}

function compareVersions(left: string, right: string) {
  const a = versionPattern.exec(left)?.[1]?.split('.').map(BigInt);
  const b = versionPattern.exec(right)?.[1]?.split('.').map(BigInt);
  if (!a || !b) return left.localeCompare(right);
  for (const [index, part] of a.entries()) {
    const other = b[index]!;
    if (part !== other) return part > other ? 1 : -1;
  }
  return 0;
}

function validDownloadUrl(value: string) {
  const url = new URL(value);
  if (
    url.origin !== 'https://github.com' ||
    url.username ||
    url.password ||
    !url.pathname.startsWith('/Tylogi/TyloInfer/releases/download/')
  ) {
    throw new Error('Release assets must come from Tylogi/TyloInfer on GitHub');
  }
  return url;
}

function validAssetName(name: unknown): name is string {
  return (
    typeof name === 'string' &&
    /^[a-z0-9][a-z0-9._ -]*$/i.test(name) &&
    !/^tyloinfer[ ._-]+agent(?:[ ._-]|$)/i.test(name)
  );
}

export function normalizeRelease(
  release: GitHubRelease,
  platform: string,
  standalone: boolean,
): StudioRelease | null {
  const tag = releaseTag.exec(release.tag_name);
  if (!tag || release.draft || release.prerelease) return null;
  const version = tag[1] ?? tag[2]!;
  let asset: StudioReleaseAsset | null = null;
  for (const item of release.assets ?? []) {
    if (!validAssetName(item.name)) continue;
    const name = item.name.toLowerCase();
    const matches =
      (platform === 'darwin' && /(?:arm64|aarch64).*\.dmg$/.test(name)) ||
      (platform === 'win32' && name.endsWith(standalone ? '_x64-portable.zip' : '_x64-setup.exe'));
    const digest =
      typeof item.digest === 'string' && /^sha256:([a-f0-9]{64})$/i.exec(item.digest)?.[1];
    if (!matches || !digest || !Number.isSafeInteger(item.size) || item.size <= 0) continue;
    try {
      validDownloadUrl(item.browser_download_url);
    } catch {
      continue;
    }
    asset = {
      name: item.name,
      byte_size: item.size,
      sha256: digest.toLowerCase(),
      download_url: item.browser_download_url,
    };
    break;
  }
  return {
    version,
    tag: release.tag_name,
    name: release.name ?? release.tag_name,
    notes: release.body ?? '',
    published_at: release.published_at,
    page_url: `${releasesPage}/tag/${encodeURIComponent(release.tag_name)}`,
    prerelease: false,
    asset,
  };
}

async function downloadRelease(
  asset: StudioReleaseAsset,
  destination: string,
  report: (bytes: number) => void,
) {
  let url = validDownloadUrl(asset.download_url);
  const expectedDigest = asset.sha256;
  if (
    !expectedDigest ||
    !digestPattern.test(expectedDigest) ||
    !Number.isSafeInteger(asset.byte_size) ||
    asset.byte_size <= 0
  ) {
    throw new Error('Release does not publish a verified installer');
  }
  const signal = AbortSignal.timeout(60 * 60 * 1000);
  let response;
  for (let redirects = 0; ; redirects++) {
    response = await fetch(url, { redirect: 'manual', signal });
    if (![301, 302, 303, 307, 308].includes(response.status)) break;
    await response.body?.cancel();
    url = new URL(response.headers.get('location') ?? '', url);
    if (
      redirects >= 4 ||
      url.username ||
      url.password ||
      ![
        'https://github.com',
        'https://release-assets.githubusercontent.com',
        'https://objects.githubusercontent.com',
      ].includes(url.origin)
    )
      throw new Error('Untrusted release download redirect');
  }
  if (!response.ok || !response.body)
    throw new Error(`Release download failed (HTTP ${response.status})`);

  const digest = createHash('sha256');
  let bytes = 0;
  await pipeline(
    response.body as unknown as AsyncIterable<Uint8Array>,
    async function* (source) {
      for await (const chunk of source) {
        bytes += chunk.length;
        if (bytes > asset.byte_size) throw new Error('Release download size mismatch');
        digest.update(chunk);
        report(bytes);
        yield chunk;
      }
    },
    createWriteStream(destination, { flags: 'wx' }),
  );
  if (bytes !== asset.byte_size || digest.digest('hex') !== expectedDigest) {
    throw new Error('Release download failed SHA-256 or size verification');
  }
}

async function sha256(path: string) {
  const digest = createHash('sha256');
  for await (const chunk of createReadStream(path)) {
    const value: unknown = chunk as unknown;
    if (typeof value !== 'string' && !Buffer.isBuffer(value))
      throw new Error('Release file stream returned an invalid chunk');
    digest.update(value);
  }
  return digest.digest('hex');
}

async function verifyMacApp(bundle: string) {
  const { stdout } = await command('/usr/bin/plutil', [
    '-extract',
    'CFBundleIdentifier',
    'raw',
    '-o',
    '-',
    join(bundle, 'Contents/Info.plist'),
  ]);
  if (stdout.trim() !== 'com.tylogi.tyloinfer')
    throw new Error('Update bundle identifier does not match TyloInfer');
  await command('/usr/bin/codesign', ['--verify', '--deep', '--strict', bundle]);
}

async function unpackMacImage(image: string, staging: string, destination: string) {
  const mount = join(staging, 'mount');
  await mkdir(mount);
  await command('/usr/bin/hdiutil', [
    'attach',
    image,
    '-nobrowse',
    '-readonly',
    '-mountpoint',
    mount,
  ]);
  try {
    const source = join(mount, 'TyloInfer.app');
    await verifyMacApp(source);
    await command('/usr/bin/ditto', [source, destination]);
    await verifyMacApp(destination);
  } finally {
    await command('/usr/bin/hdiutil', ['detach', mount, '-force']);
  }
}

async function verifyWindowsExecutable(path: string) {
  const file = await open(path, 'r');
  try {
    const buffer = Buffer.alloc(2);
    await file.read(buffer, 0, buffer.length, 0);
    if (buffer.toString() !== 'MZ') throw new Error('Release does not contain a valid executable');
  } finally {
    await file.close();
  }
}

async function unpackWindowsPortable(archive: string, destination: string) {
  const tar = join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'tar.exe');
  const { stdout } = await command(tar, ['-tf', archive], { maxBuffer: 4096 });
  if (stdout.trim() !== 'TyloInfer.exe')
    throw new Error('Portable ZIP must contain exactly TyloInfer.exe');
  const child = spawn(tar, ['-xOf', archive, 'TyloInfer.exe'], {
    windowsHide: true,
    stdio: ['ignore', 'pipe', 'ignore'],
  });
  const results = await Promise.allSettled([
    new Promise<void>((done, fail) => {
      child.once('error', fail);
      child.once('exit', (code) => {
        if (code === 0) done();
        else fail(new Error('Could not extract TyloInfer.exe'));
      });
    }),
    pipeline(
      child.stdout,
      async function* (source: AsyncIterable<Buffer>) {
        let bytes = 0;
        for await (const chunk of source) {
          bytes += chunk.length;
          if (bytes > 2 * 1024 ** 3) throw new Error('Portable executable is too large');
          yield chunk;
        }
      },
      createWriteStream(destination, { flags: 'wx' }),
    ).catch((error) => {
      child.kill();
      throw error;
    }),
  ]);
  for (const result of results) {
    if (result.status === 'rejected') throw result.reason;
  }
  await verifyWindowsExecutable(destination);
}

async function launch(program: string, args: string[], log: number | 'ignore' = 'ignore') {
  await new Promise<void>((done, fail) => {
    const child = spawn(program, args, {
      detached: true,
      windowsHide: true,
      stdio: ['ignore', log, log],
    });
    child.once('error', fail);
    child.once('spawn', () => {
      child.unref();
      done();
    });
  });
}

// The helper runs outside the Electron bundle so it can replace that bundle after exit.
const replaceMacApp = `
set -eu
pid=$1
source=$2
target=$3
count=0
while kill -0 "$pid" 2>/dev/null; do
  count=$((count + 1))
  [ "$count" -lt 120 ] || exit 1
  sleep 1
done
work=$(/usr/bin/mktemp -d "\${target%/*}/.TyloInfer.update.XXXXXX")
if /usr/bin/ditto "$source" "$work/next.app" && /usr/bin/codesign --verify --deep --strict "$work/next.app" && /bin/mv "$target" "$work/previous.app"; then
  if ! /bin/mv "$work/next.app" "$target"; then
    /bin/mv "$work/previous.app" "$target" || exit 1
  fi
fi
/bin/rm -rf "$work"
/usr/bin/open "$target"
`;

export function studioUpdateHandlers(
  app: Pick<App, 'isPackaged' | 'getAppPath' | 'getVersion' | 'exit'>,
  dataDir: string,
  stopOwnedServer: () => void | Promise<void>,
  developmentVersion?: string,
) {
  const platform = process.platform;
  const mac = platform === 'darwin';
  const windows = platform === 'win32';
  const supported = (mac && process.arch === 'arm64') || (windows && process.arch === 'x64');
  const launcher = process.env.TYLOINFER_STUDIO_LAUNCHER ?? '';
  const standalone = windows && isAbsolute(launcher) && extname(launcher).toLowerCase() === '.exe';
  const root = join(dataDir, 'updates', standalone ? 'standalone' : '');
  const versions = join(root, 'versions');
  const preferencesPath = join(root, 'update-preferences.json');
  const releasesPath = join(root, 'releases.json');
  let progress: StudioUpdateProgress | null = null;
  let operation: Promise<unknown> = Promise.resolve();

  function queue<T>(run: () => T | Promise<T>): Promise<T> {
    const result = operation.then(run);
    operation = result.catch(() => {});
    return result;
  }

  const identity = (async () => {
    const manifest = app.isPackaged
      ? await readJson<{ studioVersion?: string; version?: string }>(
          join(app.getAppPath(), 'package.json'),
        )
      : null;
    const version =
      typeof manifest?.studioVersion === 'string' && versionPattern.test(manifest.studioVersion)
        ? manifest.studioVersion
        : `${manifest?.version ?? developmentVersion ?? app.getVersion()}+dev.local`;
    return { version, release: app.isPackaged && version === app.getVersion() };
  })();

  function versionDir(version: string) {
    if (typeof version !== 'string' || !versionPattern.test(version))
      throw new Error('Invalid release version');
    return join(versions, version);
  }

  function artifact(directory: string, release: Pick<InstalledRelease, 'asset'>) {
    if (mac) return join(directory, 'TyloInfer.app');
    if (standalone) return join(directory, 'TyloInfer.exe');
    const name = release.asset?.name;
    return windows && validAssetName(name) && /_x64-setup\.exe$/i.test(name)
      ? join(directory, name)
      : null;
  }

  async function installedVersion(version: string): Promise<InstalledStudioVersion | null> {
    const directory = versionDir(version);
    const metadata = await readJson<InstallMetadata>(join(directory, 'release.json'));
    if (!metadata || metadata.release?.version !== version) return null;
    const { release } = metadata;
    const path = artifact(directory, release);
    const info = path
      ? await lstat(path).catch((error) => {
          if (hasErrorCode(error, 'ENOENT')) return null;
          throw error;
        })
      : null;
    const ready = mac ? Boolean(info?.isDirectory()) : Boolean(info?.isFile());
    return {
      version,
      tag: release.tag,
      current: false,
      ready,
      byte_size: mac ? (release.asset?.byte_size ?? 0) : (info?.size ?? 0),
      installed_at_epoch_seconds: metadata.installed_at_epoch_seconds,
      notes: release.notes,
      prerelease: release.prerelease,
    };
  }

  async function preferences() {
    const saved = await readJson<Partial<UpdatePreferences>>(preferencesPath);
    return {
      automatic_check: saved?.automatic_check !== false,
      automatic_download: saved?.automatic_download === true,
    };
  }

  async function status(force: boolean): Promise<StudioUpdateStatus> {
    const prefs = await preferences();
    const current = await identity;
    let cache = await readJson<ReleaseCatalog>(releasesPath);
    let error: string | null = null;
    if (
      force ||
      (prefs.automatic_check && timestamp() - (cache?.checked_at_epoch_seconds ?? 0) >= 6 * 60 * 60)
    ) {
      try {
        const result = await fetch(releasesApi, {
          redirect: 'error',
          signal: AbortSignal.timeout(20_000),
          headers: { 'user-agent': `TyloInfer/${current.version}` },
        });
        if (!result.ok) throw new Error(`GitHub release check failed (HTTP ${result.status})`);
        const releases = ((await result.json()) as GitHubRelease[])
          .map((release) => normalizeRelease(release, supported ? platform : '', standalone))
          .filter((release) => release !== null)
          .sort((a, b) => compareVersions(b.version, a.version));
        cache = {
          checked_at_epoch_seconds: timestamp(),
          releases: releases.filter(
            (release, index) => index === 0 || releases[index - 1]?.version !== release.version,
          ),
        };
        await writeJson(releasesPath, cache);
      } catch (failure) {
        error = failure instanceof Error ? failure.message : String(failure);
      }
    }
    const releases = (cache?.releases ?? []).filter(
      (item) => !item.prerelease && releaseTag.test(item.tag),
    );
    const latest = releases[0] ?? null;
    const entries = await readdir(versions, { withFileTypes: true }).catch((failure) => {
      if (hasErrorCode(failure, 'ENOENT')) return [];
      throw failure;
    });
    const installed = (
      await Promise.all(
        entries
          .filter((entry) => entry.isDirectory() && versionPattern.test(entry.name))
          .map((entry) => installedVersion(entry.name)),
      )
    ).filter((item) => item !== null);
    const cached = installed.find((item) => item.version === current.version);
    const running = {
      version: current.version,
      tag: `v${current.version}`,
      current: true,
      ready: true,
      byte_size: cached?.byte_size ?? 0,
      installed_at_epoch_seconds: cached?.installed_at_epoch_seconds ?? 0,
      notes: cached?.notes ?? '',
      prerelease: !current.release,
    };
    return {
      ...prefs,
      current_version: current.version,
      current_release: current.release,
      checked_at_epoch_seconds: cache?.checked_at_epoch_seconds ?? null,
      update_available: latest !== null && compareVersions(latest.version, current.version) > 0,
      platform_supported: supported,
      releases_page: releasesPage,
      latest,
      releases,
      error,
      installed_versions: [
        running,
        ...installed
          .filter((item) => item.version !== current.version)
          .sort((a, b) => compareVersions(b.version, a.version)),
      ],
    };
  }

  async function preference(name: keyof UpdatePreferences, enabled: boolean) {
    if (typeof enabled !== 'boolean') throw new Error('Update preference must be a boolean');
    await writeJson(preferencesPath, { ...(await preferences()), [name]: enabled });
    return status(false);
  }

  async function download(tag: string): Promise<InstalledStudioVersion> {
    if (!supported || typeof tag !== 'string' || !releaseTag.test(tag))
      throw new Error('Invalid or unsupported release');
    const cache = await readJson<ReleaseCatalog>(releasesPath);
    const release = cache?.releases.find((item) => item.tag === tag && !item.prerelease);
    const asset = release?.asset;
    if (!release || !asset || !validAssetName(asset.name))
      throw new Error('This release has no verified installer for this platform');
    const directory = versionDir(release.version);
    const existing = await installedVersion(release.version);
    if (existing?.ready) return existing;

    await mkdir(versions, { recursive: true });
    const staging = await mkdtemp(join(versions, '.download-'));
    const destination = join(staging, 'prepared');
    const archive = join(staging, asset.name);
    const report = (stage: 'downloading' | 'preparing', bytes: number) => {
      progress = { tag, stage, received_bytes: bytes, total_bytes: asset.byte_size };
    };
    try {
      await mkdir(destination);
      report('downloading', 0);
      await downloadRelease(asset, archive, (bytes) => {
        report('downloading', bytes);
      });
      report('preparing', asset.byte_size);
      const path = artifact(destination, release);
      if (!path) throw new Error('Invalid installer filename');
      if (mac) await unpackMacImage(archive, staging, path);
      else if (standalone) await unpackWindowsPortable(archive, path);
      else {
        await verifyWindowsExecutable(archive);
        await rename(archive, path);
      }
      await writeJson(join(destination, 'release.json'), {
        release,
        installed_at_epoch_seconds: timestamp(),
        staged_sha256: standalone ? await sha256(path) : undefined,
      });
      await rm(directory, { recursive: true, force: true });
      await rename(destination, directory);
      const prepared = await installedVersion(release.version);
      if (!prepared?.ready) throw new Error('Prepared release is missing');
      return prepared;
    } finally {
      progress = null;
      // A failed detach can leave a live mount. Never recurse into its contents.
      if (mac) await rmdir(join(staging, 'mount')).catch(() => {});
      const contents = await readdir(staging);
      if (!contents.includes('mount')) await rm(staging, { recursive: true, force: true });
      else await rm(archive, { force: true });
    }
  }

  async function install(version: string) {
    if (!supported || !app.isPackaged)
      throw new Error('Application updates require the packaged app');
    const directory = versionDir(version);
    const metadata = await readJson<InstallMetadata>(join(directory, 'release.json'));
    if (metadata?.release?.version !== version || !(await installedVersion(version))?.ready) {
      throw new Error('Selected version has not been downloaded');
    }
    const path = artifact(directory, metadata.release);
    if (!path) throw new Error('Invalid installer filename');
    if (mac) {
      await verifyMacApp(path);
      const target = resolve(process.execPath, '../../..');
      await verifyMacApp(target);
      await access(dirname(target), 2);
      const current = await identity;
      const snapshot = versionDir(current.version);
      if (!(await installedVersion(current.version))?.ready) {
        await mkdir(snapshot, { recursive: true });
        const temporary = await mkdtemp(join(snapshot, '.snapshot-'));
        try {
          const staged = join(temporary, 'TyloInfer.app');
          await command('/usr/bin/ditto', [target, staged]);
          await verifyMacApp(staged);
          await rename(staged, join(snapshot, 'TyloInfer.app'));
          await writeJson(join(snapshot, 'release.json'), {
            release: {
              version: current.version,
              tag: `v${current.version}`,
              prerelease: !current.release,
              notes: 'Snapshot retained before an application update.',
            },
            installed_at_epoch_seconds: timestamp(),
          });
        } finally {
          await rm(temporary, { recursive: true, force: true });
        }
      }
      await stopOwnedServer();
      const log = await open(join(root, 'updater.log'), 'w');
      try {
        await launch(
          '/bin/sh',
          ['-c', replaceMacApp, 'tyloinfer-updater', String(process.pid), path, target],
          log.fd,
        );
      } finally {
        await log.close();
      }
    } else {
      await verifyWindowsExecutable(path);
      const expected = standalone ? metadata.staged_sha256 : metadata.release.asset?.sha256;
      if (
        expected &&
        (!digestPattern.test(expected) || (await sha256(path)) !== expected.toLowerCase())
      ) {
        throw new Error('Cached release SHA-256 verification failed');
      }
      await stopOwnedServer();
      if (standalone) {
        const temporary = `${launcher}.${process.pid}.partial`;
        try {
          await copyFile(path, temporary);
          await rename(temporary, launcher);
        } finally {
          await rm(temporary, { force: true });
        }
        await launch(launcher, [`/WAITPID=${process.pid}`]);
      } else await launch(path, []);
    }
    app.exit(0);
  }

  return {
    studio_update_status: ({ force }: Partial<UpdateStatusArgs> = {}) =>
      queue(() => status(force === true)),
    studio_update_progress: () => progress,
    studio_update_set_automatic: ({ enabled }: UpdatePreferenceArgs) =>
      queue(() => preference('automatic_check', enabled)),
    studio_update_set_download: ({ enabled }: UpdatePreferenceArgs) =>
      queue(() => preference('automatic_download', enabled)),
    studio_update_download: ({ tag }: DownloadVersionArgs) => queue(() => download(tag)),
    studio_update_install: ({ version }: InstalledVersionArgs) => queue(() => install(version)),
    studio_update_delete: ({ version }: InstalledVersionArgs) =>
      queue(async () => {
        if (version === (await identity).version)
          throw new Error('The running version cannot be removed');
        await rm(versionDir(version), { recursive: true, force: true });
        await rm(join(root, 'downloads', version), { recursive: true, force: true });
        return status(false);
      }),
  };
}
