import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, mkdir, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { normalizeRelease, studioUpdateHandlers } from './updates.mts';

const downloads = 'https://github.com/Tylogi/TyloInfer/releases/download/v0.2.0/';
const checksum = 'a'.repeat(64);
const asset = (name: string, url = downloads + name) => ({
  name, browser_download_url: url, size: 1024, digest: `sha256:${checksum}`,
});

test('the catalog only offers verified assets for the selected Studio package', () => {
  const installer = 'TyloInfer_0.2.0_x64-setup.exe';
  const portable = 'TyloInfer_0.2.0_x64-portable.zip';
  const dmg = 'TyloInfer_0.2.0_arm64.dmg';
  const release = { tag_name: 'v0.2.0', assets: [
    asset('TyloInfer-Agent_0.2.0_x64-setup.exe'),
    asset(installer, 'https://example.com/' + installer),
    asset(installer), asset(portable), asset(dmg),
  ] };
  assert.equal(normalizeRelease(release, 'win32', false)?.asset?.name, installer);
  assert.equal(normalizeRelease(release, 'win32', true)?.asset?.name, portable);
  assert.equal(normalizeRelease(release, 'darwin', false)?.asset?.sha256, checksum);
  assert.equal(normalizeRelease(release, 'linux', false)?.asset, null);
  assert.equal(normalizeRelease({ ...release, prerelease: true }, 'win32', false), null);
  assert.equal(normalizeRelease({ ...release, tag_name: 'agent-v0.2.0' }, 'win32', false), null);
});

test('existing update preferences and catalog are reused without fetching', async t => {
  const localData = await mkdtemp(join(tmpdir(), 'tyloinfer-studio-updates-'));
  t.after(() => rm(localData, { recursive: true, force: true }));
  const oldLocalData = process.env.LOCALAPPDATA;
  const oldLauncher = process.env.TYLOINFER_STUDIO_LAUNCHER;
  process.env.LOCALAPPDATA = localData;
  delete process.env.TYLOINFER_STUDIO_LAUNCHER;
  t.after(() => {
    if (oldLocalData === undefined) delete process.env.LOCALAPPDATA;
    else process.env.LOCALAPPDATA = oldLocalData;
    if (oldLauncher !== undefined) process.env.TYLOINFER_STUDIO_LAUNCHER = oldLauncher;
  });
  const root = join(localData, 'com.tylogi.tyloinfer', 'updates');
  await mkdir(root, { recursive: true });
  await writeFile(join(root, 'update-preferences.json'), JSON.stringify({ automatic_check: false, automatic_download: true }));
  await writeFile(join(root, 'releases.json'), JSON.stringify({ checked_at_epoch_seconds: 1, releases: [
    normalizeRelease({ tag_name: 'v0.2.0', assets: [] }, '', false),
  ] }));
  const fetch = t.mock.method(globalThis, 'fetch', () => { throw new Error('Unexpected network call'); });
  const handlers = studioUpdateHandlers({ isPackaged: false, getPath: () => localData, getAppPath: () => localData, getVersion: () => '0.1.0', exit: () => {} }, () => {}, '0.1.0');
  const status = await handlers.studio_update_status();
  assert.equal(status.automatic_check, false);
  assert.equal(status.automatic_download, true);
  assert.equal(status.latest?.tag, 'v0.2.0');
  assert.equal(status.installed_versions[0]?.current, true);
  assert.equal(fetch.mock.callCount(), 0);
  await assert.rejects(handlers.studio_update_delete({ version: '../updates' }), /Invalid release version/);
  await assert.rejects(handlers.studio_update_delete({ version: status.current_version }), /running version/);
});

test('only verified Windows downloads are published and cached bytes are checked again before install', async t => {
  const localData = await mkdtemp(join(tmpdir(), 'tyloinfer-studio-download-'));
  t.after(() => rm(localData, { recursive: true, force: true }));
  const oldLocalData = process.env.LOCALAPPDATA;
  const oldLauncher = process.env.TYLOINFER_STUDIO_LAUNCHER;
  process.env.LOCALAPPDATA = localData;
  delete process.env.TYLOINFER_STUDIO_LAUNCHER;
  t.after(() => {
    if (oldLocalData === undefined) delete process.env.LOCALAPPDATA;
    else process.env.LOCALAPPDATA = oldLocalData;
    if (oldLauncher !== undefined) process.env.TYLOINFER_STUDIO_LAUNCHER = oldLauncher;
  });
  t.mock.property(process, 'platform', 'win32');
  t.mock.property(process, 'arch', 'x64');
  const root = join(localData, 'com.tylogi.tyloinfer', 'updates');
  const versions = join(root, 'versions');
  const name = 'TyloInfer_0.2.0_x64-setup.exe';
  const bytes = Buffer.alloc(1024);
  bytes.write('MZ');
  const sha256 = createHash('sha256').update(bytes).digest('hex');
  const release = normalizeRelease({ tag_name: 'v0.2.0', assets: [asset(name)] }, 'win32', false);
  assert.ok(release?.asset);
  await mkdir(root, { recursive: true });
  await writeFile(join(localData, 'package.json'), JSON.stringify({ studioVersion: '0.1.0' }));
  const stopOwnedServer = t.mock.fn();
  const handlers = studioUpdateHandlers({
    isPackaged: true, getVersion: () => '0.1.0', getAppPath: () => localData,
    getPath: () => localData, exit: () => {},
  }, stopOwnedServer);
  t.mock.method(globalThis, 'fetch', () => new Response(bytes));

  const catalog = join(root, 'releases.json');
  await writeFile(catalog, JSON.stringify({ releases: [release] }));
  await assert.rejects(handlers.studio_update_download({ tag: release.tag }), /SHA-256/);
  assert.deepEqual(await readdir(versions), []);

  release.asset.sha256 = sha256;
  await writeFile(catalog, JSON.stringify({ releases: [release] }));
  assert.equal((await handlers.studio_update_download({ tag: release.tag })).ready, true);
  assert.deepEqual(await readdir(versions), [release.version]);
  const executable = join(versions, release.version, name);
  assert.deepEqual(await readFile(executable), bytes);
  bytes[2] = 1;
  await writeFile(executable, bytes);
  await assert.rejects(handlers.studio_update_install({ version: release.version }), /Cached release SHA-256/);
  assert.equal(stopOwnedServer.mock.callCount(), 0);
});
