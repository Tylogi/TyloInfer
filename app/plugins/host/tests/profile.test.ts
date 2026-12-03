import assert from 'node:assert/strict';
import test from 'node:test';
import { copyFile, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { startHost } from '../../../electron/agent/host.mts';
import { DirectoryLock } from '../../../shared/inference/db/lock.ts';

test('official DSH boots with the engine plugin and releases the catalog on exit', { timeout: 45000 }, async () => {
  const app = resolve(import.meta.dirname, '../../..');
  const directory = await mkdtemp(join(tmpdir(), 'tylo-dsh-profile-'));
  const home = join(directory, 'home');
  const data = join(directory, 'data');
  let host: ReturnType<typeof startHost> | undefined;
  try {
    const manifest = JSON.parse(await readFile(join(app, 'package.json'), 'utf8'));
    const dependencies = Object.fromEntries(['@deepseek-ai/dsh', '@deepseek-ai/dsh-app-boot', '@deepseek-ai/dsh-base', '@deepseek-ai/dsh-web-app'].map(name => [name, manifest.dependencies[name]]));
    dependencies['@tyloinfer/dsh-plugin'] = manifest.version;
    await writeFile(join(directory, 'package.json'), JSON.stringify({ type: 'module', dependencies }));
    for (const name of Object.keys(dependencies)) {
      const link = join(directory, 'node_modules', name);
      await mkdir(dirname(link), { recursive: true });
      await symlink(name === '@tyloinfer/dsh-plugin' ? join(app, 'plugins/dist/dsh') : join(app, 'node_modules', name), link, 'junction');
    }
    await copyFile(process.execPath, join(directory, process.platform === 'win32' ? 'node.exe' : 'node'));
    await copyFile(join(app, 'dist/electron/agent/boot.mjs'), join(directory, 'boot.mjs'));
    host = startHost(directory, home, directory, { ...process.env, TYLOINFER_DATA_DIR: data });
    const ready = await host.ready;
    assert.equal((await fetch(new URL('/tyloinfer/status', ready.url))).status, 401);
    const login = await fetch(ready.url, { redirect: 'manual' });
    const cookie = login.headers.getSetCookie().map(value => value.split(';')[0]).join('; ');
    assert.ok(cookie, 'the DSH launch token must create an authenticated browser session');
    const response = await fetch(new URL('/tyloinfer/status', ready.url), { headers: { cookie } });
    assert.equal(response.status, 200);
    const status = await response.json();
    assert.equal(status.provider, 'tyloinfer-engine');
    assert.equal(status.core.connected, true);
    assert.ok(status.entries.some((entry: any) => entry.id === 'tyloinfer-host' && entry.active));
    assert.throws(() => new DirectoryLock(data), { code: 'data_directory_locked' });
    await host.stop();
    new DirectoryLock(data).release();
    const lock = new DirectoryLock(data);
    try {
      host = startHost(directory, home, directory, { ...process.env, TYLOINFER_DATA_DIR: data });
      await assert.rejects(host.ready, /stopped before it became ready/);
      await host.stop();
      assert.match(await readFile(join(home, 'agent-startup.log'), 'utf8'), /engine plugin did not start/);
    } finally { lock.release(); }
  } catch (error) {
    const log = await readFile(join(home, 'agent-startup.log'), 'utf8').catch(() => '');
    throw new Error(`${String(error)}\n${log.replace(/token=[^\s"&]+/g, 'token=[redacted]')}`, { cause: error });
  } finally {
    await host?.stop();
    await rm(directory, { recursive: true, force: true });
  }
});
