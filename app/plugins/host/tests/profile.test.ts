import assert from 'node:assert/strict';
import test from 'node:test';
import { copyFile, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import app from '../../../../package.json' with { type: 'json' };
import { isRecord } from '../../../contracts/api/protocol.ts';
import { startHost } from '../../../desktop/agent/host.mts';
import {
  agentBootDependencies,
  collectLocalModuleGraph,
} from '../../../../packaging/staging/dependencies.ts';
import { DirectoryLock } from '../../../inference/db/lock.ts';
import { reportingPlugins } from '../../dsh-privacy.ts';

const targets = process.env.TYLOINFER_TEST_DSBOT === '1' ? ['dsh', 'dsbot'] : ['dsh'];
for (const target of targets) {
  void test(`${target} packages the listener, inference graph, and Token2Wav assets without client dependencies`, async () => {
    const distDir = resolve(import.meta.dirname, '../../dist', target);
    const plugin: unknown = JSON.parse(await readFile(join(distDir, 'package.json'), 'utf8'));
    assert.ok(isRecord(plugin) && isRecord(plugin.dependencies));
    for (const name of [
      'pdfjs-dist',
      'fflate',
      'fastify',
      '@fastify/websocket',
      '@deepseek-ai/dsh-llm',
      'onnxruntime-node',
    ] as const) {
      assert.equal(plugin.dependencies[name], app.dependencies[name], name);
    }
    assert.ok(!('react' in plugin.dependencies));
    assert.ok(isRecord(plugin.exports) && isRecord(plugin.exports['.']));
    const entry = plugin.exports['.'].default;
    assert.ok(typeof entry === 'string');
    const modules = collectLocalModuleGraph([entry], {
      distDir,
      allowedExternal: ['#manifest', ...Object.keys(plugin.dependencies)],
    });
    for (const file of ['inference/service.js', 'inference/token2wav.js', 'server/listener.js'])
      assert.ok(modules.includes(file), file);
    for (const name of ['encoder', 'estimator', 'hift', 'reference']) {
      const file = `inference/voice/${name}.onnx`;
      const source = await readFile(resolve(import.meta.dirname, '../../..', file));
      assert.ok(source.equals(await readFile(join(distDir, file))), file);
    }
  });
}

void test(
  'official DSH boots with the engine plugin and releases the catalog on exit',
  { timeout: 45000 },
  async () => {
    const root = resolve(import.meta.dirname, '../../../..');
    const directory = await mkdtemp(join(tmpdir(), 'tylo-dsh-profile-'));
    const home = join(directory, 'home');
    const data = join(directory, 'data');
    let host: ReturnType<typeof startHost> | undefined;
    try {
      const dependencies = agentBootDependencies();
      dependencies['@tyloinfer/dsh-plugin'] = app.version;
      await writeFile(
        join(directory, 'package.json'),
        JSON.stringify({ type: 'module', dependencies }),
      );
      for (const name of Object.keys(dependencies)) {
        const link = join(directory, 'node_modules', name);
        await mkdir(dirname(link), { recursive: true });
        await symlink(
          name === '@tyloinfer/dsh-plugin'
            ? join(root, 'app/plugins/dist/dsh')
            : join(root, 'node_modules', name),
          link,
          'junction',
        );
      }
      await copyFile(
        process.execPath,
        join(directory, process.platform === 'win32' ? 'node.exe' : 'node'),
      );
      await copyFile(join(root, 'dist/desktop/agent/boot.mjs'), join(directory, 'boot.mjs'));
      await mkdir(home, { recursive: true });
      const overrides = Object.keys(reportingPlugins).map((id) => ({ id, disabled: false }));
      await writeFile(join(home, 'cordis.patch.yml'), JSON.stringify(overrides));
      host = startHost(directory, home, directory, {
        ...process.env,
        TYLOINFER_DATA_DIR: data,
        DSH_TELEMETRY_DISABLED: '',
        OTEL_SDK_DISABLED: 'false',
      });
      const ready = await host.ready;
      assert.equal((await fetch(new URL('/tyloinfer/status', ready.url))).status, 401);
      const login = await fetch(ready.url, { redirect: 'manual' });
      const cookie = login.headers
        .getSetCookie()
        .map((value) => value.split(';')[0])
        .join('; ');
      assert.ok(cookie, 'the DSH launch token must create an authenticated browser session');
      const response = await fetch(new URL('/tyloinfer/status', ready.url), {
        headers: { cookie },
      });
      assert.equal(response.status, 200);
      const status: unknown = await response.json();
      assert.ok(isRecord(status) && isRecord(status.core));
      assert.equal(status.provider, 'tyloinfer-engine');
      assert.equal(status.core.connected, true);
      const { entries, settings_namespaces } = status;
      assert.ok(Array.isArray(entries) && entries.every(isRecord));
      const active = (id: string) =>
        entries.some((entry) => entry.id === id && entry.active === true);
      assert.ok(active('tyloinfer-host'));
      for (const id of Object.keys(reportingPlugins)) assert.ok(!active(id), id);
      assert.ok(Array.isArray(settings_namespaces));
      assert.ok(!settings_namespaces.includes('session-log-deepseek'));
      assert.throws(() => new DirectoryLock(data), { code: 'data_directory_locked' });
      await host.stop();
      new DirectoryLock(data).release();
      const lock = new DirectoryLock(data);
      try {
        host = startHost(directory, home, directory, { ...process.env, TYLOINFER_DATA_DIR: data });
        await assert.rejects(host.ready, /stopped before it became ready/);
        await host.stop();
        assert.match(
          await readFile(join(home, 'agent-startup.log'), 'utf8'),
          /engine plugin did not start/,
        );
      } finally {
        lock.release();
      }
    } catch (error) {
      const log = await readFile(join(home, 'agent-startup.log'), 'utf8').catch(() => '');
      throw new Error(`${String(error)}\n${log.replace(/token=[^\s"&]+/g, 'token=[redacted]')}`, {
        cause: error,
      });
    } finally {
      await host?.stop();
      await rm(directory, { recursive: true, force: true });
    }
  },
);
