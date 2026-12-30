import { fixtureReads } from './fixtures/model-reads.ts';
import { itemAt } from './itemAt.ts';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { Optimizations } from '../../inference/models/optimizations.ts';

void test('optimization updates verify release assets and preserve disabled packages on success and failure', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'tylo-optimization-'));
  let busy = false;
  const packages = new Optimizations(
    {
      roots: [],
      executable: process.execPath,
      rpc: {
        ...fixtureReads(),
        getHardware: () => Promise.resolve({ backend: 'cuda', pluginAbi: 1, cudaRuntimeMajor: 12 }),
      },
      runtimeEnvironment: { TYLOINFER_PLUGIN_DIR: root },
    },
    () => busy,
  );
  t.after(async () => {
    await packages.close();
    await rm(root, { recursive: true, force: true });
  });

  const library = 'tyloinfer-opt-qwen4' + (process.platform === 'win32' ? '.dll' : '.so');
  const destination = join(root, 'cuda', 'qwen4', library);
  const item = {
    schema: 1,
    id: 'qwen4',
    version: '1',
    library,
    backend: 'cuda',
    abi: 1,
    cuda_runtime_major: 12,
    platform: process.platform === 'win32' ? 'Windows' : 'Linux',
    architecture: process.arch === 'arm64' ? 'aarch64' : 'x86_64',
    files: [library, 'LICENSE'].map((name) => ({
      name,
      size: name.length,
      sha256: createHash('sha256').update(name).digest('hex'),
      url: 'https://github.com/Tylogi/TyloInfer/releases/download/v1/' + name,
    })),
  };
  t.mock.method(globalThis, 'fetch', (url: string) => {
    if (url.endsWith('optimization-packages.json'))
      return Promise.resolve(Response.json({ schema: 1, packages: [item] }));
    const file = item.files.find((entry) => entry.url === url);
    assert.ok(file);
    return Promise.resolve(new Response(file.name));
  });
  async function install() {
    const job = packages.install(item.id, item.version);
    for (let attempt = 0; attempt < 200 && packages.status(job.id).status === 'running'; attempt++)
      await delay(10);
    return packages.status(job.id).status;
  }

  assert.equal((await packages.list(true)).data[0]?.available_version, '1');
  busy = true;
  assert.throws(() => packages.install('qwen4', '1'), /unload models/);
  busy = false;
  const unrelated = Promise.withResolvers<void>();
  const reportOther = packages.trackWorker(unrelated.promise);
  const pending = (await packages.list(false)).data[0]!;
  assert.equal(pending.loaded, false);
  assert.equal(pending.busy, true);
  assert.throws(() => packages.install(item.id, item.version), { code: 'optimization_busy' });
  reportOther(['dflash2']);
  assert.equal((await packages.list(false)).data[0]?.busy, false);
  assert.equal(await install(), 'succeeded');
  const first = Promise.withResolvers<void>(),
    second = Promise.withResolvers<void>();
  const reportFirst = packages.trackWorker(first.promise);
  reportFirst(['qwen4']);
  packages.trackWorker(second.promise)(['qwen4']);
  first.resolve();
  await first.promise;
  assert.equal((await packages.list(false)).data[0]?.loaded, true);
  assert.throws(() => packages.install(item.id, item.version), { code: 'optimization_busy' });
  second.resolve();
  await second.promise;
  reportFirst(['qwen4']); // A late health reply cannot resurrect an exited instance.
  assert.equal((await packages.list(false)).data[0]?.busy, false);
  unrelated.resolve();
  packages.configure(item.id, false);
  item.version = '2';
  await packages.list(true);
  assert.equal(await install(), 'succeeded');
  assert.equal((await packages.list(false)).data[0]?.enabled, false);
  item.version = '3';
  itemAt(item.files, 0).sha256 = '0'.repeat(64);
  await packages.list(true);
  assert.equal(await install(), 'failed');
  assert.equal(await readFile(destination, 'utf8'), library);
  const current = (await packages.list(false)).data[0];
  assert.equal(current?.installed_version, '2');
  assert.equal(current?.enabled, false);
  const extra = join(root, 'cuda', 'qwen4', 'notes.txt');
  await writeFile(extra, 'user file');
  itemAt(item.files, 0).sha256 = createHash('sha256').update(library).digest('hex');
  await packages.list(true);
  assert.equal(await install(), 'failed');
  assert.equal(await readFile(extra, 'utf8'), 'user file');
  itemAt(item.files, 0).url = 'https://example.org/untrusted';
  assert.equal((await packages.list(true)).catalog_error, 'Catalog unavailable');
});
