import assert from 'node:assert/strict';
import { mkdir, mkdtemp, realpath, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { launchOptions } from '../../inference/models/launch.ts';

const model = { id: 'sample', name: 'sample', source: 'local' as const, bytes: 0 };
await test('Metal and CUDA use a bundled tokenizer only when present in a safetensors directory', async (t) => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'tylo-resources-')));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(join(root, 'lib'));
  const library = join(root, 'lib', 'mlx.metallib');
  await writeFile(library, '');
  const tq = { ...model, path: 'sample.tq' };
  const metal = await launchOptions(tq, join(root, 'tyloi-metal'));
  assert.deepEqual(metal.arguments, []);
  if (!process.env.TYLOINFER_MLX_METALLIB)
    assert.equal(metal.environment?.TYLOINFER_MLX_METALLIB, library);
  assert.deepEqual(await launchOptions(tq, 'tyloi-cuda'), { arguments: [], environment: {} });
  const directory = { ...model, path: root, format: 'safetensors' as const };
  assert.deepEqual((await launchOptions(directory, 'tyloi-cuda')).arguments, []);
  const tokenizer = join(root, 'tokenizer.gguf');
  await writeFile(tokenizer, '');
  assert.deepEqual((await launchOptions(directory, 'tyloi-cuda')).arguments, [
    '--tokenizer',
    tokenizer,
  ]);
});

await test('GGUF files and parts leave tokenizer selection to the engine', async () => {
  for (const path of ['sample.gguf', 'sample-00001-of-00002.gguf', 'sample.gguf.part-1-of-2']) {
    const gguf = { ...model, path, format: 'gguf' as const };
    assert.deepEqual((await launchOptions(gguf, 'tyloi-cuda')).arguments, [], path);
  }
});
