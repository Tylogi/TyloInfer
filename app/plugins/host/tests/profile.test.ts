import assert from 'node:assert/strict';
import test from 'node:test';
import { readFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import app from '../../../../package.json' with { type: 'json' };
import { isRecord } from '../../../shared/contracts/api/protocol.ts';
void test(`DSH packages server dependencies and Token2Wav assets without client dependencies`, async () => {
  const distDir = resolve(import.meta.dirname, '../../dist/dsh');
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
  assert.deepEqual(plugin.peerDependencies, { react: app.dependencies.react });
  for (const name of ['encoder', 'estimator', 'hift', 'reference']) {
    const source = await readFile(
      resolve(import.meta.dirname, `../../../shared/inference/voice/${name}.onnx`),
    );
    assert.ok(source.equals(await readFile(join(distDir, `lib/voice/${name}.onnx`))), name);
  }
});
