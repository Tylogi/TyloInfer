import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { HostRpcClient } from '../rpc/client.ts';
import { InferenceSession, Tensor } from 'onnxruntime-node';
import { Token2Wav } from '../token2wav.ts';

void test('Token2Wav decodes the reference through the host and cleans up temporary graphs', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'tylo-token2wav-'));
  const assets = join(root, 'assets', 'token2wav');
  await mkdir(assets, { recursive: true });
  const sources: string[] = [];
  const graphSources: string[] = [];
  let runs = 0;
  t.mock.method(InferenceSession, 'create', (source: string) => {
    assert.equal(dirname(source), assets);
    sources.push(source);
    if (source.includes('.onnx.')) {
      graphSources.push(source);
      assert.equal(existsSync(source), true);
    }
    return Promise.resolve({
      run() {
        runs += 1;
        if (runs === 1)
          return {
            logmel: new Tensor('float32', new Float32Array(160), [1, 80, 2]),
            fbank: new Tensor('float32', new Float32Array(160), [1, 80, 2]),
            prompt: new Tensor('float32', new Float32Array(160), [1, 80, 2]),
          };
        if (runs === 2) return { indices: new Tensor('int32', Int32Array.of(1, 2), [1, 2]) };
        return { output: new Tensor('float32', new Float32Array(4), [1, 4]) };
      },
      release() {},
    });
  });
  try {
    const encoded = Buffer.from('encoded reference audio');
    await writeFile(join(root, 'assets', 'system_ref_audio.wav'), encoded);
    const host = new HostRpcClient();
    const pcm = new Float32Array(1600).fill(0.25);
    t.mock.method(host, 'decodeAudio', (request: unknown) => {
      assert.deepEqual(request, { instanceId: 'fixture', data: encoded });
      return Promise.resolve({ pcmF32: new Uint8Array(pcm.buffer) });
    });
    const wav = new Token2Wav(host, 'fixture', root);
    assert.deepEqual(await wav.prepare(), pcm);
    assert.deepEqual(sources.slice(1, 3), [
      join(assets, 'speech_tokenizer_v2_25hz.onnx'),
      join(assets, 'campplus.onnx'),
    ]);
    assert.equal(graphSources.length, 4);
    for (const source of graphSources) assert.equal(existsSync(source), false);
    assert.deepEqual(
      (await readdir(assets)).filter((name) => name.includes('.onnx.')),
      [],
    );
    await wav.close();
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
