import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import { Runtime } from '../../shared/inference/runtime.ts';
import { NativeHost } from '../../shared/inference/native-host.ts';
import { Engine } from '../../shared/inference/engine.ts';

const executable =
  process.env.TYLOINFER_TEST_HOST ??
  fileURLToPath(
    new URL(
      '../../../build/' +
        (process.platform === 'darwin'
          ? 'metal/tyloi-host'
          : process.platform === 'win32'
            ? 'tyloi-host.exe'
            : 'tyloi-host'),
      import.meta.url,
    ),
  );
const native = { skip: !existsSync(executable) && !process.env.TYLOINFER_TEST_HOST, timeout: 45_000 };

// One full-attention layer with a tiny vocabulary, no downloads or Python.
async function checkpoint(path: string) {
  await mkdir(path);
  const save = (file: string, value: unknown) => writeFile(join(path, file), JSON.stringify(value));
  await save('config.json', {
    model_type: 'qwen3_5',
    text_config: {
      model_type: 'qwen3_5_text',
      vocab_size: 32,
      hidden_size: 64,
      intermediate_size: 128,
      num_hidden_layers: 1,
      num_attention_heads: 1,
      num_key_value_heads: 1,
      head_dim: 64,
      rms_norm_eps: 1e-6,
      max_position_embeddings: 512,
      layer_types: ['full_attention'],
      eos_token_id: 4,
      tie_word_embeddings: false,
      attn_output_gate: true,
    },
  });
  await save('generation_config.json', { bos_token_id: 3, eos_token_id: 4, pad_token_id: 3 });
  await save('tokenizer_config.json', {
    bos_token: '<bos>',
    eos_token: '<eos>',
    pad_token: '<bos>',
    chat_template: '{{ messages[0].content }}',
    add_bos_token: false,
  });
  await save('tokenizer.json', {
    model: {
      type: 'BPE',
      vocab: {
        a: 0,
        b: 1,
        ab: 2,
        ...Object.fromEntries(Array.from({ length: 27 }, (_, i) => ['token' + (i + 5), i + 5])),
      },
      merges: [['a', 'b']],
    },
    added_tokens: ['<bos>', '<eos>'].map((content, i) => ({
      id: i + 3,
      content,
      special: true,
      single_word: false,
      lstrip: false,
      rstrip: false,
      normalized: false,
    })),
  });
  let size = 0;
  const tensors: Record<string, unknown> = {};
  function weight(name: string, ...shape: number[]) {
    const start = size;
    size += shape.reduce((a, b) => a * b) * 2;
    tensors[name + '.weight'] = { dtype: 'F16', shape, data_offsets: [start, size] };
  }
  const model = 'model.language_model.';
  weight(model + 'embed_tokens', 32, 64);
  weight('lm_head', 32, 64);
  weight(model + 'norm', 64);
  const block = model + 'layers.0.';
  for (const name of ['input_layernorm', 'post_attention_layernorm', 'self_attn.q_norm', 'self_attn.k_norm'])
    weight(block + name, 64);
  for (const key of 'qkvo') weight(block + 'self_attn.' + key + '_proj', key === 'q' ? 128 : 64, 64);
  weight(block + 'mlp.gate_proj', 128, 64);
  weight(block + 'mlp.up_proj', 128, 64);
  weight(block + 'mlp.down_proj', 64, 128);
  const header = Buffer.from(JSON.stringify(tensors));
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(header.length));
  await writeFile(join(path, 'model.safetensors'), Buffer.concat([length, header, Buffer.alloc(size)]));
}

test(
  'native runtime inspects without a worker, generates, serves snapshots and reloads',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-host-'));
    t.after(() => rm(root, { recursive: true, force: true }));
    const path = join(root, '小模型');
    await checkpoint(path);
    const runtime = await Runtime.open({
      directory: root,
      executable,
      maxRequests: 2,
      inputAdapter: {
        async prepare(_, messages) {
          return { messages, async cleanup() {} };
        },
      },
    });
    t.after(() => runtime.close());
    const model = await runtime.models.register(path);
    const metadata = await model.analysis();
    const cli = JSON.parse(
      execFileSync(executable, ['--model', path, '--inspect-model-json'], { encoding: 'utf8' }),
    );
    assert.deepEqual(metadata.tensors, cli.tensors);
    assert.ok(metadata.config);
    const machine = await runtime.hardware();
    assert.equal(machine.engines, 0);
    assert.equal(typeof machine.sample_age_ms, 'number');
    await model.load({ contextSize: 128 });
    assert.equal(runtime.models.resources().loadedModels, 1);
    const events = [];
    for await (const event of model.generate([{ role: 'user', content: 'ab' }], { maxTokens: 4, topK: 1 }))
      events.push(event.event);
    assert.equal(events.filter((name) => name === 'complete').length, 1);
    assert.equal(events.at(-1), 'usage');
    await sleep(550);
    const first = (await model.status()).runtime;
    assert.ok(first.sequence >= 1);
    assert.equal(first.instance_id, first.activity.instance_id);
    await model.unload();
    assert.equal(runtime.models.resources().loadedModels, 0);
    assert.equal((await runtime.hardware()).engines, 0);
    await model.load();
    await sleep(550);
    assert.notEqual((await model.status()).runtime.instance_id, first.instance_id);
  },
);

test(
  'native host isolates cancellation, failed loads, budget conflicts and worker exit',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-host-'));
    t.after(() => rm(root, { recursive: true, force: true }));
    const path = join(root, 'tiny');
    await checkpoint(path);
    const host = new NativeHost();
    await host.start(executable);
    t.after(() => host.close());
    const summary = await host.request('model.inspect', { path, companions: [] });
    assert.ok(summary.tensor_count > 1);
    assert.equal(summary.tensors, undefined);
    const page = await host.request('model.inspect', { path, companions: [], offset: 1, limit: 2 });
    assert.equal(Object.keys(page.tensors).length, 2);
    const worker = (model: string, file = path, bytes = 60) =>
      new Engine({
        command: executable,
        args: ['--model', file, '--model-name', model, '--ctx-size', '128'],
        managed: { host, model, bytes, budget: 100, maxModels: 2 },
        controlTimeoutMs: 3000,
        startupTimeoutMs: 15000,
      });
    await assert.rejects(worker('bad', join(root, 'missing')).start(), { code: 'runtime_start_failed' });
    const other = worker('other');
    const engine = worker('first');
    await Promise.all([engine.start(), assert.rejects(other.start(), { code: 'model_memory_budget' })]);
    assert.equal((await host.hardware()).engines, 1);
    const controller = new AbortController();
    const params = {
      input: { messages: [{ role: 'user', content: 'ab' }] },
      stream: true,
      sampling: { max_new_tokens: 64, top_k: 1 },
    };
    const successful = Array.fromAsync(engine.stream('generate', params));
    const pending = engine.stream('generate', params, controller.signal).next();
    controller.abort();
    await assert.rejects(pending, { code: 'cancelled' });
    assert.equal((await successful).filter((frame) => frame.event === 'complete').length, 1);
    assert.equal((await engine.request('health')).model, 'first');
    const second = worker('second', path, 40);
    await second.start();
    process.kill(engine.pid!, 'SIGKILL');
    await engine.finished;
    assert.equal((await second.request('health')).model, 'second');
    const oldHost = host.pid!;
    process.kill(oldHost, 'SIGKILL');
    await second.finished;
    assert.equal(second.alive, false);
    assert.equal((await host.hardware()).engines, 0);
    assert.notEqual(host.pid, oldHost);
    const restarted = worker('second');
    await restarted.start();
    await restarted.close();
    assert.equal((await host.hardware()).engines, 0);
  },
);
