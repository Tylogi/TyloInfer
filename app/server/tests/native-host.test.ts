import assert from 'node:assert/strict';
import { execFile, execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { Api } from '../api/server.ts';
import { Sessions } from '../sessions/sessions.ts';
import { executable, native } from './fixtures/native-host.ts';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import { Runtime } from '../../shared/inference/runtime.ts';
import { NativeHost } from '../../shared/inference/native-host.ts';
import { Engine } from '../../shared/inference/engine.ts';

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
        'Ċ': 5, // Byte-level BPE newline.
        ...Object.fromEntries(Array.from({ length: 26 }, (_, i) => ['token' + (i + 6), i + 6])),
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
    let runtime: Runtime | undefined;
    t.after(async () => {
      try { await runtime?.close(); }
      finally { await rm(root, { recursive: true, force: true }); }
    });
    const path = join(root, '小模型');
    await checkpoint(path);
    runtime = await Runtime.open({
      directory: root,
      executable,
      maxRequests: 2,
    });
    const model = await runtime.models.register(path);
    const metadata = await runtime.models.inspect(model.record);
    const cli = JSON.parse(
      execFileSync(executable, ['--model', path, '--inspect-model-json'], { encoding: 'utf8' }),
    );
    assert.deepEqual(metadata.tensors, cli.tensors);
    assert.ok(metadata.config);
    const analysis = await model.analysis();
    const tensors = analysis.tensors as Record<string, { parameters: number }>;
    assert.equal(tensors['model.block.0.attention.query.weight']?.parameters, 128 * 64);
    assert.equal((analysis.graph as { topology: { text_layers: number } }).topology.text_layers, 1);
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
    const adapter = runtime.models.options.inputAdapter!;
    assert.equal(await adapter.decode!(model.record, [3, 2, 0, 4]), '<bos>aba<eos>');
    await assert.rejects(adapter.decode!(model.record, [32]), { code: 'cache_decode_failed' });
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
    const host = new NativeHost();
    t.after(async () => {
      try { await host.close(); }
      finally { await rm(root, { recursive: true, force: true }); }
    });
    const path = join(root, 'tiny');
    await checkpoint(path);
    await host.start(executable);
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

test('live acceptance checks the Server and unloads only the model it started', native, async t => {
  const directory = await mkdtemp(join(tmpdir(), 'tylo-live-'));
  let runtime: Runtime | undefined;
  let api: Api | undefined;
  t.after(async () => {
    try { await api?.close(); }
    finally {
      try { await runtime?.close(); }
      finally { await rm(directory, { recursive: true, force: true }); }
    }
  });
  const path = join(directory, 'tiny');
  await checkpoint(path);
  runtime = await Runtime.open({ directory, executable });
  const model = await runtime.models.register(path);
  const { database, models, media, downloads, hub } = runtime;
  api = new Api({ database, models, media, downloads, hub, sessions: new Sessions(database, media) });
  const { port } = await api.listen('127.0.0.1', 0);
  const script = fileURLToPath(new URL('../../../bench/live_api_test.mjs', import.meta.url));
  const args = [script, '--url', 'http://127.0.0.1:' + port, '--model', model.id, '--load',
    '--backend', process.platform === 'darwin' ? 'metal' : 'cuda', '--output-tokens', '5',
    '--requirements', '{"contextSize":512}'];
  for (const preloaded of [false, true]) {
    if (preloaded) await model.load();
    const { stdout } = await promisify(execFile)(process.execPath, args);
    const report = JSON.parse(stdout);
    assert.equal(report.status, 'pass');
    const passed = report.checks.filter((item: { status: string }) => item.status === 'pass')
      .map((item: { check: string }) => item.check);
    for (const name of ['chat_cold', 'chat_warm_sse', 'agent_anthropic_sse']) assert.ok(passed.includes(name));
    assert.equal(passed.includes('model_unload'), !preloaded);
    assert.equal(model.describe().state, preloaded ? 'loaded' : 'unloaded');
  }
});
