import assert from 'node:assert/strict';
import { execFile, execFileSync, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { Api } from '../api/server.ts';
import { Sessions } from '../sessions/sessions.ts';
import { executable, native } from './fixtures/native-host.ts';
import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test, { type TestContext } from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import { InferenceService } from '../../shared/inference/service.ts';
import { NativeHost } from '../../shared/inference/native-host.ts';
import { Engine } from '../../shared/inference/engine.ts';

// One full-attention layer with a tiny vocabulary, no downloads or Python.
async function checkpoint(path: string, videoModel?: 'qwen4' | 'qwen3_5') {
  const architecture = videoModel ?? 'qwen3_5';
  const video = !!videoModel;
  const vocabSize = video ? 36 : 32;
  await mkdir(path);
  const save = (file: string, value: unknown) => writeFile(join(path, file), JSON.stringify(value));
  await save('config.json', {
    model_type: architecture,
    ...(video && {
      image_token_id: 32, video_token_id: 33, vision_start_token_id: 34, vision_end_token_id: 35,
      vision_config: {
        hidden_size: 64, intermediate_size: 128, depth: 1, num_heads: 1,
        patch_size: 16, temporal_patch_size: 2, spatial_merge_size: 2,
        out_hidden_size: 64, num_position_embeddings: 256,
      },
    }),
    text_config: {
      model_type: architecture + '_text',
      vocab_size: vocabSize,
      ...(video && { rope_parameters: { mrope_section: [12, 10, 10], mrope_interleaved: true } }),
      ...(architecture === 'qwen4' && {
        full_attention_interval: 1, hc_count: 1, hc_lowrank: 8,
        linear_num_key_heads: 1, linear_num_value_heads: 1, linear_key_head_dim: 64,
        linear_value_head_dim: 64, linear_conv_kernel_dim: 4,
        indexer_n_heads: 1, indexer_head_dim: 64, indexer_compress_ratio: 4, indexer_budget: 2048,
        indexer_kv_heads: 1, ple_conv_kernel_size: 4, ngram_size: 2, heads_per_ngram: 1,
        split_ngram_parts: 1, ngram_vocab_size_base: 32, ple_embed_dim: 64,
      }),
      hidden_size: 64,
      intermediate_size: 128,
      num_hidden_layers: 1,
      num_attention_heads: 1,
      num_key_value_heads: 1,
      head_dim: 64,
      rms_norm_eps: 1e-6,
      max_position_embeddings: video ? 2048 : 512,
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
    // Keep the fixture's "ab" merge from crossing a video conversation turn.
    chat_template: video
      ? '{% for m in messages %}{{ m.content }}.{% endfor %}'
      : '{% for m in messages %}{{ m.content }}{% endfor %}',
    add_bos_token: false,
  });
  const markers = video ? ['<|image_pad|>', '<|video_pad|>', '<|vision_start|>', '<|vision_end|>'] : [];
  await save('tokenizer.json', {
    model: {
      type: 'BPE',
      vocab: {
        a: 0,
        b: 1,
        ab: 2,
        'Ċ': 5, // Byte-level BPE newline.
        ...Object.fromEntries(Array.from({ length: 26 }, (_, i) => ['<>.0123456789Ġsecond'[i] ?? 'token' + (i + 6), i + 6])),
      },
      merges: [['a', 'b']],
    },
    added_tokens: ['<bos>', '<eos>', ...markers].map((content, i) => ({
      id: i < 2 ? i + 3 : i + 30,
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
    tensors[name.endsWith('.bias') ? name : name + '.weight'] = { dtype: 'F16', shape, data_offsets: [start, size] };
  }
  const model = 'model.language_model.';
  weight(model + 'embed_tokens', vocabSize, 64);
  weight('lm_head', vocabSize, 64);
  weight(model + 'norm', 64);
  const block = model + 'layers.0.';
  for (const name of ['input_layernorm', 'post_attention_layernorm', 'self_attn.q_norm', 'self_attn.k_norm'])
    weight(block + name, 64);
  for (const key of 'qkvo') weight(block + 'self_attn.' + key + '_proj', key === 'q' ? 128 : 64, 64);
  weight(block + 'mlp.gate_proj', 128, 64);
  weight(block + 'mlp.up_proj', 128, 64);
  weight(block + 'mlp.down_proj', 64, 128);
  if (architecture === 'qwen4') {
    weight(block + 'self_attn.indexer.q_layernorm', 64);
    weight(block + 'self_attn.indexer.k_layernorm', 64);
    weight(block + 'self_attn.indexer.index_qk_proj', 128, 64);
  }
  if (video) {
    function visual(name: string, output: number, ...shape: number[]) {
      weight('model.visual.' + name, output, ...shape);
      weight('model.visual.' + name + '.bias', output);
    }
    visual('patch_embed.proj', 64, 3, 2, 16, 16);
    weight('model.visual.pos_embed', 256, 64);
    for (const name of ['blocks.0.norm1', 'blocks.0.norm2', 'merger.norm']) visual(name, 64);
    visual('blocks.0.attn.qkv', 192, 64);
    visual('blocks.0.attn.proj', 64, 64);
    visual('blocks.0.mlp.linear_fc1', 128, 64);
    visual('blocks.0.mlp.linear_fc2', 64, 128);
    visual('merger.linear_fc1', 256, 256);
    visual('merger.linear_fc2', 64, 256);
  }
  const header = Buffer.from(JSON.stringify(tensors));
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(header.length));
  await writeFile(join(path, 'model.safetensors'), Buffer.concat([length, header, Buffer.alloc(size)]));
}

test('native configuration reload preserves the worker weight budget and still generates', native, async t => {
  const root = await mkdtemp(join(tmpdir(), 'tylo-reload-'));
  let runtime: InferenceService | undefined;
  t.after(async () => {
    try { await runtime?.close(); }
    finally { await rm(root, { recursive: true, force: true }); }
  });
  const path = join(root, 'checkpoint');
  await checkpoint(path);
  runtime = await InferenceService.open({ directory: root, executable, maxInstances: 1 });
  const model = await runtime.models.register(path);
  await model.load({ contextSize: 128 });
  const capabilities = (await model.status()).runtime;
  if (!capabilities?.resident_weight_dynamic_budget) { t.skip('Worker has no dynamic weight budget'); return; }
  await model.unload();
  const weightBytes = 256 * 1024 * 1024;
  await runtime.models.policy.configure({ weightBytes });
  await model.load({ contextSize: 128 });
  const previous = (await model.status()).runtime;
  await model.configure({ contextSize: 256 });
  const current = (await model.status()).runtime;
  assert.ok(previous && current);
  assert.notEqual(previous.instance_id, current.instance_id);
  assert.equal(current.resident_weight_budget_bytes, weightBytes);
  const prefixHotBytes = 16 * 1024 * 1024;
  const prefixRamBytes = 32 * 1024 * 1024;
  if (current.prefix_cache_ram_max_bytes !== undefined) {
    // The second edit must preserve the freshly applied RAM limit, even on
    // workers with host-only snapshots and no separate hot tier.
    await runtime.models.policy.configure({ prefixRamBytes });
    await runtime.models.policy.configure({ prefixHotBytes });
    const after = (await model.status()).runtime;
    assert.equal(after?.prefix_cache_ram_max_bytes, prefixRamBytes);
  }
  const events = [];
  for await (const event of model.generate([{ role: 'user', content: 'ab' }], { maxTokens: 2, topK: 1 }))
    events.push(event.event);
  assert.equal(events.filter(name => name === 'complete').length, 1);
});

test(
  'native runtime inspects without a worker, generates, serves snapshots and reloads',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-host-'));
    let runtime: InferenceService | undefined;
    t.after(async () => {
      try { await runtime?.close(); }
      finally { await rm(root, { recursive: true, force: true }); }
    });
    const path = join(root, '小模型');
    await checkpoint(path);
    runtime = await InferenceService.open({
      directory: root,
      executable,
      maxRequests: 2,
    });
    const model = await runtime.models.register(path);
    const metadata = await runtime.models.inspect(model['record']);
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
    await assert.rejects(model.realtime(), { code: 'unsupported_operation', status: 501 });
    assert.equal(model.describe().activeRequests, 0);
    assert.equal(model.describe().state, 'loaded');
    const events = [];
    for await (const event of model.generate([{ role: 'user', content: 'ab' }], { maxTokens: 4, topK: 1 }))
      events.push(event.event);
    assert.equal(events.filter((name) => name === 'complete').length, 1);
    assert.equal(events.at(-1), 'usage');
    await sleep(550);
    const first = (await model.status()).runtime;
    assert.ok(first?.activity && typeof first.sequence === 'number' && first.sequence >= 1);
    assert.equal(first.instance_id, first.activity.instance_id);
    const transport = runtime.models.options.host!;
    const unload = t.mock.method(transport, 'request');
    unload.mock.mockImplementationOnce(async op => {
      assert.equal(op, 'engine.unload');
      throw new Error('temporary transport failure');
    });
    await assert.rejects(model.unload(), /temporary transport failure/);
    unload.mock.restore();
    assert.equal(model.describe().state, 'loaded');
    assert.equal((await model.status()).runtime?.instance_id, first.instance_id);
    await model.unload();
    assert.equal(runtime.models.resources().loadedModels, 0);
    const host = runtime.models.options.host!;
    assert.equal(await host.decodeTokens(path, [3, 2, 0, 4]), '<bos>aba<eos>');
    await assert.rejects(host.decodeTokens(path, [32]), { code: 'cache_decode_failed' });
    assert.equal((await runtime.hardware()).engines, 0);
    await model.load();
    await sleep(550);
    assert.notEqual((await model.status()).runtime?.instance_id, first.instance_id);
  },
);

test('closing during host startup prevents a late spawn', { timeout: 5_000 }, async t => {
  const host = new NativeHost();
  const root = await mkdtemp(join(tmpdir(), 'tylo-startup-'));
  t.after(async () => {
    await host.close();
    await rm(root, { recursive: true, force: true });
  });
  const starting = host.start(join(root, 'not-started'));
  const closing = host.close();
  await assert.rejects(starting, { code: 'host_connection', message: 'Host closed' });
  await closing;
  assert.equal(host.pid, undefined);
  await assert.rejects(host.start(join(root, 'not-restarted')), { code: 'host_connection' });
});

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
    assert.ok(typeof summary.tensor_count === 'number' && summary.tensor_count > 1);
    assert.equal(summary.tensors, undefined);
    const page = await host.request('model.inspect', { path, companions: [], offset: 1, limit: 2 });
    assert.equal(Object.keys(page.tensors ?? {}).length, 2);
    const batch = await Promise.all(Array.from({ length: 8 }, (_, offset) =>
      host.request('model.inspect', { path, companions: [], offset, limit: 1 })));
    for (const entry of batch) assert.equal(Object.keys(entry.tensors ?? {}).length, 1);
    assert.equal((await host.hardware()).engines, 0);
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
    const pid = engine.pid;
    await assert.rejects(engine.realtime(), { code: 'unsupported_operation', status: 501 });
    assert.equal(engine.alive, true);
    assert.equal(engine.pid, pid);
    const controller = new AbortController();
    const params = {
      input: { messages: [{ role: 'user', content: 'ab' }] },
      stream: true,
      sampling: { max_new_tokens: 64, top_k: 1 },
    };
    // A host-side rejection can arrive before worker registration and carry
    // only the request ID. Neither the next request nor the worker should stall.
    const send = host.send.bind(host);
    const intercept = t.mock.method(host, 'send');
    intercept.mock.mockImplementationOnce((_op, target, id) =>
      send('request.cancel', { instance_id: target.instance_id }, id));
    await assert.rejects(engine.stream('generate', params, AbortSignal.timeout(1500)).next(),
      { code: 'runtime_protocol', status: 400 });
    intercept.mock.restore();
    assert.equal(engine.pid, pid);
    const successful = Array.fromAsync(engine.stream('generate', params));
    const pending = engine.stream('generate', params, controller.signal).next();
    controller.abort();
    await assert.rejects(pending, { code: 'cancelled' });
    assert.equal((await successful).filter((frame) => frame.event === 'complete').length, 1);
    assert.equal((await engine.request('health')).model, 'first');
    // Losing the response to one teardown must not terminate a sibling.
    const retiring = worker('retiring', path, 40);
    await retiring.start();
    const request = host.request.bind(host);
    const unload = t.mock.method(host, 'request');
    unload.mock.mockImplementationOnce((op, data, timeout, listener) => {
      assert.equal(op, 'engine.unload');
      const stop = new AbortController();
      const pending = request(op, data, timeout, listener, stop.signal);
      stop.abort();
      return pending;
    });
    await assert.rejects(retiring.close(), { name: 'AbortError' });
    unload.mock.restore();
    await retiring.finished;
    assert.equal((await engine.request('health')).model, 'first');
    assert.equal(engine.pid, pid);
    assert.equal((await host.hardware()).engines, 1);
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
    const interrupted = worker('interrupted');
    const starting = assert.rejects(interrupted.start(), { code: 'runtime_closed' });
    await Promise.all([starting, interrupted.close()]);
    assert.equal((await host.hardware()).engines, 0);
    const restarted = worker('second');
    await restarted.start();
    await restarted.close();
    assert.equal((await host.hardware()).engines, 0);
  },
);

test('live acceptance checks the Server and unloads only the model it started', native, async t => {
  const directory = await mkdtemp(join(tmpdir(), 'tylo-live-'));
  let runtime: InferenceService | undefined;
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
  runtime = await InferenceService.open({ directory, executable });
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
    const checks: { status: string; check: string }[] = report.checks;
    const passed = checks.filter((item) => item.status === 'pass')
      .map((item) => item.check);
    for (const name of ['chat_cold', 'chat_warm_sse', 'agent_anthropic_sse']) assert.ok(passed.includes(name));
    assert.equal(passed.includes('model_unload'), !preloaded);
    assert.equal(model.describe().state, preloaded ? 'loaded' : 'unloaded');
  }
});

test('QSA reports the loaded packed KV precision and clears it when switching to block encoding', native, async t => {
  if (process.platform === 'darwin') { t.skip('requires the CUDA block cache'); return; }
  const directory = await mkdtemp(join(tmpdir(), 'tylo-packed-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const path = join(directory, 'tiny');
  await checkpoint(path, 'qwen4');
  const runtime = await InferenceService.open({ directory, executable });
  try {
    const model = await runtime.models.register(path);
    for (const bits of [8, 3.5]) {
      await model.load({ contextSize: 2048, kvPlacement: 'ram', kvQuantizationBits: bits });
      const status = (await model.status()).runtime;
      assert.equal(status?.kv_quantization_supported, 1);
      assert.equal(status?.kv_quantization_bits, bits);
      await model.unload();
    }
    await model.load({ contextSize: 2048, kvPlacement: 'ram', qsaMode: 'affine8' });
    const status = (await model.status()).runtime;
    assert.equal(status?.kv_quantization_bits, 0);
    assert.equal(status?.qsa_kv_ram_enabled, 1);
    assert.equal(status?.qsa_kv_ssd_enabled, 0);
    assert.equal(status?.qsa_kv_fixed_bits, 8);
    assert.equal(status?.qsa_kv_adaptive, 0);
    assert.equal(model.describe().settings.kvQuantizationBits, undefined);
    const plan = await model.loadPlan({ kvQuantizationBits: 4 });
    assert.equal(plan.cacheMode, 'legacy');
    assert.equal(plan.precision, 4);
    for (const qsaMode of ['tq4', 'auto'] as const) {
      await model.unload();
      await model.load({ contextSize: 2048, kvPlacement: 'auto_ssd', qsaMode });
      const cache = (await model.status()).runtime;
      assert.equal(cache?.qsa_kv_ssd_enabled, 1);
      assert.equal(cache?.qsa_kv_fixed_bits, qsaMode === 'auto' ? 0 : 4);
      assert.equal(cache?.qsa_kv_adaptive, qsaMode === 'auto' ? 1 : 0);
    }
  } finally {
    await runtime.close();
  }
});

test('cancel during visual preparation frees the request while the host still owns the files', native, async t => {
  if (process.platform === 'darwin' || ['ffmpeg', 'ffprobe'].some(name => spawnSync(name, ['-version']).status !== 0))
    { t.skip('requires CUDA, ffmpeg and ffprobe'); return; }
  const directory = await mkdtemp(join(tmpdir(), 'tylo-cancel-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const path = join(directory, 'tiny');
  await checkpoint(path, 'qwen4');
  const runtime = await InferenceService.open({ directory, executable });
  const started = Promise.withResolvers<string>();
  const release = Promise.withResolvers<void>();
  try {
    const model = await runtime.models.register(path);
    await model.load({ contextSize: 2048, maxConcurrentRequests: 1 });
    const host = runtime.models.options.host!;
    const request = host.request.bind(host);
    t.mock.method(host, 'request', async (...args: Parameters<NativeHost['request']>) => {
      if (args[0] === 'model.prepare') {
        started.resolve(String(args[1]!.directory));
        await release.promise;
      }
      return request(...args);
    });
    const image = await runtime.media.put(execFileSync('ffmpeg', [
      '-v', 'error', '-f', 'lavfi', '-i', 'color=green:size=64x64', '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-',
    ]), { name: 'pixel.png', mimeType: 'image/png' });
    const controller = new AbortController();
    const turn = model.generate([{ role: 'user', content: [
      { type: 'image', mediaId: image.id }, { type: 'text', text: 'Describe.' },
    ] }], { signal: controller.signal, maxTokens: 4 });
    const next = turn.next();
    const workspace = await Promise.race([started.promise, next.then(() => assert.fail('media not prepared'))]);
    controller.abort();
    const aborted = assert.rejects(next, { name: 'AbortError' });
    await Promise.race([aborted, sleep(1500, undefined, { ref: false }).then(() => assert.fail('stalled cancellation'))]);
    assert.equal(model.describe().activeRequests, 0);
    assert.ok((await stat(join(workspace, '0.raw'))).size);
    release.resolve();
    for (let i = 0; i < 100 && await stat(workspace).catch(() => null); ++i) await sleep(20);
    await assert.rejects(stat(workspace), { code: 'ENOENT' });
    let completed = false;
    for await (const event of model.generate([{ role: 'user', content: 'Hello' }], { maxTokens: 4 }))
      if (event.event === 'complete') completed = true;
    assert.equal(completed, true);
  } finally {
    release.resolve();
    await runtime.close();
  }
});

async function verifyVideoSession(t: TestContext, family: 'qwen4' | 'qwen3_5') {
  if (process.platform === 'darwin' || ['ffmpeg', 'ffprobe'].some(name => spawnSync(name, ['-version']).status !== 0))
    { t.skip('requires CUDA, ffmpeg and ffprobe'); return; }
  const directory = await mkdtemp(join(tmpdir(), 'tylo-video-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const path = join(directory, 'tiny');
  await checkpoint(path, family);
  const runtime = await InferenceService.open({ directory, executable });
  const { database, models, media, downloads, hub } = runtime;
  const sessions = new Sessions(database, media);
  const api = new Api({ database, models, media, downloads, hub, sessions });
  try {
    const model = await models.register(path);
    await model.load({ contextSize: 2048, qsaMode: 'legacy' });
    const health = await model.capabilities();
    assert.equal(health.vision_available, true);
    assert.equal(health.video_available, true);
    const capabilities = health.model_capabilities as { features: Record<string, boolean>; media_processor: string };
    assert.equal(capabilities.media_processor, 'qwen_grid');
    const { features } = capabilities;
    assert.equal(features.image_input, health.vision_available);
    assert.equal(features.video_input, health.video_available);
    assert.equal(features.interleaved_vision, true);
    const { runtime: status } = await model.status();
    assert.equal(status?.vision_available, health.vision_available);
    assert.equal(status?.video_available, health.video_available);
    const { port } = await api.listen('127.0.0.1', 0);
    const session = sessions.create({});
    const invalid = await fetch('http://127.0.0.1:' + port + '/api/sessions/' + session.id + '/generate', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        requestId: 'bad-video', model: model.id, expectedRevision: 0, stream: true,
        messages: [{ role: 'user', content: [{ type: 'video_url', video_url: { url: 'data:video/mp4;base64,YWJj' } }] }],
      }),
    });
    assert.equal(invalid.status, 422);
    assert.equal((await invalid.json()).error.code, 'media_invalid');
    assert.deepEqual(session.messages(), []);
    assert.deepEqual(session.requests(), []);
    assert.equal(session.snapshot().revision, 0);
    const file = join(directory, 'test.mp4');
    execFileSync('ffmpeg', [
      '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=512x256:rate=10:duration=3', '-c:v', 'mpeg4', file,
    ]);
    const video = await media.put(await readFile(file), { name: 'test.mp4', mimeType: 'video/mp4' });
    const second = join(directory, 'second.mp4');
    execFileSync('ffmpeg', [
      '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:size=256x256:rate=6:duration=1', '-c:v', 'mpeg4', second,
    ]);
    const other = await media.put(await readFile(second), { name: 'second.mp4', mimeType: 'video/mp4' });
    const image = await media.put(execFileSync('ffmpeg', [
      '-v', 'error', '-f', 'lavfi', '-i', 'color=green:size=256x256', '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-',
    ]), { name: 'green.png', mimeType: 'image/png' });
    const requests = t.mock.method(models.options.host!, 'request');
    const reads = t.mock.method(media, 'read');
    let previous = 0;
    for (const content of [
      [{ type: 'video', mediaId: video.id }, { type: 'text', text: 'a' }],
      [{ type: 'image', mediaId: image.id }, { type: 'video', mediaId: other.id }, { type: 'text', text: 'a' }],
      'b',
      'after cache clear',
      'after rebuild',
    ]) {
      const cleared = content === 'after cache clear';
      if (cleared) await model.cache('clear');
      const response = await fetch('http://127.0.0.1:' + port + '/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-TyloInfer-Session-Id': session.id },
        body: JSON.stringify({ model: model.name, messages: [{ role: 'user', content }], max_tokens: 4, top_k: 1 }),
      });
      const result = await response.json();
      assert.equal(response.status, 200, JSON.stringify(result));
      assert.ok(result.usage.prompt_tokens > Math.max(384, previous),
        JSON.stringify({ family, previous, usage: result.usage }));
      if (cleared) assert.equal(result.usage.prompt_tokens_details.cached_tokens, 0);
      else if (previous) assert.ok(result.usage.prompt_tokens_details.cached_tokens >= previous - 1, JSON.stringify(result.usage));
      assert.equal(result.usage.completion_tokens, 4);
      previous = result.usage.prompt_tokens;
    }
    assert.equal(session.messages().length, 10);
    const prepared = requests.mock.calls
      .filter(({ arguments: [op] }) => op === 'model.prepare')
      .map(({ arguments: [, params] }) => (params!.inputs as { type: string; cached_hash?: string }[])
        .filter(item => item.type === 'video_url').map(item => !!item.cached_hash));
    assert.deepEqual(prepared, [[false], [true, false], [true, true], [true, true], [false, false], [true, true]]);
    assert.deepEqual(reads.mock.calls.map(call => call.arguments[0]).filter(id => id !== image.id),
      [video.id, other.id, video.id, other.id]);
  } finally {
    try { await api.close(); }
    finally { await runtime.close(); }
  }
}

for (const family of ['qwen4', 'qwen3_5'] as const) {
  test(`${family} CUDA reuses a video prefix across mixed attachments and text follow-ups`, native,
    t => verifyVideoSession(t, family));
}

for (const family of ['D1', 'D3'] as const) {
  const decisionModel = process.env['TYLOINFER_TEST_' + family + '_MODEL'];
  test('native ' + family + ' decisions survive text, media and a rejected request through the local API', {
    ...native, skip: native.skip || !decisionModel, timeout: 120_000,
  }, async t => {
    const directory = await mkdtemp(join(tmpdir(), 'tylo-decide-'));
    t.after(() => rm(directory, { recursive: true, force: true }));
    const runtime = await InferenceService.open({ directory, executable });
    const { database, models, media, downloads, hub } = runtime;
    const api = new Api({ database, models, media, downloads, hub, sessions: new Sessions(database, media) });
    try {
      const model = await models.register(decisionModel!);
      await model.load({ contextSize: 4096 });
      const { port } = await api.listen('127.0.0.1', 0);
      const call = (path: string, extra: Record<string, unknown> = {}) => fetch('http://127.0.0.1:' + port + path, {
        method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: model.name, state: 'A green circle.',
          questions: { green: { type: 'noul', instructions: 'Does the input mention green?' } }, ...extra }),
      });
      const check = async (response: Response) => {
        const result = await response.json();
        assert.equal(response.status, 200, JSON.stringify(result));
        assert.equal(result.answers?.green?.type, 'noul');
      };
      await check(await call('/v1/systemone'));
      assert.equal((await call('/v1/decisions', { questions: {} })).status, 400);
      const health = await model.capabilities();
      const decision = health.decision_capabilities as { features?: { image_input?: boolean } };
      await t.test(decision?.features?.image_input ? 'accepts an image and a video together' : 'rejects images on a text-only checkpoint', async child => {
        if (!decision?.features?.image_input) {
          const response = await call('/v1/decisions', { images: ['data:image/png;base64,iVBORw0KGgo='] });
          assert.equal(response.status, 422);
          assert.equal((await response.json()).error.code, 'image_unavailable');
          return;
        }
        if (['ffmpeg', 'ffprobe'].some(name => spawnSync(name, ['-version']).status !== 0))
          { child.skip('requires ffmpeg and ffprobe'); return; }
        const png = execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'color=green:size=256x256',
          '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-']);
        const clip = join(directory, 'sample.mp4');
        execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'color=green:size=256x256:rate=6:duration=1',
          '-c:v', 'mpeg4', clip]);
        const mediaRequest = { images: ['data:image/png;base64,' + png.toString('base64')],
          videos: ['data:video/mp4;base64,' + (await readFile(clip)).toString('base64')] };
        const requests = t.mock.method(models.options.host!, 'request');
        const results = await Promise.all(Array.from({ length: 4 }, () => call('/v1/decisions', mediaRequest)));
        for (const response of results) await check(response);
        assert.ok(requests.mock.calls.some(call => call.arguments[0] === 'model.prepare'));
      });
      await check(await call('/api/models/' + model.id + '/decide'));
      assert.equal(model.describe().activeRequests, 0);
    } finally {
      try { await api.close(); }
      finally { await runtime.close(); }
    }
  });
}
