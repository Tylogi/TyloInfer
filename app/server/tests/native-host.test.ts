import assert from 'node:assert/strict';
import { execFile, execFileSync, spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { Api } from '../api/server.ts';
import { Sessions } from '../sessions/sessions.ts';
import { executable, native, nativeCleanup } from './fixtures/native-host.ts';
import { mkdir, mkdtemp, readdir, readFile, rm, stat, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { createServer } from 'node:net';
import { once } from 'node:events';
import test, { type TestContext } from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import { InferenceService } from '../../inference/service.ts';
import { NativeHost } from '../../inference/native-host.ts';
import { Engine } from '../../inference/engine.ts';
import { nativeCacheOptions } from '../../contracts/format/native.ts';

type HostFrame = {
  type?: string;
  id?: string;
  error?: { status_code: number; code: string };
  [key: string]: unknown;
};
type HealthBody = { optimization_packages?: unknown[] };
type InspectBody = { tensors: unknown };
type RuntimeInfoBody = { backend: string };
type ConfigBody = { text_config: { max_position_embeddings: number; rms_norm_eps: number } };
type MetricsBody = {
  mfq_metrics: { prefill_tps: number; ttft_ms: number; sampling?: unknown };
  usage?: unknown;
};
type SmokeReport = { status: string; checks: { status: string; check: string }[] };
type ErrorBody = { error: { code: string } };
type CompletionUsageBody = {
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    prompt_tokens_details: { cached_tokens: number };
  };
};
type DecisionBody = { answers?: { green?: { type: string } } };

function parseJson<T>(source: string): T {
  return JSON.parse(source) as T;
}

async function readJson<T>(response: Response): Promise<T> {
  return parseJson<T>(await response.text());
}

// One full-attention layer with a tiny vocabulary, no downloads or Python.
async function checkpoint(path: string, videoModel?: 'qwen4' | 'qwen4_exp' | 'qwen3_5') {
  const architecture = videoModel ?? 'qwen3_5';
  const video = !!videoModel;
  const experimental = architecture === 'qwen4_exp';
  const vocabSize = video ? 36 : 32;
  await mkdir(path);
  const save = (file: string, value: unknown) => writeFile(join(path, file), JSON.stringify(value));
  await save('config.json', {
    model_type: architecture,
    ...(video && {
      image_token_id: 32,
      video_token_id: 33,
      vision_start_token_id: 34,
      vision_end_token_id: 35,
      vision_config: {
        hidden_size: 64,
        intermediate_size: 128,
        depth: 1,
        num_heads: 1,
        patch_size: 16,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        out_hidden_size: 64,
        num_position_embeddings: 256,
      },
    }),
    text_config: {
      model_type: architecture + '_text',
      vocab_size: vocabSize,
      ...(video && { rope_parameters: { mrope_section: [12, 10, 10], mrope_interleaved: true } }),
      ...(architecture.startsWith('qwen4') && {
        full_attention_interval: 1,
        hc_count: experimental ? 2 : 1,
        hc_lowrank: 8,
        ...(experimental && {
          num_experts: 2,
          num_experts_per_tok: 1,
          moe_intermediate_size: 128,
          shared_expert_intermediate_size: 128,
        }),
        linear_num_key_heads: 1,
        linear_num_value_heads: 1,
        linear_key_head_dim: 64,
        linear_value_head_dim: 64,
        linear_conv_kernel_dim: 4,
        indexer_n_heads: 1,
        indexer_head_dim: 64,
        indexer_compress_ratio: 4,
        indexer_budget: 2048,
        indexer_kv_heads: 1,
        ple_conv_kernel_size: 4,
        ngram_size: 2,
        heads_per_ngram: 1,
        split_ngram_parts: 1,
        ngram_vocab_size_base: 32,
        ple_embed_dim: 64,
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
  const markers = video
    ? ['<|image_pad|>', '<|video_pad|>', '<|vision_start|>', '<|vision_end|>']
    : [];
  await save('tokenizer.json', {
    model: {
      type: 'BPE',
      vocab: {
        a: 0,
        b: 1,
        ab: 2,
        Ċ: 5, // Byte-level BPE newline.
        ...Object.fromEntries(
          Array.from({ length: 26 }, (_, i) => [
            '<>.0123456789Ġsecond'[i] ?? 'token' + (i + 6),
            i + 6,
          ]),
        ),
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
    tensors[name.endsWith('.bias') ? name : name + '.weight'] = {
      dtype: 'F16',
      shape,
      data_offsets: [start, size],
    };
  }
  const model = 'model.language_model.';
  weight(model + 'embed_tokens', vocabSize, 64);
  weight('lm_head', vocabSize, 64);
  weight(model + 'norm', 64);
  const block = model + 'layers.0.';
  for (const name of [
    'input_layernorm',
    'post_attention_layernorm',
    'self_attn.q_norm',
    'self_attn.k_norm',
  ])
    weight(block + name, 64);
  for (const key of 'qkvo')
    weight(block + 'self_attn.' + key + '_proj', key === 'q' ? 128 : 64, 64);
  if (experimental) {
    for (const name of [
      model + 'hyper_connection_mixer',
      block + 'attn_hyper_connection',
      block + 'mlp_hyper_connection',
    ]) {
      weight(name + '.hc_norm', 128);
      weight(name + '.input_mix_weight_down', 8, 128);
      weight(name + '.input_mix_weight_up', 128, 8);
      if (!name.endsWith('_mixer')) weight(name + '.block_inject_weight', 2, 128);
    }
    weight(block + 'mlp.gate', 2, 64);
    weight(block + 'mlp.experts.gate_proj', 2, 128, 64);
    weight(block + 'mlp.experts.up_proj', 2, 128, 64);
    weight(block + 'mlp.experts.down_proj', 2, 64, 128);
    weight(block + 'mlp.shared_expert_gate', 1, 64);
  }
  const ffn = block + (experimental ? 'mlp.shared_expert.' : 'mlp.');
  weight(ffn + 'gate_proj', 128, 64);
  weight(ffn + 'up_proj', 128, 64);
  weight(ffn + 'down_proj', 64, 128);
  if (architecture.startsWith('qwen4')) {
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
  await writeFile(
    join(path, 'model.safetensors'),
    Buffer.concat([length, header, Buffer.alloc(size)]),
  );
}

void test(
  'standalone stdio rejects an oversized line and reads the next request',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-stdio-'));
    t.after(() => rm(root, { recursive: true, force: true }));
    const path = join(root, 'checkpoint');
    await checkpoint(path);
    const input = Buffer.concat([
      Buffer.alloc((64 << 20) + 1, 32),
      Buffer.from('\n{"op":"health","id":"healthy"}\n{"op":"shutdown","id":"last"}\n'),
    ]);
    const child = spawnSync(
      executable,
      ['--transport', 'stdio', '--model', path, '--ctx-size', '128'],
      { input, encoding: 'utf8', timeout: 30_000 },
    );
    assert.equal(child.status, 0, child.error?.message ?? child.stderr);
    const frames = child.stdout
      .trim()
      .split('\n')
      .map((line) => parseJson<HostFrame>(line));
    assert.deepEqual(
      frames.slice(-3).map((frame) => [frame.type, frame.id]),
      [
        ['error', ''],
        ['result', 'healthy'],
        ['result', 'last'],
      ],
    );
    assert.equal(frames.at(-3)!.error!.status_code, 413);
    assert.equal(frames.at(-3)!.error!.code, 'request_too_large');
  },
);

void test(
  'worker drains pending replies and the shutdown acknowledgement before exit',
  {
    ...native,
    skip: native.skip || process.platform === 'win32',
  },
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-drain-'));
    const path = join(root, 'checkpoint');
    await checkpoint(path);
    const child = spawn(join(dirname(executable), 'tyloi-engine'), [
      '--worker',
      '--model',
      path,
      '--ctx-size',
      '128',
    ]);
    t.after(async () => {
      child.kill();
      await rm(root, { recursive: true, force: true });
    });
    const closed = once(child, 'close');
    let errors = '';
    child.stderr.on('data', (chunk) => (errors += chunk));
    // POSIX child stdio uses duplex socket pairs. Delay reads until the output queue backs up.
    const requests = Array.from({ length: 512 }, (_, i) => ({
      id: String(i).padStart(1024, '0'),
      op: 'count_tokens',
      params: { prompt: 'ab' },
    }));
    const frames = [...requests, { id: 'last', op: 'shutdown' }];
    await new Promise<void>((resolve, reject) => {
      (child.stdout as unknown as NodeJS.WritableStream).write(
        frames.map((frame) => JSON.stringify(frame) + '\n').join(''),
        (error) => (error ? reject(error) : resolve()),
      );
    });
    let output = '';
    for await (const chunk of child.stdout) output += chunk;
    assert.equal((await closed)[0], 0, errors);
    const replies = output
      .trim()
      .split('\n')
      .map((line) => parseJson<HostFrame>(line));
    assert.equal(replies.length, frames.length);
    assert.deepEqual(
      replies
        .filter((frame) => frame.type === 'result')
        .map((frame) => frame.id)
        .sort(),
      frames.map((frame) => frame.id).sort(),
    );
  },
);

void test(
  'native cache refresh requires the configured key and health reports packages',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-http-'));
    const path = join(root, 'checkpoint');
    await checkpoint(path);
    const probe = createServer().listen(0, '127.0.0.1');
    await once(probe, 'listening');
    const address = probe.address();
    assert.ok(address && typeof address !== 'string');
    await new Promise<void>((resolve) => probe.close(() => resolve()));
    const child = spawn(executable, [
      '--transport',
      'http',
      '--model',
      path,
      '--ctx-size',
      '128',
      '--api-key',
      'fixture',
      '--port',
      String(address.port),
    ]);
    const closed = once(child, 'close');
    t.after(async () => {
      child.kill();
      await closed;
      await rm(root, { recursive: true, force: true });
    });
    let errors = '';
    child.stderr.on('data', (chunk) => (errors += chunk));
    let output = '';
    for await (const chunk of child.stdout) {
      output += chunk;
      if (output.includes('HTTP runtime transport ready')) break;
    }
    assert.match(output, /HTTP runtime transport ready/, errors);
    const url = 'http://127.0.0.1:' + address.port + '/runtime/';
    const health = await readJson<HealthBody>(await fetch(url + 'health'));
    assert.ok(Array.isArray(health.optimization_packages));
    const refresh = (key: string) =>
      fetch(url + 'cache/refresh', { method: 'POST', headers: { Authorization: 'Bearer ' + key } });
    assert.equal((await refresh('wrong')).status, 401);
    assert.equal((await refresh('fixture')).status, 200);
  },
);

void test(
  'replacement at the same path keeps the live identity until an explicit reload',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-replace-'));
    const path = join(root, 'checkpoint');
    await checkpoint(path);
    const service = await InferenceService.open({ directory: root, executable });
    t.after(async () => {
      try {
        await service.close();
      } finally {
        await rm(root, { recursive: true, force: true });
      }
    });
    const model = await service.models.register(path);
    await model.load({ contextSize: 128 });
    const initial = await model.status();
    const replacement = join(root, 'replacement');
    await checkpoint(replacement, 'qwen4');
    for (const file of await readdir(replacement))
      await writeFile(join(path, file), await readFile(join(replacement, file)));
    await service.models.refresh();
    const live = await model.status();
    assert.equal(live.summary?.architecture, initial.summary?.architecture);
    assert.ok(live.runtime && initial.runtime);
    assert.equal(live.runtime.instance_id, initial.runtime.instance_id);
    assert.match(live.error ?? '', /changed/i);
    await assert.rejects(model.generate([{ role: 'user', content: 'ab' }]).next(), {
      code: 'model_changed',
    });
    await assert.rejects(model.analysis(), { code: 'model_changed' });
    await assert.rejects(model.loadPlan(), { code: 'model_changed' });
    await model.load({ contextSize: 128 });
    const next = await model.status();
    assert.ok(next.runtime);
    assert.notEqual(next.runtime.instance_id, initial.runtime.instance_id);
    assert.equal(next.summary?.architecture, 'qwen4_text');
    assert.equal((await model.capabilities()).model_type, 'qwen4');
    assert.equal(next.error, undefined);
  },
);

void test(
  'native configuration reload preserves the worker weight budget and still generates',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-reload-'));
    const cleanup = nativeCleanup(t, root);
    const path = join(root, 'checkpoint');
    await checkpoint(path);
    const runtime = await InferenceService.open({ directory: root, executable, maxInstances: 1 });
    cleanup.defer(() => runtime.close());
    const model = await runtime.models.register(path);
    await model.load({ contextSize: 128 });
    const capabilities = (await model.status()).runtime;
    if (!capabilities?.resident_weight_dynamic_budget) {
      t.skip('Worker has no dynamic weight budget');
      return;
    }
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
    for await (const event of model.generate([{ role: 'user', content: 'ab' }], {
      maxTokens: 2,
      topK: 1,
    }))
      events.push(event.event);
    assert.equal(events.filter((name) => name === 'complete').length, 1);
  },
);

void test(
  'native runtime inspects without a worker, generates, serves snapshots and reloads',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-host-'));
    const cleanup = nativeCleanup(t, root);
    const path = join(root, '小模型');
    await checkpoint(path);
    const runtime = await InferenceService.open({
      directory: root,
      executable,
      maxRequests: 2,
    });
    cleanup.defer(() => runtime.close());
    const model = await runtime.models.register(path);
    const metadata = await runtime.models.inspect(model['record']);
    const cli = parseJson<InspectBody>(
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
    const info = parseJson<RuntimeInfoBody>(
      execFileSync(executable, ['--runtime-info-json'], { encoding: 'utf8' }),
    );
    assert.equal(machine.backend, info.backend);
    assert.equal(typeof machine.sample_age_ms, 'number');
    await model.load({ contextSize: 128 });
    const loaded = await runtime.hardware();
    assert.equal(loaded.engines, 1);
    assert.equal(loaded.stale, false);
    assert.ok(loaded.sequence! > machine.sequence!);
    assert.equal(runtime.models.resources().loadedModels, 1);
    await assert.rejects(model.realtime(), { code: 'unsupported_operation', status: 501 });
    assert.equal(model.describe().activeRequests, 0);
    assert.equal(model.describe().state, 'loaded');
    const events = [];
    for await (const event of model.generate([{ role: 'user', content: 'ab' }], {
      maxTokens: 4,
      topK: 1,
    }))
      events.push(event.event);
    assert.equal(events.filter((name) => name === 'complete').length, 1);
    assert.equal(events.at(-1), 'usage');
    await sleep(550);
    const first = (await model.status()).runtime;
    assert.ok(first?.activity && typeof first.sequence === 'number' && first.sequence >= 1);
    assert.equal(first.instance_id, first.activity.instance_id);
    const transport = runtime.models.options.host!;
    const unload = t.mock.method(transport, 'request');
    unload.mock.mockImplementationOnce((op) => {
      assert.equal(op, 'engine.unload');
      return Promise.reject(new Error('temporary transport failure'));
    });
    await assert.rejects(model.unload(), /temporary transport failure/);
    unload.mock.restore();
    assert.equal(model.describe().state, 'loaded');
    assert.equal((await model.status()).runtime?.instance_id, first.instance_id);
    const beforeUnload = await runtime.hardware();
    await model.unload();
    const snapshots = await Promise.all(Array.from({ length: 8 }, () => runtime.hardware()));
    for (const sample of snapshots) {
      assert.equal(sample.engines, 0);
      assert.equal(sample.stale, false);
      assert.ok(sample.sequence! > beforeUnload.sequence!);
    }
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

void test(
  'a one-token cold batch leaves the deferred predictor usable by the next request',
  {
    ...native,
    skip: native.skip || !process.env.TYLOINFER_TEST_QSA_MTP_MODEL,
    timeout: 180_000,
  },
  async (t) => {
    const companion = process.env.TYLOINFER_TEST_QSA_MTP_HEAD;
    const engine = new Engine({
      command: executable,
      args: [
        '--transport',
        'stdio',
        '--model',
        process.env.TYLOINFER_TEST_QSA_MTP_MODEL!,
        ...(companion ? ['--gguf-companion', companion] : []),
        '--ctx-size',
        '2048',
        '--max-concurrent-requests',
        '2',
      ],
      startupTimeoutMs: 120_000,
    });
    t.after(() => engine.close());
    await engine.start();
    const prompt = 'The first six positive integers are 1, 2,';
    for (const [limit, enabled] of [
      [1, true],
      [4, true],
      [1, true],
      [4, false],
    ] as const) {
      const frames = await Array.fromAsync(
        engine.stream('generate', {
          input: { messages: [{ role: 'user', content: prompt }], preformatted_prompt: prompt },
          sampling: { max_new_tokens: limit, temperature: 0, top_k: 1, enable_mtp: enabled },
          cache: { enabled: false },
          stream: true,
          include_usage: true,
        }),
      );
      const usage = frames.find((frame) => frame.event === 'usage')?.usage as {
        completion_tokens: number;
      };
      const metrics = frames.find((frame) => frame.event === 'complete')?.metrics as {
        mtp_used?: number;
      };
      assert.equal(usage.completion_tokens, limit);
      assert.equal(Boolean(metrics.mtp_used), enabled && limit > 1);
    }
  },
);

void test(
  'batch cancellation leaves sibling streams, subsequent requests and graph replay intact',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-batch-'));
    const cleanup = nativeCleanup(t, root);
    const path = join(root, 'tiny');
    await checkpoint(path);
    const runtime = await InferenceService.open({ directory: root, executable, maxRequests: 3 });
    cleanup.defer(() => runtime.close());
    const model = await runtime.models.register(path);
    await model.load({ contextSize: 512, maxConcurrentRequests: 3 });
    const generate = async (index: number, cancel = false) => {
      const controller = new AbortController();
      const messages = [{ role: 'user' as const, content: 'ab'.repeat(4 + index) }];
      let deltas = 0,
        completed = 0,
        tokens = 0;
      for await (const event of model.generate(messages, {
        maxTokens: 128,
        topK: 1,
        temperature: 0,
        prefixCache: false,
        enableMtp: false,
        signal: controller.signal,
      })) {
        if (event.event === 'delta' && ++deltas === 12 && cancel) controller.abort();
        if (event.event === 'complete') ++completed;
        if (event.event === 'usage') tokens = event.usage!.completion_tokens;
      }
      assert.equal(completed, 1);
      assert.equal(tokens, 128);
    };
    // Status is sampled independently of the final generation frame.
    const idle = async (requests: number) => {
      assert.equal(model.describe().activeRequests, 0);
      for (let retry = 0; retry < 100; ++retry) {
        const state = (await model.status()).runtime;
        assert.ok(state);
        if (
          state.continuous_batching_requests === undefined ||
          (Number(state.continuous_batching_requests) >= requests &&
            !state.continuous_batching_active &&
            !state.continuous_batching_prefilling)
        )
          return state;
        await sleep(50);
      }
      assert.fail('Batch did not drain');
    };

    await Promise.all([generate(0), generate(1)]);
    const before = await idle(2);
    await Promise.all([
      generate(0),
      assert.rejects(generate(1, true), { code: 'cancelled' }),
      generate(2),
    ]);
    const after = await idle(5);
    await generate(1);
    await Promise.all([generate(2), generate(0)]);
    const reused = await idle(8);
    assert.equal(reused.instance_id, before.instance_id);
    if (Number(before.continuous_batching_cuda_graph_replays) > 0) {
      assert.ok(
        Number(after.continuous_batching_cuda_graph_replays) >
          Number(before.continuous_batching_cuda_graph_replays),
      );
      assert.ok(
        Number(reused.continuous_batching_cuda_graph_replays) >
          Number(after.continuous_batching_cuda_graph_replays),
      );
    }
  },
);

void test(
  'replacing automatic load settings forgets old overrides before the first reload',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-replan-'));
    const cleanup = nativeCleanup(t, root);
    const path = join(root, 'checkpoint');
    await checkpoint(path);
    const runtime = await InferenceService.open({
      directory: root,
      executable,
      maxInstances: 1,
      maxRequests: 2,
    });
    cleanup.defer(() => runtime.close());
    const model = await runtime.models.register(path);
    const prefixRamBytes = 32 * 1024 * 1024;
    await runtime.models.policy.configure({ prefixRamBytes });
    await model.load({
      contextSize: 256,
      maxConcurrentRequests: 1,
      prefillChunkSize: 32,
      prefixCache: true,
      prefixCacheRamBytes: prefixRamBytes / 2,
      prefixCacheDiskBytes: 0,
    });
    const before = (await model.status()).runtime;
    if (before?.prefix_cache_ram_max_bytes === undefined) return t.skip('no RAM prefix cache');
    assert.equal(before.prefix_cache_ram_max_bytes, prefixRamBytes / 2);
    await runtime.models.policy.configure({
      prefixRamBytes: prefixRamBytes * 2,
      prefixDiskBytes: prefixRamBytes,
    });
    const restricted = (await model.status()).runtime;
    assert.equal(restricted?.prefix_cache_ram_max_bytes, prefixRamBytes / 2);
    assert.equal(restricted?.prefix_cache_disk_max_bytes ?? 0, 0);
    await runtime.models.policy.configure({ prefixRamBytes, prefixDiskBytes: 0 });
    const transport = t.mock.method(runtime.models.options.host!, 'request');
    const replacement = { contextSize: 128, automaticContext: true, prefixCache: true };
    const preview = await model.loadPlan(replacement);
    assert.equal(preview.settings.prefixCacheRamBytes, prefixRamBytes / 2);
    await model.configure(replacement);
    const edited = (await model.status()).runtime;
    assert.equal(edited?.prefix_cache_ram_max_bytes, prefixRamBytes);
    assert.equal(model.describe().settings.maxConcurrentRequests, undefined);
    assert.equal(model.describe().settings.prefillChunkSize, undefined);
    await model.unload();
    await model.load();
    assert.equal(
      (await model.status()).runtime?.prefix_cache_ram_max_bytes,
      edited.prefix_cache_ram_max_bytes,
    );
    const launches = transport.mock.calls
      .filter((call) => call.arguments[0] === 'engine.load')
      .map((call) => call.arguments[1]!.args as string[]);
    assert.equal(launches.length, 2);
    for (const args of launches) {
      assert.ok(!args.includes('--prefill-chunk-size'));
      assert.ok(args.includes('--continuous-batching'));
      assert.equal(args[args.indexOf('--continuous-batching') + 1], '2');
    }
  },
);

void test(
  'manual and automatic context use compatible default INT8 prefixes on CUDA',
  native,
  async (t) => {
    if (process.platform === 'darwin') return t.skip('requires CUDA packed KV');
    const root = await mkdtemp(join(tmpdir(), 'tylo-kv-identity-'));
    const cleanup = nativeCleanup(t, root);
    const path = join(root, 'checkpoint');
    await checkpoint(path);
    const runtime = await InferenceService.open({ directory: root, executable });
    cleanup.defer(() => runtime.close());
    const model = await runtime.models.register(path);
    const spec = {
      maxContextSize: 512,
      kvPlacement: 'vram' as const,
      prefixCache: true,
      prefixCacheRamBytes: 0,
      prefixCacheDiskBytes: 16 * 1024 ** 2,
    };
    for (const [options, precision, cached] of [
      [{ contextSize: 512 }, 8, 0],
      [{ automaticContext: true }, 8, 169],
      [{ contextSize: 512, kvQuantizationBits: 0 }, 16, 0],
      [{ contextSize: 512, kvQuantizationBits: 8 }, 8, 169],
      [{ contextSize: 512 }, 8, 169],
    ] as const) {
      await model.configure({ ...spec, ...options });
      const plan = await model.loadPlan();
      assert.equal(plan.precision, precision);
      await model.load();
      const status = (await model.status()).runtime;
      assert.ok(status);
      assert.equal(status.kv_quantization_bits, precision === 16 ? 0 : precision);
      const events = await Array.fromAsync(
        model.generate([{ role: 'user', content: 'ab'.repeat(170) }], {
          topK: 1,
          maxTokens: 3,
          prefixCache: true,
        }),
      );
      assert.equal(
        events.find((event) => event.event === 'complete')?.metrics?.cached_tokens,
        cached,
      );
      await model.unload();
    }
  },
);

void test(
  'named and anonymous requests honor cache opt-out across model reloads',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-cache-policy-'));
    const cleanup = nativeCleanup(t, root);
    const path = join(root, 'checkpoint');
    await checkpoint(path);
    const runtime = await InferenceService.open({ directory: root, executable });
    cleanup.defer(() => runtime.close());
    const model = await runtime.models.register(path);
    const ask = async (sessionId?: string, prefixCache?: boolean) => {
      const events = await Array.fromAsync(
        model.generate([{ role: 'user', content: 'ab'.repeat(40) }], {
          sessionId,
          prefixCache,
          topK: 1,
          maxTokens: 3,
        }),
      );
      const completed = events.find((event) => event.event === 'complete');
      const usage = events.find((event) => event.event === 'usage')?.usage;
      const details = usage?.prompt_tokens_details as { cached_tokens?: number } | undefined;
      const hits = details?.cached_tokens ?? 0;
      assert.equal(completed?.metrics?.cached_tokens, hits);
      return hits;
    };
    for (const enabled of [true, false]) {
      await model.load({ contextSize: 128, prefixCache: enabled, prefixCacheDiskBytes: 0 });
      const status = (await model.status()).runtime;
      assert.ok(status);
      assert.equal(await ask('same'), 0);
      assert.equal(await ask('same', false), 0);
      const reused = await ask('same', true);
      if (!enabled) assert.equal(reused, 0);
      else if (status.prefix_cache_supported) assert.ok(reused > 0);
      assert.equal(await ask(undefined, false), 0);
      if (!enabled) {
        await runtime.models.policy.configure({ prefixRamBytes: 32 * 1024 ** 2 });
        await assert.rejects(model.cache('budget', { ram_target_bytes: 1024 ** 2 }), {
          code: 'prefix_cache_disabled',
        });
        assert.equal(await ask(undefined, true), 0);
        assert.equal(await ask('same', true), 0);
        assert.ok(status);
        assert.equal(await ask('same'), 0);
      }
      assert.equal(model.describe().activeRequests, 0);
      await model.unload();
    }
  },
);

void test(
  'deep Unicode model and service directories survive restart with disk prefixes',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-path-'));
    let runtime: InferenceService | undefined;
    t.after(async () => {
      try {
        await runtime?.close();
      } finally {
        await rm(root, { recursive: true, force: true });
      }
    });
    const directory = join(
      root,
      'group '.repeat(14).trim(),
      'a'.repeat(96),
      'b'.repeat(96),
      '\u03b4-\u{1f9f0}',
    );
    const path = join(directory, 'checkpoint');
    await mkdir(directory, { recursive: true });
    await checkpoint(path);
    for (const expected of [0, 39]) {
      runtime = await InferenceService.open({ directory, executable });
      const model = await runtime.models.register(path);
      assert.equal(model.describe().inspectionError, undefined);
      await model.load({
        contextSize: 128,
        prefixCache: true,
        prefixCacheRamBytes: 0,
        prefixCacheDiskBytes: 32 << 20,
      });
      const events = await Array.fromAsync(
        model.generate([{ role: 'user', content: 'ab'.repeat(40) }], {
          maxTokens: 3,
          topK: 1,
          prefixCache: true,
        }),
      );
      assert.equal(events.find((e) => e.event === 'complete')?.metrics?.cached_tokens, expected);
      await model.unload();
      assert.ok((await model.cacheEntries()).count > 0);
      await runtime.close();
      runtime = undefined;
    }
  },
);

void test(
  'directory checkpoints reuse disk prefixes across KV growth and isolate config changes',
  native,
  async (t) => {
    const directory = await mkdtemp(join(tmpdir(), 'tylo-cache-growth-'));
    const cleanup = nativeCleanup(t, directory);
    const path = join(directory, 'checkpoint');
    await checkpoint(path);
    const config = join(path, 'config.json');
    const json = parseJson<ConfigBody>(await readFile(config, 'utf8'));
    const update = async (epsilon: number) => {
      json.text_config.max_position_embeddings = 4096;
      json.text_config.rms_norm_eps = epsilon;
      await writeFile(config, JSON.stringify(json));
      await utimes(config, 1700000000, 1700000000);
    };
    await update(1e-6);
    const runtime = await InferenceService.open({ directory, executable });
    cleanup.defer(() => runtime.close());
    const model = await runtime.models.register(path);
    const settings = {
      contextSize: 4096,
      prefixCache: true,
      prefixCacheDiskBytes: 64 << 20,
      prefixCacheRamBytes: 0,
    };
    const ask = async (length: number) => {
      const events = await Array.fromAsync(
        model.generate([{ role: 'user', content: 'ab'.repeat(length) }], {
          prefixCache: true,
          temperature: 0,
          topK: 1,
          maxTokens: 3,
        }),
      );
      return events.find((event) => event.event === 'complete')?.metrics?.cached_tokens;
    };
    let previous = 0;
    for (const length of [192, 192, 300, 1900, 2911, 2911]) {
      await model.load(settings);
      assert.equal(await ask(length), previous);
      await model.unload();
      previous = length - 1;
    }
    const inventory = await model.cacheEntries();
    assert.equal(inventory.namespaces.length, 1);
    const first = inventory.entries.find((entry) => entry.prefixTokens === 191);
    assert.ok(first);
    assert.equal((await model.cacheText(first.namespace, first.id)).text, 'ab'.repeat(191));

    // Keep the header intact and corrupt the tail. Restore the longest valid
    // prefix, then confirm the next request can reuse the repaired checkpoint.
    const tail = inventory.entries.find((entry) => entry.prefixTokens === 2910);
    assert.ok(tail);
    const bucket = join(directory, 'cache', tail.namespace, tail.id.slice(0, 2));
    const name = (await readdir(bucket)).find(
      (file) => file === tail.id + '.tqkv' || file === tail.id + '.mfqkv',
    );
    assert.ok(name);
    const file = join(bucket, name);
    const bytes = await readFile(file);
    bytes[bytes.length - 1] = bytes.at(-1)! ^ 1;
    await writeFile(file, bytes);
    for (const expected of [2816, 2910]) {
      await model.load(settings);
      assert.equal(await ask(2911), expected);
      await model.unload();
    }
    await update(2e-6);
    await model.load(settings);
    assert.equal(await ask(192), 0);
    await model.unload();
    assert.equal((await model.cacheEntries()).namespaces.length, 2);
    assert.ok((await model.purgeCache()).releasedBytes > 0);
    assert.equal((await model.cacheEntries()).count, 0);
  },
);

void test('closing during host startup prevents a late spawn', { timeout: 5_000 }, async (t) => {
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

void test(
  'a lost cancellation response cannot unload a worker that released the request',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-release-'));
    const host = new NativeHost();
    t.after(async () => {
      try {
        await host.close();
      } finally {
        await rm(root, { recursive: true, force: true });
      }
    });
    const path = join(root, 'tiny');
    await checkpoint(path);
    await host.start(executable);
    const engine = new Engine({
      command: executable,
      args: ['--model', path, '--model-name', 'release', '--ctx-size', '128'],
      managed: { host, model: 'release', bytes: 60, budget: 100, maxModels: 1 },
    });
    const send = host.request.bind(host);
    const intercept = t.mock.method(host, 'request');
    let hold: ((release: () => void) => void) | undefined;
    intercept.mock.mockImplementationOnce((op, args, timeout, listen, signal) =>
      send(
        op,
        args,
        timeout,
        (frame) => {
          if (
            hold &&
            !(frame instanceof Error) &&
            (frame.data as { event?: string })?.event === 'request.released'
          ) {
            hold(() => listen!(frame));
          } else listen!(frame);
        },
        signal,
      ),
    );
    await engine.start();
    const pid = engine.pid;
    const params = {
      input: { messages: [{ role: 'user', content: 'ab' }] },
      stream: true,
      sampling: { max_new_tokens: 64, top_k: 1 },
    };
    for (const loseAck of [false, true]) {
      const release = Promise.withResolvers<() => void>();
      const acknowledged = Promise.withResolvers<void>();
      hold = release.resolve;
      intercept.mock.mockImplementationOnce(async (op, args, timeout, listen, signal) => {
        assert.equal(op, 'request.cancel');
        const result = await send(op, args, timeout, listen, signal);
        acknowledged.resolve();
        if (loseAck) throw new Error('Lost cancellation acknowledgement');
        return result;
      });
      const controller = new AbortController();
      const pending = engine.stream('generate', params, controller.signal).next();
      controller.abort();
      let finished = false;
      const cancelled = assert.rejects(pending, { code: 'cancelled' }).then(() => {
        finished = true;
      });
      const [confirm] = await Promise.all([release.promise, acknowledged.promise]);
      await sleep(0);
      assert.equal(finished, false);
      hold = undefined;
      confirm();
      await cancelled;
      assert.equal(engine.pid, pid);
      assert.equal((await engine.request('health')).model, 'release');
    }
    intercept.mock.restore();
    const next = await Array.fromAsync(engine.stream('generate', params));
    assert.equal(next.filter((frame) => frame.event === 'complete').length, 1);
    await engine.close();
  },
);

void test(
  'native host isolates cancellation, failed loads, budget conflicts and worker exit',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-host-'));
    const host = new NativeHost();
    t.after(async () => {
      try {
        await host.close();
      } finally {
        await rm(root, { recursive: true, force: true });
      }
    });
    const path = join(root, 'tiny');
    await checkpoint(path);
    await host.start(executable);
    const summary = await host.request('model.inspect', { path, companions: [] });
    assert.ok(typeof summary.tensor_count === 'number' && summary.tensor_count > 1);
    assert.equal(summary.tensors, undefined);
    const page = await host.request('model.inspect', { path, companions: [], offset: 1, limit: 2 });
    assert.equal(Object.keys(page.tensors ?? {}).length, 2);
    const batch = await Promise.all(
      Array.from({ length: 8 }, (_, offset) =>
        host.request('model.inspect', { path, companions: [], offset, limit: 1 }),
      ),
    );
    for (const entry of batch) assert.equal(Object.keys(entry.tensors ?? {}).length, 1);
    // Obsolete panel reads must not fill the host queue ahead of a live inspection.
    const abandoned = Array.from({ length: 96 }, () => {
      const controller = new AbortController();
      const read = host.request(
        'model.inspect',
        { path, companions: [] },
        undefined,
        undefined,
        controller.signal,
      );
      controller.abort();
      return assert.rejects(read, { name: 'AbortError' });
    });
    const live = host.request('model.inspect', { path, companions: [] });
    await Promise.all(abandoned);
    assert.equal((await live).tensor_count, summary.tensor_count);
    assert.equal((await host.hardware()).engines, 0);
    const worker = (model: string, file = path, bytes = 60) =>
      new Engine({
        command: executable,
        args: ['--model', file, '--model-name', model, '--ctx-size', '128'],
        managed: { host, model, bytes, budget: 100, maxModels: 2 },
        controlTimeoutMs: 3000,
        startupTimeoutMs: 15000,
      });
    await assert.rejects(worker('bad', join(root, 'missing')).start(), {
      code: 'runtime_start_failed',
    });
    const ready = await host.request('engine.load', {
      model: 'ready',
      maxModels: 1,
      environment: {},
      args: ['--model', path, '--model-name', 'ready', '--ctx-size', '128'],
    });
    const instance_id = String(ready.instance_id);
    const lateAbort = await host.request('engine.abort_load', { target_id: instance_id.slice(2) });
    assert.equal(lateAbort.status, 'gone');
    assert.equal((await host.request('health', { instance_id })).status, 'ok');
    await host.request('engine.unload', { instance_id });
    const other = worker('other');
    const engine = worker('first');
    await Promise.all([
      engine.start(),
      assert.rejects(other.start(), { code: 'model_memory_budget' }),
    ]);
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
    for (const input of [{}, { session_id: '' }, { session_id: 'invalid id' }])
      await assert.rejects(engine.request('session.cancel', input), {
        code: 'invalid_request_error',
        status: 400,
      });
    assert.equal((await engine.request('session.cancel', { session_id: 'idle' })).cancelled, false);
    // A host-side rejection can arrive before worker registration and carry
    // only the request ID. Neither the next request nor the worker should stall.
    const send = host.send.bind(host);
    const intercept = t.mock.method(host, 'send');
    intercept.mock.mockImplementationOnce((_op, target, id) =>
      send('request.cancel', { instance_id: target.instance_id }, id),
    );
    await assert.rejects(engine.stream('generate', params, AbortSignal.timeout(1500)).next(), {
      code: 'runtime_protocol',
      status: 400,
    });
    intercept.mock.restore();
    assert.equal(engine.pid, pid);
    const successful = Array.fromAsync(engine.stream('generate', params));
    const pending = engine.stream('generate', params, controller.signal).next();
    controller.abort();
    await assert.rejects(pending, { code: 'cancelled' });
    assert.equal((await successful).filter((frame) => frame.event === 'complete').length, 1);
    assert.equal((await engine.request('health')).model, 'first');
    // A stalled status poll must not evict a busy worker.
    const stalled = t.mock.method(host, 'send');
    stalled.mock.mockImplementationOnce((op) => {
      assert.equal(op, 'status');
      return Promise.resolve();
    });
    await assert.rejects(engine.request('status', {}, 25), { code: 'runtime_timeout' });
    const poll = new AbortController();
    stalled.mock.mockImplementationOnce((op) => {
      assert.equal(op, 'health');
      poll.abort();
      return Promise.resolve();
    });
    await assert.rejects(engine.request('health', {}, 1000, poll.signal), { code: 'cancelled' });
    stalled.mock.restore();
    assert.equal(engine.pid, pid);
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
    const released = worker('released', path, 40);
    await released.start();
    const dropped = t.mock.method(host, 'request');
    dropped.mock.mockImplementationOnce(async (op, params, timeout, listener, signal) => {
      assert.equal(op, 'engine.unload');
      await request(op, params, timeout, listener, signal);
      await released.finished;
      throw new Error('Unload acknowledgement lost after worker exit');
    });
    await released.close();
    dropped.mock.restore();
    assert.equal((await engine.request('health')).model, 'first');
    assert.equal(engine.pid, pid);
    assert.equal((await host.hardware()).engines, 1);
    const second = worker('second', path, 40);
    await second.start();
    const interruptedStreams = [
      engine.stream('generate', params),
      engine.stream('generate', params),
    ];
    const sibling = Array.fromAsync(second.stream('generate', params));
    for (const frame of await Promise.all(interruptedStreams.map((stream) => stream.next())))
      assert.equal(frame.done, false);
    process.kill(engine.pid!, 'SIGKILL');
    await engine.finished;
    for (const stream of interruptedStreams)
      await assert.rejects(stream.next(), { code: 'runtime_exited' });
    assert.equal((await sibling).filter((frame) => frame.event === 'complete').length, 1);
    assert.equal((await second.request('health')).model, 'second');
    const oldHost = host.pid!;
    const interruptedByHost = second.stream('generate', params);
    assert.equal((await interruptedByHost.next()).done, false);
    process.kill(oldHost, 'SIGKILL');
    await second.finished;
    await assert.rejects(interruptedByHost.next(), { code: 'host_connection' });
    assert.equal(second.alive, false);
    const cancelled = new AbortController();
    cancelled.abort();
    await assert.rejects(
      host.request('hardware.status', {}, undefined, undefined, cancelled.signal),
      { name: 'AbortError' },
    );
    assert.equal(host.pid, oldHost);
    const restart = host.hardware();
    const waiting = new AbortController();
    const stopped = host.request('hardware.status', {}, undefined, undefined, waiting.signal);
    waiting.abort();
    await assert.rejects(stopped, { name: 'AbortError' });
    assert.equal((await restart).engines, 0);
    assert.notEqual(host.pid, oldHost);
    const interrupted = worker('interrupted');
    const starting = assert.rejects(interrupted.start(), { code: 'runtime_closed' });
    await Promise.all([starting, interrupted.close()]);
    assert.equal((await host.hardware()).engines, 0);
    const restarted = worker('second');
    await restarted.start();
    const retries = await Promise.all(
      [0, 1].map(() => Array.fromAsync(restarted.stream('generate', params))),
    );
    for (const events of retries)
      assert.equal(events.filter((frame) => frame.event === 'complete').length, 1);
    await restarted.close();
    assert.equal((await host.hardware()).engines, 0);
  },
);

void test(
  'chat draft controls reach native sampling and both response modes return inference counters',
  native,
  async (t) => {
    const directory = await mkdtemp(join(tmpdir(), 'tylo-controls-'));
    const cleanup = nativeCleanup(t, directory);
    const path = join(directory, 'tiny');
    await checkpoint(path);
    const runtime = await InferenceService.open({ directory, executable });
    cleanup.defer(() => runtime.close());
    const { database, models, media, downloads, hub } = runtime;
    const model = await models.register(path);
    await model.load({ contextSize: 128 });
    const api = new Api({
      database,
      models,
      media,
      downloads,
      hub,
      sessions: new Sessions(database, media),
    });
    cleanup.defer(() => api.close());
    const { port } = await api.listen('127.0.0.1', 0);
    for (const stream of [false, true]) {
      const response = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          model: model.name,
          messages: [{ role: 'user', content: 'ab' }],
          max_tokens: 3,
          top_k: 1,
          enable_mtp: stream,
          mtp_max_draft_tokens: 2,
          stream,
          stream_options: { include_usage: true },
        }),
      });
      assert.equal(response.status, 200);
      const body = stream
        ? (await response.text())
            .split('\n')
            .filter((line) => line.startsWith('data: {'))
            .map((line) => parseJson<MetricsBody>(line.slice(6)))
            .find((item) => item.usage)
        : await readJson<MetricsBody>(response);
      assert.ok(body);
      assert.ok(Number.isFinite(body.mfq_metrics.prefill_tps));
      assert.ok(Number.isFinite(body.mfq_metrics.ttft_ms));
      assert.equal(body.mfq_metrics.sampling, undefined);
      const [entry] = models.metrics(model.id, 1);
      assert.partialDeepStrictEqual(entry?.metrics, {
        sampling: { enable_mtp: stream, mtp_max_draft_tokens: 2 },
      });
    }
  },
);

void test(
  'live acceptance checks the Server and unloads only the model it started',
  native,
  async (t) => {
    const directory = await mkdtemp(join(tmpdir(), 'tylo-live-'));
    const cleanup = nativeCleanup(t, directory);
    const path = join(directory, 'tiny');
    await checkpoint(path);
    const runtime = await InferenceService.open({ directory, executable });
    cleanup.defer(() => runtime.close());
    const model = await runtime.models.register(path);
    const { database, models, media, downloads, hub } = runtime;
    const api = new Api({
      database,
      models,
      media,
      downloads,
      hub,
      sessions: new Sessions(database, media),
    });
    cleanup.defer(() => api.close());
    const { port } = await api.listen('127.0.0.1', 0);
    const script = fileURLToPath(new URL('../../../bench/live_api_test.mjs', import.meta.url));
    const args = [
      script,
      '--url',
      'http://127.0.0.1:' + port,
      '--model',
      model.id,
      '--load',
      '--backend',
      process.platform === 'darwin' ? 'metal' : 'cuda',
      '--output-tokens',
      '5',
      '--requirements',
      '{"contextSize":512}',
    ];
    for (const preloaded of [false, true]) {
      if (preloaded) await model.load();
      const { stdout } = await promisify(execFile)(process.execPath, args);
      const report = parseJson<SmokeReport>(stdout);
      assert.equal(report.status, 'pass');
      const checks: { status: string; check: string }[] = report.checks;
      const passed = checks.filter((item) => item.status === 'pass').map((item) => item.check);
      for (const name of ['chat_cold', 'chat_warm_sse', 'agent_anthropic_sse'])
        assert.ok(passed.includes(name));
      assert.equal(passed.includes('model_unload'), !preloaded);
      assert.equal(model.describe().state, preloaded ? 'loaded' : 'unloaded');
    }
  },
);

void test(
  'QSA reports the loaded packed KV precision and clears it when switching to block encoding',
  native,
  async (t) => {
    if (process.platform === 'darwin') {
      t.skip('requires the CUDA block cache');
      return;
    }
    const directory = await mkdtemp(join(tmpdir(), 'tylo-packed-'));
    t.after(() => rm(directory, { recursive: true, force: true }));
    const path = join(directory, 'tiny');
    await checkpoint(path, 'qwen4');
    const runtime = await InferenceService.open({ directory, executable });
    try {
      const model = await runtime.models.register(path);
      for (const bits of [8, 3.5] as const) {
        const options = {
          contextSize: 2048,
          kvPlacement: 'ram' as const,
          kvQuantizationBits: bits,
        };
        const plan = await model.loadPlan(options);
        assert.equal(plan.tier?.indexerBytes, (2048 + 512) * (64 + 2) * 2);
        await model.load(options);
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
  },
);

void test(
  'cancel during visual preparation frees the request while the host still owns the files',
  native,
  async (t) => {
    if (
      process.platform === 'darwin' ||
      ['ffmpeg', 'ffprobe'].some((name) => spawnSync(name, ['-version']).status !== 0)
    ) {
      t.skip('requires CUDA, ffmpeg and ffprobe');
      return;
    }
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
      const image = await runtime.media.put(
        execFileSync('ffmpeg', [
          '-v',
          'error',
          '-f',
          'lavfi',
          '-i',
          'color=green:size=64x64',
          '-frames:v',
          '1',
          '-f',
          'image2pipe',
          '-vcodec',
          'png',
          '-',
        ]),
        { name: 'pixel.png', mimeType: 'image/png' },
      );
      const controller = new AbortController();
      const turn = model.generate(
        [
          {
            role: 'user',
            content: [
              { type: 'image', mediaId: image.id },
              { type: 'text', text: 'Describe.' },
            ],
          },
        ],
        { signal: controller.signal, maxTokens: 4 },
      );
      const next = turn.next();
      const workspace = await Promise.race([
        started.promise,
        next.then(() => assert.fail('media not prepared')),
      ]);
      controller.abort();
      const aborted = assert.rejects(next, { name: 'AbortError' });
      await Promise.race([
        aborted,
        sleep(1500, undefined, { ref: false }).then(() => assert.fail('stalled cancellation')),
      ]);
      assert.equal(model.describe().activeRequests, 0);
      assert.ok((await stat(join(workspace, '0.raw'))).size);
      release.resolve();
      for (let i = 0; i < 100 && (await stat(workspace).catch(() => null)); ++i) await sleep(20);
      await assert.rejects(stat(workspace), { code: 'ENOENT' });
      let completed = false;
      for await (const event of model.generate([{ role: 'user', content: 'Hello' }], {
        maxTokens: 4,
      }))
        if (event.event === 'complete') completed = true;
      assert.equal(completed, true);
    } finally {
      release.resolve();
      await runtime.close();
    }
  },
);

async function verifyVideoSession(t: TestContext, family: 'qwen4' | 'qwen3_5') {
  if (
    process.platform === 'darwin' ||
    ['ffmpeg', 'ffprobe'].some((name) => spawnSync(name, ['-version']).status !== 0)
  ) {
    t.skip('requires CUDA, ffmpeg and ffprobe');
    return;
  }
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
    const capabilities = health.model_capabilities as {
      features: Record<string, boolean>;
      media_processor: string;
    };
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
    const invalid = await fetch(
      'http://127.0.0.1:' + port + '/api/sessions/' + session.id + '/generate',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          requestId: 'bad-video',
          model: model.id,
          expectedRevision: 0,
          stream: true,
          messages: [
            {
              role: 'user',
              content: [{ type: 'video_url', video_url: { url: 'data:video/mp4;base64,YWJj' } }],
            },
          ],
        }),
      },
    );
    assert.equal(invalid.status, 422);
    assert.equal((await readJson<ErrorBody>(invalid)).error.code, 'media_invalid');
    assert.deepEqual(session.messages(), []);
    assert.deepEqual(session.requests(), []);
    assert.equal(session.snapshot().revision, 0);
    const file = join(directory, 'test.mp4');
    execFileSync('ffmpeg', [
      '-v',
      'error',
      '-f',
      'lavfi',
      '-i',
      'testsrc2=size=512x256:rate=10:duration=3',
      '-c:v',
      'mpeg4',
      file,
    ]);
    const video = await media.put(await readFile(file), {
      name: 'test.mp4',
      mimeType: 'video/mp4',
    });
    const second = join(directory, 'second.mp4');
    execFileSync('ffmpeg', [
      '-v',
      'error',
      '-f',
      'lavfi',
      '-i',
      'color=blue:size=256x256:rate=6:duration=1',
      '-c:v',
      'mpeg4',
      second,
    ]);
    const other = await media.put(await readFile(second), {
      name: 'second.mp4',
      mimeType: 'video/mp4',
    });
    const image = await media.put(
      execFileSync('ffmpeg', [
        '-v',
        'error',
        '-f',
        'lavfi',
        '-i',
        'color=green:size=256x256',
        '-frames:v',
        '1',
        '-f',
        'image2pipe',
        '-vcodec',
        'png',
        '-',
      ]),
      { name: 'green.png', mimeType: 'image/png' },
    );
    const requests = t.mock.method(models.options.host!, 'request');
    const reads = t.mock.method(media, 'read');
    let previous = 0;
    for (const content of [
      [
        { type: 'video', mediaId: video.id },
        { type: 'text', text: 'a' },
      ],
      [
        { type: 'image', mediaId: image.id },
        { type: 'video', mediaId: other.id },
        { type: 'text', text: 'a' },
      ],
      'b',
      'after cache clear',
      'after rebuild',
      'after release',
      'after eviction',
    ]) {
      const cleared = content === 'after cache clear';
      if (cleared) await model.cache('clear');
      if (content === 'after release') await model.closeContext(session.id);
      const evicted = content === 'after eviction';
      if (evicted) {
        await model.cache('budget', { target_bytes: 0, ram_target_bytes: 0, disk_target_bytes: 0 });
        const revision = session.snapshot().revision;
        // The cached videos skip decoding on the first attempt, leaving only the image.
        reads.mock.mockImplementationOnce(
          () => Promise.resolve(Buffer.alloc(0)),
          reads.mock.callCount() + 1,
        );
        const rejected = await fetch('http://127.0.0.1:' + port + '/v1/chat/completions', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-TyloInfer-Session-Id': session.id },
          body: JSON.stringify({
            model: model.name,
            messages: [{ role: 'user', content: 'rejected' }],
            max_tokens: 4,
          }),
        });
        assert.equal(rejected.status, 409, await rejected.text());
        assert.equal(session.snapshot().revision, revision);
        assert.equal(session.messages().length, 12);
      }
      const response = await fetch('http://127.0.0.1:' + port + '/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-TyloInfer-Session-Id': session.id },
        body: JSON.stringify({
          model: model.name,
          messages: [{ role: 'user', content }],
          max_tokens: 4,
          top_k: 1,
        }),
      });
      const result = await readJson<CompletionUsageBody>(response);
      assert.equal(response.status, 200, JSON.stringify(result));
      assert.ok(
        result.usage.prompt_tokens > Math.max(384, previous),
        JSON.stringify({ family, previous, usage: result.usage }),
      );
      if (cleared || evicted) assert.equal(result.usage.prompt_tokens_details.cached_tokens, 0);
      else if (content === 'after release')
        assert.equal(result.usage.prompt_tokens_details.cached_tokens, 0);
      else if (previous)
        assert.ok(
          result.usage.prompt_tokens_details.cached_tokens >= previous - 1,
          JSON.stringify(result.usage),
        );
      assert.equal(result.usage.completion_tokens, 4);
      previous = result.usage.prompt_tokens;
    }
    assert.equal(session.messages().length, 14);
    const prepared = requests.mock.calls
      .filter(({ arguments: [op] }) => op === 'model.prepare')
      .map(({ arguments: [, params] }) =>
        (params!.inputs as { type: string; cached_hash?: string }[])
          .filter((item) => item.type === 'video_url')
          .map((item) => !!item.cached_hash),
      );
    assert.deepEqual(prepared, [
      [false],
      [true, false],
      [true, true],
      [false, false],
      [true, true],
      [false, false],
      [true, true],
      [false, false],
    ]);
    assert.deepEqual(
      reads.mock.calls.map((call) => call.arguments[0]).filter((id) => id !== image.id),
      [video.id, other.id, video.id, other.id, video.id, other.id, video.id, video.id, other.id],
    );
  } finally {
    try {
      await api.close();
    } finally {
      await runtime.close();
    }
  }
}

for (const family of ['qwen4', 'qwen3_5'] as const) {
  void test(
    `${family} CUDA reuses a video prefix across mixed attachments and text follow-ups`,
    native,
    (t) => verifyVideoSession(t, family),
  );
}

for (const family of ['D1', 'D3'] as const) {
  const decisionModel = process.env['TYLOINFER_TEST_' + family + '_MODEL'];
  void test(
    'native ' +
      family +
      ' decisions survive text, media and a rejected request through the local API',
    {
      ...native,
      skip: native.skip || !decisionModel,
      timeout: 120_000,
    },
    async (t) => {
      const directory = await mkdtemp(join(tmpdir(), 'tylo-decide-'));
      t.after(() => rm(directory, { recursive: true, force: true }));
      const runtime = await InferenceService.open({ directory, executable });
      const { database, models, media, downloads, hub } = runtime;
      const api = new Api({
        database,
        models,
        media,
        downloads,
        hub,
        sessions: new Sessions(database, media),
      });
      try {
        const model = await models.register(decisionModel!);
        const summary = model.describe().summary;
        assert.equal(summary?.structuredDecisions, true);
        const options = nativeCacheOptions(
          {
            automaticContext: true,
            maxContextSize: 4096,
            kvQuantizationBits: 8,
            streamLayerWeights: true,
          },
          false,
          summary?.architecture,
          summary?.structuredDecisions,
        );
        const plan = await model.loadPlan(options);
        assert.equal(plan.usable, true, plan.reason);
        assert.equal(plan.contextSize, 4096);
        if (family === 'D1') {
          assert.equal(plan.kvBytes, 0);
          assert.equal(options.kvQuantizationBits, 0);
          assert.ok(summary?.decisionMemory?.stream_vram_bytes);
        } else assert.equal(options.kvQuantizationBits, 8);
        await model.load(options);
        const { port } = await api.listen('127.0.0.1', 0);
        const call = (path: string, extra: Record<string, unknown> = {}) =>
          fetch('http://127.0.0.1:' + port + path, {
            method: 'POST',
            headers: { 'content-type': 'application/json' },
            body: JSON.stringify({
              model: model.name,
              state: 'A green circle.',
              questions: { green: { type: 'noul', instructions: 'Does the input mention green?' } },
              ...extra,
            }),
          });
        const check = async (response: Response) => {
          const result = await readJson<DecisionBody>(response);
          assert.equal(response.status, 200, JSON.stringify(result));
          assert.equal(result.answers?.green?.type, 'noul');
        };
        await check(await call('/v1/systemone'));
        assert.equal((await call('/v1/decisions', { questions: {} })).status, 400);
        const health = await model.capabilities();
        const decision = health.decision_capabilities as { features?: { image_input?: boolean } };
        await t.test(
          decision?.features?.image_input
            ? 'accepts an image and a video together'
            : 'rejects images on a text-only checkpoint',
          async (child) => {
            if (!decision?.features?.image_input) {
              const response = await call('/v1/decisions', {
                images: ['data:image/png;base64,iVBORw0KGgo='],
              });
              assert.equal(response.status, 422);
              assert.equal((await readJson<ErrorBody>(response)).error.code, 'image_unavailable');
              return;
            }
            if (['ffmpeg', 'ffprobe'].some((name) => spawnSync(name, ['-version']).status !== 0)) {
              child.skip('requires ffmpeg and ffprobe');
              return;
            }
            const png = execFileSync('ffmpeg', [
              '-v',
              'error',
              '-f',
              'lavfi',
              '-i',
              'color=green:size=256x256',
              '-frames:v',
              '1',
              '-f',
              'image2pipe',
              '-vcodec',
              'png',
              '-',
            ]);
            const clip = join(directory, 'sample.mp4');
            execFileSync('ffmpeg', [
              '-v',
              'error',
              '-f',
              'lavfi',
              '-i',
              'color=green:size=256x256:rate=6:duration=1',
              '-c:v',
              'mpeg4',
              clip,
            ]);
            const mediaRequest = {
              images: ['data:image/png;base64,' + png.toString('base64')],
              videos: ['data:video/mp4;base64,' + (await readFile(clip)).toString('base64')],
            };
            const requests = t.mock.method(models.options.host!, 'request');
            const results = await Promise.all(
              Array.from({ length: 4 }, () => call('/v1/decisions', mediaRequest)),
            );
            for (const response of results) await check(response);
            assert.ok(requests.mock.calls.some((call) => call.arguments[0] === 'model.prepare'));
          },
        );
        await check(await call('/api/models/' + model.id + '/decide'));
        assert.equal(model.describe().activeRequests, 0);
      } finally {
        try {
          await api.close();
        } finally {
          await runtime.close();
        }
      }
    },
  );
}

for (const family of ['qwen4', 'qwen4_exp'] as const) {
  void test(
    family + ' loads and decodes single and batched inputs through the shared runtime',
    native,
    async (t) => {
      const directory = await mkdtemp(join(tmpdir(), 'tylo-family-'));
      const cleanup = nativeCleanup(t, directory);
      const path = join(directory, 'tiny');
      await checkpoint(path, family);
      const runtime = await InferenceService.open({
        directory,
        executable,
        maxRequests: 2,
        runtimeEnvironment: { TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB: '0.125' },
      });
      cleanup.defer(() => runtime.close());
      const model = await runtime.models.register(path);
      await model.load({ contextSize: 128, maxConcurrentRequests: 2, prefixCache: false });
      const health = await model.capabilities();
      assert.equal(health.model_type, family);
      assert.ok(Array.isArray(health.optimization_packages));
      if (family === 'qwen4_exp') assert.ok(!health.optimization_packages.includes('qwen4'));
      const generate = async (content: string) => {
        let text = '',
          tokens = 0,
          complete = 0;
        for await (const event of model.generate([{ role: 'user', content }], {
          maxTokens: 6,
          topK: 1,
          temperature: 0,
          enableMtp: false,
        })) {
          if (event.event === 'delta') text += event.delta?.content ?? '';
          if (event.event === 'usage') tokens = event.usage!.completion_tokens;
          if (event.event === 'complete') complete++;
        }
        assert.equal(complete, 1);
        assert.equal(tokens, 6);
        return text;
      };
      const single = await generate('ab');
      const paired = await Promise.all([generate('ab'), generate('abab')]);
      assert.equal(paired[0], single);
      assert.equal(model.describe().activeRequests, 0);
    },
  );
}
