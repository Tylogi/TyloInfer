import { itemAt } from '../../../shared/tests/itemAt.ts';
import { ReasoningEffortId } from '@deepseek-ai/dsh-llm';
import { SessionId } from '@deepseek-ai/dsh-session/types';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtemp, rm, writeFile, readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ServerError } from '#plugin-shared/inference/errors';
import { InferenceService } from '#plugin-shared/inference/service';
import { EngineAdapter, PROVIDER } from '#plugin-host/engine';
import { createRpcHandler } from '#plugin-host/rpc';
import { PluginService } from '#plugin-host/service';
import { installLoopNotice } from '#plugin-host/loop-notice';

test('plugin HTTP API shares models, listener changes, and authentication with the owner controls', async (t) => {
  const f = await fixture(t);
  const service = new PluginService(f.runtime);
  await service.api.listen('127.0.0.1', 0);
  t.after(() => service.close());
  const rpc = createRpcHandler(f.runtime, 'test', 5000, 300000, service);
  const call = (endpoint: string, payload = {}, peer: any = owner) =>
    rpc(endpoint, payload, undefined, peer);
  const info = await call('service/get');
  assert.equal(info.ok, true);
  if (!info.ok) return;
  const base = info.value.openai_base_url;
  await f.model.load({ contextSize: 512 });
  const list = await (await fetch(base + '/models')).json();
  assert.ok(list.data.some((model: any) => model.id === f.model.name));
  const enabled = await call('service/authentication', { enabled: true });
  assert.equal(enabled.ok, true);
  if (!enabled.ok) return;
  assert.equal((await fetch(base + '/models')).status, 401);
  assert.equal(
    (await fetch(base + '/models', { headers: { Authorization: 'Bearer ' + enabled.value.token } }))
      .status,
    200,
  );
  const changed = await call('service/authentication', {
    enabled: true,
    apiKey: 'test-custom-key',
  });
  assert.equal(changed.ok, true);
  assert.equal(
    (await fetch(base + '/models', { headers: { Authorization: 'Bearer ' + enabled.value.token } }))
      .status,
    401,
  );
  assert.equal(
    (await fetch(base + '/models', { headers: { 'x-api-key': 'test-custom-key' } })).status,
    200,
  );
  assert.equal(
    (await call('service/authentication', { enabled: false }, { principal: { kind: 'guest' } })).ok,
    false,
  );
  assert.equal((await call('service/authentication', { enabled: false })).ok, true);
  assert.equal((await fetch(base + '/models')).status, 200);
  const occupied = new PluginService(f.runtime);
  await occupied.api.listen('127.0.0.1', 0);
  t.after(() => occupied.close());
  assert.equal((await call('service/listen', { host: '0.0.0.0' })).ok, false);
  assert.equal((await call('service/listen', { port: 70000 })).ok, false);
  const nextPort = occupied.api.address.port;
  const saved = await call('service/listen', { port: nextPort });
  assert.ok(saved.ok);
  assert.equal(saved.value.port, info.value.port);
  assert.equal(saved.value.configuredPort, nextPort);
  assert.equal((await call('service/authentication', { enabled: true })).ok, true);
  const network = await call('service/listen', { host: '0.0.0.0' });
  assert.ok(network.ok);
  assert.equal(network.value.host, '127.0.0.1');
  assert.equal(network.value.configuredHost, '0.0.0.0');
  assert.equal(network.value.configuredPort, nextPort);
  assert.equal((await call('service/authentication', { enabled: false })).ok, false);
  assert.equal((await call('service/listen', { host: '127.0.0.1' })).ok, true);
  assert.equal((await call('service/authentication', { enabled: false })).ok, true);
  assert.equal((await fetch(base + '/models')).status, 200);
  await f.model.unload();
  await call('models/load', { id: f.model.id, options: { contextSize: 512 } });
  const jobs = await call('operations/list');
  assert.equal(jobs.ok, true);
  if (!jobs.ok) return;
  assert.equal(jobs.value.jobs.length, 1);
  assert.equal(jobs.value.jobs[0].status, 'succeeded');
  assert.equal(JSON.stringify(jobs.value).includes(enabled.value.token), false);
  await call('operations/remove', { id: jobs.value.jobs[0].id, confirmed: true });
  assert.equal(f.model.describe().state, 'loaded');
});

test('plugin startup uses an available port when the saved port is occupied', async (t) => {
  const f = await fixture(t);
  const occupied = new PluginService(f.runtime);
  const service = new PluginService(f.runtime);
  t.after(async () => {
    await service.close();
    await occupied.close();
  });
  const saved = await occupied.api.listen('127.0.0.1', 0, true);
  await service.start();
  assert.notEqual(service.api.address.port, saved.port);
  assert.equal((await fetch(service.snapshot().openai_base_url + '/models')).status, 200);
  assert.deepEqual(f.runtime.database.getSetting('listener', null), saved);
});

const owner = { principal: { kind: 'owner' } };
const hardware = async () => ({
  backend: 'cuda' as const,
  cpuName: 'fixture',
  cpuCores: 1,
  memoryArchitecture: 'unknown' as const,
  host: { totalBytes: 2 ** 30, availableBytes: 2 ** 30 },
  devices: [],
});
async function fixture(t: any, ...args: string[]) {
  const directory = await mkdtemp(join(tmpdir(), 'tylo-plugin-'));
  let cleaned = 0;
  const options = {
    directory,
    executable: process.execPath,
    runtimeArguments: [
      fileURLToPath(new URL('../../../server/tests/fixtures/engine.mjs', import.meta.url)),
      ...args,
    ],
    hardware,
    startupTimeoutMs: 2000,
  };
  const runtime = await InferenceService.open(options);
  t.after(async () => {
    try {
      await runtime.close();
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
  const path = join(directory, 'fixture.tq');
  await writeFile(path, 'weights');
  const rpc = createRpcHandler(runtime, 'test');
  const call = (endpoint: string, payload: any, signal?: AbortSignal, peer: any = owner) =>
    rpc(endpoint, payload, signal, peer);
  const model = await runtime.models.register(path);
  const generate = t.mock.method(model, 'generate').mock;
  t.mock.method(model, 'prepareInput', async (messages: any) => {
    return {
      messages: messages.map((message: any) => ({
        ...message,
        content: Array.isArray(message.content) ? 'prepared image' : message.content,
      })),
      async cleanup() {
        cleaned++;
      },
    };
  });
  return { runtime, options, path, model, call, generate, cleaned: () => cleaned };
}
const request = (model: string, text: string) => ({
  provider: PROVIDER,
  model,
  messages: [{ role: 'user' as const, content: [{ type: 'text' as const, text }] }],
});
async function collect(stream: AsyncIterable<any>) {
  const result = [];
  for await (const item of stream) result.push(item);
  return result;
}

test(
  'the plugin tracks expert bytes and waits while loading advances',
  { timeout: 10000 },
  async (t) => {
    const f = await fixture(t, '--progressive-load');
    const rpc = createRpcHandler(f.runtime, 'test', 5000, 600);
    const loading = rpc('models/load', { id: f.model.id, options: {} }, undefined, owner);
    for (let i = 0; i < 80 && !f.model.describe().loadProgress; i++)
      await new Promise((resolve) => setTimeout(resolve, 10));
    const jobs = await rpc('operations/list', {}, undefined, owner);
    const loaded = await loading;
    assert.ok(jobs.ok);
    const data = jobs.value.jobs[0].progress_data;
    assert.equal(data.phase, 'experts');
    assert.equal(data.total, 5000);
    assert.equal(data.completed_layers, undefined);
    assert.equal(jobs.value.jobs[0].progress, data.completed / data.total);
    assert.ok(loaded.ok);
    assert.equal(loaded.value.state, 'loaded');
  },
);

test('aborting Studio analysis cancels the model inspection', async (t) => {
  const f = await fixture(t);
  const controller = new AbortController();
  const started = Promise.withResolvers<AbortSignal>();
  t.mock.method(f.model, 'analysis', async (signal?: AbortSignal) => {
    assert.ok(signal);
    started.resolve(signal);
    await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
    signal.throwIfAborted();
  });
  const read = f.call(
    'studio/read',
    { resource: 'analysis', model: f.model.id },
    controller.signal,
  );
  const signal = await started.promise;
  controller.abort();
  assert.equal((await read).ok, false);
  assert.ok(signal.aborted);
});

for (const [first, second, method] of [
  ['status', 'instances', 'capabilities'],
  ['analysis', 'cache_profile', 'analysis'],
  ['cache_profile', 'analysis', 'analysis'],
] as const)
  for (const cancelBoth of [false, true]) {
    test(
      'Studio shares ' +
        first +
        ' and ' +
        second +
        ' when cancelling ' +
        (cancelBoth ? 'both' : 'one'),
      { timeout: 5000 },
      async (t) => {
        const f = await fixture(t);
        if (method === 'capabilities') {
          await f.model.load({ contextSize: 256 });
          t.mock.method(f.model, 'status', async () => ({
            ...f.model.describe(),
            runtime: { instance_id: 'shared' },
          }));
        }
        const entered = Promise.withResolvers<AbortSignal>();
        const result = Promise.withResolvers<Record<string, unknown>>();
        const probe = t.mock.method(f.model, method, async (signal: AbortSignal) => {
          entered.resolve(signal);
          signal.addEventListener('abort', () => result.reject(signal.reason), { once: true });
          return result.promise;
        });
        const a = new AbortController(),
          b = new AbortController();
        const read = (resource: string, signal: AbortSignal) =>
          f.call('studio/read', { resource, model: f.model.id }, signal);
        const one = read(first, a.signal);
        const shared = await entered.promise;
        const two = read(second, b.signal);
        await new Promise((resolve) => setImmediate(resolve));
        a.abort();
        assert.equal((await one).ok, false);
        assert.equal(shared.aborted, false);
        if (cancelBoth) b.abort();
        else result.resolve({ backend: 'cuda', config: {}, tensors: {} });
        assert.equal((await two).ok, !cancelBoth);
        assert.equal(shared.aborted, cancelBoth);
        assert.equal(probe.mock.callCount(), 1);
      },
    );
  }

test('Studio reads provide complete page data through the owner RPC', async (t) => {
  const f = await fixture(t);
  let inspections = 0;
  t.mock.method(f.model, 'analysis', async () => {
    inspections++;
    return {
      config: {
        model_type: 'qwen3',
        num_hidden_layers: 2,
        hidden_size: 256,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        max_position_embeddings: 32768,
      },
      paths: [f.path],
      tensors: {
        'layers.0.q_proj.weight': {
          shape: [256, 256],
          nbytes: 32768,
          dtype: 'Q4_K',
          category: 'attention',
          projection: 'q',
          layer: 0,
        },
      },
    };
  });
  t.mock.method(f.model, 'capabilities', async () => ({ backend: 'cuda', mtp_available: true }));
  const idle = await f.call('studio/read', { resource: 'status' });
  assert.equal(idle.ok && idle.value.backend, 'cuda');
  const catalog = await f.call('studio/read', { resource: 'catalog' });
  assert.equal(catalog.ok, true);
  if (!catalog.ok) return;
  assert.equal(catalog.value.data[0].id, f.model.id);
  assert.equal(catalog.value.data[0].tensor_count, 1);
  assert.equal(catalog.value.data[0].estimated_resident_weight_bytes, 32768);
  await f.call('studio/read', { resource: 'catalog' });
  assert.equal(inspections, 0);
  await f.model.load({ contextSize: 512 });
  for (const resource of ['status', 'instances', 'serving', 'analysis', 'cache_profile']) {
    const result = await f.call('studio/read', { resource, model: f.model.id });
    assert.equal(result.ok, true, resource);
    if (!result.ok) continue;
    if (resource === 'status') {
      assert.equal(result.value.backend, 'cuda');
      assert.equal(result.value.instance_id, f.model.id);
    }
    if (resource === 'instances') {
      assert.equal(result.value.data[0].state, 'ready');
      assert.equal(result.value.data[0].model, f.model.describe().name);
    }
    if (resource === 'analysis') {
      assert.equal(result.value.cache_profile.max_context, 32768);
      assert.equal(result.value.layer_count, 2);
      assert.equal(result.value.tensors[0].format, 'Q4_K');
    }
    if (resource === 'serving')
      assert.equal(result.value.activity[0].model, f.model.describe().name);
  }
  const folder = await f.call('studio/read', { resource: 'directory', path: f.options.directory });
  assert.partialDeepStrictEqual(folder, { ok: true, value: { files: [{ name: 'fixture.tq' }] } });
  assert.equal(
    (
      await f.call('studio/read', { resource: 'catalog' }, undefined, {
        principal: { kind: 'guest' },
      })
    ).ok,
    false,
  );
  assert.equal(
    (await f.call('studio/read', { resource: 'analysis', model: '../escape' })).ok,
    false,
  );
  const changed = await f.call('policy/configure', { mtpEnabled: false });
  assert.equal(changed.ok, true);
  assert.equal(f.runtime.models.policy.mtpEnabled, false);
  const policy = await f.call('studio/read', { resource: 'policy' });
  if (policy.ok) assert.equal(policy.value.mtpEnabled, false);
  assert.equal((await f.call('policy/configure', { arbitrary: 1 })).ok, false);
  assert.equal(
    (
      await f.call('policy/configure', { mtpEnabled: true }, undefined, {
        principal: { kind: 'guest' },
      })
    ).ok,
    false,
  );
});

test('Studio refreshes capabilities when the same model gets a new worker between polls', async (t) => {
  const f = await fixture(t);
  await f.model.load({ contextSize: 256 });
  let instance = 'one',
    probes = 0;
  t.mock.method(f.model, 'status', async () => ({
    ...f.model.describe(),
    runtime: { instance_id: instance },
  }));
  t.mock.method(f.model, 'capabilities', async () => {
    ++probes;
    return { mtp_available: instance === 'one', vision_available: instance === 'two' };
  });
  const read = async () => {
    const result = await f.call('studio/read', { resource: 'status', model: f.model.id });
    assert.ok(result.ok);
    return [result.value.mtp_available, result.value.vision_available];
  };
  assert.deepEqual(await read(), [true, false]);
  assert.deepEqual(await read(), [true, false]);
  assert.equal(probes, 1);
  await f.model.configure({ contextSize: 512 });
  instance = 'two';
  assert.deepEqual(await read(), [false, true]);
  assert.equal(probes, 2);
});

test('plugin manages models and generates through stdio with HTTP unavailable', async (t) => {
  t.mock.method(globalThis, 'fetch', () => {
    throw new Error('HTTP must not be used');
  });
  const f = await fixture(t);
  const adapter = new EngineAdapter(f.runtime.models);
  assert.deepEqual(await adapter.listModels(PROVIDER), []);
  assert.equal(
    (await f.call('models/load', { id: f.model.id, options: { contextSize: 4096 } })).ok,
    true,
  );
  assert.equal((await adapter.listModels(PROVIDER))[0]?.id, f.model.id);
  const info = await adapter.resolveModel(PROVIDER, f.model.id);
  assert.equal(info.context?.contextWindow, 4096);
  assert.equal(info.inputModalities, undefined);
  const chunks = await collect(
    adapter.stream({
      ...request(f.model.id, '你好'),
      maxTokens: 17,
      temperature: 0.25,
      system: 'Be concise',
      sessionId: SessionId('conversation-1'),
    }),
  );
  assert.deepEqual(chunks.find((chunk) => chunk.type === 'block-end').block, {
    type: 'text',
    text: '你好',
  });
  assert.deepEqual(chunks.at(-1), { type: 'finish', reason: { kind: 'stop' } });
  const [messages, options] = f.generate.calls[0].arguments;
  assert.deepEqual(messages[0], { role: 'system', content: 'Be concise' });
  assert.equal(options.maxTokens, 17);
  assert.equal(options.temperature, 0.25);
  assert.equal(options.template, undefined);
  assert.equal(options.sessionId, 'conversation-1');
  assert.equal(f.cleaned(), 1);
  assert.equal((await f.call('models/unload', { id: f.model.id })).ok, true);
  assert.equal(f.model.describe().state, 'unloaded');
});

test('background title requests do not claim the conversation session', async (t) => {
  const f = await fixture(t);
  await f.model.load({ contextSize: 4096 });
  const idle = Promise.withResolvers<void>();
  const adapter = new EngineAdapter(f.runtime.models, undefined, undefined, (id) =>
    id === 'conversation-1' ? idle.promise : undefined,
  );
  const conversation = { ...request(f.model.id, 'Hello'), sessionId: SessionId('conversation-1') };
  const title = {
    ...request(f.model.id, 'Title'),
    sessionId: conversation.sessionId,
    purpose: 'session-title',
  };
  const controller = new AbortController();
  const cancelled = collect(adapter.stream({ ...title, signal: controller.signal }));
  controller.abort();
  await assert.rejects(cancelled, { name: 'AbortError' });
  const pending = collect(adapter.stream(title));
  await collect(adapter.stream(conversation));
  assert.equal(f.generate.calls.length, 1);
  idle.resolve();
  await pending;
  const sessions = Object.fromEntries(
    f.generate.calls.map(({ arguments: [messages, options] }: any) => [
      messages[0].content,
      options.sessionId,
    ]),
  );
  assert.deepEqual(sessions, { Hello: 'conversation-1', Title: undefined });
  assert.equal(title.sessionId, 'conversation-1');
  assert.equal(f.generate.calls[0]!.arguments[1].prefixCache, undefined);
  assert.equal(f.generate.calls[1]!.arguments[1].prefixCache, false);
});

test('a tool reminder is delivered once and never leaks into the next prompt', async (t) => {
  const f = await fixture(t);
  await f.model.load({ contextSize: 4096 });
  const local = { model: { current: () => ({ provider: PROVIDER }) } };
  const hooks = new Map();
  const take = installLoopNotice({
    on: (key: string, handler: unknown) => hooks.set(key, handler),
    get: () => new Map([['local', local]]),
  });
  const repeat = () => {
    for (let i = 0; i < 3; ++i)
      hooks.get('tools/result')(
        {
          agent: local,
          toolStep: {},
          name: 'read',
          arguments: {},
          signal: new AbortController().signal,
          callId: 'result',
          rootCallId: 'result',
        },
        { isError: false, content: [] },
      );
  };
  const adapter = new EngineAdapter(f.runtime.models, undefined, undefined, undefined, take);
  const sessionId = SessionId('local');
  const initial = request(f.model.id, 'Inspect');
  const history = [
    ...initial.messages,
    { role: 'tool', toolCallId: 'result', content: [{ type: 'text', text: 'Done' }] },
  ];
  repeat();
  assert.equal(take('unrelated', 'result'), undefined);
  await collect(adapter.stream({ ...initial, sessionId, messages: history } as any));
  assert.match(f.generate.calls[0]!.arguments[0].at(-1).content, /unchanged results/);
  assert.equal(history.length, 2);
  await collect(adapter.stream({ ...request(f.model.id, 'Read it again'), sessionId }));
  assert.equal(f.generate.calls[1]!.arguments[0].at(-1).content, 'Read it again');
  repeat();
  assert.equal(take(sessionId, 'different'), undefined);
  assert.equal(take(sessionId, 'result'), undefined);
  repeat();
  hooks.get('agent/status')({ agent: local, status: 'idle' });
  assert.equal(take(sessionId, 'result'), undefined);
});

test('DSH reminders stay on their tool step and do not duplicate local notices', async (t) => {
  const f = await fixture(t);
  await f.model.load({ contextSize: 4096 });
  const adapter = new EngineAdapter(
    f.runtime.models,
    undefined,
    undefined,
    undefined,
    (_, id) => id && 'Local reminder',
  );
  const original = request(f.model.id, 'Read');
  const reminder = {
    role: 'user',
    source: { kind: 'repeat-tool-reminder', form: 'notice' },
    content: [{ type: 'text', text: 'DSH reminder' }],
  };
  const history = [
    ...original.messages,
    { role: 'tool', toolCallId: 'result', content: [{ type: 'text', text: 'Data' }] },
    reminder,
  ];
  const send = (messages: unknown[]) =>
    collect(adapter.stream({ ...original, sessionId: 'local', messages } as any));
  await send(history);
  assert.deepEqual(
    f.generate.calls[0]!.arguments[0].map((message: any) => message.content),
    ['Read', 'Data', 'DSH reminder'],
  );
  const context = {
    ...reminder,
    source: { kind: 'context', form: 'notice' },
    content: [{ type: 'text', text: 'Context' }],
  };
  await send([...history, ...request(f.model.id, 'Read again').messages, context]);
  assert.deepEqual(
    f.generate.calls[1]!.arguments[0].map((message: any) => message.content),
    ['Read', 'Data', 'Read again', 'Context'],
  );
});

test('only unchanged tool cycles notify the local agent, with bounded reminders', () => {
  const hooks = new Map();
  const notices: string[] = [];
  const local = { model: { current: () => ({ provider: PROVIDER }) } };
  const other = { model: { current: () => ({ provider: 'other' }) } };
  const take = installLoopNotice({
    on: (key: string, handler: unknown) => hooks.set(key, handler),
    get: () =>
      new Map([
        ['local', local],
        ['other', other],
      ]),
  });
  const call = (name: string, result: number, agent = local, toolStep = {}, file = 'a') => {
    hooks.get('tools/result')(
      {
        agent,
        toolStep,
        name,
        arguments: { file },
        signal: new AbortController().signal,
        callId: 'call',
        rootCallId: 'call',
      },
      { isError: false, content: [{ type: 'text', text: String(result) }] },
    );
    const notice = take(agent === local ? 'local' : 'other', 'call');
    if (notice) notices.push(notice);
  };
  const parallel = {};
  for (let i = 0; i < 6; i++) call('read', i);
  for (let i = 0; i < 6; i++) call('read', 0, local, {}, String(i));
  for (let i = 0; i < 6; i++) call('read', 0, other);
  for (let i = 0; i < 6; i++) call('read', 0, local, parallel);
  for (let i = 0; i < 2; i++) {
    call('edit', 1);
    call('test', 2);
  }
  assert.equal(notices.length, 0);
  call('edit', 1);
  call('test', 2);
  assert.equal(notices.length, 1);
  assert.match(notices[0]!, /unchanged results/);
  assert.equal(take('local', 'call'), undefined);
  hooks.get('agent/status')({ agent: local, status: 'idle' });
  call('test', 2);
  call('test', 2);
  assert.equal(notices.length, 1);
  call('test', 2);
  assert.equal(notices.length, 2);
  hooks.get('agent/status')({ agent: local, status: 'idle' });
  for (let i = 0; i < 3; i++) {
    call('edit', 1, local, {}, String(i));
    call('test', 2);
  }
  assert.equal(notices.length, 2);
  hooks.get('agent/status')({ agent: local, status: 'idle' });
  for (let i = 0; i < 5; i++) {
    call('edit', 1);
    call('test', i);
  }
  assert.equal(notices.length, 2);
  hooks.get('agent/status')({ agent: local, status: 'idle' });
  for (let i = 0; i < 3; i++) {
    if (i === 1) call('read', i);
    call('edit', 1);
    call('test', 2);
  }
  assert.equal(notices.length, 3);
  for (let i = 0; i < 2; i++) call('test', 2);
  assert.equal(notices.length, 3);
  call('test', 2);
  assert.equal(notices.length, 4);
  for (let i = 0; i < 30; i++) call('test', 2);
  assert.equal(notices.length, 4);
  hooks.get('agent/status')({ agent: local, status: 'idle' });
  call('test', 2);
  call('test', 2);
  call('read', 3);
  call('test', 2);
  assert.equal(notices.length, 4);
  call('test', 2);
  assert.equal(notices.length, 5);
  hooks.get('agent/status')({ agent: local, status: 'idle' });
  call('edit', 1);
  call('test', 2);
  call('edit', 1);
  call('read', 3);
  call('test', 2);
  assert.equal(notices.length, 5);
  call('edit', 1);
  call('test', 2);
  assert.equal(notices.length, 6);
});

test('DSH selects an advertised effort instead of inserting another default row', async (t) => {
  const f = await fixture(t);
  const runtime = {
    sampling_defaults: { enable_thinking: true },
    chat_template_capabilities: {
      thinking: { supported: true },
      reasoning_effort: { values: ['high'] },
    },
  };
  t.mock.method(f.model, 'status', async () => ({ runtime }));
  const adapter = new EngineAdapter(f.runtime.models);
  const info = await adapter.resolveModel(PROVIDER, f.model.id);
  assert.equal(info.reasoning?.defaultEffort, 'on');
  assert.deepEqual(
    info.reasoning?.efforts.map((e) => e.name),
    ['off', 'default', 'high'],
  );
  runtime.sampling_defaults.enable_thinking = false;
  assert.equal((await adapter.resolveModel(PROVIDER, f.model.id)).reasoning?.defaultEffort, 'off');
});

test('DSH exposes only supported Thinking controls and passes per-model generation settings to the engine', async (t) => {
  const f = await fixture(t);
  const defaults = {
    reasoningEffort: 'high',
    temperature: 0.6,
    maxTokens: 128,
    topK: 12,
    topP: 0.9,
    seed: 0,
  };
  const adapter = new EngineAdapter(f.runtime.models, undefined, (id) =>
    id === f.model.id ? defaults : {},
  );
  assert.equal((await adapter.resolveModel(PROVIDER, f.model.id)).reasoning, undefined);
  t.mock.method(f.model, 'status', async () => ({
    runtime: {
      chat_template_capabilities: {
        thinking: { supported: true },
        reasoning_effort: { values: ['high', 'max'] },
      },
    },
  }));
  const info = await adapter.resolveModel(PROVIDER, f.model.id);
  assert.deepEqual(
    info.reasoning?.efforts.map((e) => e.id),
    ['off', 'on', 'high', 'max'],
  );
  assert.deepEqual(
    info.reasoning?.efforts.map((e) => e.name),
    ['off', 'default', 'high', 'max'],
  );
  assert.equal(info.reasoning?.defaultEffort, 'high');
  assert.equal(info.defaultMaxTokens, 128);
  await collect(
    adapter.stream({
      ...request(f.model.id, 'hello'),
      reasoningEffort: info.reasoning?.defaultEffort,
    }),
  );
  const options = f.generate.calls[0].arguments[1];
  assert.deepEqual(options.template, { enable_thinking: true, reasoning_effort: 'high' });
  assert.equal(options.temperature, 0.6);
  assert.equal(options.maxTokens, 128);
  for (const effort of ['off', 'on', 'max']) {
    await collect(
      adapter.stream({
        ...request(f.model.id, 'hello'),
        reasoningEffort: ReasoningEffortId(effort),
        temperature: 0,
        maxTokens: 16,
      }),
    );
    const options = f.generate.calls.at(-1).arguments[1];
    assert.deepEqual(
      options.template,
      effort === 'max'
        ? { enable_thinking: true, reasoning_effort: 'max' }
        : { enable_thinking: effort === 'on' },
    );
    assert.equal(options.temperature, 0);
    assert.equal(options.maxTokens, 16);
    assert.equal(options.topK, 12);
    assert.equal(options.topP, 0.9);
    assert.equal(options.seed, 0);
  }
});

test('engine adapter preserves reasoning, tool fragments, token usage and tool history', async (t) => {
  const f = await fixture(t);
  const adapter = new EngineAdapter(f.runtime.models);
  const chunks = await collect(
    adapter.stream({
      ...request(f.model.id, 'fixture:tools'),
      tools: [
        {
          name: 'weather',
          description: 'Get weather',
          parameters: { type: 'object', properties: { city: { type: 'string' } } },
        },
      ],
    }),
  );
  const blocks = chunks.filter((chunk) => chunk.type === 'block-end').map((chunk) => chunk.block);
  assert.deepEqual(blocks, [
    { type: 'reasoning', text: 'Thinking' },
    { type: 'tool-call', id: 'call-1', name: 'weather', arguments: '{"city":"上海"}' },
  ]);
  assert.deepEqual(chunks.find((chunk) => chunk.type === 'usage').usage, {
    inputTokens: 1,
    outputTokens: 3,
    totalTokens: 5,
    cacheReadTokens: 1,
  });
  assert.deepEqual(chunks.at(-1).reason, { kind: 'tool-calls' });
  assert.equal(f.generate.calls[0].arguments[1].tools[0].function.name, 'weather');
  const history: any = [
    { role: 'assistant', content: blocks },
    { role: 'tool', toolCallId: 'call-1', content: [{ type: 'text', text: '晴天' }] },
  ];
  await collect(adapter.stream({ provider: PROVIDER, model: f.model.id, messages: history }));
  const [messages] = f.generate.calls[1].arguments;
  assert.equal(messages[0].reasoning_content, 'Thinking');
  assert.equal(messages[0].tool_calls[0].function.arguments, '{"city":"上海"}');
  assert.equal(messages[1].tool_call_id, 'call-1');
  const limited = await collect(adapter.stream(request(f.model.id, 'fixture:length')));
  assert.deepEqual(limited.at(-1).reason, { kind: 'max-tokens' });
  const truncated = await collect(adapter.stream(request(f.model.id, 'fixture:truncated-tool')));
  assert.deepEqual(truncated.at(-1).reason, { kind: 'max-tokens' });
  await assert.rejects(collect(adapter.stream(request(f.model.id, 'fixture:canceled'))), {
    name: 'AbortError',
  });
  f.generate.mockImplementationOnce(async function* () {
    yield Promise.reject(
      new ServerError(499, 'generation_cancelled', 'Remote generation was cancelled'),
    );
  });
  await assert.rejects(collect(adapter.stream(request(f.model.id, 'remote'))), {
    name: 'AbortError',
  });
});

test('tool calls reach the agent only after the whole batch validates', async (t) => {
  const f = await fixture(t);
  const adapter = new EngineAdapter(f.runtime.models);
  for (const kind of [
    'truncated-tool',
    'invalid-tool-args',
    'missing-tool',
    'missing-tool-id',
    'duplicate-id',
    'invalid-tool-type',
    'failed-finish',
  ]) {
    const chunks: Awaited<ReturnType<typeof collect>> = [];
    const consume = async () => {
      for await (const chunk of adapter.stream(request(f.model.id, 'fixture:' + kind)))
        chunks.push(chunk);
    };
    if (kind === 'truncated-tool') {
      await consume();
      assert.equal(chunks.at(-1).reason.kind, 'max-tokens');
    } else await assert.rejects(consume());
    assert.ok(
      !chunks.some(
        (c) =>
          c.blockType === 'tool-call' ||
          c.type === 'tool-call-delta' ||
          c.block?.type === 'tool-call',
      ),
      kind,
    );
    assert.equal(f.model.describe().activeRequests, 0);
  }
  const retry = await collect(adapter.stream(request(f.model.id, 'fixture:parallel-tools')));
  const calls = retry.filter((c) => c.type === 'block-end').map((c) => c.block);
  assert.deepEqual(
    calls.map((c) => [c.id, JSON.parse(c.arguments).part]),
    [
      ['read-1', 1],
      ['read-2', 2],
    ],
  );
  assert.equal(retry.at(-1).reason.kind, 'tool-calls');
});

for (const action of ['cancel', 'forced unload']) {
  test(`${action} between chunks stops buffered text and tool calls`, async (t) => {
    const f = await fixture(t);
    const adapter = new EngineAdapter(f.runtime.models);
    for (const [input, blockType] of [
      ['wait', 'text'],
      ['fixture:tools', 'tool-call'],
    ] as const) {
      const controller = new AbortController();
      const stream = adapter.stream({ ...request(f.model.id, input), signal: controller.signal });
      try {
        let found = false;
        while (!found) {
          const item = await stream.next();
          assert.ok(!item.done);
          found = item.value.type === 'block-start' && item.value.blockType === blockType;
        }
        if (action === 'cancel') controller.abort();
        else await f.model.unload({ force: true });
        await assert.rejects(stream.next(), { name: 'AbortError' });
        assert.equal(f.model.describe().activeRequests, 0);
      } finally {
        await stream.return(undefined);
      }
    }
  });
}

test('cancelling after a tool block closes suppresses the buffered finish', async (t) => {
  const f = await fixture(t);
  const adapter = new EngineAdapter(f.runtime.models);
  const controller = new AbortController();
  const stream = adapter.stream({
    ...request(f.model.id, 'fixture:tools'),
    signal: controller.signal,
  });
  try {
    for (;;) {
      const item = await stream.next();
      assert.ok(!item.done);
      if (item.value.type === 'block-end' && item.value.block.type === 'tool-call') break;
    }
    controller.abort();
    await assert.rejects(stream.next(), { name: 'AbortError' });
    assert.equal(f.model.describe().activeRequests, 0);
  } finally {
    await stream.return(undefined);
  }
});

test('cancelling a pending model lookup or attachment read does not wait for the provider', async (t) => {
  const f = await fixture(t);
  for (const step of ['status', 'image']) {
    const started = Promise.withResolvers<void>();
    const resume = Promise.withResolvers<void>();
    const stall = async () => {
      started.resolve();
      await resume.promise;
    };
    const adapter = new EngineAdapter(f.runtime.models, async (ref) => {
      await stall();
      return { ref, data: Buffer.alloc(0) };
    });
    const controller = new AbortController();
    if (step === 'status') t.mock.method(f.model, 'status', stall);
    const pending =
      step === 'status'
        ? adapter.resolveModel(PROVIDER, f.model.id, controller.signal)
        : adapter
            .stream({
              provider: PROVIDER,
              model: f.model.id,
              signal: controller.signal,
              messages: [
                {
                  role: 'user',
                  content: [{ type: 'image', attachment: { mediaType: 'image/png' } as any }],
                },
              ],
            })
            .next();
    await started.promise;
    controller.abort();
    try {
      await assert.rejects(
        Promise.race([pending, new Promise((resolve) => setTimeout(resolve, 500).unref())]),
        { name: 'AbortError' },
      );
    } finally {
      resume.resolve();
      await pending.catch(() => {});
    }
    assert.equal(f.generate.calls.length, 0);
  }
});

test('image input reads the DSH attachment and cancellation releases the model', async (t) => {
  const f = await fixture(t, '--fixture-vision');
  const attachment: any = { id: 'image', mediaType: 'image/png' };
  const adapter = new EngineAdapter(f.runtime.models, async (ref) => {
    assert.equal(ref, attachment);
    return { ref, data: Buffer.from('fixture-image') };
  });
  await collect(
    adapter.stream({
      provider: PROVIDER,
      model: f.model.id,
      messages: [{ role: 'user', content: [{ type: 'image', attachment }] }],
    }),
  );
  assert.equal(
    f.generate.calls[0].arguments[0][0].content[0].image_url.url,
    'data:image/png;base64,' + Buffer.from('fixture-image').toString('base64'),
  );
  const controller = new AbortController();
  const stream = adapter.stream({ ...request(f.model.id, 'wait'), signal: controller.signal });
  await stream.next();
  controller.abort();
  await assert.rejects(collect(stream));
  assert.equal(f.model.describe().activeRequests, 0);
  assert.equal(f.cleaned(), 2);
  const abandoned = adapter.stream(request(f.model.id, 'wait'));
  await abandoned.next();
  await abandoned.return(undefined);
  assert.equal(f.model.describe().activeRequests, 0);
  assert.equal(f.cleaned(), 3);
});

test(
  'cancelling a plugin load preview stops the pending inspection',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture(t);
    const entered = Promise.withResolvers<void>();
    const drained = Promise.withResolvers<void>();
    t.mock.method(
      f.runtime.models,
      'inspect',
      async (_record: unknown, _analysis: unknown, _settings: unknown, signal?: AbortSignal) => {
        assert.ok(signal);
        entered.resolve();
        if (!signal.aborted)
          await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
        drained.resolve();
        signal.throwIfAborted();
        return {};
      },
    );
    const ctrl = new AbortController();
    const preview = f.call('models/load-plan', { id: f.model.id, options: {} }, ctrl.signal);
    await entered.promise;
    ctrl.abort();
    assert.equal((await preview).ok, false);
    await drained.promise;
    assert.equal(f.model.describe().state, 'unloaded');
  },
);

test('RPC rejects untrusted, invalid and canceled requests without writes', async (t) => {
  const f = await fixture(t);
  for (const peer of [undefined, {}, { principal: { kind: 'guest' } }]) {
    const result = await createRpcHandler(f.runtime, 'test')(
      'models/load',
      { id: f.model.id, options: {} },
      undefined,
      peer,
    );
    assert.equal(result.ok, false);
    if (!result.ok) assert.equal(result.error.code, 'tyloinfer/forbidden');
  }
  for (const [endpoint, payload] of [
    ['models/load', { id: f.model.id, options: { unsupported: true } }],
    ['models/register', { path: '../escape' }],
    ['server/listener', { host: '127.0.0.1', port: 8090, confirmed: true }],
    ['core/read', { resource: '__proto__' }],
  ]) {
    const result = await f.call(endpoint as string, payload);
    assert.equal(result.ok, false);
    if (!result.ok) assert.equal(result.error.code, 'tyloinfer/bad-request');
  }
  const result = await f.call('models/load', { id: f.model.id, options: {} }, AbortSignal.abort());
  assert.equal(result.ok, false);
  assert.equal(f.model.describe().state, 'unloaded');
  assert.equal(f.generate.callCount(), 0);
});

test('RPC preserves uncertain writes and runtime locks survive until cleanup', async (t) => {
  const f = await fixture(t);
  await assert.rejects(InferenceService.open(f.options), { code: 'data_directory_locked' });
  const original = f.runtime.models.discover.bind(f.runtime.models);
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const method = t.mock.method(f.runtime.models, 'discover', async (path: string) => {
    await gate;
    return original(path);
  });
  const rpc = createRpcHandler(f.runtime, 'test', 5, 5);
  const keepAlive = setTimeout(() => {}, 1000);
  try {
    const result = await rpc(
      'models/discover',
      { directory: f.options.directory },
      undefined,
      owner,
    );
    assert.equal(result.ok, false);
    if (!result.ok)
      assert.deepEqual(result.error.details, { mayHaveBeenApplied: true, retryable: false });
    assert.equal(method.mock.callCount(), 1);
  } finally {
    clearTimeout(keepAlive);
    release();
  }
  await itemAt(method.mock.calls, 0).result;
  await f.runtime.close();
  await f.runtime.close();
  const reopened = await InferenceService.open(f.options);
  try {
    assert.equal((await reopened.models.get(f.model.id)).describe().state, 'unloaded');
  } finally {
    await reopened.close();
  }
});

test('download RPC resolves selected Hub files before checking reuse or downloading', async (t) => {
  const f = await fixture(t);
  const data = Buffer.from('fixture weights');
  t.mock.method(f.runtime.hub, 'files', async () => [
    {
      path: 'weights.tq',
      size: data.length,
      sha256: createHash('sha256').update(data).digest('hex'),
      url: 'https://huggingface.co/fixture/model/resolve/main/weights.tq',
    },
  ]);
  t.mock.method(
    globalThis,
    'fetch',
    async () => new Response(data, { headers: { 'content-length': String(data.length) } }),
  );
  const input = {
    provider: 'huggingface',
    repository: 'fixture/model',
    directory: 'selected',
    files: ['weights.tq'],
  };
  const invalid = await f.call('downloads/create', { ...input, files: ['missing.tq'] });
  assert.equal(invalid.ok, false);
  if (!invalid.ok) assert.equal(invalid.error.details.core_error.code, 'file_not_found');
  assert.equal(f.runtime.downloads.list().length, 0);
  const created = await f.call('downloads/create', input);
  assert.equal(created.ok, true);
  if (!created.ok) return;
  const download = f.runtime.downloads.get(created.value.id);
  assert.equal((await download.wait()).status, 'completed');
  assert.deepEqual(
    await readFile(join(f.runtime.downloads.directory().path, 'selected/weights.tq')),
    data,
  );
  const reused = await f.call('downloads/reuse', input);
  assert.equal(reused.ok, true);
  if (reused.ok)
    assert.deepEqual(reused.value.files, [
      { path: 'weights.tq', reusable: true, bytes: data.length },
    ]);
});
