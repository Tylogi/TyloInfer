import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtemp, rm, writeFile, readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Runtime } from '../../dist/dsh/shared/inference/runtime.js';
import { EngineAdapter, PROVIDER } from '../../dist/dsh/lib/host/engine.js';
import { createRpcHandler } from '../../dist/dsh/lib/host/rpc.js';

const owner = { principal: { kind: 'owner' } };
const hardware = async () => ({ cpuName: 'fixture', cpuCores: 1, memoryArchitecture: 'unknown' as const, host: { totalBytes: 2 ** 30, availableBytes: 2 ** 30 }, devices: [] });
async function fixture(t: any) {
  const directory = await mkdtemp(join(tmpdir(), 'tylo-plugin-'));
  const prepared: any[] = [];
  let cleaned = 0;
  const options = {
    directory, executable: process.execPath,
    runtimeArguments: [fileURLToPath(new URL('../../../server/tests/fixtures/engine.mjs', import.meta.url))],
    hardware, startupTimeoutMs: 2000,
    inputAdapter: { async prepare(_record: any, messages: any, options: any) {
      prepared.push({ messages, options });
      return { messages: messages.map((message: any) => ({ ...message, content: Array.isArray(message.content) ? 'prepared image' : message.content })), async cleanup() { cleaned++; } };
    } },
  };
  const runtime = await Runtime.open(options);
  t.after(async () => { try { await runtime.close(); } finally { await rm(directory, { recursive: true, force: true }); } });
  const path = join(directory, 'fixture.tq');
  await writeFile(path, 'weights');
  const rpc = createRpcHandler(runtime, 'test');
  const call = (endpoint: string, payload: any, signal?: AbortSignal, peer: any = owner) => rpc(endpoint, payload, signal, peer);
  const model = await runtime.models.register(path);
  return { runtime, options, path, model, call, prepared, cleaned: () => cleaned };
}
const request = (model: string, text: string) => ({ provider: PROVIDER, model, messages: [{ role: 'user' as const, content: [{ type: 'text' as const, text }] }] });
async function collect(stream: AsyncIterable<any>) { const result = []; for await (const item of stream) result.push(item); return result; }

test('plugin manages models and generates through stdio with HTTP unavailable', async t => {
  t.mock.method(globalThis, 'fetch', () => { throw new Error('HTTP must not be used'); });
  const f = await fixture(t);
  const adapter = new EngineAdapter(f.runtime.models);
  assert.deepEqual(await adapter.listModels(PROVIDER), []);
  assert.equal((await f.call('models/load', { id: f.model.id, options: { contextSize: 4096 } })).ok, true);
  assert.equal((await adapter.listModels(PROVIDER))[0]?.id, f.model.id);
  const info = await adapter.resolveModel(PROVIDER, f.model.id);
  assert.equal(info.context?.contextWindow, 4096);
  assert.equal(info.inputModalities, undefined);
  const chunks = await collect(adapter.stream({ ...request(f.model.id, '你好'), maxTokens: 17, temperature: 0.25, system: 'Be concise', sessionId: 'conversation-1' }));
  assert.deepEqual(chunks.find(chunk => chunk.type === 'block-end').block, { type: 'text', text: '你好' });
  assert.deepEqual(chunks.at(-1), { type: 'finish', reason: { kind: 'stop' } });
  assert.deepEqual(f.prepared[0].messages[0], { role: 'system', content: 'Be concise' });
  assert.equal(f.prepared[0].options.maxTokens, 17);
  assert.equal(f.prepared[0].options.temperature, 0.25);
  assert.equal(f.prepared[0].options.sessionId, 'conversation-1');
  assert.equal(f.cleaned(), 1);
  assert.equal((await f.call('models/unload', { id: f.model.id })).ok, true);
  assert.equal(f.model.describe().state, 'unloaded');
});

test('engine adapter preserves reasoning, tool fragments, token usage and tool history', async t => {
  const f = await fixture(t);
  const adapter = new EngineAdapter(f.runtime.models);
  const chunks = await collect(adapter.stream({ ...request(f.model.id, 'fixture:tools'), tools: [{ name: 'weather', description: 'Get weather', parameters: { type: 'object', properties: { city: { type: 'string' } } } }] }));
  const blocks = chunks.filter(chunk => chunk.type === 'block-end').map(chunk => chunk.block);
  assert.deepEqual(blocks, [{ type: 'reasoning', text: 'Thinking' }, { type: 'tool-call', id: 'call-1', name: 'weather', arguments: '{"city":"上海"}' }]);
  assert.deepEqual(chunks.find(chunk => chunk.type === 'usage').usage, { inputTokens: 1, outputTokens: 3, totalTokens: 5, cacheReadTokens: 1 });
  assert.deepEqual(chunks.at(-1).reason, { kind: 'tool-calls' });
  assert.equal(f.prepared[0].options.tools[0].function.name, 'weather');
  const history: any = [
    { role: 'assistant', content: blocks },
    { role: 'tool', toolCallId: 'call-1', content: [{ type: 'text', text: '晴天' }] },
  ];
  await collect(adapter.stream({ provider: PROVIDER, model: f.model.id, messages: history }));
  assert.equal(f.prepared[1].messages[0].reasoning_content, 'Thinking');
  assert.equal(f.prepared[1].messages[0].tool_calls[0].function.arguments, '{"city":"上海"}');
  assert.equal(f.prepared[1].messages[1].tool_call_id, 'call-1');
  const limited = await collect(adapter.stream(request(f.model.id, 'fixture:length')));
  assert.deepEqual(limited.at(-1).reason, { kind: 'max-tokens' });
  const truncated = await collect(adapter.stream(request(f.model.id, 'fixture:truncated-tool')));
  assert.deepEqual(truncated.at(-1).reason, { kind: 'max-tokens' });
  await assert.rejects(collect(adapter.stream(request(f.model.id, 'fixture:canceled'))), { name: 'AbortError' });
});

test('image input reads the DSH attachment and cancellation releases the model', async t => {
  const f = await fixture(t);
  const attachment: any = { id: 'image', mediaType: 'image/png' };
  const adapter = new EngineAdapter(f.runtime.models, async ref => {
    assert.equal(ref, attachment);
    return { ref, data: Buffer.from('fixture-image') };
  });
  await collect(adapter.stream({ provider: PROVIDER, model: f.model.id, messages: [{ role: 'user', content: [{ type: 'image', attachment }] }] }));
  assert.equal(f.prepared[0].messages[0].content[0].image_url.url, 'data:image/png;base64,' + Buffer.from('fixture-image').toString('base64'));
  const controller = new AbortController();
  const stream = adapter.stream({ ...request(f.model.id, 'wait'), signal: controller.signal });
  await stream.next();
  controller.abort();
  await assert.rejects(collect(stream));
  assert.equal(f.model.describe().activeRequests, 0);
  assert.equal(f.cleaned(), 2);
  const abandoned = adapter.stream(request(f.model.id, 'wait'));
  await abandoned.next();
  await abandoned.return();
  assert.equal(f.model.describe().activeRequests, 0);
  assert.equal(f.cleaned(), 3);
});

test('RPC rejects untrusted, invalid and canceled requests without writes', async t => {
  const f = await fixture(t);
  for (const peer of [undefined, {}, { principal: { kind: 'guest' } }]) {
    const result = await createRpcHandler(f.runtime, 'test')('models/load', { id: f.model.id, options: {} }, undefined, peer);
    assert.equal(result.ok, false);
    if (!result.ok) assert.equal(result.error.code, 'tyloinfer/forbidden');
  }
  for (const [endpoint, payload] of [['models/load', { id: f.model.id, options: { unsupported: true } }], ['models/register', { path: '../escape' }], ['server/listener', { host: '127.0.0.1', port: 8090, confirmed: true }], ['core/read', { resource: '__proto__' }]]) {
    const result = await f.call(endpoint as string, payload);
    assert.equal(result.ok, false);
    if (!result.ok) assert.equal(result.error.code, 'tyloinfer/bad-request');
  }
  const result = await f.call('models/load', { id: f.model.id, options: {} }, AbortSignal.abort());
  assert.equal(result.ok, false);
  assert.equal(f.model.describe().state, 'unloaded');
  assert.equal(f.prepared.length, 0);
});

test('RPC preserves uncertain writes and runtime locks survive until cleanup', async t => {
  const f = await fixture(t);
  await assert.rejects(Runtime.open(f.options), { code: 'data_directory_locked' });
  const original = f.runtime.models.discover.bind(f.runtime.models);
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  const method = t.mock.method(f.runtime.models, 'discover', async (path: string) => { await gate; return original(path); });
  const rpc = createRpcHandler(f.runtime, 'test', 5, 5);
  const keepAlive = setTimeout(() => {}, 1000);
  try {
    const result = await rpc('models/discover', { directory: f.options.directory }, undefined, owner);
    assert.equal(result.ok, false);
    if (!result.ok) assert.deepEqual(result.error.details, { mayHaveBeenApplied: true, retryable: false });
    assert.equal(method.mock.callCount(), 1);
  } finally { clearTimeout(keepAlive); release(); }
  await method.mock.calls[0]!.result;
  await f.runtime.close();
  await f.runtime.close();
  const reopened = await Runtime.open(f.options);
  try { assert.equal((await reopened.models.get(f.model.id)).describe().state, 'unloaded'); }
  finally { await reopened.close(); }
});

test('download RPC resolves selected Hub files before checking reuse or downloading', async t => {
  const f = await fixture(t);
  const data = Buffer.from('fixture weights');
  t.mock.method(f.runtime.hub, 'files', async () => [{ path: 'weights.tq', size: data.length, sha256: createHash('sha256').update(data).digest('hex'), url: 'https://huggingface.co/fixture/model/resolve/main/weights.tq' }]);
  t.mock.method(globalThis, 'fetch', async () => new Response(data, { headers: { 'content-length': String(data.length) } }));
  const input = { provider: 'huggingface', repository: 'fixture/model', directory: 'selected', files: ['weights.tq'] };
  const invalid = await f.call('downloads/create', { ...input, files: ['missing.tq'] });
  assert.equal(invalid.ok, false);
  if (!invalid.ok) assert.equal(invalid.error.details.core_error.code, 'file_not_found');
  assert.equal(f.runtime.downloads.list().length, 0);
  const created = await f.call('downloads/create', input);
  assert.equal(created.ok, true);
  if (!created.ok) return;
  const download = f.runtime.downloads.get(created.value.id);
  assert.equal((await download.wait()).status, 'completed');
  assert.deepEqual(await readFile(join(f.runtime.downloads.directory().path, 'selected/weights.tq')), data);
  const reused = await f.call('downloads/reuse', input);
  assert.equal(reused.ok, true);
  if (reused.ok) assert.deepEqual(reused.value.files, [{ path: 'weights.tq', reusable: true, bytes: data.length }]);
});
