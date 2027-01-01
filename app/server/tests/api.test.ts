import { fixtureHardware, fixtureReads, FixtureRpc } from './fixtures/model-reads.ts';
import { itemAt } from './itemAt.ts';
import type { Listing } from '../../shared/contracts/format/directories.ts';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, writeFile, rm, mkdir, realpath, readdir } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { Database } from '../../shared/inference/db/database.ts';
import { Models } from '../../shared/inference/models/models.ts';
import { maxInFlightRequests } from '../../shared/inference/models/admission.ts';
import { Sessions } from '../sessions/sessions.ts';
import { Media } from '../../shared/inference/media/media.ts';
import { Downloads } from '../../shared/inference/models/downloads/index.ts';
import { Hub } from '../../shared/inference/models/hub.ts';
import { Api } from '../api/server.ts';
import { HttpRequest } from '../api/http.ts';
import { servingView } from '../../shared/contracts/format/telemetry.ts';
import { request as httpRequest } from 'node:http';
import { createConnection } from 'node:net';
import { once } from 'node:events';
import { WebSocket } from 'ws';

type PolicyBody = {
  mtpEnabled: boolean;
  prefixRamBytes: number;
  prefixCacheRamBytes: number;
  residentBytes: number | null;
};
type ModelListBody = { models: { id: string; name: string }[] };
type DirectoryBody = Listing & { modelCount: number; parent: string | null };
type DownloadDirectoryBody = {
  directory: {
    totalBytes: number;
    freeBytes: number;
    availableBytes: number;
    evictPrefixCache: boolean;
  };
};
type MetricsBody = {
  requests: number;
  completionTokens: number;
  prefillMs: number;
  sessionStartedAt: string;
  [key: string]: unknown;
};
type ToolResultBody = {
  result: {
    message: {
      tool_calls: { id?: string; function: { name: string; arguments?: string } }[];
    };
    usage: { prompt_tokens_details: { cached_tokens: number } };
  };
};
type RequestStateBody = { request: { state: string } };
type ErrorBody = { error: { code: string; type?: string; message?: string; param?: string } };
type AnthropicModel = {
  id: string;
  type: 'model';
  display_name: string;
  created_at: string;
};
type OpenAiModel = { id: string; object: 'model'; created: number; owned_by: string };
type OpenAiModelPage = { object: 'list'; data: OpenAiModel[] };
type AnthropicPage = {
  data: AnthropicModel[];
  first_id: string;
  last_id: string;
  has_more: boolean;
  error: { type: string };
  id?: string;
  type?: string;
};
type OpenAiBody = {
  model: string;
  choices: [
    {
      message: { content: string | null; refusal: string | null; tool_calls?: unknown[] };
      logprobs: null;
    },
  ];
  usage: { total_tokens: number };
};
type GenerateBody = { message: { content: string } };
type SessionGenerateBody = ToolResultBody & {
  request: { state: string; metrics: { usage: { completion_tokens: number } } };
};
type AnthropicMessageBody = {
  model: string;
  content: [{ text: string }];
  usage: { output_tokens: number };
};
type CompletionBody = {
  choices: [
    {
      finish_reason?: string;
      logprobs: null;
      message: { content: string | null; refusal: string | null; tool_calls?: unknown[] };
    },
  ];
};
type MessagesCompletionBody = {
  stop_reason: string;
  content: { type: string }[];
};
type LimitedGenerateBody = {
  result: { finishReason: string; message: { tool_calls?: unknown[] } };
  message: { content: string };
  messages: { role: string; tool_calls?: unknown[] }[];
};
type ChatChunkBody = {
  model: string;
  usage?: { total_tokens: number } | null;
  choices: [
    {
      delta: {
        role?: string;
        content?: string | null;
        tool_calls?: {
          index: number;
          id?: string;
          type?: string;
          function: { name?: string; arguments?: string };
        }[];
      };
      finish_reason?: string | null;
      logprobs: null;
    },
  ];
};
type SessionBody = { id: string; request: { state: string }; messages: unknown[] };
type ApiKeyBody = { id: string; token: string };
type ModelEndpointBody = { type: string; data?: { id: string; type: string }[] };
type CancelBody = { state: string };
type ServerBody = {
  listener: { host: string; port: number };
  configuredHost: string;
  configuredPort: number;
};
type AuthSettingBody = { enabled: boolean; token?: string };
type NetworkBody = { host: string; port: number };
type MediaBody = { id: string };
type DocumentBody = { text: string };

async function readJson<T>(response: Response): Promise<T> {
  return JSON.parse(await response.text()) as T;
}

function parseJson<T>(source: string): T {
  return JSON.parse(source) as T;
}

function dataFrames(source: string): ChatChunkBody[] {
  return source
    .split('\n')
    .filter((line) => line.startsWith('data: {'))
    .map((line) => parseJson<ChatChunkBody>(line.slice(6)));
}

async function fixture(token?: string, existing?: string) {
  const directory = existing ?? (await mkdtemp(join(tmpdir(), 'tylo-api-')));
  const database = new Database(join(directory, 'server.sqlite'));
  const media = new Media(database, join(directory, 'media'));
  if (!existing) await writeFile(join(directory, 'fixture.gguf'), 'GGUFweights');
  const rpcClient = new FixtureRpc();
  const models = new Models(
    database,
    {
      roots: [directory],
      rpc: {
        ...fixtureReads(),
        inspectModel: () =>
          Promise.resolve({
            config: { model_type: 'fixture' },
            tensors: { 'model.block.0.attention.q.weight': { nbytes: 32768, dtype: 'Q4_K' } },
          }),
      },
      hardware: () => Promise.resolve(fixtureHardware()),
      maxRequests: 2,
    },
    rpcClient,
  );
  rpcClient.setFailureHandler((message) => models.hostFailed(message));
  const sessions = new Sessions(database, media);
  const downloads = new Downloads(database, join(directory, 'downloads'));
  const web = join(directory, 'web');
  if (!existing) {
    await mkdir(web);
    await writeFile(join(web, 'index.html'), '<html>Studio</html>');
  }
  const hub = new Hub();
  const api = new Api({
    database,
    models,
    sessions,
    media,
    downloads,
    hub,
    token,
    webDirectory: web,
  });
  const address = await api.listen('127.0.0.1', 0);
  const url = `http://127.0.0.1:${address.port}`;
  const call = (path: string, method = 'GET', value?: unknown, key = token) =>
    fetch(url + path, {
      method,
      headers: {
        ...(key ? { authorization: `Bearer ${key}` } : {}),
        ...(value !== undefined ? { 'content-type': 'application/json' } : {}),
      },
      body: value === undefined ? undefined : JSON.stringify(value),
    });
  return {
    directory,
    database,
    models,
    sessions,
    hub,
    api,
    url,
    call,
    async close(keepFiles = false) {
      if (database.connection.isOpen) {
        await api.close();
        await models.close();
        await downloads.close();
        database.close();
      }
      if (!keepFiles) await rm(directory, { recursive: true, force: true });
    },
  };
}

void test('runtime policy validates, persists and protects active allocations', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  assert.equal((await readJson<PolicyBody>(await f.call('/api/server/policy'))).mtpEnabled, true);
  const update = await f.call('/api/server/policy', 'PUT', {
    mtpEnabled: false,
    prefixRamBytes: 8192,
    prefixDiskBytes: 16384,
  });
  assert.equal(update.status, 200);
  assert.equal((await readJson<PolicyBody>(update)).prefixRamBytes, 8192);
  assert.equal(f.models.policy.mtpEnabled, false);
  assert.equal(f.models.policy.defaults().prefixCacheRamBytes, 8192);
  assert.equal((await f.call('/api/server/policy', 'PUT', { prefixRamBytes: -1 })).status, 400);
  assert.equal((await f.call('/api/server/policy', 'PUT', { arbitrary: true })).status, 400);
  const [model] = (await readJson<ModelListBody>(await f.call('/api/models'))).models;
  assert.ok(model);
  assert.equal((await f.call(`/api/models/${model.id}/load`, 'POST', {})).status, 200);
  assert.equal((await f.call('/api/server/policy', 'PUT', { residentBytes: 1024 })).status, 409);
  assert.equal(
    (await readJson<PolicyBody>(await f.call('/api/server/policy'))).residentBytes,
    null,
  );
  assert.equal((await f.call('/api/server/policy', 'PUT', { mtpEnabled: true })).status, 200);
});

void test('directory browsing allows empty folders and reports native model files', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const empty = join(f.directory, 'empty');
  await mkdir(empty);
  const response = await f.call('/api/directories?path=' + encodeURIComponent(f.directory));
  assert.equal(response.status, 200);
  const catalog = await readJson<Listing>(response);
  assert.ok(catalog.directories.some((d) => d.name === 'empty'));
  assert.ok(catalog.files.some((d) => d.name === 'fixture.gguf'));
  const listing = await readJson<DirectoryBody>(
    await f.call('/api/directories?path=' + encodeURIComponent(empty)),
  );
  assert.equal(listing.modelCount, 0);
  assert.equal(listing.parent, await realpath(f.directory));
  assert.equal(
    (await f.call('/api/directories?path=' + encodeURIComponent(join(empty, 'missing')))).status,
    404,
  );
});

void test('download storage reports capacity and validates the eviction switch', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const d = (await readJson<DownloadDirectoryBody>(await f.call('/api/downloads/directory')))
    .directory;
  assert.ok(d.totalBytes >= d.freeBytes);
  assert.ok(d.freeBytes >= d.availableBytes);
  assert.equal(d.evictPrefixCache, false);
  assert.equal(
    (await f.call('/api/downloads/storage', 'PUT', { evictPrefixCache: 'yes' })).status,
    400,
  );
  const changed = await f.call('/api/downloads/storage', 'PUT', { evictPrefixCache: true });
  assert.equal(changed.status, 200);
  assert.equal((await readJson<DownloadDirectoryBody>(changed)).directory.evictPrefixCache, true);
});

void test('metric windows handle offsets and count only new generations across polls', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const add = f.database.connection.prepare(
    'INSERT INTO model_metrics(model_id,created_at,usage,metrics) VALUES(?,?,?,?)',
  );
  const insert = (date: string, latency?: number) =>
    add.run(
      'model',
      date,
      JSON.stringify({
        prompt_tokens: 5,
        completion_tokens: 4,
        prompt_tokens_details: { cached_tokens: 2 },
      }),
      JSON.stringify({ prefill_ms: 7, first_step_tokens: 1, decode_ms: 9, ttft_ms: latency }),
    );
  const since = '2026-01-01T10:00:00+02:00';
  const get = (when?: string) => f.models.metricTotals(when);
  assert.equal(get()?.requests, 0);
  insert('2026-01-01T07:59:59.000Z', 10);
  insert('2026-01-01T08:00:00.000Z', 20);
  assert.equal(get(since)?.requests, 1);
  assert.equal(get()?.ttftMs, 15);
  insert('2026-01-01T08:00:01.000Z');
  insert('2026-01-01T08:00:02.000Z', 60);
  const session = get(since);
  assert.deepEqual(
    { ...session },
    {
      requests: 3,
      startedAt: '2026-01-01T08:00:00.000Z',
      promptTokens: 15,
      completionTokens: 12,
      decodeTokens: 9,
      prefillTokens: 9,
      cachedTokens: 6,
      timedPrefillTokens: 9,
      timedDecodeTokens: 9,
      prefillMs: 21,
      decodeMs: 27,
      ttftMs: 40,
    },
  );
  assert.equal(get()?.ttftMs, 30);
  assert.equal(get('2026-01-02T00:00:00Z')?.requests, 0);
  assert.deepEqual(get(since), session);
  assert.equal(get()?.requests, 4);
});

void test('cached and untimed tokens do not inflate generation rates', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const usage = { prompt_tokens: 1100, completion_tokens: 51 };
  const timing = { prefill_ms: 100, decode_ms: 1000, first_step_tokens: 1 };
  for (const [index, metrics] of [
    timing,
    { first_step_tokens: 1 },
    { ...timing, cached_tokens: 1000 },
  ].entries()) {
    f.models.recordMetrics(
      'sample',
      index === 2 ? usage : { ...usage, prompt_tokens_details: { cached_tokens: 1000 } },
      metrics,
    );
    const totals = await readJson<MetricsBody>(await f.call('/api/metrics/summary'));
    const view = servingView(totals, [], 'session', totals.sessionStartedAt).totals;
    assert.equal(view.prefill_tokens, 100 * (index + 1));
    assert.equal(view.cached_tokens, 1000 * (index + 1));
    assert.equal(view.completion_tokens, 51 * (index + 1));
    assert.equal(view.prefill_tps, 1000);
    assert.equal(view.decode_tps, 50);
  }
});

void test('an unavailable metrics table cannot turn a completed tool call into a failed request', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = (await f.models.list())[0]!.id;
  const session = f.sessions.create({});
  const run = (requestId: string) =>
    f.call(`/api/sessions/${session.id}/generate`, 'POST', {
      requestId,
      model,
      expectedRevision: session.snapshot().revision,
      messages: [{ role: 'user', content: 'fixture:parallel-tools' }],
    });
  f.database.connection.exec(`CREATE TEMP TRIGGER busy BEFORE INSERT ON model_metrics
    BEGIN SELECT RAISE(ABORT,'metrics write unavailable'); END`);
  const reply = await run('busy');
  assert.equal(reply.status, 200);
  assert.equal((await readJson<ToolResultBody>(reply)).result.message.tool_calls.length, 2);
  assert.equal(session.request('busy').state, 'completed');
  assert.equal(f.models.metricTotals().requests, 0);
  f.database.connection.exec('DROP TRIGGER busy');
  assert.equal(
    (await readJson<RequestStateBody>(await run('available'))).request.state,
    'completed',
  );
  assert.equal(f.models.metricTotals().requests, 1);
});

void test('metric totals include more than the recent 100 requests', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const [model] = (await readJson<ModelListBody>(await f.call('/api/models'))).models;
  assert.ok(model);
  for (let i = 0; i < 120; i++)
    f.models.recordMetrics(
      model.id,
      { prompt_tokens: 8, completion_tokens: 4 },
      { prefill_tokens: 8, prefill_ms: 2, decode_ms: 10, ttft_ms: 3 },
    );
  const totals = await readJson<MetricsBody>(await f.call('/api/metrics/summary'));
  assert.equal(totals.requests, 120);
  assert.equal(totals.completionTokens, 480);
  assert.equal(totals.prefillMs, 240);
  assert.equal((await f.call('/api/metrics/summary?since=invalid')).status, 400);
});

void test('decision requests accept up to 16 MiB of JSON', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const { models } = await readJson<ModelListBody>(await f.call('/api/models'));
  const path = `/api/models/${models[0]!.id}/decide`;
  const question = { questions: { answer: { type: 'noul' } } };
  const state = 'x'.repeat(16 * 1024 * 1024 - JSON.stringify({ state: '', ...question }).length);
  const input = { state, ...question };
  assert.equal((await f.call(path, 'POST', input)).status, 200);
  assert.equal((await f.call(path, 'POST', { ...input, state: state + 'x' })).status, 413);
});

void test('oversized chunked requests return a structured error and leave the API usable', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const response = await new Promise<{ status?: number; body: string }>((resolve, reject) => {
    const request = httpRequest(
      f.url + '/v1/chat/completions',
      {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'transfer-encoding': 'chunked' },
      },
      (reply) => {
        let body = '';
        reply.setEncoding('utf8');
        reply.on('data', (chunk) => {
          body += chunk;
        });
        reply.on('error', reject);
        reply.on('end', () => {
          resolve({ status: reply.statusCode, body });
        });
      },
    );
    request.on('error', reject);
    request.write(Buffer.alloc(8 * 1024 * 1024, 32));
    request.end('{}');
  });
  assert.equal(response.status, 413);
  assert.equal(parseJson<ErrorBody>(response.body).error.code, 'body_too_large');
  assert.equal((await f.call('/health')).status, 200);
});

void test('decision media accepts only image and video parts', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const { models } = await readJson<ModelListBody>(await f.call('/api/models'));
  const path = `/api/models/${models[0]!.id}/decide`;
  for (const input of [
    { media: 'not an array' },
    { media: [{ type: 'text', text: 'spoof' }] },
    { media: [{ type: 'video_url', video_url: { url: 'file:///tmp/video' } }] },
    { media: [{ type: 'image', mediaId: 'bad' }] },
    { mfq_multimodal: {}, media_prompt: 'fake' },
  ])
    assert.equal((await f.call(path, 'POST', { state: 'x', ...input })).status, 400);
});

void test('System One uses the selected model, generate scope and shared decision media', async (t) => {
  const f = await fixture('root-test');
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  const input = { model: model.name, state: 'red', questions: { red: { type: 'noul' } } };
  const path = '/v1/systemone';
  const read = f.api.auth.create('reader', ['models:read']);
  const key = f.api.auth.create('judge', ['generate']);
  assert.equal((await f.call(path, 'POST', input, '')).status, 401);
  assert.equal((await f.call(path, 'POST', input, read.token)).status, 403);
  assert.equal((await f.call(path, 'POST', { ...input, model: 'missing' })).status, 404);
  for (const invalid of [
    { model: undefined },
    { questions: undefined },
    { questions: {} },
    { images: 'file' },
    { videos: ['file:///tmp/video'] },
    { videos: ['data:video/mp4;base64,AQ=='], media: [] },
    { mfq_multimodal: {}, media_prompt: 'fake' },
    { prefix_cache: true },
    { chat_template_kwargs: {} },
  ])
    assert.equal((await f.call(path, 'POST', { ...input, ...invalid })).status, 400);

  const answers = { red: { noul: 0.99 } };
  const decide = t.mock.method(model, 'decide', () =>
    Promise.resolve({ model: model.id, answers }),
  );
  const image = 'data:image/png;base64,AQ==';
  const video = 'data:video/mp4;base64,Ag==';
  const response = await f.call(
    path,
    'POST',
    {
      ...input,
      state: undefined,
      images: [image],
      videos: [video],
    },
    key.token,
  );
  assert.equal(response.status, 200);
  assert.deepEqual(await readJson<{ model: string; answers: unknown }>(response), {
    model: input.model,
    answers,
  });
  const [body, options] = itemAt(decide.mock.calls, 0).arguments;
  assert.deepEqual(body, {
    ...input,
    state: '',
    media: [
      { type: 'image_url', image_url: { url: image } },
      { type: 'video_url', video_url: { url: video } },
    ],
  });
  assert.ok(options?.signal instanceof AbortSignal);
  assert.equal((await f.call('/v1/decisions', 'POST', input, key.token)).status, 200);
  assert.deepEqual(itemAt(decide.mock.calls, 1).arguments[0], input);
});

void test('public model IDs and pagination use names while native IDs stay stable', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  const path = join(f.directory, 'second.gguf');
  await writeFile(path, 'GGUFweights');
  const second = await f.models.register(path, 'Qwen4-35B-A3B-Q8_0');
  const names = [model.name, second.name];
  const native = await readJson<ModelListBody>(await f.call('/api/models'));
  assert.deepEqual([native.models[0]!.id, native.models[1]!.id], [model.id, second.id]);
  assert.match(model.id, /^[a-f0-9]{24}$/);
  const list = await readJson<OpenAiModelPage>(await f.call('/v1/models'));
  assert.deepEqual(
    list.data,
    names.map((id) => ({ id, object: 'model', created: 0, owned_by: 'tyloinfer' })),
  );
  const openaiWithApiKey = await fetch(f.url + '/v1/models', {
    headers: { 'x-api-key': 'not-an-anthropic-request' },
  });
  assert.equal((await readJson<OpenAiModelPage>(openaiWithApiKey)).object, 'list');
  const anthropic = async (suffix: string) =>
    readJson<AnthropicPage>(
      await fetch(f.url + '/v1/models' + suffix, {
        headers: { 'anthropic-version': '2023-06-01' },
      }),
    );
  const first = await anthropic('?limit=1');
  assert.equal(first.first_id, 'fixture');
  assert.equal(first.last_id, 'fixture');
  assert.equal(first.has_more, true);
  assert.deepEqual(await anthropic('/fixture'), first.data[0]);
  const next = await anthropic('?after_id=' + first.last_id);
  assert.equal(next.data[0]!.id, names[1]);
  assert.equal(next.data[0]!.display_name, names[1]);
  assert.deepEqual((await anthropic('?before_id=' + next.first_id)).data, first.data);

  await f.models.setAlias('chat', model.id);
  for (const key of ['fixture', 'chat']) {
    const detail = await readJson<AnthropicModel>(
      await fetch(f.url + '/v1/models/' + key, {
        headers: { 'anthropic-version': '2023-06-01' },
      }),
    );
    assert.deepEqual(detail, {
      id: key,
      type: 'model',
      display_name: key,
      created_at: '1970-01-01T00:00:00Z',
    });
  }
  await assert.rejects(f.models.register(path, model.name), { code: 'model_name_conflict' });
  const folder = join(f.directory, 'copies');
  await mkdir(folder);
  await writeFile(join(folder, 'fixture.gguf'), 'GGUFweights');
  await f.models.discover(folder);
  const publicNames = (await readJson<OpenAiModelPage>(await f.call('/v1/models'))).data.map(
    (item: { id: string }) => item.id,
  );
  assert.deepEqual(publicNames, ['chat', second.name]);
  const walked: string[] = [];
  let page = await anthropic('?limit=1');
  for (;;) {
    assert.equal(page.data.length, 1);
    assert.equal(page.data[0]!.id, page.last_id);
    assert.equal((await f.call('/v1/models/' + page.last_id)).status, 200);
    walked.push(page.last_id);
    if (!page.has_more) break;
    assert.ok(walked.length < publicNames.length);
    page = await anthropic('?limit=1&after_id=' + encodeURIComponent(page.last_id));
  }
  assert.deepEqual(walked, publicNames);
  assert.equal((await f.call('/v1/models/fixture')).status, 409);
  assert.equal((await f.call('/v1/models/chat')).status, 200);
  await f.models.setAlias('org/chat', model.id);
  for (const path of ['org/chat', 'org%2Fchat']) {
    assert.equal((await anthropic('/' + path)).id, 'org/chat');
    assert.equal(
      (await readJson<AnthropicModel>(await f.call('/v1/models/' + path))).id,
      'org/chat',
    );
  }
  const previous = await anthropic('?limit=1&before_id=' + second.name);
  assert.equal(previous.first_id, 'org/chat');
  assert.equal(previous.has_more, true);
  const earliest = await anthropic('?limit=1&before_id=' + encodeURIComponent(previous.first_id));
  assert.equal(earliest.first_id, 'chat');
  assert.equal(earliest.has_more, false);
  const ambiguous = await anthropic('?after_id=fixture');
  assert.equal(ambiguous.error.type, 'invalid_request_error');
});

void test('explicit writes reject collisions, discovered conflicts never route by alias', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const alpha = await f.models.get('fixture');
  await f.models.setAlias('Beta', alpha.id);
  const path = join(f.directory, 'Beta.gguf');
  await writeFile(path, 'GGUFweights');
  assert.equal((await f.call('/api/models', 'POST', { path })).status, 409);
  await assert.rejects(f.models.register(path, alpha.id), { code: 'model_name_conflict' });
  await f.models.refresh();
  await assert.rejects(f.models.get('Beta'), { code: 'ambiguous_model' });
  const detail = await f.call('/v1/models/Beta');
  const chat = await f.call('/v1/chat/completions', 'POST', {
    model: 'Beta',
    messages: [{ role: 'user', content: 'hello' }],
  });
  for (const response of [detail, chat]) {
    assert.equal(response.status, 409);
    assert.equal((await readJson<ErrorBody>(response)).error.code, 'ambiguous_model');
  }
  assert.equal(alpha.describe().state, 'unloaded');
  assert.deepEqual(await f.models.listPublicNames(), ['fixture']);
  await writeFile(join(f.directory, alpha.id + '.gguf'), 'GGUFweights');
  await f.models.refresh();
  assert.equal((await f.call('/v1/models/' + alpha.id)).status, 404);
  assert.deepEqual(await f.models.listPublicNames(), ['fixture']);
});

void test('component and secondary shard names cannot shadow public models', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  const insert = f.database.connection.prepare('INSERT INTO models(id,record) VALUES (?,?)');
  for (const record of [
    { id: 'projector', format: 'gguf', gguf: { component: 'mmproj' } },
    { id: 'head', format: 'gguf', gguf: { component: 'mtp' } },
    { id: 'shard', format: 'tq', path: 'fixture-00002-of-00002.tq' },
  ])
    insert.run(
      record.id,
      JSON.stringify({ ...record, name: model.name, source: 'local', bytes: 1 }),
    );
  f.database.connection
    .prepare('INSERT INTO model_aliases(alias,model_id) VALUES (?,?)')
    .run('fixture', 'head');
  assert.equal((await f.call('/v1/models/fixture')).status, 200);
  assert.equal((await f.models.get('fixture')).id, model.id);
  assert.equal((await f.models.get('head')).id, 'head');
  for (const id of ['head', 'projector', 'shard'])
    await assert.rejects(f.models.setAlias('companion', id), { code: 'model_component' });
  assert.deepEqual(await f.models.listPublicNames(), ['fixture']);
  f.database.connection
    .prepare('INSERT INTO model_aliases(alias,model_id) VALUES (?,?)')
    .run('old', 'head');
  await f.models.setAlias('old', model.id);
  assert.equal((await f.models.get('old')).id, model.id);
});

void test('public endpoints reject native model IDs before inference', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const { id } = await f.models.get('fixture');
  assert.equal((await f.call('/api/models/' + id)).status, 200);
  await assert.rejects(f.models.setAlias(id, id), { code: 'alias_conflict' });
  assert.equal((await f.call('/v1/models/' + id)).status, 404);
  // Older installations could store the model's own ID as an alias.
  f.database.connection
    .prepare('INSERT INTO model_aliases(alias, model_id) VALUES (?, ?)')
    .run(id, id);
  assert.equal((await f.call('/v1/models/' + id)).status, 404);
  for (const cursor of ['before_id', 'after_id']) {
    const response = await fetch(f.url + '/v1/models?' + cursor + '=' + id, {
      headers: { 'anthropic-version': '2023-06-01' },
    });
    assert.equal(response.status, 400);
  }
  const chat = { model: id, max_tokens: 8, messages: [{ role: 'user', content: 'hello' }] };
  for (const path of ['/v1/chat/completions', '/v1/messages'])
    assert.equal((await f.call(path, 'POST', chat)).status, 404, path);
  const decision = { model: id, state: 'red', questions: { red: { type: 'noul' } } };
  for (const path of ['/v1/systemone', '/v1/decisions'])
    assert.equal((await f.call(path, 'POST', decision)).status, 404, path);
  assert.equal((await f.models.get(id)).describe().state, 'unloaded');
});

void test('HTTP uses model objects, native generation and standard chat protocols', async () => {
  const f = await fixture();
  try {
    const { models } = await readJson<ModelListBody>(await f.call('/api/models'));
    const { id, name: model } = models[0]!;
    assert.equal((await f.call(`/api/models/${id}/load`, 'POST', {})).status, 200);
    const generated = await readJson<GenerateBody>(
      await f.call(`/api/models/${id}/generate`, 'POST', {
        messages: [{ role: 'user', content: 'hello' }],
      }),
    );
    assert.equal(generated.message.content, 'hello');
    await f.models.setAlias('chat', id);
    const openai = await readJson<OpenAiBody>(
      await f.call('/v1/chat/completions', 'POST', {
        model: 'chat',
        messages: [{ role: 'user', content: 'hello' }],
      }),
    );
    assert.equal(openai.model, 'fixture');
    assert.equal(openai.choices[0].message.content, 'hello');
    assert.equal(openai.choices[0].message.refusal, null);
    assert.equal(openai.choices[0].logprobs, null);
    assert.equal(openai.usage.total_tokens, 5);
    assert.equal('mfq_metrics' in openai, false);
    const stream = await (
      await f.call('/v1/chat/completions', 'POST', {
        model,
        messages: [{ role: 'user', content: 'hello' }],
        stream: true,
        stream_options: { include_usage: true },
      })
    ).text();
    assert.match(stream, /"chat.completion.chunk"/);
    const chunks = dataFrames(stream);
    for (const chunk of chunks) assert.equal(chunk.model, 'fixture');
    assert.equal(chunks[0]?.choices?.[0]?.delta?.role, 'assistant');
    assert.equal(chunks[0]?.choices?.[0]?.logprobs, null);
    for (const chunk of chunks.slice(0, -1)) {
      if (chunk.choices?.length) assert.equal(chunk.usage, null);
    }
    assert.deepEqual(chunks.at(-1)?.choices, []);
    assert.match(stream, /data: \[DONE\]/);
    assert.match(stream, /"total_tokens":5/);
    assert.equal(stream.includes('mfq_metrics'), false);
    const anthropic = await readJson<AnthropicMessageBody>(
      await f.call('/v1/messages', 'POST', {
        model,
        max_tokens: 32,
        messages: [{ role: 'user', content: 'hello' }],
      }),
    );
    assert.equal(anthropic.model, 'fixture');
    assert.equal(anthropic.content[0].text, 'hello');
    assert.equal(anthropic.usage.output_tokens, 3);
    const anthropicStream = await (
      await f.call('/v1/messages', 'POST', {
        model: 'chat',
        max_tokens: 32,
        stream: true,
        messages: [{ role: 'user', content: 'hello' }],
      })
    ).text();
    assert.match(anthropicStream, /event: message_start/);
    assert.match(anthropicStream, /"model":"fixture"/);
    assert.match(anthropicStream, /event: content_block_delta/);
    assert.match(anthropicStream, /event: message_stop/);
  } finally {
    await f.close();
  }
});

void test('rewind and delete release the session on the original worker after an alias moves', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const first = await f.models.get('fixture');
  const path = join(f.directory, 'second.gguf');
  await writeFile(path, 'GGUFweights');
  const second = await f.models.register(path);
  const oldClose = t.mock.method(first, 'closeContext');
  const newClose = t.mock.method(second, 'closeContext');
  for (const action of ['rewind', 'delete']) {
    const session = f.sessions.create({});
    const url = '/api/sessions/' + session.id;
    await f.models.setAlias('chat', first.id);
    const result = await f.call(url + '/generate', 'POST', {
      requestId: 'turn',
      expectedRevision: 0,
      model: 'chat',
      messages: [{ role: 'user', content: 'hello' }],
    });
    assert.equal(result.status, 200, await result.text());
    assert.equal(session.request('turn').model, 'chat');
    f.models.removeAlias('chat');
    await f.models.setAlias('chat', second.id);
    const response =
      action === 'delete'
        ? await f.call(url, 'DELETE')
        : await f.call(url + '/rewind', 'POST', {
            messageId: null,
            expectedRevision: session.snapshot().revision,
          });
    assert.equal(response.status, 200, await response.text());
    assert.equal(oldClose.mock.calls.at(-1)?.arguments[0], session.id);
    assert.equal(newClose.mock.callCount(), 0);
    f.models.removeAlias('chat');
  }
});

void test('unknown session models leave the request ID, history and revision available for retry', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const session = f.sessions.create({});
  const send = (model: string) =>
    f.call(`/api/sessions/${session.id}/generate`, 'POST', {
      requestId: 'retry',
      expectedRevision: 0,
      model,
      messages: [{ role: 'user', content: 'hello' }],
    });
  assert.equal((await send('missing-model')).status, 404);
  assert.equal(session.snapshot().revision, 0);
  assert.deepEqual(session.messages(), []);
  assert.deepEqual(session.requests(), []);
  assert.equal((await send(itemAt(await f.models.list(), 0).id)).status, 200);
  assert.equal(session.messages().length, 2);
});

void test('unsupported media on first use does not break the next text turn', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const session = f.sessions.create({});
  const model = itemAt(await f.models.list(), 0).id;
  const send = (content: unknown) =>
    f.call(`/api/sessions/${session.id}/generate`, 'POST', {
      requestId: 'retry',
      expectedRevision: 0,
      model,
      messages: [{ role: 'user', content }],
    });
  const rejected = await send([
    { type: 'video_url', video_url: { url: 'data:video/mp4;base64,YWJj' } },
  ]);
  assert.equal(rejected.status, 422);
  assert.deepEqual(session.messages(), []);
  assert.equal((await send('hello')).status, 200);
  assert.equal(session.messages().length, 2);
});

void test('routed sessions preserve the usage sent after completion by a peer server', async (t) => {
  const upstream = await fixture();
  t.after(() => upstream.close());
  const f = await fixture();
  t.after(() => f.close());
  f.models.saveNode({ name: 'peer', url: upstream.url, enabled: true });
  await f.models.listNodes(true);
  const remote = (await f.models.list()).find((m) => m.source === 'remote');
  assert.ok(remote);
  const session = f.sessions.create({});
  const response = await f.call(`/api/sessions/${session.id}/generate`, 'POST', {
    requestId: 'first',
    expectedRevision: 0,
    model: remote.id,
    messages: [{ role: 'user', content: 'fixture:tools' }],
  });
  const body = await readJson<SessionGenerateBody & { error?: { message: string } }>(response);
  assert.equal(response.status, 200, body.error?.message);
  assert.equal(session.request('first').state, 'completed');
  assert.equal(body.result.message.tool_calls[0]!.function.name, 'weather');
  assert.equal(body.result.usage.prompt_tokens_details.cached_tokens, 1);
  assert.equal(body.request.metrics.usage.completion_tokens, 3);
  const cancelled = await f.call(`/api/sessions/${session.id}/generate`, 'POST', {
    requestId: 'cancelled',
    expectedRevision: session.snapshot().revision,
    model: remote.id,
    messages: [{ role: 'user', content: 'fixture:canceled' }],
  });
  assert.equal(cancelled.status, 499);
  assert.equal(session.request('cancelled').state, 'cancelled');
  assert.equal(session.messages().length, 3);
  assert.equal(f.models.resources().loadedModels, 0);
});

void test("reciprocal nodes never import each other's remote aliases", async (t) => {
  const left = await fixture();
  t.after(() => left.close());
  const right = await fixture();
  t.after(() => right.close());
  left.models.saveNode({ name: 'peer', url: right.url, enabled: true });
  right.models.saveNode({ name: 'peer', url: left.url, enabled: true });
  for (let pass = 0; pass < 3; ++pass) {
    await Promise.all([left, right].map((f) => f.models.listNodes(true)));
    for (const f of [left, right]) {
      const models = await f.models.list();
      assert.equal(models.filter((m) => m.source === 'remote').length, 1);
      assert.equal(models.filter((m) => m.source === 'local').length, 1);
    }
  }
});

void test(
  'a circular model mapping terminates and releases both nodes before the next turn',
  { timeout: 8000 },
  async (t) => {
    const left = await fixture();
    t.after(() => left.close());
    const right = await fixture();
    t.after(() => right.close());
    const a = (await left.models.list())[0]!.id;
    const b = (await right.models.list())[0]!.id;
    left.models.saveNode({ name: 'peer', url: right.url, enabled: true, models: { [a]: b } });
    right.models.saveNode({ name: 'peer', url: left.url, enabled: true, models: { [b]: a } });
    const send = globalThis.fetch;
    let hops = 0;
    t.mock.method(globalThis, 'fetch', (url: string, options: RequestInit) => {
      // Bound the fixture even if recursion protection regresses.
      if (++hops > 3) return Promise.resolve(new Response(null, { status: 503 }));
      return send(url, options);
    });
    const source = await left.models.get(a);
    const target = await right.models.get(b);
    const generate = () => Array.fromAsync(source.generate([{ role: 'user', content: 'test' }]));
    const events = await generate();
    assert.equal(events.filter((event) => event.event === 'complete').length, 1);
    assert.equal(hops, 2);
    assert.equal(source.describe().activeRequests, 0);
    assert.equal(target.describe().activeRequests, 0);
    await target.unload();
    left.models.configure({ localFallback: false });
    right.models.configure({ localFallback: false });
    hops = 0;
    await assert.rejects(generate(), { status: 508 });
    assert.equal(hops, 2);
    assert.equal(source.describe().activeRequests, 0);
    assert.equal(target.describe().activeRequests, 0);
    right.models.configure({ preferRemote: false });
    hops = 0;
    assert.equal((await generate()).filter((event) => event.event === 'complete').length, 1);
    assert.equal(hops, 1);
  },
);

void test('routed sessions reject duplicate or late output after completion', async (t) => {
  const upstream = await fixture();
  t.after(() => upstream.close());
  const f = await fixture();
  t.after(() => f.close());
  const model = await upstream.models.get((await upstream.models.list())[0]!.id);
  f.models.saveNode({ name: 'peer', url: upstream.url, enabled: true });
  await f.models.listNodes(true);
  const remote = (await f.models.list()).find((m) => m.source === 'remote');
  assert.ok(remote);
  const done = { event: 'complete', finish_reason: 'stop' } as const;
  const usage = {
    event: 'usage',
    usage: { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 },
  } as const;
  const delta = { event: 'delta', delta: { content: 'late' } } as const;
  const generate = t.mock.method(model, 'generate');
  for (const extra of [done, usage, delta]) {
    generate.mock.mockImplementationOnce(async function* () {
      await Promise.resolve();
      yield done;
      yield usage;
      yield extra;
    });
    const session = f.sessions.create({});
    const response = await f.call(`/api/sessions/${session.id}/generate`, 'POST', {
      requestId: 'invalid',
      expectedRevision: 0,
      model: remote.id,
      messages: [{ role: 'user', content: 'hello' }],
    });
    assert.equal(response.status, 502);
    assert.equal((await readJson<ErrorBody>(response)).error.code, 'remote_protocol');
    assert.equal(session.messages().length, 1);
    assert.equal(session.request('invalid').state, 'failed');
  }
});

void test('invalid sampling is rejected before loading or accepting a session turn', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get((await f.models.list())[0]!.id);
  const session = f.sessions.create({});
  const messages = [{ role: 'user', content: 'test' }];
  for (const options of [
    { mtpMaxDraftTokens: 0 },
    { mtpMaxDraftTokens: 8 },
    { topP: 0 },
    { topK: 1025 },
    { temperature: 11 },
    { repetitionPenalty: 0 },
    { presencePenalty: -3 },
    { frequencyPenalty: 2.1 },
    { temperature: 1, topP: 0.9, topK: 0 },
    { maxTokens: 2147483648 },
  ]) {
    const res = await f.call(`/api/sessions/${session.id}/generate`, 'POST', {
      model: model.id,
      expectedRevision: 0,
      requestId: 'invalid',
      messages,
      options,
    });
    assert.equal(res.status, 400, JSON.stringify(options));
    assert.equal((await readJson<ErrorBody>(res)).error.code, 'invalid_sampling');
  }
  assert.equal(session.messages().length, 0);
  assert.equal(model.describe().state, 'unloaded');
});

void test('private generation controls stay on native endpoints', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get((await f.models.list())[0]!.id);
  const generate = t.mock.method(model, 'generate');
  for (const fields of [
    { enable_mtp: true },
    { mtp_max_draft_tokens: 3 },
    { enable_vision: true },
    { reasoning_format: 'deepseek' },
  ]) {
    const response = await f.call('/v1/chat/completions', 'POST', {
      model: model.name,
      messages: [{ role: 'user', content: 'test' }],
      ...fields,
    });
    assert.equal(response.status, 200, JSON.stringify(fields));
    await response.text();
    const sent = generate.mock.calls.at(-1)?.arguments[1];
    assert.equal(sent?.enableMtp, undefined);
    assert.equal(sent?.mtpMaxDraftTokens, undefined);
    assert.equal(sent?.enableVision, undefined);
    assert.equal('reasoningFormat' in (sent ?? {}), false);
  }
  const mediaId = await f.call('/v1/chat/completions', 'POST', {
    model: model.name,
    messages: [{ role: 'user', content: [{ type: 'image', mediaId: 'a'.repeat(64) }] }],
  });
  assert.equal(mediaId.status, 400);
  const mediaError = (await readJson<ErrorBody>(mediaId)).error;
  assert.equal(mediaError.code, 'invalid_media_id');
  assert.equal(mediaError.param, 'messages');
  for (const field of ['reasoningFormat', 'reasoning_format']) {
    const response = await f.call(`/api/models/${model.id}/generate`, 'POST', {
      messages: [{ role: 'user', content: 'test' }],
      options: { [field]: 'none' },
    });
    assert.equal(response.status, 400);
    assert.equal((await readJson<ErrorBody>(response)).error.code, 'unknown_field');
  }
  const native = await f.call(`/api/models/${model.id}/generate`, 'POST', {
    messages: [{ role: 'user', content: 'test' }],
    options: { enableMtp: true, mtpMaxDraftTokens: 3, enableVision: false },
  });
  assert.equal(native.status, 200);
  assert.equal(generate.mock.calls.at(-1)?.arguments[1]?.enableMtp, true);
  assert.equal(generate.mock.calls.at(-1)?.arguments[1]?.mtpMaxDraftTokens, 3);
});

void test('chat completions accept OpenAI fields and reject unsupported semantics', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get((await f.models.list())[0]!.id);
  const generate = t.mock.method(model, 'generate');
  const base = {
    model: model.name,
    messages: [
      { role: 'developer', content: 'Be concise', name: null },
      { role: 'assistant', function_call: null, tool_calls: null, reasoning_content: null },
      { role: 'user', content: 'hello' },
    ],
    user: 'client-user',
    metadata: { trace: 'ignored' },
    store: false,
    service_tier: null,
    max_tokens: null,
    max_completion_tokens: 8,
    temperature: null,
    top_p: null,
    top_k: null,
    repetition_penalty: null,
    presence_penalty: null,
    frequency_penalty: null,
    seed: null,
    reasoning_effort: null,
    logprobs: null,
    top_logprobs: null,
    logit_bias: null,
    modalities: ['text'],
    n: null,
    stream: null,
    stream_options: null,
    tools: null,
    tool_choice: null,
    parallel_tool_calls: null,
    response_format: null,
    stop: 'END',
  };
  const response = await f.call('/v1/chat/completions', 'POST', base);
  assert.equal(response.status, 200, await response.text());
  assert.deepEqual(generate.mock.calls.at(-1)?.arguments[1]?.stop, ['END']);
  assert.deepEqual(generate.mock.calls.at(-1)?.arguments[0][1], {
    role: 'assistant',
    content: null,
  });

  const legacy = await f.call('/v1/chat/completions', 'POST', {
    ...base,
    messages: [{ role: 'assistant', function_call: { name: 'lookup', arguments: '{}' } }],
  });
  assert.equal(legacy.status, 400);
  const { error } = await readJson<ErrorBody>(legacy);
  assert.equal(error.code, 'invalid_message');
  assert.match(error.message ?? '', /tool_calls/);

  const arrayStop = await f.call('/v1/chat/completions', 'POST', {
    ...base,
    stop: ['END', 'DONE'],
    modalities: null,
    logprobs: false,
    logit_bias: {},
  });
  assert.equal(arrayStop.status, 200);
  assert.deepEqual(generate.mock.calls.at(-1)?.arguments[1]?.stop, ['END', 'DONE']);
  const tooManyStops = await f.call('/v1/chat/completions', 'POST', {
    ...base,
    stop: Array.from({ length: 17 }, () => 'stop'),
  });
  assert.equal(tooManyStops.status, 400);

  for (const [param, value] of [
    ['max_tokens', 0],
    ['max_completion_tokens', -1],
    ['top_k', 1025],
    ['repetition_penalty', 0],
    ['parallel_tool_calls', 1],
    ['tool_choice', 'invalid'],
    ['response_format', { type: 'invalid' }],
    ['tools', 'invalid'],
    ['stop', ['']],
    ['reasoning_effort', 'on'],
    ['model', null],
  ] as const) {
    const invalid = await f.call('/v1/chat/completions', 'POST', {
      ...base,
      stream: true,
      max_completion_tokens: null,
      [param]: value,
    });
    assert.equal(invalid.status, 400, param);
    assert.equal((await readJson<ErrorBody>(invalid)).error.param, param);
  }
  for (const [param, value] of [
    ['n', 2],
    ['logprobs', true],
    ['top_logprobs', 1],
    ['logit_bias', { '42': 1 }],
    ['modalities', ['audio']],
  ] as const) {
    const invalid = await f.call('/v1/chat/completions', 'POST', { ...base, [param]: value });
    assert.equal(invalid.status, 400, param);
    const error = await readJson<ErrorBody>(invalid);
    assert.equal(error.error.code, 'invalid_request_error', param);
    assert.equal(error.error.param, param, param);
  }
});

void test(
  'worker exit interrupts both sessions and concurrent retries share a fresh worker',
  { timeout: 8000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const model = await f.models.get((await f.models.list())[0]!.id);
    const a = f.sessions.create({}),
      b = f.sessions.create({});
    const generate = (session: typeof a, requestId: string, content: string, stream = false) =>
      f.call(`/api/sessions/${session.id}/generate`, 'POST', {
        requestId,
        model: model.id,
        stream,
        expectedRevision: session.snapshot().revision,
        messages: [{ role: 'user', content }],
      });
    const response = await generate(a, 'first', 'fixture:park-tools', true);
    const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
    let wire = '';
    while (!wire.includes('read-2')) {
      const chunk = await reader.read();
      assert.ok(!chunk.done);
      wire += chunk.value;
    }
    const crash = await generate(b, 'first', 'fixture:exit-worker');
    assert.ok([502, 503].includes(crash.status));
    await crash.body?.cancel();
    while (!(await reader.read()).done) {
      /* Drain the interrupted stream. */
    }
    for (const session of [a, b]) {
      assert.equal(session.request('first').state, 'failed');
      assert.equal(session.messages().length, 1);
    }
    assert.equal(model.describe().activeRequests, 0);
    await Promise.all(
      [a, b].map(async (session) => {
        const result = await generate(session, 'retry', 'fixture:parallel-tools');
        assert.equal(result.status, 200);
        assert.equal((await readJson<ToolResultBody>(result)).result.message.tool_calls.length, 2);
        assert.equal(session.request('retry').state, 'completed');
        assert.equal(session.messages().length, 3);
      }),
    );
    assert.equal(model.describe().state, 'loaded');
    assert.equal(model.describe().activeRequests, 0);
  },
);

void test('SQLite capacity exhaustion keeps the input and permits a retry after space is freed', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get((await f.models.list())[0]!.id);
  await model.load();
  const session = f.sessions.create({});
  const db = f.database.connection;
  const count = Number(db.prepare('PRAGMA page_count').get()!.page_count);
  const page = Number(db.prepare('PRAGMA page_size').get()!.page_size);
  const send = (requestId: string, content: string) =>
    f.call(`/api/sessions/${session.id}/generate`, 'POST', {
      requestId,
      model: model.id,
      expectedRevision: session.snapshot().revision,
      messages: [{ role: 'user', content }],
    });
  // The input fits, but the echoed response needs another sixteen pages.
  db.exec(`PRAGMA max_page_count=${count + 22}`);
  const full = await send('full', 'x'.repeat(16 * page));
  assert.equal(full.status, 507);
  assert.equal((await readJson<ErrorBody>(full)).error.code, 'storage_full');
  assert.equal(db.isTransaction, false);
  assert.equal(model.describe().activeRequests, 0);
  assert.equal(session.request('full').state, 'failed');
  assert.deepEqual(
    session.messages().map((m) => m.role),
    ['user'],
  );
  db.exec(`PRAGMA max_page_count=${count + 256}`);
  const retry = await send('retry', 'fixture:parallel-tools');
  assert.equal(retry.status, 200);
  assert.equal((await readJson<RequestStateBody>(retry)).request.state, 'completed');
});

void test(
  'a session write failure rolls back the entire assistant turn and lets the next request recover',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const model = await f.models.get((await f.models.list())[0]!.id);
    const session = f.sessions.create({});
    const send = (requestId: string, expectedRevision: number) =>
      f.call(`/api/sessions/${session.id}/generate`, 'POST', {
        requestId,
        expectedRevision,
        model: model.id,
        messages: [{ role: 'user', content: 'fixture:parallel-tools' }],
      });
    f.database.connection
      .exec(`CREATE TEMP TRIGGER unavailable BEFORE UPDATE OF state ON session_requests
      BEGIN SELECT RAISE(ROLLBACK,'storage unavailable'); END`);
    const failed = await send('write', 0);
    assert.equal(failed.status, 503);
    assert.equal((await readJson<ErrorBody>(failed)).error.code, 'session_storage_unavailable');
    assert.equal(model.describe().activeRequests, 0);
    f.database.connection.exec('DROP TRIGGER unavailable');
    const retry = await send('retry', 1);
    assert.equal(retry.status, 200);
    assert.equal((await readJson<ToolResultBody>(retry)).result.message.tool_calls.length, 2);
    assert.equal(session.request('write').state, 'interrupted');
    assert.deepEqual(
      session.messages().map((message) => message.role),
      ['user', 'user', 'assistant'],
    );
  },
);

void test(
  'reopening the service during parallel tools keeps partial calls out of both histories',
  { timeout: 8000 },
  async (t) => {
    let f = await fixture();
    t.after(() => f.close());
    const model = (await f.models.list())[0]!.id;
    const ids = [f.sessions.create({}).id, f.sessions.create({}).id];
    const readers = await Promise.all(
      ids.map(async (id) => {
        const response = await f.call(`/api/sessions/${id}/generate`, 'POST', {
          requestId: 'first',
          model,
          stream: true,
          expectedRevision: f.sessions.get(id).snapshot().revision,
          messages: [{ role: 'user', content: 'fixture:park-tools' }],
        });
        assert.equal(response.status, 200);
        const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
        let wire = '';
        while (!wire.includes('read-2')) {
          const chunk = await reader.read();
          assert.ok(!chunk.done);
          wire += chunk.value;
        }
        return reader;
      }),
    );
    await f.close(true);
    await Promise.allSettled(readers.map((reader) => reader.cancel()));
    f = await fixture(undefined, f.directory);
    await Promise.all(
      ids.map(async (id) => {
        const session = f.sessions.get(id);
        assert.equal(session.request('first').state, 'interrupted');
        assert.deepEqual(
          session.messages().map((m) => m.role),
          ['user'],
        );
        const retry = {
          requestId: 'resume',
          expectedRevision: session.snapshot().revision,
          model,
          messages: [{ role: 'user', content: 'fixture:parallel-tools' }],
        };
        for (let attempt = 0; attempt < 2; attempt++) {
          const reply = await f.call(`/api/sessions/${id}/generate`, 'POST', retry);
          assert.equal(reply.status, 200);
          assert.equal((await readJson<RequestStateBody>(reply)).request.state, 'completed');
          const history = session.messages();
          assert.equal(history.length, 3);
          assert.deepEqual(
            history[2]!.tool_calls?.map((call) => call.id),
            ['read-1', 'read-2'],
          );
        }
      }),
    );
  },
);

void test('tool concurrency settings reach the worker and serial requests never expose parallel calls', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = (await f.models.list())[0]!.name;
  const messages = [{ role: 'user', content: 'fixture:parallel-policy' }];
  for (const parallel of [false, true]) {
    const chat = await f.call('/v1/chat/completions', 'POST', {
      model,
      messages,
      parallel_tool_calls: parallel,
    });
    assert.equal(chat.status, 200);
    assert.equal(
      (await readJson<CompletionBody>(chat)).choices[0].message.content,
      String(parallel),
    );
    const reply = await f.call('/v1/messages', 'POST', {
      model,
      messages,
      max_tokens: 64,
      tool_choice: { type: 'auto', disable_parallel_tool_use: !parallel },
    });
    assert.equal(reply.status, 200);
    assert.equal((await readJson<AnthropicMessageBody>(reply)).content[0].text, String(parallel));
  }
  const invalid = await f.call('/v1/chat/completions', 'POST', {
    model,
    messages,
    parallel_tool_calls: 'false',
  });
  assert.equal(invalid.status, 400);
  const tools = [{ role: 'user', content: 'fixture:parallel-tools' }];
  const serial = await f.call('/v1/chat/completions', 'POST', {
    model,
    messages: tools,
    parallel_tool_calls: false,
  });
  assert.equal(serial.status, 502);
  assert.equal((await readJson<ErrorBody>(serial)).error.code, 'generation_protocol');
  const parallel = await f.call('/v1/chat/completions', 'POST', {
    model,
    messages: tools,
    parallel_tool_calls: true,
  });
  const parallelBody = await readJson<CompletionBody>(parallel);
  assert.equal(parallelBody.choices[0].message.tool_calls?.length, 2);
  assert.equal(parallelBody.choices[0].message.content, null);
  assert.equal(parallelBody.choices[0].message.refusal, null);
  assert.equal(parallelBody.choices[0].logprobs, null);
});

void test(
  'interrupting parallel tools preserves sibling calls and permits tool results on retry',
  { timeout: 8000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const model = await f.models.get((await f.models.list())[0]!.id);
    const a = f.sessions.create({}),
      b = f.sessions.create({});
    const generate = (session: typeof a, id: string, content: string, stream = false) =>
      f.call(`/api/sessions/${session.id}/generate`, 'POST', {
        requestId: id,
        model: model.id,
        stream,
        expectedRevision: session.snapshot().revision,
        messages: [{ role: 'user', content }],
      });
    const response = await generate(a, 'hold', 'fixture:park-tools', true);
    const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
    let wire = '';
    while (!wire.includes('read-2')) {
      const chunk = await reader.read();
      assert.ok(!chunk.done);
      wire += chunk.value;
    }
    const other = generate(b, 'ok', 'fixture:parallel-tools');
    const stop = await f.call(`/api/sessions/${a.id}/requests/hold/cancel`, 'POST');
    assert.equal(stop.status, 200);
    while (!(await reader.read()).done) {
      /* Drain the cancellation response. */
    }
    assert.equal(a.request('hold').state, 'cancelled');
    assert.equal(a.messages().length, 1);
    const retry = await generate(a, 'retry', 'fixture:parallel-tools');
    for (const [session, completion] of [
      [a, retry],
      [b, await other],
    ] as const) {
      assert.equal(completion.status, 200);
      const { result } = await readJson<ToolResultBody>(completion);
      const calls = result.message.tool_calls;
      assert.deepEqual(
        calls.map((call) => [call.id, parseJson<unknown>(call.function.arguments!)]),
        [
          ['read-1', { part: 1 }],
          ['read-2', { part: 2 }],
        ],
      );
      const next = await f.call(`/api/sessions/${session.id}/generate`, 'POST', {
        requestId: 'results',
        model: model.id,
        expectedRevision: session.snapshot().revision,
        messages: calls.map((call) => ({
          role: 'tool',
          tool_call_id: call.id,
          content: 'ok',
        })),
      });
      assert.equal(next.status, 200);
      assert.equal((await readJson<RequestStateBody>(next)).request.state, 'completed');
    }
    assert.equal(model.describe().activeRequests, 0);
  },
);

void test('tool fragments with conflicting IDs cannot be committed to session history', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = (await f.models.list())[0]!.id;
  for (const content of ['fixture:changed-id', 'fixture:duplicate-id']) {
    const session = f.sessions.create({});
    const response = await f.call(`/api/sessions/${session.id}/generate`, 'POST', {
      requestId: 'bad',
      model,
      expectedRevision: 0,
      messages: [{ role: 'user', content }],
    });
    assert.equal(response.status, 502);
    assert.equal((await readJson<ErrorBody>(response)).error.code, 'generation_protocol');
    assert.equal(session.request('bad').state, 'failed');
    assert.equal(session.messages().length, 1);
  }
});

void test('tool argument IDs retain all digits across both messages response modes', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = (await f.models.list())[0]!.name;
  const input = {
    model,
    max_tokens: 64,
    messages: [{ role: 'user', content: 'fixture:exact-id' }],
  };
  for (const stream of [true, false]) {
    const reply = await f.call('/v1/messages', 'POST', { ...input, stream });
    assert.equal(reply.status, 200);
    const wire = await reply.text();
    assert.match(wire, /\[9007199254740993,-10000000000000001\]/);
  }
});

void test('messages tool history preserves integer IDs returned by the preceding turn', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get((await f.models.list())[0]!.id);
  const generate = t.mock.method(model, 'generate');
  const id = '9007199254740993';
  const body = JSON.stringify({
    model: model.name,
    max_tokens: 64,
    temperature: 0.5,
    messages: [
      { role: 'user', content: 'look up' },
      {
        role: 'assistant',
        content: [
          { type: 'tool_use', id: 'a', name: 'lookup', input: { ids: ['placeholder'] } },
          { type: 'tool_use', id: 'b', name: 'lookup', input: { ids: [1, 2] } },
        ],
      },
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'a', content: 'ok' },
          { type: 'tool_result', tool_use_id: 'b', content: 'ok' },
        ],
      },
    ],
  }).replace('"placeholder"', id);
  const response = await fetch(f.url + '/v1/messages', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body,
  });
  assert.equal(response.status, 200);
  await readJson<unknown>(response);
  const [history, options] = generate.mock.calls.at(-1)!.arguments;
  assert.equal(options?.temperature, 0.5);
  assert.deepEqual(
    history[1]!.tool_calls?.map((call) => call.function.arguments),
    ['{"ids":[' + id + ']}', '{"ids":[1,2]}'],
  );
});

void test('a malformed parallel tool batch fails before any call is saved or presented for execution', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const { id: model, name } = (await f.models.list())[0]!;
  const session = f.sessions.create({});
  const path = `/api/sessions/${session.id}/generate`;
  for (const kind of [
    'invalid-tool-args',
    'missing-tool-id',
    'missing-tool',
    'invalid-tool-type',
    'failed-finish',
  ]) {
    const messages = [{ role: 'user', content: 'fixture:' + kind }];
    const reply = await f.call(path, 'POST', {
      requestId: kind,
      expectedRevision: session.snapshot().revision,
      model,
      messages,
    });
    assert.equal(reply.status, 502);
    assert.equal(session.request(kind).state, 'failed');
    assert.equal(session.messages().filter((m) => m.role === 'assistant').length, 0);
    const result = await f.call('/v1/messages', 'POST', { model: name, messages, max_tokens: 32 });
    assert.equal(result.status, 502);
  }
  const retry = await f.call(path, 'POST', {
    requestId: 'ok',
    model,
    expectedRevision: session.snapshot().revision,
    messages: [{ role: 'user', content: 'fixture:parallel-tools' }],
  });
  assert.equal(retry.status, 200);
  assert.equal(session.messages().at(-1)?.tool_calls?.length, 2);
});

void test('token-limited tools do not become executable calls or poison the next session turn', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const { id: model, name } = (await f.models.list())[0]!;
  const messages = [{ role: 'user', content: 'fixture:truncated-tool' }];
  const input = { model: name, messages, max_tokens: 16 };
  const chat = await readJson<CompletionBody>(await f.call('/v1/chat/completions', 'POST', input));
  assert.equal(chat.choices[0].finish_reason, 'length');
  assert.equal(chat.choices[0].message.tool_calls, undefined);
  const response = await f.call('/v1/messages', 'POST', input);
  assert.equal(response.status, 200);
  const result = await readJson<MessagesCompletionBody>(response);
  assert.equal(result.stop_reason, 'max_tokens');
  assert.deepEqual(
    result.content.map((item) => item.type),
    ['thinking'],
  );
  const stream = await (await f.call('/v1/messages', 'POST', { ...input, stream: true })).text();
  assert.match(stream, /"stop_reason":"max_tokens"/);
  assert.match(stream, /event: message_stop/);
  assert.doesNotMatch(stream, /tool_use|event: error/);

  const session = f.sessions.create({});
  const path = `/api/sessions/${session.id}/generate`;
  const limited = await f.call(path, 'POST', {
    requestId: 'limit',
    expectedRevision: 0,
    model,
    messages,
  });
  const body = await readJson<LimitedGenerateBody>(limited);
  assert.equal(body.result.finishReason, 'length');
  assert.equal(body.result.message.tool_calls, undefined);
  assert.equal(body.messages.at(-1)?.role, 'assistant');
  assert.equal(body.messages.at(-1)?.tool_calls, undefined);
  const next = await f.call(path, 'POST', {
    requestId: 'next',
    expectedRevision: session.snapshot().revision,
    model,
    messages: [{ role: 'user', content: 'fixture:tools' }],
  });
  assert.equal((await readJson<LimitedGenerateBody>(next)).result.finishReason, 'tool_calls');
});

void test('a tool delta reaches the client while generation is still pending', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const response = await fetch(f.url + '/v1/chat/completions', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model: 'fixture',
      stream: true,
      messages: [{ role: 'user', content: 'fixture:park-tools' }],
    }),
    signal: AbortSignal.timeout(5000),
  });
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  try {
    let wire = '';
    while (!wire.includes('\n\n')) {
      const chunk = await reader.read();
      assert.ok(!chunk.done);
      wire += chunk.value;
    }
    const first = dataFrames(wire)[0]!.choices[0];
    assert.equal(first.delta.role, 'assistant');
    assert.equal(first.delta.tool_calls?.[0]?.id, 'read-1');
    assert.equal(first.finish_reason, null);
  } finally {
    await reader.cancel();
  }
});

void test('chat streams forward tool fragments and distinguish errors, length and successful calls', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = (await f.models.list())[0]!.name;
  const stream = (kind: string) =>
    f.call('/v1/chat/completions', 'POST', {
      model,
      stream: true,
      messages: [{ role: 'user', content: 'fixture:' + kind }],
    });
  for (const kind of ['failed-finish', 'duplicate-id']) {
    const response = await stream(kind);
    assert.equal(response.status, 502, kind);
    assert.doesNotMatch(await response.text(), /"tool_calls":|\[DONE\]/);
  }
  for (const kind of [
    'invalid-tool-args',
    'missing-tool-id',
    'changed-id',
    'tool-stream-error',
    'stream-error',
  ]) {
    const response = await stream(kind);
    assert.equal(response.status, 200, kind);
    const body = await response.text();
    assert.match(body, /data: \{"error":/);
    if (kind !== 'stream-error') assert.match(body, /"tool_calls":/);
    assert.doesNotMatch(body, /event: error|\[DONE\]|"finish_reason":"tool_calls"/);
  }
  const partial = await (await stream('truncated-tool')).text();
  assert.match(partial, /"reasoning_content":"Thinking"/);
  assert.match(partial, /"finish_reason":"length"/);
  assert.match(partial, /"id":"truncated"/);
  assert.doesNotMatch(partial, /"finish_reason":"tool_calls"/);
  assert.match(partial, /\[DONE\]/);
  const split = await (await stream('split-tool')).text();
  const splitCalls = dataFrames(split).flatMap((frame) => frame.choices[0].delta.tool_calls ?? []);
  assert.deepEqual(
    splitCalls.map((call) => [call.index, call.id, call.function.name, call.function.arguments]),
    [
      [0, 'split', 'read', '{"part'],
      [0, undefined, undefined, '":1}'],
    ],
  );
  assert.ok(dataFrames(split).some((frame) => frame.choices?.[0]?.finish_reason === 'tool_calls'));
  assert.match(split, /\[DONE\]/);
  const batch = await (await stream('parallel-tools')).text();
  const frames = dataFrames(batch).map((frame) => frame.choices[0]);
  assert.deepEqual(
    frames[0]!.delta.tool_calls!.map((call) => [
      call.index,
      call.id,
      parseJson<unknown>(call.function.arguments!),
    ]),
    [
      [0, 'read-1', { part: 1 }],
      [1, 'read-2', { part: 2 }],
    ],
  );
  assert.equal(frames[1]!.finish_reason, 'tool_calls');
  assert.match(batch, /\[DONE\]/);
});

void test('a cancelled finish reason ends a session without committing partial output', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const session = f.sessions.create({});
  const model = (await f.models.list())[0]!;
  const response = await f.call(`/api/sessions/${session.id}/generate`, 'POST', {
    requestId: 'interrupted',
    expectedRevision: 0,
    model: model.id,
    messages: [{ role: 'user', content: 'fixture:canceled' }],
  });
  assert.equal(session.request('interrupted').state, 'cancelled');
  assert.equal(response.status, 499);
  assert.equal(session.messages().length, 1);
});

void test('compatibility APIs never report an interrupted answer as a normal stop', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = (await f.models.list())[0]!.name;
  const input = {
    model,
    max_tokens: 32,
    messages: [{ role: 'user', content: 'fixture:canceled' }],
  };
  for (const path of ['/v1/messages', '/v1/chat/completions', '/v1/chat/completions/']) {
    const plain = await f.call(path, 'POST', input);
    assert.equal(plain.status, 499);
    await plain.body?.cancel();
    const stream = await (await f.call(path, 'POST', { ...input, stream: true })).text();
    if (path !== '/v1/messages') {
      assert.match(stream, /data: \{"error":/);
      assert.doesNotMatch(stream, /event: error/);
    } else assert.match(stream, /event: error/);
    assert.doesNotMatch(stream, /message_stop|\[DONE\]/);
  }
});

void test(
  'a media request can be cancelled during decoding without attaching the rejected input',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const session = f.sessions.create({});
    const model = await f.models.get(itemAt(await f.models.list(), 0).id);
    const started = Promise.withResolvers<void>();
    const generate: typeof model.generate = async function* (_messages, { signal } = {}) {
      assert.ok(signal);
      started.resolve();
      signal.throwIfAborted();
      yield new Promise<never>((_, reject) => {
        signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), {
          once: true,
        });
      });
    };
    t.mock.method(model, 'generate', generate);
    const base = '/api/sessions/' + session.id;
    const response = f
      .call(base + '/generate', 'POST', {
        requestId: 'media',
        expectedRevision: 0,
        model: model.id,
        messages: [
          {
            role: 'user',
            content: [{ type: 'video_url', video_url: { url: 'data:video/mp4;base64,YWJj' } }],
          },
        ],
      })
      .catch(() => undefined);
    await started.promise;
    assert.equal(session.messages().length, 0);
    assert.equal((await f.call(base + '/requests/media/cancel', 'POST')).status, 200);
    await response;
    assert.equal(session.request('media').state, 'cancelled');
    assert.equal(session.snapshot().revision, 0);
    assert.equal(session.messages().length, 0);
  },
);

for (const action of ['cancel', 'forced unload']) {
  void test(
    `${action} releases a session blocked by a slow session consumer`,
    { timeout: 5000 },
    async (t) => {
      const f = await fixture();
      t.after(() => f.close());
      const model = await f.models.get((await f.models.list())[0]!.id);
      const session = f.sessions.create({});
      const blocked = Promise.withResolvers<void>();
      const event = Object.getOwnPropertyDescriptors(HttpRequest.prototype).event.value!;
      t.mock.method(
        HttpRequest.prototype,
        'event',
        function (this: HttpRequest, ...args: Parameters<typeof event>) {
          if (args[0] === 'delta') {
            t.mock.method(this.reply.raw, 'write', () => {
              blocked.resolve();
              return false;
            });
          }
          return event.apply(this, args);
        },
      );
      const path = `/api/sessions/${session.id}`;
      const response = f
        .call(path + '/generate', 'POST', {
          requestId: 'stalled',
          expectedRevision: 0,
          model: model.id,
          stream: true,
          messages: [{ role: 'user', content: 'wait' }],
        })
        .then((r) => r.text())
        .catch(() => '');
      await blocked.promise;
      const stop =
        action === 'cancel'
          ? await f.call(path + '/requests/stalled/cancel', 'POST')
          : await f.call(`/api/models/${model.id}/unload`, 'POST', { force: true });
      assert.equal(stop.status, 200);
      const stream = await Promise.race([
        response,
        new Promise<string>((resolve) => setTimeout(() => resolve('stalled'), 1000).unref()),
      ]);
      assert.match(stream, /generation_cancelled|"code":"cancelled"/);
      assert.equal(session.request('stalled').state, 'cancelled');
      assert.equal(model.describe().activeRequests, 0);
      assert.equal(session.messages().length, 1);
      assert.equal((await f.call(path, 'DELETE')).status, 200);
    },
  );
}

void test('server close waits for session generation cleanup before releasing the database', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const session = f.sessions.create({});
  const model = await f.models.get(itemAt(await f.models.list(), 0).id);
  let cleaned = false;
  const generate: typeof model.generate = async function* (_messages, { signal } = {}) {
    yield { event: 'delta', delta: { content: 'partial' } };
    assert.ok(signal);
    if (!signal.aborted) await once(signal, 'abort');
    await new Promise((resolve) => setTimeout(resolve, 30));
    cleaned = true;
    signal.throwIfAborted();
  };
  t.mock.method(model, 'generate', generate);
  const response = await f.call(`/api/sessions/${session.id}/generate`, 'POST', {
    requestId: 'active',
    expectedRevision: 0,
    model: model.id,
    stream: true,
    messages: [{ role: 'user', content: 'hello' }],
  });
  const reader = response.body!.getReader();
  await reader.read();
  const drained = reader.read().catch(() => undefined);
  await f.api.close();
  await drained;
  assert.equal(cleaned, true);
  assert.equal(session.request('active').state, 'interrupted');
  assert.equal(session.messages().length, 1);
});

void test('session generation commits messages and replays without a model lookup', async () => {
  const f = await fixture();
  try {
    const model = itemAt(await f.models.list(), 0);
    const session = await readJson<SessionBody>(
      await f.call('/api/sessions', 'POST', { title: 'test' }),
    );
    const input = {
      requestId: 'first',
      expectedRevision: 0,
      model: model.id,
      messages: [{ role: 'user', content: 'hello' }],
    };
    const first = await readJson<SessionBody>(
      await f.call(`/api/sessions/${session.id}/generate`, 'POST', input),
    );
    assert.equal(first.request.state, 'completed');
    assert.equal(first.messages.length, 2);
    const object = await f.models.get(model.id);
    await object.unload();
    const deletion = (await object.deletion()) as { token: string };
    await object.delete(deletion.token);
    const replay = await readJson<SessionBody>(
      await f.call(`/api/sessions/${session.id}/generate`, 'POST', input),
    );
    assert.equal(replay.request.state, 'completed');
    assert.equal(replay.messages.length, 2);
    const replayStream = await (
      await f.call(`/api/sessions/${session.id}/generate`, 'POST', {
        ...input,
        stream: true,
      })
    ).text();
    assert.match(replayStream, /event: complete/);
  } finally {
    await f.close();
  }
});

for (const action of ['forced unload', 'cancel', 'disconnect']) {
  for (const phase of ['load', 'delta']) {
    void test(
      `${action} during ${phase} ends the turn once and permits a retry`,
      { timeout: 8000 },
      async (t) => {
        const f = await fixture();
        t.after(() => f.close());
        const model = await f.models.get((await f.models.list())[0]!.id);
        const session = f.sessions.create({});
        const path = `/api/sessions/${session.id}/generate`;
        const reached = Promise.withResolvers<void>();
        const resume = Promise.withResolvers<void>();
        const disconnected = Promise.withResolvers<void>();
        const released = Promise.withResolvers<void>();
        const release = session.release.bind(session);
        t.mock.method(session, 'release', (id: string) => {
          release(id);
          released.resolve();
        });
        const park = () => {
          reached.resolve();
          return resume.promise;
        };
        if (phase === 'load') t.mock.method(model, 'load').mock.mockImplementationOnce(park);
        const event = Object.getOwnPropertyDescriptors(HttpRequest.prototype).event.value!;
        t.mock.method(
          HttpRequest.prototype,
          'event',
          async function (this: HttpRequest, ...args: Parameters<typeof event>) {
            if (args[0] === 'accepted')
              this.signal.addEventListener('abort', () => disconnected.resolve(), { once: true });
            await event.apply(this, args);
            if (args[0] === phase) await park();
          },
        );
        const generate = t.mock.method(model, 'generate');
        const input = {
          requestId: 'turn',
          expectedRevision: 0,
          model: model.id,
          messages: [{ role: 'user', content: phase === 'delta' ? 'wait' : 'question' }],
        };
        const response = f.call(path, 'POST', { ...input, stream: true });
        await reached.promise;
        try {
          if (action === 'disconnect') {
            await (await response).body!.cancel();
            await disconnected.promise;
          } else {
            const stop =
              action === 'cancel'
                ? await f.call(`/api/sessions/${session.id}/requests/turn/cancel`, 'POST')
                : await f.call(`/api/models/${model.id}/unload`, 'POST', { force: true });
            assert.equal(stop.status, 200);
          }
        } finally {
          resume.resolve();
        }
        await released.promise;
        if (action !== 'disconnect')
          assert.doesNotMatch(await (await response).text(), /internal_error|event: complete/);
        assert.equal(session.request('turn').state, 'cancelled');
        assert.equal(model.describe().activeRequests, 0);
        assert.equal(session.messages().length, 1);
        const retry = await readJson<RequestStateBody>(await f.call(path, 'POST', input));
        assert.equal(retry.request.state, 'cancelled');
        assert.equal(generate.mock.callCount(), 1);
        const next = await f.call(path, 'POST', {
          ...input,
          requestId: 'next',
          expectedRevision: 1,
          messages: [{ role: 'user', content: 'next' }],
        });
        assert.equal(next.status, 200);
        assert.equal(session.request('next').state, 'completed');
        assert.equal(session.messages().length, 3);
      },
    );
  }
}

void test('cancel reaches the running engine and never persists a partial assistant message', async () => {
  const f = await fixture();
  try {
    const model = itemAt(await f.models.list(), 0);
    const session = f.sessions.create({ title: 'cancel' });
    const response = await f.call(`/api/sessions/${session.id}/generate`, 'POST', {
      requestId: 'cancel',
      expectedRevision: 0,
      model: model.id,
      messages: [{ role: 'user', content: 'wait' }],
      stream: true,
    });
    const reader = response.body!.getReader();
    await reader.read();
    const cancelled = await readJson<CancelBody>(
      await fetch(f.url + `/api/sessions/${session.id}/requests/cancel/cancel`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
      }),
    );
    assert.equal(cancelled.state, 'cancelled');
    while (!(await reader.read()).done) {
      /* Drain cancellation and engine cleanup. */
    }
    assert.equal(session.messages().length, 1);
    assert.equal(session.request('cancel').state, 'cancelled');
    assert.equal((await f.models.get(model.id)).describe().activeRequests, 0);
    const deleted = await fetch(f.url + `/api/sessions/${session.id}`, {
      method: 'DELETE',
      headers: { 'content-type': 'application/json' },
    });
    assert.equal(deleted.status, 200);
  } finally {
    await f.close();
  }
});

void test('removed routes and old option names are rejected, even with a web UI', async () => {
  const f = await fixture();
  try {
    assert.equal(await (await f.call('/chat')).text(), '<html>Studio</html>');
    for (const route of [
      '/api/v1/jobs',
      '/api/jobs',
      '/jobs',
      '/api/v1/runtime/instances',
      '/api/v1/sessions',
      '/v1/messages/count_tokens',
      '/api/realtime',
    ])
      assert.equal((await f.call(route)).status, 404, route);
    const model = itemAt(await f.models.list(), 0);
    assert.equal(
      (
        await f.call(`/api/models/${model.id}/generate`, 'POST', {
          messages: [],
          mfq_session_id: 'obsolete',
        })
      ).status,
      400,
    );
    assert.equal(
      (
        await f.call(`/api/models/${model.id}/configuration`, 'PUT', {
          instance_id: 'obsolete',
        })
      ).status,
      400,
    );
    const tableNames = f.database.connection
      .prepare("SELECT name FROM sqlite_master WHERE type='table'")
      .all()
      .map((row) => row.name);
    assert.ok(!tableNames.includes('jobs'));
    assert.ok(!tableNames.includes('job_events'));
  } finally {
    await f.close();
  }
});

void test('API hooks preserve preflight, JSON errors and raw uploads', async (t) => {
  const f = await fixture('root-test');
  t.after(() => f.close());
  const headers = { authorization: 'Bearer root-test', 'content-type': 'application/json' };
  const options = await fetch(f.url + '/v1/systemone', {
    method: 'OPTIONS',
    headers: { origin: f.url },
  });
  assert.equal(options.status, 204);
  assert.match(options.headers.get('access-control-allow-headers') ?? '', /content-type/);
  assert.doesNotMatch(
    options.headers.get('access-control-allow-headers') ?? '',
    /x-tyloinfer-output-budget|x-tyloinfer-session-id/i,
  );
  assert.equal(options.headers.get('access-control-allow-origin'), f.url);
  const invalid = await fetch(f.url + '/v1/systemone', { method: 'POST', headers, body: '{' });
  assert.equal(invalid.status, 400);
  assert.equal((await readJson<ErrorBody>(invalid)).error.code, 'invalid_json');
  const upload = await fetch(f.url + '/api/media', { method: 'POST', headers, body: '{' });
  assert.equal(upload.status, 201);
  const file = await f.call('/api/media/' + (await readJson<MediaBody>(upload)).id);
  assert.equal(await file.text(), '{');
  const badPath = await f.call('/api/models/%zz');
  assert.equal(badPath.status, 400);
  assert.equal((await readJson<ErrorBody>(badPath)).error.code, 'invalid_path');
});

void test('auth scopes, origin checks and uploaded active content stay isolated', async () => {
  const f = await fixture('root-test');
  try {
    assert.equal((await fetch(f.url + '/api/models')).status, 401);
    const key = await readJson<ApiKeyBody>(
      await f.call('/api/keys', 'POST', {
        name: 'read only',
        scopes: ['models:read'],
      }),
    );
    assert.equal((await f.call('/api/models', 'GET', undefined, key.token)).status, 200);
    assert.equal((await f.call('/api/sessions', 'POST', {}, key.token)).status, 403);
    assert.equal((await f.call('/api/optimizations', 'GET', undefined, key.token)).status, 403);
    assert.equal(
      (await f.call('/api/optimizations/qwen4', 'POST', { version: '1' }, key.token)).status,
      403,
    );
    assert.deepEqual(await readJson<unknown>(await f.call('/api/optimizations')), {
      data: [],
      backend: 'metal',
    });
    const generate = await readJson<ApiKeyBody>(
      await f.call('/api/keys', 'POST', {
        name: 'generation only',
        scopes: ['generate'],
      }),
    );
    const generated = await f.call(
      '/v1/chat/completions',
      'POST',
      { model: 'fixture', messages: [{ role: 'user', content: 'hello' }] },
      generate.token,
    );
    assert.equal(generated.status, 200);
    assert.equal((await f.call('/api/sessions', 'POST', {}, generate.token)).status, 403);
    const keys = await (await f.call('/api/keys')).text();
    assert.ok(!keys.includes(key.token));
    assert.ok(!keys.includes('root-test'));
    assert.equal(
      (
        await fetch(f.url + '/api/models', {
          headers: {
            origin: 'https://untrusted.example',
            authorization: 'Bearer root-test',
          },
        })
      ).status,
      403,
    );
    const media = await readJson<MediaBody>(
      await fetch(f.url + '/api/media', {
        method: 'POST',
        headers: {
          authorization: 'Bearer root-test',
          'content-type': 'text/html',
          'x-file-name': encodeURIComponent('测试.html'),
        },
        body: '<script>alert(1)</script>',
      }),
    );
    const download = await f.call('/api/media/' + media.id);
    assert.match(download.headers.get('content-disposition')!, /^attachment;/);
    assert.equal(download.headers.get('x-content-type-options'), 'nosniff');
    assert.equal(await download.text(), '<script>alert(1)</script>');
    await f.call('/api/keys/' + key.id, 'DELETE');
    assert.equal((await f.call('/api/models', 'GET', undefined, key.token)).status, 401);
  } finally {
    await f.close();
  }
});

void test('custom root keys protect both inference protocols and can be replaced without disabling auth', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const path = '/api/server/authentication';
  const key = 'test-custom-key';
  const set = (apiKey: unknown, previous?: string) =>
    f.call(path, 'PUT', { enabled: true, apiKey }, previous);
  for (const invalid of ['', 'a b', 'a\n', '中', 'a'.repeat(513), null, 42])
    assert.equal((await set(invalid)).status, 400);
  assert.deepEqual(await readJson<AuthSettingBody>(await set(key)), { enabled: true });
  assert.equal((await f.call('/v1/models')).status, 401);
  assert.notEqual(f.database.getSetting('authentication.rootHash', ''), key);
  const body = { model: 'fixture', messages: [{ role: 'user', content: 'hello' }], max_tokens: 32 };
  const openai = (token: string) => f.call('/v1/chat/completions', 'POST', body, token);
  const anthropic = (token: string) =>
    fetch(f.url + '/v1/messages', {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-api-key': token },
      body: JSON.stringify(body),
    });
  assert.equal((await openai('wrong')).status, 401);
  assert.equal((await anthropic('wrong')).status, 401);
  assert.equal((await openai(key)).status, 200);
  assert.equal((await anthropic(key)).status, 200);
  assert.equal((await set('replacement', 'wrong')).status, 401);
  assert.equal((await set('replacement', key)).status, 200);
  assert.equal((await openai(key)).status, 401);
  assert.equal((await anthropic('replacement')).status, 200);
});

void test('environment-managed authentication cannot be overwritten', async (t) => {
  const f = await fixture('managed');
  t.after(() => f.close());
  assert.equal(
    (await f.call('/api/server/authentication', 'PUT', { enabled: true, apiKey: 'new' })).status,
    409,
  );
  assert.equal((await f.call('/v1/models')).status, 200);
});

void test('authentication configuration and key rotation persist only hashes', async () => {
  const f = await fixture();
  try {
    const enabled = await readJson<AuthSettingBody>(
      await f.call('/api/server/authentication', 'PUT', { enabled: true }),
    );
    assert.equal(enabled.enabled, true);
    assert.equal(typeof enabled.token, 'string');
    assert.equal((await f.call('/api/models')).status, 401);
    const issued = await readJson<ApiKeyBody>(
      await f.call(
        '/api/keys',
        'POST',
        { name: 'sdk', scopes: ['models:read', 'generate'] },
        enabled.token,
      ),
    );
    const headers = {
      'x-api-key': issued.token,
      'anthropic-version': '2023-06-01',
    };
    const listing = await readJson<ModelEndpointBody>(
      await fetch(f.url + '/v1/models', { headers }),
    );
    assert.equal(listing.data![0]!.type, 'model');
    assert.equal(
      (
        await readJson<ModelEndpointBody>(
          await fetch(f.url + '/v1/models/' + listing.data![0]!.id, { headers }),
        )
      ).type,
      'model',
    );
    const rotated = await readJson<ApiKeyBody>(
      await f.call(`/api/keys/${issued.id}/rotate`, 'POST', undefined, enabled.token),
    );
    assert.equal(rotated.id, issued.id);
    assert.equal((await f.call('/api/models', 'GET', undefined, issued.token)).status, 401);
    assert.equal((await f.call('/api/models', 'GET', undefined, rotated.token)).status, 200);
    const keys = await (await f.call('/api/keys', 'GET', undefined, enabled.token)).text();
    assert.ok(!keys.includes(rotated.token));
    assert.ok(!keys.includes('hash'));
    assert.notEqual(f.database.getSetting('authentication.rootHash', ''), enabled.token);
    assert.equal(
      (await f.call('/api/server/authentication', 'PUT', { enabled: false }, enabled.token)).status,
      200,
    );
    assert.equal((await f.call('/api/models')).status, 200);
  } finally {
    await f.close();
  }
});

void test('saving a busy port defers the conflict until the actual bind', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const other = await fixture();
  t.after(() => other.close());
  const path = '/api/server/listener';
  const previous = f.api.address;
  const unchanged = await f.call(path, 'PUT', previous);
  assert.equal(unchanged.status, 200);
  assert.deepEqual(await readJson<unknown>(unchanged), previous);
  const next = other.api.address;
  assert.equal((await f.call(path, 'PUT', { port: next.port })).status, 200);
  await assert.rejects(f.api.listen(next.host, next.port), { code: 'listener_port_in_use' });
  assert.deepEqual(f.database.getSetting('listener', null), next);
  const status = await readJson<ServerBody>(await f.call('/api/server'));
  assert.deepEqual(status.listener, previous);
  assert.equal(status.configuredPort, next.port);
  assert.deepEqual(f.api.address, previous);
  assert.equal((await f.call('/health')).status, 200);
});

void test(
  'shutdown drains unfinished attachments and leaves no partial media on restart',
  { timeout: 5000 },
  async (t) => {
    let f = await fixture();
    t.after(() => f.close());
    const req = httpRequest(f.url + '/api/media', {
      method: 'POST',
      headers: { 'content-type': 'text/plain', 'content-length': 512000 },
    });
    req.on('error', () => {});
    t.after(() => req.destroy());
    req.write('x'.repeat(65536));
    const path = join(f.directory, 'media');
    for (let i = 0; i < 100 && !(await readdir(path)).length; ++i)
      await new Promise((resolve) => setTimeout(resolve, 10));
    assert.equal((await readdir(path)).length, 1);
    await f.close(true);
    assert.deepEqual(await readdir(path), []);
    f = await fixture(undefined, f.directory);
    const file = await fetch(f.url + '/api/media', {
      method: 'POST',
      headers: { 'content-type': 'text/plain' },
      body: 'complete',
    });
    assert.equal(file.status, 201);
    const extracted = await f.call('/api/documents', 'POST', {
      mediaId: (await readJson<MediaBody>(file)).id,
    });
    assert.equal(extracted.status, 201);
    assert.equal((await readJson<DocumentBody>(extracted)).text, 'complete');
    assert.equal((await readdir(path)).length, 1);
  },
);

void test(
  'a disconnected analysis or planner stops inspection without cancelling other readers',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const [model] = await f.models.list();
    const inspect = f.models.inspect.bind(f.models);
    const entered = Promise.withResolvers<void>();
    const drained = Promise.withResolvers<void>();
    const requests = new Set<AbortSignal>();
    const waitForAbort = async (signal?: AbortSignal): Promise<never> => {
      assert.ok(signal);
      requests.add(signal);
      if (requests.size === 2) entered.resolve();
      if (!signal.aborted) await once(signal, 'abort');
      requests.delete(signal);
      if (!requests.size) drained.resolve();
      signal.throwIfAborted();
      throw new Error('Inspection was not cancelled');
    };
    const probe = t.mock.method(
      f.models,
      'inspect',
      async (_record: unknown, _analysis: unknown, _settings: unknown, signal?: AbortSignal) => {
        await waitForAbort(signal);
        return {};
      },
    );
    const rpc = f.models.options.rpc!;
    t.mock.method(rpc, 'planModel', (...args: Parameters<typeof rpc.planModel>) => {
      return waitForAbort(args[1]);
    });
    const controller = new AbortController();
    const base = f.url + '/api/models/' + model!.id;
    const pending = Promise.allSettled([
      fetch(base + '/analysis', { signal: controller.signal }),
      fetch(base + '/load-plan', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: '{}',
        signal: controller.signal,
      }),
    ]);
    await entered.promise;
    controller.abort();
    await Promise.all([pending, drained.promise]);
    assert.equal(requests.size, 0);
    probe.mock.mockImplementation(inspect);
    assert.equal((await f.call('/api/models/' + model!.id + '/analysis')).status, 200);
  },
);

void test(
  'disconnecting cache viewers stops both the inventory scan and text decode',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const [entry] = await f.models.list();
    const model = await f.models.get(entry!.id);
    const base = f.url + '/api/models/' + model.id + '/cache/';
    const started = Promise.withResolvers<void>();
    const stopped = Promise.withResolvers<void>();
    let readers = 0;
    const waitForAbort = async (signal?: AbortSignal): Promise<never> => {
      assert.ok(signal);
      if (++readers === 2) started.resolve();
      if (!signal.aborted) await once(signal, 'abort');
      if (--readers === 0) stopped.resolve();
      throw signal.reason;
    };
    t.mock.method(model, 'cacheEntries', (...args: Parameters<typeof model.cacheEntries>) =>
      waitForAbort(args[1]),
    );
    t.mock.method(model, 'cacheText', (...args: Parameters<typeof model.cacheText>) =>
      waitForAbort(args[4]),
    );
    const controller = new AbortController();
    const pending = Promise.allSettled([
      fetch(base + 'entries?query=example&searchIn=text', { signal: controller.signal }),
      fetch(base + 'text?namespace=example&id=example', { signal: controller.signal }),
    ]);
    await started.promise;
    controller.abort();
    await Promise.all([pending, stopped.promise]);
    assert.equal(readers, 0);
    assert.equal((await f.call('/api/models')).status, 200);
  },
);

void test(
  'shutdown cancels and drains session export before closing storage',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const file = await f.sessions.media.put(Buffer.from('shared'), {
      name: 'data.txt',
      mimeType: 'text/plain',
    });
    const session = f.sessions.create();
    session.append([{ role: 'user', content: [{ type: 'document', mediaId: file.id }] }], 0);
    const entered = Promise.withResolvers<void>();
    let drained = false;
    t.mock.method(f.sessions.media, 'read', async (_id: string, signal: AbortSignal) => {
      entered.resolve();
      if (!signal.aborted)
        await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
      await new Promise((resolve) => setImmediate(resolve));
      drained = f.database.connection.isOpen;
      signal.throwIfAborted();
    });
    const response = f.call(`/api/sessions/${session.id}/export`).catch(() => undefined);
    await entered.promise;
    await f.close();
    await response;
    assert.ok(drained);
  },
);

void test('the saved host and port are independent and network access requires authentication', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const live = f.api.address;
  const path = '/api/server/listener';
  const auth = '/api/server/authentication';
  const network = { host: '0.0.0.0' };
  const denied = await f.call(path, 'PUT', network);
  assert.equal((await readJson<ErrorBody>(denied)).error.code, 'authentication_required');
  const token = 'test-only-listener-key';
  assert.equal((await f.call(auth, 'PUT', { enabled: true, apiKey: token })).status, 200);
  for (const invalid of [
    {},
    { host: 'http://localhost' },
    { host: '999.0.0.1' },
    { host: 'fe80::1%eth0' },
    { port: 0 },
    { port: 65536 },
  ])
    assert.equal((await f.call(path, 'PUT', invalid, token)).status, 400);
  const saved = await f.call(path, 'PUT', network, token);
  assert.deepEqual(await readJson<NetworkBody>(saved), { ...network, port: live.port });
  assert.equal((await f.call(auth, 'PUT', { enabled: false }, token)).status, 409);
  const port = live.port === 8091 ? 8092 : 8091;
  assert.equal((await f.call(path, 'PUT', { port }, token)).status, 200);
  const status = await readJson<ServerBody>(await f.call('/api/server', 'GET', undefined, token));
  assert.deepEqual(status.listener, live);
  assert.equal(status.configuredHost, network.host);
  assert.equal(status.configuredPort, port);
  const undo = await f.call(path, 'PUT', { host: live.host }, token);
  assert.deepEqual(await readJson<NetworkBody>(undo), { host: live.host, port });
  assert.equal((await f.call(auth, 'PUT', { enabled: false }, token)).status, 200);
  assert.deepEqual(f.api.address, live);
});

void test(
  'shutdown closes partial requests on both current and retiring listeners',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const incomplete = async () => {
      const socket = createConnection(f.api.address);
      t.after(() => {
        socket.destroy();
      });
      await once(socket, 'connect');
      socket.write('GET /health HTTP/1.1\r\nHost: localhost\r\n');
      socket.on('error', () => {});
      return {
        closed: new Promise<void>((resolve) =>
          socket.once('close', () => {
            resolve();
          }),
        ),
      };
    };
    const previous = await incomplete();
    await f.api.listen('127.0.0.1', 0);
    const current = await incomplete();
    await Promise.all([f.api.close(), f.api.close(), previous.closed, current.closed]);
    await assert.rejects(f.api.listen('127.0.0.1', 0), { code: 'server_closing' });
  },
);

void test('shutdown cannot leave a replacement listener running', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const pending = f.api.listen('127.0.0.1', 0, true);
  const stopped = f.api.close();
  await Promise.allSettled([pending]);
  await stopped;
  const url = 'http://127.0.0.1:' + f.api.address.port + '/health';
  await assert.rejects(fetch(url, { signal: AbortSignal.timeout(2000) }));
});

void test('listener persistence failure preserves the current listening socket', async () => {
  const f = await fixture();
  try {
    const previous = f.api.address;
    const original = f.database.setSetting.bind(f.database);
    f.database.setSetting = () => {
      throw new Error('disk full');
    };
    await assert.rejects(f.api.listen('127.0.0.1', 0, true), /disk full/);
    f.database.setSetting = original;
    assert.deepEqual(f.api.address, previous);
    assert.equal((await f.call('/health')).status, 200);
  } finally {
    await f.close();
  }
});

void test('malformed request targets do not crash the listener and repository README uses its exact route', async () => {
  const f = await fixture();
  try {
    const status = await new Promise<number | undefined>((resolve, reject) => {
      const call = httpRequest(
        {
          host: f.api.address.host,
          port: f.api.address.port,
          path: 'http://[',
        },
        (response) => {
          response.resume();
          resolve(response.statusCode);
        },
      );
      call.on('error', reject);
      call.end();
    });
    assert.equal(status, 400);
    assert.equal((await f.call('/health')).status, 200);
    f.hub.readme = (provider, repository) => {
      assert.equal(provider, 'huggingface');
      assert.equal(repository, 'owner/model');
      return Promise.resolve('# Model');
    };
    const readme = await f.call('/api/hub/huggingface/owner%2Fmodel/readme');
    assert.equal(readme.status, 200);
    assert.match(await readme.text(), /Model/);
    assert.equal((await f.call('/api/hub/huggingface/owner%2Fmodel/obsolete')).status, 404);
  } finally {
    await f.close();
  }
});

void test('chat and native requests pass reasoning effort to sampling without template overrides', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  const generate = t.mock.method(f.models.rpc, 'generate');
  const messages = [{ role: 'user', content: 'hello' }];
  const chat = (fields: Record<string, unknown>) =>
    f.call('/v1/chat/completions', 'POST', { model: model.name, messages, ...fields });
  for (const reasoning_effort of [
    undefined,
    null,
    'none',
    'minimal',
    'low',
    'medium',
    'high',
    'xhigh',
    'max',
  ]) {
    const response = await chat({ reasoning_effort, stream: reasoning_effort === 'xhigh' });
    assert.equal(response.status, 200, await response.text());
    assert.equal(
      generate.mock.calls.at(-1)?.arguments[0].sampling?.reasoningEffort,
      reasoning_effort ?? undefined,
    );
  }
  const native = (options: Record<string, unknown>) =>
    f.call(`/api/models/${model.id}/generate`, 'POST', { messages, options });
  for (const reasoningEffort of ['none', 'on']) {
    assert.equal((await native({ reasoningEffort })).status, 200);
    assert.equal(
      generate.mock.calls.at(-1)?.arguments[0].sampling?.reasoningEffort,
      reasoningEffort,
    );
  }
  assert.deepEqual((await model.status()).runtime?.thinking, {
    levels: ['none', 'on'],
    default_level: 'on',
  });
  generate.mock.resetCalls();
  for (const reasoning_effort of ['on', '', 'unknown', 1, true, ['high']]) {
    const response = await chat({ reasoning_effort });
    assert.equal(response.status, 400);
    assert.equal((await readJson<ErrorBody>(response)).error.code, 'invalid_reasoning_effort');
  }
  assert.equal((await native({ template: {} })).status, 400);
  assert.equal(generate.mock.callCount(), 0);
  const client = await chat({
    sdk_extra: {},
    stop: ['END', '\n'],
    max_tokens: null,
    max_completion_tokens: 7,
    tools: [
      {
        type: 'function',
        function: { name: '01.example-tool', description: null, parameters: null, strict: null },
      },
    ],
  });
  assert.equal(client.status, 200, await client.text());
  const sent = generate.mock.calls.at(-1)!.arguments[0];
  assert.equal(sent.sampling?.maxTokens, 7);
  assert.deepEqual(sent.sampling?.stopSequences, ['END', '\n']);
  assert.ok(sent.input?.$case === 'chat');
  assert.deepEqual(parseJson<unknown>(sent.input.value.toolsJson), [
    { type: 'function', function: { name: '01.example-tool' } },
  ]);
});

void test('Anthropic thinking passes the on/off choice to the engine', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const generate = t.mock.method(f.models.rpc, 'generate');
  const send = (thinking: unknown) =>
    f.call('/v1/messages', 'POST', {
      model: 'fixture',
      max_tokens: 2048,
      messages: [{ role: 'user', content: 'hello' }],
      thinking,
    });
  for (const [thinking, expected] of [
    [{ type: 'enabled', budget_tokens: 1024 }, 'on'],
    [{ type: 'disabled' }, 'none'],
    [{ type: 'adaptive' }, 'on'],
    [undefined, undefined],
  ] as const) {
    assert.equal((await send(thinking)).status, 200);
    assert.equal(generate.mock.calls.at(-1)?.arguments[0].sampling?.reasoningEffort, expected);
  }
  const runtime = (await f.models.rpc.listInstances({})).instances[0]!.runtime!;
  runtime.thinkingLevels = ['none', 'low', 'high'];
  runtime.defaultThinkingLevel = 'none';
  assert.equal((await send({ type: 'adaptive' })).status, 200);
  assert.equal(generate.mock.calls.at(-1)?.arguments[0].sampling?.reasoningEffort, 'on');
  assert.equal((await send({ type: 'enabled' })).status, 200);
  assert.equal(generate.mock.calls.at(-1)?.arguments[0].sampling?.reasoningEffort, 'on');
  assert.equal((await send({ type: 'unknown' })).status, 400);
  assert.equal((await send({ type: 'enabled', budget_tokens: 0 })).status, 400);
  assert.equal((await send({ type: 'disabled', budget_tokens: 1024 })).status, 400);
});

void test('closing a realtime socket releases its request before cold load finishes', async (t) => {
  const f = await fixture('root-test');
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  const entered = Promise.withResolvers<void>();
  const release = Promise.withResolvers<void>();
  t.mock.method(model, 'load', async () => {
    entered.resolve();
    await release.promise;
    throw new Error('test load ended');
  });
  const base = f.url.replace(/^http/, 'ws');
  const auth = ['tyloinfer', `auth.${Buffer.from('root-test').toString('base64url')}`];
  const socket = new WebSocket(`${base}/api/models/${model.id}/realtime`, auth);
  await once(socket, 'open');
  await entered.promise;
  const closed = once(socket, 'close');
  socket.close();
  await closed;
  for (let i = 0; i < 25 && model.describe().activeRequests; i++)
    await new Promise((resolve) => setTimeout(resolve, 10));
  const active = model.describe().activeRequests;
  release.resolve();
  assert.equal(active, 0);
});

void test(
  'invalid realtime input stops the rest of the queued frames',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture('root-test');
    t.after(() => f.close());
    const model = await f.models.get('fixture');
    const base = f.url.replace(/^http/, 'ws');
    const auth = ['tyloinfer', `auth.${Buffer.from('root-test').toString('base64url')}`];
    const disconnected = Promise.withResolvers<void>();
    const sent: unknown[] = [];
    t.mock.method(model, 'realtime', (signal: AbortSignal) => {
      signal.addEventListener('abort', () => disconnected.resolve(), { once: true });
      return Promise.resolve({
        async *events() {
          yield { type: 'ready' };
          await disconnected.promise;
        },
        send(data: unknown) {
          sent.push(data);
          return Promise.resolve();
        },
        close() {
          return Promise.resolve();
        },
      });
    });
    const socket = new WebSocket(`${base}/api/models/${model.id}/realtime`, auth);
    await once(socket, 'message');
    const closed = once(socket, 'close');
    socket.send('{');
    socket.send(JSON.stringify({ type: 'session.init' }));
    assert.equal((await closed)[0], 1008);
    await disconnected.promise;
    assert.deepEqual(sent, []);
  },
);

void test('realtime WebSocket checks origin, query and scope before upgrade', async (t) => {
  const f = await fixture('root-test');
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  const base = f.url.replace(/^http/, 'ws');
  const path = `/api/models/${model.id}/realtime`;
  const protocols = (key: string) => [
    'tyloinfer',
    `auth.${Buffer.from(key).toString('base64url')}`,
  ];
  const auth = protocols('root-test');
  const read = f.api.auth.create('reader', ['models:read']);

  const status = (route: string, protocols: string[], origin?: string) =>
    new Promise<number>((resolve, reject) => {
      const socket = new WebSocket(base + route, protocols, { origin });
      socket.once('open', () => {
        socket.close();
        reject(new Error('WebSocket unexpectedly opened'));
      });
      socket.once('unexpected-response', (_request, response) => {
        response.resume();
        resolve(response.statusCode ?? 0);
      });
      socket.once('error', reject);
    });

  assert.equal(await status('/health', auth), 404);
  assert.equal(await status(path + '?unexpected=true', auth), 404);
  assert.equal(await status(path, ['other']), 400);
  assert.equal(await status(path, ['tyloinfer']), 401);
  assert.equal(await status(path, auth, 'https://untrusted.example'), 403);
  assert.equal(await status(path, protocols(read.token)), 403);

  t.mock.method(model, 'realtime', () =>
    Promise.resolve({
      async *events() {
        await Promise.resolve();
        yield { type: 'ready' };
      },
      send() {
        return Promise.resolve();
      },
      close() {
        return Promise.resolve();
      },
    }),
  );
  const received = await new Promise<unknown>((resolve, reject) => {
    const socket = new WebSocket(base + path, auth);
    socket.once('message', (data) => {
      resolve(
        parseJson<unknown>(
          new TextDecoder().decode(Array.isArray(data) ? Buffer.concat(data) : data),
        ),
      );
    });
    socket.once('error', reject);
  });
  assert.deepEqual(received, { type: 'ready' });
});

void test('inference routes reserve input before JSON parsing, after authentication', async (t) => {
  const f = await fixture('test-token');
  t.after(() => f.close());
  const release = f.models.inputBudget.reserve(1024 ** 3);
  const malformed = (path: string, token = 'test-token') =>
    fetch(f.url + path, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer ' + token },
      body: '{',
    });
  try {
    assert.equal((await malformed('/v1/messages', 'wrong')).status, 401);
    for (const path of [
      '/v1/chat/completions',
      '/v1/messages',
      '/v1/systemone',
      '/v1/decisions',
      '/api/models/fixture/generate',
      '/api/models/fixture/decide',
      '/api/sessions/fixture/generate',
    ]) {
      const response = await malformed(path);
      assert.equal(response.status, 429, path);
      const { error } = await readJson<ErrorBody>(response);
      if (path === '/v1/messages') assert.equal(error.type, 'rate_limit_error');
      else assert.equal(error.code, 'runtime_busy');
    }
    assert.equal((await f.call('/health')).status, 200);
  } finally {
    release();
  }
  assert.equal((await malformed('/v1/messages')).status, 400);
  f.models.inputBudget.reserve(1024 ** 3)();
});

void test(
  'disconnect during onRequest never consumes an upload slot or bytes',
  { timeout: 10000 },
  async (t) => {
    const entered = Promise.withResolvers<void>(),
      disconnected = Promise.withResolvers<void>();
    const prototype = Api.prototype as unknown as { begin: Api['begin'] };
    const begin = prototype.begin;
    t.mock.method(
      prototype,
      'begin',
      async function (this: Api, ...[request, reply]: Parameters<typeof begin>) {
        void begin.call(this, request, reply);
        entered.resolve();
        await new Promise((resolve) => reply.raw.once('close', resolve));
        disconnected.resolve();
      },
    );
    const f = await fixture();
    t.after(() => f.close());
    const budget = f.models.inputBudget;
    const reserve = t.mock.method(budget, 'reserveBody');
    const request = httpRequest(f.url + '/v1/decisions', {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'content-length': 4096 },
    });
    request.on('error', () => {});
    request.write('{');
    await entered.promise;
    request.destroy();
    await disconnected.promise;
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(reserve.mock.callCount(), 0);
    for (const release of [budget.reserveBody(1), budget.reserve(1)]) {
      release();
      release();
    }
    const full = budget.reserve(1024 ** 3);
    assert.throws(() => budget.reserve(1), { status: 429 });
    full();
    const readers = Array.from({ length: maxInFlightRequests }, () => budget.reserveBody(1));
    assert.throws(() => budget.reserveBody(1), { status: 429 });
    readers.forEach((release) => release());
  },
);

void test(
  'aborted chunked input releases the full route reservation',
  { timeout: 10000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const budget = f.models.inputBudget;
    const reserve = budget.reserveBody.bind(budget);
    const started = Promise.withResolvers<number>();
    const released = Promise.withResolvers<void>();
    t.mock.method(budget, 'reserveBody', (bytes: number) => {
      const release = reserve(bytes);
      started.resolve(bytes);
      return () => {
        release();
        released.resolve();
      };
    });
    const request = httpRequest(f.url + '/v1/decisions', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
    });
    request.on('error', () => {});
    request.write('{');
    try {
      assert.equal(await started.promise, 16 * 1024 ** 2);
    } finally {
      request.destroy();
    }
    await released.promise;
    budget.reserve(1024 ** 3)();
  },
);

void test('slow request bodies are bounded separately from active generation streams', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const budget = f.models.inputBudget;
  const uploads = Array.from({ length: maxInFlightRequests }, () => budget.reserveBody(1));
  try {
    assert.equal((await f.call('/v1/messages', 'POST', {})).status, 429);
    budget.reserve(1)();
  } finally {
    for (const release of uploads) release();
  }
  assert.equal((await f.call('/v1/messages', 'POST', {})).status, 400);
});
