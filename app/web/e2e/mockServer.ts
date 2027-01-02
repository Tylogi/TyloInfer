import type { Page, Request } from '@playwright/test';
import { isRecord } from '../../shared/contracts/api/protocol.ts';
import type { GenerationRecord } from '@contracts/api';
import type { ModelSummary } from '@contracts/api/native';
import type { ModelDescription } from '../../shared/contracts/api/native.ts';

const createdAt = '2026-09-23T00:00:00Z';
const model = 'Studio Test Model';
const initialSession = {
  id: 'session-1',
  revision: 0,
  title: 'Regression conversation',
  archived: false,
  createdAt,
  updatedAt: createdAt,
  metadata: { model, mode: 'text' },
};

const modelCapabilities = {
  architecture_family: 'test',
  source: 'test',
  features: {
    text: true,
    image_input: false,
    video_input: false,
    audio_input: false,
    audio_output: false,
    full_duplex: false,
    mtp: false,
  },
};

export const checkpoint: ModelDescription = {
  id: 'instance-1',
  name: model,
  format: 'gguf',
  source: 'local',
  bytes: 2 ** 30,
  state: 'loaded',
  activeRequests: 0,
  settings: { contextSize: 8192 },
};
export const hardware = {
  backend: 'cuda',
  cpuName: 'Test CPU',
  cpuCores: 8,
  memoryArchitecture: 'discrete',
  host: { totalBytes: 64 * 2 ** 30, availableBytes: 32 * 2 ** 30 },
  devices: [
    {
      id: '0',
      name: 'Test GPU',
      totalBytes: 24 * 2 ** 30,
      availableBytes: 20 * 2 ** 30,
      unified: false,
    },
  ],
};
export const inspection = {
  architecture: 'qwen3_5',
  config: {
    model_type: 'qwen3_5',
    num_hidden_layers: 24,
    max_position_embeddings: 32768,
    hidden_size: 2048,
    num_key_value_heads: 4,
    num_attention_heads: 16,
    head_dim: 128,
  },
  tensors: {},
  graph: {},
  experts: [],
};
export function localModel(
  name: string,
  id = name,
  bytes = 4 * 2 ** 30,
  architecture = 'qwen3_5',
  sparse = false,
): ModelDescription {
  const summary: ModelSummary = {
    architecture,
    contextCapacity: 131072,
    defaultContextSize: 32768,
    yarn: { supported: false, native: null, maximum: null, factor: 1 },
    sparseAttention: sparse,
    qsaCacheSupported: sparse,
    structuredDecisions: false,
    companionRequired: false,
    shards: 1,
    tensorCount: 1,
    dtypes: ['F16'],
    pleBytes: null,
    weights: { dense: bytes, experts: 0, embedding: 0 },
  };
  return {
    ...checkpoint,
    name,
    id,
    bytes,
    state: 'unloaded',
    format: 'tq',
    settings: {},
    summary,
  };
}

interface MockOptions {
  runtime?: Record<string, unknown>;
  hardware?: typeof hardware;
  analysis?: Record<string, unknown>;
  models?: ModelDescription[];
  language?: 'zh-CN' | 'en';
  theme?: 'light' | 'dark';
  preserveSettings?: boolean;
  waitForCancel?: boolean;
}

export function postData(request: Request): Record<string, unknown> {
  const raw = request.postData();
  if (!raw) return {};
  const parsed: unknown = JSON.parse(raw);
  return isRecord(parsed) ? parsed : {};
}

export async function mockStudioServer(page: Page, options: MockOptions = {}) {
  const state = {
    writes: [] as { path: string; body: Record<string, unknown> }[],
    submissions: 0,
    cancellations: 0,
    unexpected: [] as string[],
    requests: [] as string[],
    releaseResponse: () => {},
  };
  const device = options.hardware ?? hardware;
  const models = structuredClone(options.models ?? [checkpoint]);
  const policy = {
    mtpEnabled: true,
    residentBytes: null,
    weightBytes: null,
    prefixHotBytes: null,
    prefixRamBytes: null,
    prefixDiskBytes: null,
    cacheDirectory: null,
    effectiveCacheDirectory: '/data/prefix-cache',
  };
  let session = initialSession;
  const messages: unknown[] = [];
  const requests: GenerationRecord[] = [];
  await page.addInitScript(
    ({ language, theme, preserveSettings }) => {
      if (preserveSettings && localStorage.getItem('tyloinfer.studio.generation.v1')) return;
      localStorage.setItem('tyloinfer.studio.generation.v1', JSON.stringify({ language, theme }));
    },
    {
      language: options.language ?? 'en',
      theme: options.theme ?? 'light',
      preserveSettings: options.preserveSettings ?? false,
    },
  );
  await page.route('**/health', (route) =>
    route.fulfill({ json: { status: 'ok', server: 'studio-test' } }),
  );
  await page.route('**/api/**', async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    const path = url.pathname,
      method = req.method();
    if (
      method !== 'GET' &&
      req.headers()['content-type']?.includes('application/json') &&
      req.postData()
    )
      state.writes.push({ path, body: postData(req) });
    state.requests.push(`${method} ${path}`);
    const json = (value: unknown) => route.fulfill({ json: value });
    if (path === '/api/server')
      return json({
        server: 'studio-test',
        authentication: false,
        listener: { host: '127.0.0.1', port: 8090 },
      });
    if (path === '/api/server/policy') {
      if (method === 'PUT') Object.assign(policy, postData(req));
      return json(policy);
    }
    if (path === '/api/server/listener') return json(postData(req));
    if (path === '/api/hardware') return json(device);
    if (path === '/api/voice') return json({ available: false, ready: false });
    if (path === '/api/resources') return json({ models, hardware: device });
    if (path === '/api/resources/monitor')
      return json({
        sampledAt: Date.now(),
        intervalMs: 2000,
        cpuPercent: 12,
        gpuPercent: { '0': 5 },
      });
    if (path === '/api/metrics/summary')
      return json({ sessionStartedAt: createdAt, completedRequests: state.submissions });
    if (path === '/api/models/configuration')
      return json({ directories: [], defaults: {}, modelsDirectory: '/models' });
    if (path === '/api/models') return json({ models });
    const match = /^\/api\/models\/([^/]+)(?:\/(.*))?$/.exec(path);
    if (match) {
      const item = models.find((m) => m.id === decodeURIComponent(match[1]!));
      const op = match[2];
      if (op === 'load-plan') {
        const settings = postData(req);
        const reservePercent = settings.reservePercent;
        const reserve = typeof reservePercent === 'number' ? reservePercent : 10;
        const maxContext = settings.kvVramPreallocated === false ? 131072 : (30 - reserve) * 2048;
        return json({
          maxContext,
          contextSize: settings.contextSize ?? maxContext,
          settings,
          cacheMode: 'legacy',
          precision: settings.kvQuantizationBits ?? 8,
          usable: true,
          reason: null,
        });
      }
      if (op === 'logs') return json({ logs: [] });
      if (op === 'analysis') return json(options.analysis ?? inspection);
      if (op === 'cache/entries')
        return json({ entries: [], namespaces: [], blocks: [], totalBytes: 0, totalBlocks: 0 });
      if (op === 'capabilities')
        return json({ model_capabilities: modelCapabilities, model_type: 'Test' });
      if (item) {
        if (!op) return json(item);
        if (op === 'configuration' || op === 'load') {
          Object.assign(item.settings, postData(req));
          if (op === 'load') item.state = 'loaded';
          return json(item);
        }
        if (op === 'unload') {
          item.state = 'unloaded';
          return json(item);
        }
        if (op === 'status')
          return json({
            ...item,
            runtime: {
              max_context: item.settings.contextSize,
              backend: device.backend,
              model_capabilities: modelCapabilities,
              model_type: 'Test',
              instance_id: item.id,
              uptime_seconds: 60,
              ...options.runtime,
            },
          });
      }
    }
    if (path === '/api/directories') {
      const current = url.searchParams.get('path') ?? '/';
      return json({
        path: current,
        parent: current === '/' ? null : '/',
        files: [],
        shortcuts: [],
        modelCount: 0,
        directories:
          current === '/'
            ? [{ name: 'Models', path: '/models' }]
            : [{ name: 'Empty directory', path: '/models/empty' }],
      });
    }
    if (path === '/api/downloads/directory')
      return json({
        directory: {
          path: '/tmp/studio/models',
          availableBytes: 128 * 2 ** 30,
          totalBytes: 256 * 2 ** 30,
          freeBytes: 160 * 2 ** 30,
          reservedBytes: 32 * 2 ** 30,
        },
      });
    if (path === '/api/downloads/reuse') return json({ files: [] });
    if (path === '/api/hub/speed') return json({ bytesPerSecond: 1024 });
    if (path.startsWith('/api/hub/official'))
      return json({ models: [], fetchedAt: createdAt, errors: [] });
    if (path.startsWith('/api/hub/')) {
      const [, , , provider, repository] = path.split('/');
      if (!repository) return json({ models: [], next: null });
      return json({
        provider,
        repository: decodeURIComponent(repository),
        revision: 'main',
        files: [],
        tags: [],
      });
    }
    if (path === '/api/sessions') return json(method === 'GET' ? { sessions: [session] } : session);
    if (path === '/api/sessions/session-1') return json(session);
    if (path === '/api/sessions/session-1/messages') return json({ messages });
    if (path === '/api/sessions/session-1/requests') return json({ requests });
    if (path.startsWith('/api/sessions/session-1/requests/') && path.endsWith('/cancel')) {
      const request = requests.find((item) => item.requestId === path.split('/').at(-2));
      if (!request) throw new Error('Unknown request to cancel');
      state.cancellations++;
      request.state = 'cancelled';
      request.error = 'Generation was cancelled.';
      state.releaseResponse();
      return json(request);
    }
    if (path === '/api/sessions/session-1/generate' && method === 'POST') {
      const { requestId, model, expectedRevision, messages: inputs } = postData(req);
      if (
        typeof requestId !== 'string' ||
        typeof model !== 'string' ||
        expectedRevision !== session.revision ||
        !Array.isArray(inputs) ||
        !isRecord(inputs[0])
      )
        throw new Error('Invalid session generation request');
      state.submissions++;
      const questionId = 'question-' + state.submissions;
      messages.push({ ...inputs[0], id: questionId, createdAt });
      const request: GenerationRecord = {
        requestId,
        model,
        createdAt,
        inputMessageIds: [questionId],
        state: 'running',
        outputMessageIds: [],
      };
      requests.push(request);
      session = { ...session, revision: session.revision + 1 };
      const events: { event: string; data: unknown }[] = [
        { event: 'accepted', data: { requestId, session } },
      ];
      if (options.waitForCancel)
        await new Promise<void>((resolve) => {
          state.releaseResponse = resolve;
        });
      if (request.state === 'cancelled') {
        events.push({
          event: 'error',
          data: { error: { code: 'generation_cancelled', message: request.error } },
        });
      } else {
        const id = 'answer-' + state.submissions;
        const content = 'A streamed answer with **formatted content**.';
        messages.push({ role: 'assistant', id, content, createdAt });
        request.state = 'completed';
        request.outputMessageIds.push(id);
        session = { ...session, revision: session.revision + 1 };
        events.push(
          { event: 'delta', data: { event: 'delta', delta: { content } } },
          { event: 'complete', data: { request, session, messages } },
        );
      }
      return route.fulfill({
        contentType: 'text/event-stream',
        body: events
          .map(({ event, data }) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)
          .join(''),
      });
    }
    for (const key of [
      'keys',
      'profiles',
      'nodes',
      'aliases',
      'logs',
      'metrics',
      'presets',
      'downloads',
    ])
      if (path === '/api/' + key && method === 'GET') return json({ [key]: [] });
    state.unexpected.push(`${method} ${path}`);
    return route.fulfill({
      status: 404,
      json: { error: { code: 'NOT_MOCKED', message: path, retryable: false, details: {} } },
    });
  });
  return state;
}
