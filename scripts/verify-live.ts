// Live functional verification and basic throughput checks against a running TyloInfer Server.
import { performance } from 'node:perf_hooks';
import { parseArgs } from 'node:util';

interface CheckRecord {
  check: string;
  status: 'pass' | 'fail' | 'skip';
  durationMs: number;
  summary?: string;
  error?: string;
  metrics?: Record<string, number | string | boolean>;
}

interface ModelRecord {
  id: string;
  name: string;
  state?: string;
}

interface UsageMetrics {
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number;
}

interface Options {
  url: string;
  model?: string;
  apiKey?: string;
  load: boolean;
  unload: boolean;
  concurrent: number;
  maxTokens: number;
  prefixMin: number;
  decisions: boolean;
  vision: boolean;
  agentUrl?: string;
  timeoutSec: number;
  json: boolean;
  help: boolean;
}

// 1x1 solid red PNG encoded as base64 for lightweight vision smoke checks.
const TINY_PNG_DATA_URL =
  'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

const PREFIX_PARAGRAPH =
  'A prefix cache stores key-value tensors for previously evaluated prompt segments so repeated ' +
  'system instructions and shared documents avoid redundant prefill computation across requests. ';

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function asNumber(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function parsePositiveInt(raw: string | undefined, fallback: number, name: string): number {
  if (raw === undefined) return fallback;
  const value = Number(raw);
  if (!Number.isInteger(value) || value < 0) throw new Error(`Invalid --${name}: ${raw}`);
  return value;
}

function parseCli(argv: readonly string[]): Options {
  const { values } = parseArgs({
    args: [...argv],
    options: {
      url: { type: 'string', default: 'http://127.0.0.1:11435' },
      model: { type: 'string' },
      'api-key': { type: 'string' },
      load: { type: 'boolean', default: false },
      unload: { type: 'boolean', default: false },
      concurrent: { type: 'string' },
      'max-tokens': { type: 'string' },
      'prefix-min': { type: 'string' },
      decisions: { type: 'boolean', default: false },
      vision: { type: 'boolean', default: false },
      'agent-url': { type: 'string' },
      timeout: { type: 'string' },
      json: { type: 'boolean', default: false },
      help: { type: 'boolean', short: 'h', default: false },
    },
  });
  return {
    url: values.url.replace(/\/+$/, ''),
    model: values.model,
    apiKey: values['api-key'] ?? process.env.TYLOINFER_API_KEY,
    load: values.load,
    unload: values.unload,
    concurrent: parsePositiveInt(values.concurrent, 2, 'concurrent'),
    maxTokens: Math.max(1, parsePositiveInt(values['max-tokens'], 64, 'max-tokens')),
    prefixMin: parsePositiveInt(values['prefix-min'], 128, 'prefix-min'),
    decisions: values.decisions,
    vision: values.vision,
    agentUrl: values['agent-url']?.replace(/\/+$/, ''),
    timeoutSec: Math.max(1, parsePositiveInt(values.timeout, 120, 'timeout')),
    json: values.json,
    help: values.help,
  };
}

function printHelp(): void {
  console.log(`Live functional verification and basic throughput checks for TyloInfer Server.

Usage: node scripts/verify-live.ts [options]

  --url <url>          TyloInfer Server URL (default: http://127.0.0.1:11435)
  --model <id|name>    Target model id or public name (defaults to first loaded model)
  --api-key <key>      Bearer API key (falls back to TYLOINFER_API_KEY)
  --load               Load the target model via /api/models/:id/load if not loaded
  --unload             Unload the model on exit (only if loaded by this script)
  --concurrent <n>     Concurrent streaming requests (default: 2; 0 or 1 skips)
  --max-tokens <n>     Max completion tokens per check (default: 64)
  --prefix-min <n>     Minimum cached tokens required on prefix reuse check (default: 128)
  --decisions          Verify decision endpoint (/v1/decisions)
  --vision             Verify image input via /v1/chat/completions
  --agent-url <url>    Optional Agent/DSH URL reachability check
  --timeout <sec>      Per-request timeout in seconds (default: 120)
  --json               Print structured JSON report`);
}

class ApiClient {
  readonly #baseUrl: string;
  readonly #timeoutMs: number;
  readonly #headers: Record<string, string>;

  constructor(baseUrl: string, timeoutSec: number, apiKey?: string) {
    this.#baseUrl = baseUrl;
    this.#timeoutMs = timeoutSec * 1000;
    this.#headers = { 'content-type': 'application/json' };
    if (apiKey) this.#headers.authorization = `Bearer ${apiKey}`;
  }

  async open(
    path: string,
    body?: unknown,
    extraHeaders?: Record<string, string>,
  ): Promise<Response> {
    const response = await fetch(`${this.#baseUrl}${path}`, {
      method: body === undefined ? 'GET' : 'POST',
      headers: { ...this.#headers, ...extraHeaders },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(this.#timeoutMs),
    });
    if (!response.ok) {
      const detail = (await response.text()).slice(0, 240);
      throw new Error(`${path} returned HTTP ${response.status}${detail ? `: ${detail}` : ''}`);
    }
    return response;
  }

  async json(
    path: string,
    body?: unknown,
    extraHeaders?: Record<string, string>,
  ): Promise<Record<string, unknown>> {
    const response = await this.open(path, body, extraHeaders);
    const data: unknown = await response.json();
    if (!isRecord(data)) throw new Error(`${path} did not return a JSON object`);
    return data;
  }
}

async function* readSse(response: Response): AsyncGenerator<{ event: string; data: string }> {
  if (!response.body) throw new Error('Response body is empty');
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let eventName = 'message';
  let dataLines: string[] = [];

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newline = buffer.indexOf('\n');
      while (newline >= 0) {
        const line = buffer.slice(0, newline).replace(/\r$/, '');
        buffer = buffer.slice(newline + 1);
        if (line === '') {
          if (dataLines.length > 0) {
            yield { event: eventName, data: dataLines.join('\n') };
            eventName = 'message';
            dataLines = [];
          }
        } else if (line.startsWith('event:')) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trimStart());
        }
        newline = buffer.indexOf('\n');
      }
    }
    if (dataLines.length > 0) yield { event: eventName, data: dataLines.join('\n') };
  } finally {
    reader.releaseLock();
  }
}

function extractUsage(payload: Record<string, unknown>): UsageMetrics {
  const usage = isRecord(payload.usage) ? payload.usage : {};
  const details = isRecord(usage.prompt_tokens_details) ? usage.prompt_tokens_details : {};
  return {
    promptTokens: asNumber(usage.prompt_tokens) ?? 0,
    completionTokens: asNumber(usage.completion_tokens) ?? 0,
    cachedTokens: asNumber(details.cached_tokens) ?? 0,
  };
}

async function runOpenAiStream(
  api: ApiClient,
  body: Record<string, unknown>,
): Promise<{ text: string; usage: UsageMetrics; wallMs: number; ttftMs: number }> {
  const started = performance.now();
  const response = await api.open('/v1/chat/completions', {
    ...body,
    stream: true,
    stream_options: { include_usage: true },
  });
  let text = '';
  let ttftMs = 0;
  let lastUsage: UsageMetrics | undefined;
  let firstChunk = true;
  let sawDone = false;

  for await (const { data } of readSse(response)) {
    if (data === '[DONE]') {
      sawDone = true;
      break;
    }
    const parsed: unknown = JSON.parse(data);
    if (!isRecord(parsed) || !Array.isArray(parsed.choices) || lastUsage)
      throw new Error(`Unexpected stream chunk: ${data}`);
    if (!parsed.choices.length && isRecord(parsed.usage)) {
      lastUsage = extractUsage(parsed);
      continue;
    }
    const first: unknown = parsed.choices[0];
    if (
      !isRecord(first) ||
      !isRecord(first.delta) ||
      first.logprobs !== null ||
      parsed.usage !== null
    )
      throw new Error(`Invalid OpenAI delta: ${data}`);
    if (firstChunk && first.delta.role !== 'assistant')
      throw new Error('First delta is missing role=assistant');
    firstChunk = false;
    const piece =
      (typeof first.delta.content === 'string' ? first.delta.content : '') +
      (typeof first.delta.reasoning_content === 'string' ? first.delta.reasoning_content : '');
    if (piece) {
      if (ttftMs === 0) ttftMs = performance.now() - started;
      text += piece;
    }
  }
  if (!lastUsage) throw new Error('SSE stream ended without usage');
  if (!sawDone) throw new Error('SSE stream ended without [DONE]');
  if (!text.trim()) throw new Error('Streaming completion returned empty text');
  const wallMs = performance.now() - started;
  return {
    text,
    usage: lastUsage,
    wallMs,
    ttftMs: ttftMs || wallMs,
  };
}

async function main(): Promise<void> {
  const options = parseCli(process.argv.slice(2));
  if (options.help) {
    printHelp();
    return;
  }

  const api = new ApiClient(options.url, options.timeoutSec, options.apiKey);
  const records: CheckRecord[] = [];
  let loadedByScript: ModelRecord | undefined;

  async function runCheck(
    name: string,
    fn: () => Promise<{ summary?: string; metrics?: Record<string, number | string | boolean> }>,
  ): Promise<boolean> {
    const started = performance.now();
    try {
      const result = await fn();
      records.push({
        check: name,
        status: 'pass',
        durationMs: Math.round(performance.now() - started),
        summary: result.summary,
        metrics: result.metrics,
      });
      return true;
    } catch (error) {
      records.push({
        check: name,
        status: 'fail',
        durationMs: Math.round(performance.now() - started),
        error: error instanceof Error ? error.message : String(error),
      });
      return false;
    }
  }

  function skipCheck(name: string, reason: string): void {
    records.push({ check: name, status: 'skip', durationMs: 0, summary: reason });
  }

  try {
    const healthy = await runCheck('health', async () => {
      const health = await api.json('/health');
      if (health.status !== 'ok' || typeof health.version !== 'string') {
        throw new Error(`Unexpected /health payload: ${JSON.stringify(health)}`);
      }
      return { summary: `v${health.version}` };
    });
    if (!healthy) return;

    let target: ModelRecord | undefined;
    let supportsVision = false;

    const modelReady = await runCheck('model', async () => {
      const inventory = await api.json('/api/models');
      const models = (Array.isArray(inventory.models) ? inventory.models : []).filter(
        (entry): entry is ModelRecord =>
          isRecord(entry) && typeof entry.id === 'string' && typeof entry.name === 'string',
      );
      if (!models.length) throw new Error('No registered models found on server');

      if (options.model) {
        target = models.find((m) => m.id === options.model || m.name === options.model);
        if (!target) throw new Error(`Model '${options.model}' not found in /api/models`);
      } else {
        target = models.find((m) => m.state === 'loaded') ?? (options.load ? models[0] : undefined);
        if (!target) {
          throw new Error('No loaded model found (pass --model and --load to load one)');
        }
      }

      if (target.state !== 'loaded') {
        if (!options.load) {
          throw new Error(`Model '${target.name}' is ${target.state ?? 'unloaded'} (pass --load)`);
        }
        await api.json(`/api/models/${encodeURIComponent(target.id)}/load`, {});
        loadedByScript = target;
      }

      const publicModels = await api.json('/v1/models');
      const listed = Array.isArray(publicModels.data)
        ? publicModels.data.some((item) => isRecord(item) && item.id === target!.name)
        : false;
      if (!listed) throw new Error(`Model '${target.name}' missing from /v1/models`);
      const anthropicModels = await api.json('/v1/models', undefined, {
        'anthropic-version': '2023-06-01',
      });
      const anthropicItems: unknown[] = Array.isArray(anthropicModels.data)
        ? anthropicModels.data
        : [];
      const anthropicItem = anthropicItems[0];
      if (
        anthropicItem !== undefined &&
        (!isRecord(anthropicItem) || anthropicItem.type !== 'model')
      ) {
        throw new Error('Anthropic /v1/models response is missing type=model');
      }

      const caps = await api.json(`/api/models/${encodeURIComponent(target.id)}/capabilities`);
      supportsVision = caps.image_input === true;
      const backend = typeof caps.backend === 'string' ? caps.backend : 'unknown';
      return {
        summary: `${target.name} (${backend}${supportsVision ? ', vision' : ''})`,
        metrics: { model: target.name, backend, vision: supportsVision },
      };
    });
    if (!modelReady || !target) return;

    const modelName = target.name;

    await runCheck('chat_completion', async () => {
      const started = performance.now();
      const reply = await api.json('/v1/chat/completions', {
        model: modelName,
        stream: false,
        temperature: 0,
        max_tokens: null,
        max_completion_tokens: options.maxTokens,
        top_k: null,
        repetition_penalty: null,
        stop: ['<never>'],
        tools: null,
        logprobs: false,
        logit_bias: {},
        modalities: ['text'],
        user: 'smoke',
        messages: [
          { role: 'developer', content: 'Answer briefly.' },
          { role: 'assistant', tool_calls: null },
          {
            role: 'user',
            content: 'Reply in one short sentence: why are contiguous memory reads fast?',
          },
        ],
      });
      const choices: unknown[] = Array.isArray(reply.choices) ? reply.choices : [];
      const first = choices[0];
      if (
        !isRecord(first) ||
        first.logprobs !== null ||
        !isRecord(first.message) ||
        first.message.refusal !== null
      )
        throw new Error('Expected logprobs=null and message.refusal=null');
      const msg = first.message;
      const text =
        (typeof msg.content === 'string' ? msg.content : '') +
        (typeof msg.reasoning_content === 'string' ? msg.reasoning_content : '');
      if (!text.trim()) throw new Error('Completion returned empty message');
      const usage = extractUsage(reply);
      const wallMs = performance.now() - started;
      const tps = usage.completionTokens > 0 ? (usage.completionTokens / wallMs) * 1000 : 0;
      return {
        summary: `${usage.completionTokens} tok, ${tps.toFixed(1)} tok/s`,
        metrics: {
          promptTokens: usage.promptTokens,
          completionTokens: usage.completionTokens,
          decodeTps: Number(tps.toFixed(2)),
        },
      };
    });

    await runCheck('chat_stream', async () => {
      const res = await runOpenAiStream(api, {
        model: modelName,
        temperature: 0,
        max_tokens: options.maxTokens,
        messages: [{ role: 'user', content: 'List three benefits of KV caching briefly.' }],
      });
      const decodeMs = Math.max(1, res.wallMs - res.ttftMs);
      const tps =
        res.usage.completionTokens > 0 ? (res.usage.completionTokens / decodeMs) * 1000 : 0;
      return {
        summary: `TTFT ${Math.round(res.ttftMs)} ms, ${res.usage.completionTokens} tok, ${tps.toFixed(1)} tok/s`,
        metrics: {
          ttftMs: Math.round(res.ttftMs),
          completionTokens: res.usage.completionTokens,
          decodeTps: Number(tps.toFixed(2)),
        },
      };
    });

    await runCheck('anthropic_stream', async () => {
      const response = await api.open(
        '/v1/messages',
        {
          model: modelName,
          stream: true,
          temperature: 0,
          max_tokens: options.maxTokens,
          thinking: { type: 'disabled' },
          messages: [{ role: 'user', content: 'Say hello in five words or fewer.' }],
        },
        { 'anthropic-version': '2023-06-01' },
      );
      let text = '';
      let sawStop = false;
      for await (const { event, data } of readSse(response)) {
        const parsed: unknown = JSON.parse(data);
        if (!isRecord(parsed)) continue;
        if (event === 'error' || parsed.type === 'error') {
          throw new Error(`Anthropic stream error: ${data}`);
        }
        if (event === 'message_stop' || parsed.type === 'message_stop') sawStop = true;
        if (isRecord(parsed.delta) && typeof parsed.delta.text === 'string') {
          text += parsed.delta.text;
        }
      }
      if (!sawStop) throw new Error('Anthropic SSE stream ended without message_stop');
      if (!text.trim()) throw new Error('Anthropic SSE stream returned empty text');
      return { summary: `${text.trim().slice(0, 48)}` };
    });

    if (options.prefixMin > 0) {
      await runCheck('prefix_reuse', async () => {
        const prompt = {
          role: 'user',
          content: PREFIX_PARAGRAPH.repeat(12) + '\nSummarize in one sentence.',
        };
        const request = {
          model: modelName,
          temperature: 0,
          max_tokens: 16,
          reasoning_effort: 'none',
        };
        const first = await runOpenAiStream(api, { ...request, messages: [prompt] });
        const second = await runOpenAiStream(api, {
          ...request,
          messages: [
            prompt,
            { role: 'assistant', content: first.text },
            { role: 'user', content: 'Name two key concepts.' },
          ],
        });
        if (second.usage.cachedTokens < options.prefixMin) {
          throw new Error(
            `Expected >= ${options.prefixMin} cached tokens, got ${second.usage.cachedTokens}`,
          );
        }
        return {
          summary: `cached ${second.usage.cachedTokens}/${second.usage.promptTokens} tok`,
          metrics: {
            cachedTokens: second.usage.cachedTokens,
            promptTokens: second.usage.promptTokens,
          },
        };
      });
    } else {
      skipCheck('prefix_reuse', '--prefix-min 0');
    }

    if (options.concurrent > 1) {
      await runCheck('concurrent_stream', async () => {
        const started = performance.now();
        const batch = await Promise.all(
          Array.from({ length: options.concurrent }, (_, i) =>
            runOpenAiStream(api, {
              model: modelName,
              temperature: 0,
              max_tokens: options.maxTokens,
              messages: [
                { role: 'user', content: `Request ${i + 1}: explain batching in two sentences.` },
              ],
            }),
          ),
        );
        const wallMs = Math.max(1, performance.now() - started);
        const totalTokens = batch.reduce((sum, item) => sum + item.usage.completionTokens, 0);
        const aggregateTps = (totalTokens / wallMs) * 1000;
        return {
          summary: `${options.concurrent}x parallel, ${totalTokens} tok, ${aggregateTps.toFixed(1)} agg tok/s`,
          metrics: {
            concurrency: options.concurrent,
            totalTokens,
            aggregateTps: Number(aggregateTps.toFixed(2)),
          },
        };
      });
    } else {
      skipCheck('concurrent_stream', '--concurrent <= 1');
    }

    if (options.vision || supportsVision) {
      await runCheck('vision', async () => {
        const res = await runOpenAiStream(api, {
          model: modelName,
          temperature: 0,
          max_tokens: 32,
          messages: [
            {
              role: 'user',
              content: [
                { type: 'text', text: 'What color is this image? Answer briefly.' },
                { type: 'image_url', image_url: { url: TINY_PNG_DATA_URL } },
              ],
            },
          ],
        });
        return { summary: res.text.trim().slice(0, 48) };
      });
    } else {
      skipCheck('vision', 'model does not advertise image_input');
    }

    if (options.decisions) {
      await runCheck('decisions', async () => {
        const reply = await api.json('/v1/decisions', {
          model: modelName,
          state: 'A scheduled backup finished successfully and its checksum matched.',
          questions: {
            verified: { type: 'noul', instructions: 'Did the backup verify?' },
            outcome: { type: 'choice', criteria: { succeeded: null, failed: null } },
          },
        });
        return { summary: Object.keys(reply).join(', ') || 'ok' };
      });
    } else {
      skipCheck('decisions', 'pass --decisions to enable');
    }

    if (options.agentUrl) {
      await runCheck('agent', async () => {
        const response = await fetch(`${options.agentUrl}/`, {
          redirect: 'manual',
          signal: AbortSignal.timeout(options.timeoutSec * 1000),
        });
        if (response.status >= 500) {
          throw new Error(`Agent returned HTTP ${response.status}`);
        }
        return { summary: `HTTP ${response.status}` };
      });
    } else {
      skipCheck('agent', 'pass --agent-url to enable');
    }
  } finally {
    if (options.unload && loadedByScript) {
      await api
        .json(`/api/models/${encodeURIComponent(loadedByScript.id)}/unload`, {})
        .catch(() => {});
    }
  }

  const failed = records.some((item) => item.status === 'fail');
  if (options.json) {
    console.log(JSON.stringify({ status: failed ? 'fail' : 'pass', checks: records }, null, 2));
  } else {
    for (const item of records) {
      const icon = item.status === 'pass' ? 'PASS' : item.status === 'skip' ? 'SKIP' : 'FAIL';
      const detail = item.error ?? item.summary ?? '';
      console.log(
        `[${icon}] ${item.check.padEnd(18)} ${String(item.durationMs).padStart(5)} ms  ${detail}`,
      );
    }
  }
  if (failed) process.exitCode = 1;
}

if (import.meta.main) {
  await main();
}
