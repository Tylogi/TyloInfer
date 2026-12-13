// Measure TyloInfer's streaming HTTP API against an already running server.
import { closeSync, openSync, readFileSync, readSync } from 'node:fs';
import { writeFile } from 'node:fs/promises';
import { randomUUID } from 'node:crypto';
import { dirname, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { pathToFileURL } from 'node:url';

export const FULL_PREFILL_LIMIT = 1_000_000;
export const MAX_CACHED_INPUT_BYTES = 8 << 20;
const MAX_LONG_APPEND_TOKENS = 8192;
const TOKEN_COUNT_LIMIT = 262_144;
const READ_LIMIT = 1 << 20;
const NAME = /^[A-Za-z0-9_.-]{1,64}$/;
const SESSION_ID = /^[A-Za-z0-9._:-]{1,128}$/;

export const DEFAULT_PROMPT = (
  'Explain how a runtime can choose which data to keep in faster memory. '
  + 'Give concrete examples, then discuss the impact of simultaneous requests. '
);

// Stands in for Python's KeyError so callers can map missing fields the same way.
export class KeyError extends Error {
  constructor(key) {
    super(key);
    this.name = 'KeyError';
  }
}

export function field(object, key) {
  if (object == null || !Object.hasOwn(object, key)) throw new KeyError(key);
  return object[key];
}

export class BenchmarkError extends Error {}

export function require(condition, message) {
  if (!condition) throw new BenchmarkError(message);
}

export function integer(value, label, minimum = 0, maximum = null) {
  require(Number.isInteger(value) && value >= minimum
    && (maximum === null || value <= maximum), `invalid ${label}`);
  return value;
}

export function number(value, label) {
  require(typeof value === 'number' && Number.isFinite(value), `invalid ${label}`);
  return value;
}

export function tokenCount(value, label) {
  value = number(value, label);
  require(value >= 0 && Number.isInteger(value), `invalid ${label}`);
  return value;
}

// Return machine-readable violations without echoing service payloads.
export function rules(values, checks) {
  const failures = [];
  for (const [key, bounds] of Object.entries(checks)) {
    const actual = values[key];
    for (const [op, expected] of Object.entries(bounds)) {
      if (typeof actual !== 'number' || !Number.isFinite(actual)) {
        failures.push({ metric: key, check: op, expected, actual: null });
        continue;
      }
      const satisfied = { min: actual >= expected, max: actual <= expected, eq: actual === expected };
      if (!satisfied[op]) failures.push({ metric: key, check: op, expected, actual });
    }
  }
  return failures;
}

function validateChecks(checks) {
  require(checks !== null && typeof checks === 'object' && !Array.isArray(checks), 'metric checks must be an object');
  for (const [key, limits] of Object.entries(checks)) {
    require(typeof key === 'string' && NAME.test(key), 'invalid metric name');
    require(limits !== null && typeof limits === 'object' && !Array.isArray(limits)
      && Object.keys(limits).length > 0
      && Object.keys(limits).every((op) => ['min', 'max', 'eq'].includes(op)),
    `invalid checks for ${key}`);
    for (const value of Object.values(limits)) number(value, `threshold for ${key}`);
  }
}

const decoder = new TextDecoder('utf-8');

export class Client {
  constructor(profile, timeout) {
    const url = field(profile, 'url');
    let parts;
    try {
      parts = new URL(url);
    } catch {
      throw new BenchmarkError('invalid endpoint URL');
    }
    require(['http:', 'https:'].includes(parts.protocol) && parts.hostname
      && !parts.username && !parts.password && parts.search === '' && parts.hash === '',
    'invalid endpoint URL');
    this.url = url.replace(/\/+$/, '');
    this.timeout = timeout;
    this.model = field(profile, 'model');
    this.headers = { 'Content-Type': 'application/json' };
    const env = profile.key_env;
    if (env) {
      const key = process.env[env];
      require(key && !key.includes('\n') && !key.includes('\r'), 'API credential unavailable');
      this.headers.Authorization = 'Bearer ' + key;
    }
  }

  async open(route, body = null, allowedErrors = []) {
    const init = { headers: this.headers, redirect: 'manual', signal: AbortSignal.timeout(Math.ceil(this.timeout * 1000)) };
    if (body !== null && body !== undefined) {
      init.method = 'POST';
      init.body = JSON.stringify(body);
    }
    let reply;
    try {
      reply = await fetch(this.url + route, init);
    } catch {
      throw new BenchmarkError(`could not read ${route}`);
    }
    if (reply.status >= 400 && !allowedErrors.includes(reply.status)) {
      throw new BenchmarkError(`${route} returned HTTP ${reply.status}`);
    }
    return reply;
  }

  async json(route, body = null) {
    const reply = await this.open(route, body);
    const payload = await readCapped(reply, READ_LIMIT + 1);
    require(payload.length <= READ_LIMIT, `${route} response is too large`);
    const obj = JSON.parse(decoder.decode(payload));
    require(obj !== null && typeof obj === 'object' && !Array.isArray(obj), `${route} did not return an object`);
    return obj;
  }

  async count(prompt) {
    return tokenCount((await this.json('/runtime/count_tokens', { prompt })).prompt_tokens,
      'tokenized prompt count');
  }

  async generate(request) {
    const started = process.hrtime.bigint();
    const reply = await this.open('/runtime/generate', request);
    return readGeneration(reply, started, this.timeout);
  }

  async verifyPrefixGuard() {
    const nonce = randomUUID().replaceAll('-', '');
    const probe = payload(this.model, nonce + '\n' + 4 * DEFAULT_PROMPT, null,
      'guard-' + nonce, true, 1, 'ordinary', {});
    probe.stream = false;
    probe.cache.minimum_cached_tokens = 32;
    const reply = await this.open('/runtime/generate', probe, [409]);
    const verdict = JSON.parse(decoder.decode(await readCapped(reply, READ_LIMIT)));
    require(reply.status === 409 && verdict !== null && typeof verdict === 'object' && !Array.isArray(verdict)
      && verdict.error !== null && typeof verdict.error === 'object'
      && verdict.error.type === 'prefix_cache_miss',
    'server did not enforce the prefix guard on a short cold probe');
  }
}

// Read at most `limit` bytes of a response body.
export async function readCapped(response, limit) {
  if (response.headers.get('content-length') !== null && Number(response.headers.get('content-length')) > limit) {
    return Buffer.alloc(limit + 1);
  }
  const reader = response.body.getReader();
  const chunks = [];
  let size = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(Buffer.from(value));
      size += value.byteLength;
      if (size > limit) break;
    }
  } finally {
    reader.releaseLock();
  }
  return Buffer.concat(chunks);
}

// Decode SSE lines the way urllib.readline(READ_LIMIT + 1) did: one line at a
// time, blank line ends an event, EOF drops any pending event.
export async function* sseEvents(response, deadlineNs) {
  const reader = response.body.getReader();
  let buffer = Buffer.alloc(0);
  let event = [];
  let size = 0;
  try {
    for (;;) {
      require(Number(process.hrtime.bigint()) <= Number(deadlineNs), 'generation timed out');
      let raw = null;
      while (raw === null) {
        const index = buffer.indexOf(0x0a);
        if (index >= 0) {
          if (index + 1 > READ_LIMIT) throw new BenchmarkError('SSE line is too large');
          raw = buffer.subarray(0, index + 1);
          buffer = buffer.subarray(index + 1);
        } else if (buffer.length > READ_LIMIT) {
          throw new BenchmarkError('SSE line is too large');
        } else {
          const { done, value } = await reader.read();
          if (done) {
            if (buffer.length === 0) return;
            raw = buffer;
            buffer = Buffer.alloc(0);
          } else {
            buffer = Buffer.concat([buffer, Buffer.from(value)]);
          }
        }
      }
      const line = raw.toString('binary').replace(/[\r\n]+$/, '');
      if (line.length === 0) {
        if (event.length) {
          yield [Buffer.from(event.join('\n'), 'utf8'), process.hrtime.bigint()];
          event = [];
          size = 0;
        }
      } else if (line.startsWith('data:')) {
        const data = line.slice(5).replace(/^ +/, '');
        event.push(data);
        size += line.length;
        require(size <= READ_LIMIT, 'SSE event is too large');
      }
    }
  } finally {
    reader.releaseLock();
  }
}

async function readGeneration(reply, started, timeout) {
  let first = null;
  let complete = null;
  let metrics = null;
  let usage = null;
  for await (const [data, received] of sseEvents(reply, started + BigInt(Math.round(timeout * 1e9)))) {
    if (data.equals(Buffer.from('[DONE]'))) {
      require(complete !== null && usage !== null, 'generation ended without metrics or usage');
      return { started, firstDelta: first, complete, metrics, usage };
    }
    const event = JSON.parse(decoder.decode(data));
    require(event !== null && typeof event === 'object' && !Array.isArray(event), 'invalid SSE event');
    require(!('error' in event), 'generation returned an error event');
    const kind = event.event;
    if (kind === 'delta' && first === null) {
      const delta = event.delta;
      if (delta !== null && typeof delta === 'object' && !Array.isArray(delta)
        && (delta.content || delta.reasoning_content || delta.tool_calls)) {
        first = received;
      }
    } else if (kind === 'complete') {
      require(complete === null && event.finish_reason !== 'cancelled',
        'generation cancelled or completed twice');
      metrics = event.metrics;
      require(metrics !== null && typeof metrics === 'object' && !Array.isArray(metrics),
        'generation complete event lacks metrics');
      complete = received;
    } else if (kind === 'usage') {
      usage = event.usage;
      require(usage !== null && typeof usage === 'object' && !Array.isArray(usage),
        'generation usage event is invalid');
    }
  }
  throw new BenchmarkError('generation stream closed before completion');
}

export function guardPrompt(text, tokens = null, { guarded = false } = {}) {
  require(typeof text === 'string' && text.trim(), 'prompt is empty');
  if (tokens !== null && tokens !== undefined) {
    integer(tokens, 'prompt_tokens', 1, FULL_PREFILL_LIMIT - 1);
  }
  const limit = guarded ? MAX_CACHED_INPUT_BYTES : FULL_PREFILL_LIMIT;
  require(Buffer.byteLength(text, 'utf8') < limit,
    'prompt exceeds the safe full-prefill size; text append requires a guaranteed cached prefix');
}

export function payload(model, text, tokens, session, cache, maxOutput, mode, caseDef, { guard = 0 } = {}) {
  guardPrompt(text, tokens, { guarded: Boolean(guard) });
  const inputs = { preformatted_prompt: text, messages: [{ role: 'user', content: DEFAULT_PROMPT }] };
  if (tokens !== null && tokens !== undefined) {
    require(!cache, 'exact synthetic prompt sizing requires disabled prefix caching');
    inputs.benchmark_prompt_tokens = tokens;
  }
  const sampling = { max_new_tokens: maxOutput, temperature: caseDef.temperature ?? 0.7,
    seed: caseDef.seed ?? 1, enable_mtp: mode === 'spec' };
  if (mode === 'spec' && 'max_drafts' in caseDef) sampling.mtp_max_draft_tokens = caseDef.max_drafts;
  const cacheOptions = { enabled: cache };
  if (guard) cacheOptions.minimum_cached_tokens = guard;
  return { model, input: inputs, stream: true, include_usage: true,
    cache: cacheOptions, sampling, session_id: session };
}

export function laneMetrics(result, caseDef, requested, measured = true) {
  const prompt = tokenCount(result.usage.prompt_tokens, 'prompt tokens');
  const completion = tokenCount(result.usage.completion_tokens, 'completion tokens');
  const prefill = tokenCount(result.metrics.prefill_tokens, 'prefill tokens');
  const longPrefix = caseDef.prefix === 'preseeded' && measured;
  require(prompt > 0 && (prompt < FULL_PREFILL_LIMIT || longPrefix)
    && prefill < FULL_PREFILL_LIMIT && prefill <= prompt, 'invalid request token counts');
  require(completion > 0 && completion <= requested, 'unexpected generation length');
  if (!measured) return { prompt_tokens: prompt };
  require(completion >= (caseDef.min_output_tokens ?? Math.min(16, requested)),
    'generation ended too early');
  if ('prompt_tokens' in caseDef) {
    require(prompt === caseDef.prompt_tokens, 'synthetic prompt token count did not match');
  }
  if ('expected_prompt_tokens' in caseDef) {
    require(Math.abs(prompt - caseDef.expected_prompt_tokens) <= (caseDef.prompt_tolerance ?? 8),
      'real prompt token count did not match');
  }
  const cached = prompt - prefill;
  if ((caseDef.prefix ?? 'disabled') === 'disabled') {
    require(cached === 0, 'request reused a prefix with reuse disabled');
  }
  require(cached >= (caseDef.min_cached_tokens ?? 0),
    'prefix reuse did not reach the requested token count');
  require(prefill <= (caseDef.max_prefill_tokens ?? prompt),
    'too many prompt tokens were recomputed');
  const firstGroup = tokenCount(result.metrics.first_step_tokens, 'first generation group');
  require(result.firstDelta !== null && firstGroup > 0 && firstGroup < completion,
    'missing visible output or steady decode interval');
  const ppMs = number(result.metrics.prefill_ms, 'prefill_ms');
  const decodeMs = number(result.metrics.decode_ms, 'decode_ms');
  const firstStepMs = number(result.metrics.first_step_ms, 'first_step_ms');
  require(decodeMs > 0 && firstStepMs >= 0 && ppMs >= 0 && (!prefill || ppMs > 0), 'invalid request timing');
  const drafts = tokenCount(result.metrics.mtp_drafted_tokens ?? 0, 'draft tokens');
  const accepted = tokenCount(result.metrics.mtp_accepted_tokens ?? 0, 'accepted drafts');
  require(accepted <= drafts, 'accepted drafts exceed proposed drafts');
  const used = result.metrics.mtp_used ?? 0;
  require([0, 1, false, true].includes(used) && Boolean(used) === (caseDef.mode === 'spec')
    && Boolean(drafts) === Boolean(used), 'requested decoding mode did not execute');
  return { prompt_tokens: prompt, prefill_tokens: prefill, cached_tokens: cached,
    completion_tokens: completion, first_group_tokens: firstGroup,
    first_step_ms: firstStepMs, http_ttft_ms: Number(result.firstDelta - result.started) / 1e6,
    http_total_ms: Number(result.complete - result.started) / 1e6,
    prefill_tps: ppMs ? 1000 * prefill / ppMs : null,
    decode_tps: 1000 * (completion - firstGroup) / decodeMs,
    drafted_tokens: drafts, accepted_tokens: accepted,
    acceptance: drafts ? accepted / drafts : null };
}

// Run every request after a common release so prompt ingestion stays out of
// the lane-start skew (the Python version used threading.Barrier).
export function barrier(size, timeoutMs) {
  let arrived = 0;
  let done = false;
  let release;
  let rejectAll;
  const gate = new Promise((res, rej) => { release = res; rejectAll = rej; });
  const timer = setTimeout(() => {
    if (!done) { done = true; rejectAll(new Error('barrier timed out')); }
  }, timeoutMs);
  return async function wait() {
    if (++arrived === size) { done = true; clearTimeout(timer); release(); }
    await gate;
  };
}

// Promise.all that runs every task and rethrows the first failure in order.
export async function mapConcurrent(tasks) {
  const settled = await Promise.allSettled(tasks.map((task) => task()));
  const failed = settled.find((item) => item.status === 'rejected');
  if (failed) throw failed.reason;
  return settled.map((item) => item.value);
}

export async function runGroup(client, requests) {
  const wait = barrier(requests.length, client.timeout * 1000);
  return mapConcurrent(requests.map((request) => async () => {
    await wait();
    return client.generate(request);
  }));
}

export function aggregate(streams, lanes) {
  let minFirst = streams[0].firstDelta;
  let maxComplete = streams[0].complete;
  let maxFirst = streams[0].firstDelta;
  let minComplete = streams[0].complete;
  for (const stream of streams) {
    if (stream.firstDelta < minFirst) minFirst = stream.firstDelta;
    if (stream.firstDelta > maxFirst) maxFirst = stream.firstDelta;
    if (stream.complete > maxComplete) maxComplete = stream.complete;
    if (stream.complete < minComplete) minComplete = stream.complete;
  }
  const elapsed = Number(maxComplete - minFirst) / 1e9;
  require(elapsed > 0, 'invalid shared decode interval');
  const tokens = lanes.reduce((total, row) => total + row.completion_tokens - row.first_group_tokens, 0);
  const pp = lanes.map((row) => row.prefill_tps).filter((value) => value !== null);
  const acceptance = lanes.map((row) => row.acceptance).filter((value) => value !== null);
  const overlap = maxComplete - maxFirst < 0n ? 0n : minComplete - maxFirst;
  return { decode_window_ms: elapsed * 1000, steady_tokens: tokens,
    decode_overlap_ms: Number(overlap) / 1e6,
    aggregate_decode_tps: tokens / elapsed,
    min_lane_decode_tps: Math.min(...lanes.map((row) => row.decode_tps)),
    max_http_ttft_ms: Math.max(...lanes.map((row) => row.http_ttft_ms)),
    min_prefill_tps: pp.length ? Math.min(...pp) : null,
    min_spec_acceptance: acceptance.length ? Math.min(...acceptance) : null,
    min_cached_tokens: Math.min(...lanes.map((row) => row.cached_tokens)) };
}

const PLACEMENTS = new Set(['vram', 'ram', 'ssd']);

export function placementChecks(placement, status) {
  const ssdKey = 'kv_memory_ssd_enabled' in status ? 'kv_memory_ssd_enabled' : 'qsa_kv_offload_enabled';
  const checks = { [ssdKey]: { eq: placement === 'ssd' ? 1 : 0 } };
  if (placement === 'vram') {
    const ramKey = 'qsa_kv_ram_bytes' in status ? 'qsa_kv_ram_bytes' : 'kv_memory_ram_bytes';
    checks[ramKey] = { eq: 0 };
  } else if (placement === 'ram') {
    // Compact QSA allocates raw RAM payload as requests grow. It can
    // report zero live bytes between requests while its RAM mode is active.
    const ramKey = 'qsa_kv_ram_enabled' in status ? 'qsa_kv_ram_enabled' : 'kv_memory_ram_bytes';
    checks[ramKey] = { min: 1 };
  }
  return rules(status, checks);
}

export function validateCase(caseDef, profiles) {
  require(NAME.test(field(caseDef, 'name')), 'invalid case name');
  require(Object.hasOwn(profiles, field(caseDef, 'profile')), 'unknown endpoint profile');
  require(['ordinary', 'spec'].includes(field(caseDef, 'mode')), 'invalid decoding mode');
  require(['cold', 'hot'].includes(field(caseDef, 'round')), 'invalid round');
  const widths = field(caseDef, 'concurrency');
  require(Array.isArray(widths) && widths.length > 0 && new Set(widths).size === widths.length,
    'concurrency must contain distinct lane counts');
  for (const value of widths) integer(value, 'concurrency', 1, 32);
  const output = integer(field(caseDef, 'max_output_tokens'), 'max_output_tokens', 2);
  integer(caseDef.min_output_tokens ?? Math.min(16, output), 'min_output_tokens', 2, output);
  const temperature = number(caseDef.temperature ?? 0.7, 'temperature');
  require(temperature >= 0, 'invalid temperature');
  if ('max_drafts' in caseDef) {
    require(caseDef.mode === 'spec', 'max_drafts requires speculative decoding');
    integer(caseDef.max_drafts, 'max_drafts', 1);
  }
  const prefix = caseDef.prefix ?? 'disabled';
  require(['disabled', 'prime', 'preseeded'].includes(prefix), 'invalid prefix policy');
  if (prefix !== 'disabled') {
    require(caseDef.round === 'hot' && !('prompt_tokens' in caseDef),
      'prefix reuse requires a hot real prompt');
    require('prompt_text' in caseDef || 'prompt_files' in caseDef,
      'prefix run requires real prompt input');
    integer(caseDef.min_cached_tokens, 'min_cached_tokens', 1);
    integer(caseDef.max_prefill_tokens, 'max_prefill_tokens', 1, FULL_PREFILL_LIMIT - 1);
  }
  require(!('prompt_files' in caseDef && 'prompt_text' in caseDef), 'choose prompt text or files');
  require(!('append_file' in caseDef && 'append_text' in caseDef), 'choose append text or file');
  if ('prompt_files' in caseDef) {
    require(Array.isArray(caseDef.prompt_files) && caseDef.prompt_files.length >= Math.max(...widths),
      'one prompt file per lane is required');
  }
  if (prefix === 'preseeded') {
    const ids = caseDef.session_ids ?? [];
    require(Array.isArray(ids) && ids.length >= Math.max(...widths) && new Set(ids).size === ids.length
      && ids.every((item) => typeof item === 'string' && SESSION_ID.test(item)),
    'preseeded prefixes require distinct session IDs');
  }
  if ('prompt_tokens' in caseDef) {
    integer(caseDef.prompt_tokens, 'prompt_tokens', 1, FULL_PREFILL_LIMIT - 1);
  } else if (!('prompt_files' in caseDef)) {
    guardPrompt((caseDef.prompt_text ?? DEFAULT_PROMPT) + (caseDef.append_text ?? ''), null,
      { guarded: prefix === 'preseeded' });
  }
  if ('expected_prompt_tokens' in caseDef) {
    const expected = integer(field(caseDef, 'expected_prompt_tokens'), 'expected_prompt_tokens', 1);
    integer(caseDef.prompt_tolerance ?? 8, 'prompt_tolerance', 0);
    if (expected >= FULL_PREFILL_LIMIT) {
      require(prefix === 'preseeded', '1M requires an existing guarded prefix');
    }
  }
  for (const key of ['accept', 'status_delta']) validateChecks(caseDef[key] ?? {});
}

export function readPromptFile(path, ceiling) {
  const fd = openSync(path, 'r');
  try {
    const buffer = Buffer.alloc(ceiling);
    let size = 0;
    while (size < ceiling) {
      const bytesRead = readSync(fd, buffer, size, ceiling - size, null);
      if (!bytesRead) break;
      size += bytesRead;
    }
    require(size < ceiling, 'prompt file exceeds the safe request size');
    return new TextDecoder('utf-8', { fatal: true }).decode(buffer.subarray(0, size));
  } finally {
    closeSync(fd);
  }
}

async function buildLanes(caseDef, client, count, directory, contextSize) {
  const prefix = caseDef.prefix ?? 'disabled';
  const cache = prefix !== 'disabled';
  const textFiles = caseDef.prompt_files;
  const seeds = [];
  const requests = [];
  const nonce = randomUUID().replaceAll('-', '').slice(0, 12);
  const distinct = new Set();
  const suffix = 'append_file' in caseDef
    ? readPromptFile(resolve(directory, field(caseDef, 'append_file')), FULL_PREFILL_LIMIT)
    : caseDef.append_text ?? '';
  const synthetic = caseDef.prompt_tokens ?? null;
  for (let lane = 0; lane < count; lane += 1) {
    let text;
    if (textFiles) {
      const ceiling = prefix === 'preseeded' ? MAX_CACHED_INPUT_BYTES : FULL_PREFILL_LIMIT;
      text = readPromptFile(resolve(directory, textFiles[lane]), ceiling);
    } else {
      text = caseDef.prompt_text ?? DEFAULT_PROMPT;
    }
    let session;
    if (prefix === 'preseeded') {
      require(!distinct.has(text), 'preseeded lane prompts must be distinct');
      distinct.add(text);
      session = field(caseDef, 'session_ids')[lane];
    } else {
      session = `bench-${nonce}-${lane}`;
      text = `Run ${nonce} lane ${lane}.\n${text}`;
    }
    const full = text + suffix;
    const usedGuard = prefix === 'preseeded' ? caseDef.min_cached_tokens : 0;
    guardPrompt(full, synthetic, { guarded: Boolean(usedGuard) });
    const size = Buffer.byteLength(full, 'utf8');
    let expected;
    if (synthetic !== null) {
      expected = synthetic;
    } else if (size <= TOKEN_COUNT_LIMIT) {
      expected = await client.count(full);
    } else {
      expected = integer(field(caseDef, 'expected_prompt_tokens'), 'expected_prompt_tokens', 1);
    }
    if (Math.max(expected, size) >= FULL_PREFILL_LIMIT || (
      synthetic === null && size > TOKEN_COUNT_LIMIT && contextSize >= FULL_PREFILL_LIMIT
    )) {
      require(usedGuard && suffix.trim(),
        '1M requires an existing guarded prefix and an append');
      const limit = integer(field(caseDef, 'max_prefill_tokens'), 'long append limit', 1,
        MAX_LONG_APPEND_TOKENS);
      // A mislabeled prompt still cannot trigger a large prefill. The
      // serving context bounds tokens even if expected is inaccurate.
      require(usedGuard >= contextSize - field(caseDef, 'max_output_tokens') - limit,
        'guard and serving context do not bound the uncached append');
    }
    require(expected + caseDef.max_output_tokens <= contextSize,
      'request exceeds the served context');
    requests.push(payload(client.model, full, synthetic, session, cache,
      caseDef.max_output_tokens, caseDef.mode, caseDef, { guard: usedGuard }));
    if (prefix === 'prime') {
      seeds.push(payload(client.model, text, null, session, true, 1, 'ordinary', caseDef));
    }
  }
  return [seeds, requests];
}

export async function runCase(caseDef, client, profile, count, directory) {
  const health = await client.json('/runtime/health');
  require(health.status === 'ok' && health.model === client.model,
    'configured model is unavailable');
  if (caseDef.mode === 'spec') {
    require(health.mtp_available === true || health.mtp_available === 1,
      'server has no speculative predictor');
  }
  const context = integer(health.max_context, 'server context limit', 1);
  const [seeds, requests] = await buildLanes(caseDef, client, count, directory, context);
  if (caseDef.prefix === 'preseeded') await client.verifyPrefixGuard();
  if (seeds.length) {
    for (const result of await runGroup(client, seeds)) laneMetrics(result, caseDef, 1, false);
  } else if (caseDef.round === 'hot' && (caseDef.prefix ?? 'disabled') === 'disabled') {
    for (const result of await runGroup(client, requests)) laneMetrics(result, caseDef, caseDef.max_output_tokens);
  }
  const before = await client.json('/runtime/status');
  const configuration = profile.require ?? {};
  const streams = await runGroup(client, requests);
  const lanes = streams.map((result) => laneMetrics(result, caseDef, caseDef.max_output_tokens));
  const after = await client.json('/runtime/status');
  const totals = aggregate(streams, lanes);
  const deltas = {};
  for (const key of Object.keys(caseDef.status_delta ?? {})) {
    const old = before[key];
    const now = after[key];
    deltas[key] = typeof old === 'number' && typeof now === 'number' ? now - old : null;
  }
  const failures = rules(totals, caseDef.accept ?? {}).concat(rules(deltas, caseDef.status_delta ?? {}))
    .concat(placementChecks(profile.kv, after), rules(after, configuration));
  return { status: failures.length ? 'fail' : 'pass', metrics: totals,
    lanes, status_delta: deltas, violations: failures };
}

export async function runManifest(manifest, directory, only = null) {
  const profiles = field(manifest, 'profiles');
  const cases = field(manifest, 'cases');
  require(profiles !== null && typeof profiles === 'object' && !Array.isArray(profiles)
    && Object.keys(profiles).length > 0, 'missing endpoint profiles');
  require(Array.isArray(cases) && cases.length > 0, 'missing cases');
  const names = new Set();
  // Validate case structure before connecting to an endpoint.
  for (const profile of Object.values(profiles)) {
    require(PLACEMENTS.has(field(profile, 'kv')), 'invalid KV placement');
    validateChecks(profile.require ?? {});
  }
  for (const caseDef of cases) {
    validateCase(caseDef, profiles);
    require(!names.has(caseDef.name), 'duplicate case name');
    names.add(caseDef.name);
  }
  require(only === null || [...only].every((name) => names.has(name)), 'unknown case filter');
  const timeout = number(manifest.timeout_seconds ?? 180, 'timeout');
  require(timeout > 0, 'invalid timeout');
  const results = [];
  for (const caseDef of cases) {
    if (only !== null && !only.has(caseDef.name)) continue;
    const profile = profiles[caseDef.profile];
    for (const count of caseDef.concurrency) {
      const row = { case: caseDef.name, concurrency: count, mode: caseDef.mode,
        round: caseDef.round, prefix: caseDef.prefix ?? 'disabled', kv: profile.kv };
      try {
        Object.assign(row, await runCase(caseDef, new Client(profile, timeout), profile, count, directory));
      } catch (error) {
        if (error instanceof BenchmarkError) Object.assign(row, { status: 'error', error: error.message });
        else Object.assign(row, { status: 'error', error: 'input or HTTP stream could not be read' });
      }
      results.push(row);
    }
  }
  return { schema: 1, ok: results.every((row) => row.status === 'pass'), results };
}

const HELP = `usage: api_bench.mjs MANIFEST [--only NAME]... [--output FILE]

Measure TyloInfer's streaming HTTP API against an already running server.

options:
  --only NAME    run a named case, repeatable
  --output FILE  write JSON to a file
  -h, --help     show this help

'hot' warms the same workload once unless it uses a prepared prefix. Endpoint profiles select and verify placement; the runner never changes the server. Acceptance checks take min, max or eq bounds. Long append needs preseeded prompt files, session IDs, an append, minimum cached tokens and at most 8192 uncached tokens. See bench/api_bench.example.json.`;

export async function main(argv) {
  let args;
  try {
    args = parseArgs({ args: argv, allowPositionals: true, strict: true, options: {
      only: { type: 'string', multiple: true }, output: { type: 'string' },
      help: { type: 'boolean', short: 'h' },
    } });
  } catch (error) {
    console.error(error.message);
    return 2;
  }
  if (args.values.help) {
    console.log(HELP);
    return 0;
  }
  if (args.positionals.length !== 1) {
    console.error(HELP);
    return 2;
  }
  const manifestPath = resolve(args.positionals[0]);
  let report;
  try {
    const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'));
    report = await runManifest(manifest, dirname(manifestPath), args.values.only ? new Set(args.values.only) : null);
  } catch (error) {
    if (error instanceof BenchmarkError) {
      report = { schema: 1, ok: false, error: error.message, results: [] };
    } else {
      report = { schema: 1, ok: false, error: 'invalid or unreadable manifest', results: [] };
    }
  }
  const rendered = JSON.stringify(report, null, 2) + '\n';
  if (args.values.output) {
    await writeFile(args.values.output, rendered);
  } else {
    process.stdout.write(rendered);
  }
  return report.ok ? 0 : 1;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main(process.argv.slice(2)).then((code) => {
    process.exitCode = code;
  }).catch((error) => {
    console.error(error.message);
    process.exitCode = 2;
  });
}
