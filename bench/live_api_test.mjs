// Functional checks against a running TyloInfer Server.
import { readFileSync } from 'node:fs';
import { performance } from 'node:perf_hooks';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { pathToFileURL } from 'node:url';
import { randomUUID } from 'node:crypto';
import {
  BenchmarkError, Client, KeyError, barrier, field, mapConcurrent, number, readPromptFile, require, sseEvents, tokenCount,
} from './api_bench.mjs';

const DECISION = {
  state: 'A scheduled backup finished successfully and its checksum matched.',
  questions: {
    verified: { type: 'noul', instructions: 'Did the backup verify?' },
    summary: { type: 'choice', criteria: { succeeded: null, failed: null } },
    confidence: { type: 'score', criteria: ['low', 'high'] },
  },
};
const PROMPT = 'Explain why reading contiguous blocks is usually faster than reading individual bytes.';
const PARAGRAPH = (
  'A cache keeps recently accessed data close to its consumers. Each entry can be evicted '
  + 'when another allocation needs the space. A cache hit avoids reconstructing the stored state. '
);

function failureReason(error) {
  const message = error instanceof Error ? error.message : String(error);
  if (message.startsWith('/') || message.startsWith('could not read /')) {
    const status = / returned HTTP ([1-5][0-9]{2})$/.exec(message);
    return status ? 'HTTP ' + status[1] : 'HTTP request or response failed';
  }
  return message;
}

// Python exception names the ported script would have raised.
function reasonName(error) {
  if (error instanceof KeyError) return 'KeyError';
  if (error instanceof SyntaxError) return 'JSONDecodeError';
  if (typeof error === 'object' && error !== null && typeof error.code === 'string'
    && error.code.startsWith('ERR_') && !error.code.startsWith('ERR_ASSERTION')) {
    return 'OSError';
  }
  return error instanceof Error ? error.name : 'ValueError';
}

class Results {
  constructor() {
    this.checks = [];
  }

  async run(name, check, { reportDetails = true } = {}) {
    try {
      const details = await check();
      this.checks.push(reportDetails ? { check: name, status: 'pass', ...(details ?? {}) }
        : { check: name, status: 'pass' });
      return details;
    } catch (error) {
      if (error instanceof BenchmarkError) {
        this.checks.push({ check: name, status: 'fail', reason: failureReason(error) });
      } else {
        this.checks.push({ check: name, status: 'fail', reason: reasonName(error) });
      }
      return null;
    }
  }

  skip(name, reason) {
    this.checks.push({ check: name, status: 'skip', reason });
  }

  report() {
    const states = new Set(this.checks.map((item) => item.status));
    const missingModel = this.checks.some((item) => item.check === 'model_fixture' && item.status === 'skip');
    const status = states.has('fail') ? 'fail' : missingModel || !states.has('pass') ? 'skip' : 'pass';
    return { status, checks: this.checks };
  }
}

function client(args, url, keyEnv) {
  return new Client({ url, model: args.model, key_env: keyEnv }, args.timeout);
}

async function ready(api) {
  const health = await api.json('/health');
  require(health.status === 'ok' && health.server && health.version, 'TyloInfer Server is unavailable');
  return {};
}

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const modelRoute = (id) => '/api/models/' + encodeURIComponent(id);

async function findModel(api, selector) {
  const { models } = await api.json('/api/models');
  require(Array.isArray(models), 'invalid model inventory');
  const matches = models.filter(item => item.id === selector || item.name === selector);
  require(matches.length <= 1, 'model selector is ambiguous');
  return { model: matches[0] };
}

async function loaded(api, { id, name }, backend) {
  const health = await api.json(modelRoute(id) + '/capabilities');
  require(health.status === 'ok' && health.backend === backend, 'model did not load on the expected backend');
  require((await api.json('/v1/models')).data?.some(item => item.id === name),
    'loaded model is absent from the inference API');
  return { ...health, api_model: name, model_id: id };
}

async function* stream(api, route, body) {
  const deadline = process.hrtime.bigint() + BigInt(Math.round(api.timeout * 1e9));
  const response = await api.open(route, body);
  const contentType = (response.headers.get('content-type') ?? '').split(';')[0].trim().toLowerCase();
  require(contentType === 'text/event-stream', 'response is not an SSE stream');
  for await (const [data] of sseEvents(response, deadline)) {
    if (data.equals(Buffer.from('[DONE]'))) {
      yield null;
      return;
    }
    const event = JSON.parse(new TextDecoder().decode(data));
    require(event !== null && typeof event === 'object' && !Array.isArray(event)
      && !('error' in event) && event.type !== 'error', 'server returned an SSE error');
    yield event;
  }
}

function usageCounts(usage, maximum, names = ['prompt_tokens', 'completion_tokens']) {
  const [prompt, completion] = names.map((name) => tokenCount(usage[name], name));
  require(prompt > 0 && completion > 0 && completion <= maximum,
    'generation token counts are outside the request');
  return { prompt_tokens: prompt, completion_tokens: completion,
    cached_tokens: usage.prompt_tokens_details?.cached_tokens };
}

async function chat(api, model, messages, maximum, { streaming = false } = {}) {
  const body = { model, messages, max_tokens: maximum, temperature: 0, stream: streaming };
  const route = '/v1/chat/completions';
  if (!streaming) {
    const result = await api.json(route, body);
    require(result.object === 'chat.completion' && result.model === model, 'invalid chat response');
    const choice = field(result, 'choices')[0];
    const message = field(choice, 'message');
    require(message.role === 'assistant' && choice.finish_reason
      && (message.content || message.reasoning_content), 'chat returned no output');
    return usageCounts(field(result, 'usage'), maximum);
  }
  body.stream_options = { include_usage: true };
  let done = false;
  let finished = false;
  let output = false;
  let usage = null;
  for await (const event of stream(api, route, body)) {
    if (event === null) {
      done = true;
      break;
    }
    require(event.object === 'chat.completion.chunk' && event.model === model,
      'chat stream returned an invalid model or event type');
    for (const choice of event.choices ?? []) {
      finished = finished || Boolean(choice.finish_reason);
      const delta = choice.delta ?? {};
      output = output || Boolean(delta.content || delta.reasoning_content);
    }
    if (event.usage !== null && event.usage !== undefined) usage = event.usage;
  }
  require(done && finished && output && usage !== null && typeof usage === 'object',
    'chat stream did not finish with output and usage');
  return usageCounts(usage, maximum);
}

async function anthropic(api, model, maximum) {
  const body = { model, messages: [{ role: 'user', content: PROMPT }],
    max_tokens: maximum, temperature: 0, top_k: 1, stream: true };
  const kinds = new Set();
  let usage = null;
  for await (const event of stream(api, '/v1/messages', body)) {
    require(event !== null, 'unexpected terminator in an Anthropic stream');
    const kind = event.type;
    kinds.add(kind);
    if (kind === 'message_delta') usage = event.usage;
  }
  require(['message_start', 'content_block_delta', 'message_delta', 'message_stop'].every((k) => kinds.has(k))
    && usage !== null && typeof usage === 'object',
  'Anthropic stream did not finish with output and usage');
  return usageCounts(usage, maximum, ['input_tokens', 'output_tokens']);
}

function verifyPrefix(request, minimum) {
  const cached = tokenCount(request.cached_tokens, 'cached tokens');
  require((minimum ? cached >= minimum : cached === 0) && cached <= request.prompt_tokens,
    'prefix cache token counts do not match the request');
  return { cached_tokens: cached, prefill_tokens: request.prompt_tokens - cached };
}

async function concurrentChat(api, instance, requests, maximum) {
  require(tokenCount(instance.max_requests, 'concurrent request capacity') >= requests,
    'loaded instance has insufficient concurrency');
  const instanceRoute = modelRoute(instance.model_id) + '/capabilities';
  const keys = ['continuous_batching_decode_batches', 'continuous_batching_decode_tokens'];
  const counters = async () => {
    const metrics = await api.json(instanceRoute);
    return keys.map((key) => tokenCount(metrics[key], key));
  };
  const before = await counters();
  const start = barrier(requests, api.timeout * 1000);
  const apiModel = field(instance, 'api_model');
  const generate = async (row) => {
    try {
      await start();
    } catch {
      throw new BenchmarkError('could not start concurrent requests');
    }
    const messages = [{ role: 'user', content: `Example ${row}. ${PROMPT}` }];
    return chat(api, apiModel, messages, maximum, { streaming: true });
  };
  const outputs = await mapConcurrent(Array.from({ length: requests }, (_, row) => () => generate(row)));
  const after = await counters();
  const [batches, tokens] = after.map((current, index) => current - before[index]);
  require(tokens > batches && batches > 0, 'requests did not execute a shared decode batch');
  return { requests: outputs.length, decode_batches: batches, decode_tokens: tokens };
}

async function decisions(api, model) {
  const result = await api.json(modelRoute(model) + '/decide', DECISION);
  require(result.object === 'structured_decision', 'invalid decision response');
  const answers = field(result, 'answers');
  const expected = { verified: ['noul', new Set(['yes', 'no'])],
    summary: ['choice', new Set(['succeeded', 'failed'])],
    confidence: ['score', new Set(['0', '1'])] };
  require(Object.keys(answers).length === Object.keys(expected).length
    && Object.keys(expected).every((key) => Object.hasOwn(answers, key)),
  'decision question count or IDs changed');
  for (const [key, [kind, labels]] of Object.entries(expected)) {
    const answer = answers[key];
    const probabilities = field(answer, 'probabilities');
    require(answer.type === kind && Object.keys(probabilities).length === labels.size
      && Object.keys(probabilities).every((label) => labels.has(label)), 'decision options changed');
    const values = Object.values(probabilities).map((value) => number(value, 'decision probability'));
    require(values.every((value) => value >= 0 && value <= 1)
      && Math.abs(values.reduce((total, value) => total + value, 0) - 1) <= 1e-5,
    'decision probabilities do not form a distribution');
    if (kind === 'choice') {
      const winner = answer.choice;
      require(labels.has(winner) && probabilities[winner] === Math.max(...values),
        'decision winner does not match probabilities');
    } else if (kind === 'noul') {
      require(number(answer.noul, 'binary result') === probabilities.yes,
        'binary decision does not match the yes probability');
    } else {
      require(number(answer.score, 'decision score') >= 0
        && number(answer.score, 'decision score') <= labels.size - 1,
      'decision score is outside its levels');
    }
  }
  const usage = field(result, 'usage');
  const tokens = tokenCount(usage.input_tokens, 'decision input tokens');
  const cached = tokenCount(field(usage, 'input_tokens_details').cached_tokens, 'decision cached tokens');
  require(tokens > 0 && cached <= tokens && usage.output_tokens === 0, 'invalid decision token counts');
  return { input_tokens: tokens, cached_tokens: cached, answers: Object.keys(answers).length };
}

function weightPlacement(instance, kind) {
  require(instance.decisions_available === true,
    'loaded model does not expose structured decisions');
  const metrics = instance;
  if ('jev_weights_streamed' in metrics) {
    require(metrics.jev_weights_streamed === 1, 'Jev weight streaming did not activate');
  } else if (kind === 'jev') {
    throw new BenchmarkError('Jev runtime did not report weight streaming');
  }
  const ram = number(metrics.ram_weight_bytes, 'streamed RAM weight bytes');
  require(ram > 0, 'decision weights are not streamed from RAM');
  return { ram_weight_bytes: Math.trunc(ram) };
}

async function verifySpeculation(api, model, messages, maximum) {
  const health = await api.json('/runtime/health');
  require(health.status === 'ok' && health.model === model && Boolean(health.mtp_available),
    'native predictor fixture is unavailable or serves a different model');
  let measurements = {};
  for (const enabled of [false, true]) {
    const result = await api.generate({ model, input: { messages }, cache: { enabled: false },
      sampling: { temperature: 0, max_new_tokens: maximum, enable_mtp: enabled },
      stream: true, include_usage: true });
    usageCounts(result.usage, maximum);
    const metrics = result.metrics;
    require((metrics.mtp_used ?? 0) === (enabled ? 1 : 0), 'requested native decoding mode was not used');
    if (enabled) {
      const drafted = tokenCount(metrics.mtp_drafted_tokens, 'drafted tokens');
      const accepted = tokenCount(metrics.mtp_accepted_tokens, 'accepted tokens');
      require(accepted >= 0 && accepted <= drafted && drafted > 0,
        'no actual speculative drafts were produced');
      measurements = { drafted_tokens: drafted, accepted_tokens: accepted };
    }
  }
  return measurements;
}

async function bridge(api) {
  const deadline = performance.now() + Math.min(15, api.timeout) * 1000;
  for (;;) {
    const status = await api.json('/tyloinfer/status');
    const core = status.core ?? {};
    require(status.plugin === '@tyloinfer/dsh-host'
      && core.connected === true && core.protocol_compatible === true,
    'Agent host is not connected to a compatible TyloInfer core');
    const count = tokenCount(status.configured_models, 'Agent provider model count');
    if (count) return { configured_models: count };
    require(performance.now() < deadline, 'Agent provider did not register any loaded model');
    await sleep(500);
  }
}

async function vision(api, model, path, maximum) {
  const health = await api.json('/runtime/health');
  require(health.status === 'ok' && health.model === model && health.vision_available === true,
    'native vision fixture is unavailable or serves a different model');
  const fixture = JSON.parse(readPromptFile(path, (8 << 20) + 1));
  require(fixture !== null && typeof fixture === 'object' && !Array.isArray(fixture)
    && Object.keys(fixture).length === 2 && Object.hasOwn(fixture, 'messages') && Object.hasOwn(fixture, 'media')
    && fixture.media !== null && typeof fixture.media === 'object' && !Array.isArray(fixture.media)
    && !('binary_file' in fixture.media),
  'expected native text messages and inline preprocessed media');
  require(Array.isArray(fixture.messages)
    && Buffer.byteLength(JSON.stringify(fixture.messages), 'utf8') <= 64 << 10,
  'vision fixture text exceeds 64 KiB');
  const result = await api.generate({ model, input: { messages: fixture.messages }, media: fixture.media,
    cache: { enabled: false }, sampling: { max_new_tokens: maximum, enable_vision: true, enable_mtp: false },
    stream: true, include_usage: true });
  require(result.firstDelta !== null && number(result.metrics.multimodal_ms, 'vision time') > 0,
    'native vision processing did not run');
  return usageCounts(result.usage, maximum);
}

async function checkChat(results, api, instance, args) {
  const model = field(instance, 'api_model');
  const servingName = field(instance, 'model');
  const content = `Example ${randomUUID().replaceAll('-', '')}. `
    + (args.prefix_min ? PARAGRAPH.repeat(args.prefix_paragraphs) : '') + PROMPT;
  const messages = [{ role: 'user', content }];
  const cold = await results.run('chat_cold', () => chat(api, model, messages, args.output_tokens));
  const warm = await results.run('chat_warm_sse',
    () => chat(api, model, messages, args.output_tokens, { streaming: true }));
  if (args.prefix_min && cold && warm) {
    await results.run('prefix_cold_tokens', () => verifyPrefix(cold, 0));
    await results.run('prefix_reuses_tokens', () => verifyPrefix(warm, args.prefix_min));
  } else {
    results.skip('prefix_reuses_tokens', args.prefix_min ? 'chat request failed' : 'minimum prefix hit was not requested');
  }
  await results.run('agent_anthropic_sse', () => anthropic(api, model, args.output_tokens));
  if (args.concurrent) {
    await results.run('concurrent_decode',
      () => concurrentChat(api, instance, args.concurrent, args.output_tokens));
  }
  if (args.speculation) {
    await results.run('chat_speculation_requested', async () => {
      require(instance.mtp_available, 'loaded model does not expose speculative decoding');
      const result = await api.json(modelRoute(instance.model_id) + '/generate',
        { messages, options: { maxTokens: args.output_tokens, temperature: 0, enableMtp: true } });
      require(result.metrics?.mtp_drafted_tokens > 0, 'no actual speculative drafts were produced');
      return usageCounts(result.usage, args.output_tokens);
    });
    if (args.native_url) {
      await results.run('native_speculation_executed', () => verifySpeculation(
        client(args, args.native_url, args.native_key_env), args.native_model ?? servingName,
        messages, args.output_tokens));
    } else {
      results.skip('native_speculation_executed',
        'separate native worker was not supplied');
    }
  } else {
    results.skip('chat_speculation_requested', 'speculative fixture was not requested');
  }
  if (args.vision_fixture) {
    await results.run('native_vision', () => vision(client(args, args.native_url, args.native_key_env),
      args.native_model ?? servingName, args.vision_fixture, args.output_tokens));
  } else {
    results.skip('native_vision', 'no preprocessed image fixture was supplied');
  }
}

export async function run(args) {
  const results = new Results();
  const api = client(args, args.url, args.key_env);
  if (await results.run('native_health', () => ready(api)) === null) return results.report();
  const selected = await results.run('model_inventory', () => findModel(api, args.model), { reportDetails: false });
  if (!selected) return results.report();
  let current = selected.model;
  let created = false;
  if (current && current.state !== 'loaded') {
    if (args.load && current.state === 'unloaded') {
      current = await results.run('model_load',
        () => api.json(modelRoute(current.id) + '/load', args.requirements ?? {}), { reportDetails: false });
      if (!current) return results.report();
      created = true;
    } else current = null;
  }
  if (!current) {
    if (args.optional_model && !results.checks.some((item) => item.status === 'fail')) {
      results.skip('model_fixture', 'requested optional model fixture is unavailable');
    } else {
      await results.run('model_fixture', () => require(false, 'requested model fixture is unavailable'));
    }
  } else {
    try {
      const instance = await results.run('model_instance',
        () => loaded(api, current, args.backend), { reportDetails: false });
      if (instance && args.kind === 'chat') {
        await checkChat(results, api, instance, args);
      } else if (instance) {
        await results.run('decision', () => decisions(api, current.id));
        await results.run('decision_streamed_weights', async () => weightPlacement(
          await api.json(modelRoute(current.id) + '/capabilities'), args.kind));
      }
      for (const [name, url] of [['dsh', args.dsh_url], ['dsbot', args.dsbot_url]]) {
        if (url) {
          await results.run(name + '_host_bridge', () => bridge(client(args, url, null)));
        } else {
          results.skip(name + '_host_bridge', 'Agent host fixture was not supplied');
        }
      }
    } finally {
      if (created) {
        await results.run('model_unload', () =>
          api.json(modelRoute(current.id) + '/unload', {}), { reportDetails: false });
      }
    }
  }
  return results.report();
}

const HELP = `usage: live_api_test.mjs --url URL --backend {cuda,metal,hip,cpu} --model SELECTOR [options]

Functional acceptance against a running TyloInfer Server. Use --load for an unloaded model.`;

export async function main(argv) {
  let values;
  try {
    ({ values } = parseArgs({ args: argv, strict: true, options: {
      url: { type: 'string' }, backend: { type: 'string' }, model: { type: 'string' },
      kind: { type: 'string', default: 'chat' }, load: { type: 'boolean' },
      requirements: { type: 'string' }, 'requirements-file': { type: 'string' },
      'optional-model': { type: 'boolean' }, 'key-env': { type: 'string' },
      'prefix-min': { type: 'string', default: '0' },
      'prefix-paragraphs': { type: 'string', default: '64' },
      'output-tokens': { type: 'string', default: '64' },
      concurrent: { type: 'string' }, speculation: { type: 'boolean' },
      'native-url': { type: 'string' }, 'native-model': { type: 'string' },
      'native-key-env': { type: 'string' }, 'vision-fixture': { type: 'string' },
      'dsh-url': { type: 'string' }, 'dsbot-url': { type: 'string' },
      timeout: { type: 'string', default: '180' }, help: { type: 'boolean', short: 'h' },
    } }));
  } catch (error) {
    console.error(error.message);
    return 2;
  }
  if (values.help) {
    console.log(HELP);
    return 0;
  }
  const args = {};
  try {
    const invalid = (message) => { throw new BenchmarkError(message); };
    if (!values.url || !values.backend || !values.model) invalid('--url, --backend and --model are required');
    if (!['cuda', 'metal', 'hip', 'cpu'].includes(values.backend)) {
      invalid(`argument --backend: invalid choice: '${values.backend}' (choose from cuda, metal, hip, cpu)`);
    }
    if (!['chat', 'd1', 'jev'].includes(values.kind)) {
      invalid(`argument --kind: invalid choice: '${values.kind}' (choose from chat, d1, jev)`);
    }
    if (values.requirements !== undefined && values['requirements-file'] !== undefined) {
      invalid('argument --requirements: not allowed with argument --requirements-file');
    }
    const intArg = (flag, fallback) => {
      if (values[flag] === undefined) return fallback;
      if (!/^[+-]?[0-9]+$/.test(values[flag]) || !Number.isSafeInteger(Number(values[flag]))) {
        invalid(`argument --${flag}: invalid int value: '${values[flag]}'`);
      }
      return Number(values[flag]);
    };
    const timeout = Number(values.timeout);
    if (!Number.isFinite(timeout)) invalid(`argument --timeout: invalid float value: '${values.timeout}'`);
    const concurrent = intArg('concurrent', null);
    if (concurrent !== null && (concurrent < 2 || concurrent > 8)) {
      invalid(`argument --concurrent: invalid choice: ${concurrent} (choose from 2-8)`);
    }
    Object.assign(args, {
      url: values.url, backend: values.backend, model: values.model, kind: values.kind,
      load: values.load ?? false, optional_model: values['optional-model'] ?? false, key_env: values['key-env'],
      prefix_min: intArg('prefix-min', 0),
      prefix_paragraphs: intArg('prefix-paragraphs', 64),
      output_tokens: intArg('output-tokens', 64),
      concurrent,
      speculation: values.speculation ?? false,
      native_url: values['native-url'], native_model: values['native-model'],
      native_key_env: values['native-key-env'], vision_fixture: values['vision-fixture'],
      dsh_url: values['dsh-url'], dsbot_url: values['dsbot-url'],
      timeout,
    });
  } catch (error) {
    if (!(error instanceof BenchmarkError)) throw error;
    console.error(error.message);
    return 2;
  }
  let report;
  try {
    const source = values['requirements-file']
      ? readFileSync(resolve(values['requirements-file']), 'utf8').replace(/^\uFEFF/, '')
      : values.requirements ?? '{}';
    args.requirements = JSON.parse(source);
    require(args.requirements !== null && typeof args.requirements === 'object'
      && !Array.isArray(args.requirements)
      && args.prefix_min >= 0 && args.prefix_min <= 8192
      && args.prefix_paragraphs >= 1 && args.prefix_paragraphs <= 128
      && args.output_tokens >= 2 && args.output_tokens <= 256
      && Number.isFinite(args.timeout) && args.timeout > 0
      && (!args.vision_fixture || args.native_url), 'invalid acceptance settings');
    require(args.kind === 'chat' || !(args.prefix_min || args.speculation
      || args.vision_fixture || args.concurrent), 'generation checks require a chat model');
    report = await run(args);
  } catch (error) {
    report = { status: 'fail', checks: [{ check: 'configuration', status: 'fail',
      reason: error instanceof BenchmarkError ? failureReason(error) : reasonName(error) }] };
  }
  console.log(JSON.stringify(report));
  return report.status === 'fail' ? 1 : 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main(process.argv.slice(2)).then((code) => {
    process.exitCode = code;
  }).catch((error) => {
    console.error(error.message);
    process.exitCode = 2;
  });
}
