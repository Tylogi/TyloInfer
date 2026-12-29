import { itemAt } from './itemAt.ts';
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  mkdir,
  mkdtemp,
  readFile,
  writeFile,
  rm,
  stat,
  symlink,
  realpath,
  rename,
} from 'node:fs/promises';
import { setTimeout as delay } from 'node:timers/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createServer } from 'node:http';
import { getEventListeners, once } from 'node:events';
import { Database } from '../../inference/db/database.ts';
import { Models, type ModelRecord, type ModelsOptions } from '../../inference/models/models.ts';
import { Engine } from '../../inference/engine.ts';
import { Media } from '../../inference/media/media.ts';
import { NativeHost } from '../../inference/native-host.ts';
import { ServerError } from '../../inference/errors.ts';
import { cacheProfile } from '../../contracts/rules/cache-profile.ts';
import { mergeLoadSettings } from '../../inference/models/model.ts';
import { nativeCacheOptions } from '../../contracts/format/native.ts';
import { profileFor } from '../../inference/models/launch.ts';
import { KvBudget } from '../../contracts/rules/kv.ts';
import type { GenerationEvent } from '../../contracts/api/protocol.ts';
import { RequestLifetime } from '../../inference/wait.ts';

type SamplingSettings = { enable_mtp?: boolean };

function parseJson<T>(source: string): T {
  return JSON.parse(source) as T;
}

function withoutYarn(summary: NonNullable<ModelRecord['summary']>) {
  const copy = { ...summary };
  Reflect.deleteProperty(copy, 'yarn');
  return copy;
}

const fakeEngine = String.raw`
import readline from 'node:readline';
const nameIndex = process.argv.indexOf('--model-name');
const name = nameIndex < 0 ? 'fixture' : process.argv[nameIndex+1];
if(process.argv.includes('--inspect-model-json')) {
  console.log(JSON.stringify({config:{model_type:'fixture'},tensors:{weight:{shape:[2,2],nbytes:4}}}));
  process.exit(0);
}
const active = new Map();
const refuseCancel = new Set();
const send = value => process.stdout.write(JSON.stringify(value)+'\n');
if(process.env.TYLOINFER_REPORT_LOAD_PROGRESS) send({type:'load_progress',completed:1,total:2});
if(process.env.TEST_PAIR) setTimeout(()=>send({type:'ready'}),200);
else send({type:'ready'});
const finish = id => {const timer=active.get(id);clearTimeout(timer);active.delete(id);send({id,type:'done'});};
readline.createInterface({input:process.stdin}).on('line',line => {
 const {id,op,params={}}=JSON.parse(line);
 if(op==='health') send({id,type:'result',data:{status:'ok',model:name,model_type:'fixture',
  decision_capabilities:process.env.TEST_PAIR?{media_processor:'paired',features:{image_input:true,video_input:true,interleaved_vision:true}}:undefined}});
 else if(op==='status') send({id,type:'result',data:{active:active.size,args:process.env.TEST_PAIR?process.argv.slice(2):undefined}});
 else if(op==='generate') {
  const text = params.input.messages.at(-1).content;
  if(text==='badjson') {process.stdout.write('bad\n');return;}
  if(text==='crash') {process.exit(42);return;}
  if(text==='burst') {
    const lines=Array.from({length:512},(_,i)=>JSON.stringify({id,type:'event',data:{index:i}}));
    lines.push(JSON.stringify({id,type:'done'}));
    process.stdout.write(lines.join('\n')+'\n');
    return;
  }
  if(text==='flood') {
    const next=()=>send({id,type:'event',data:{event:'delta',delta:{content:'x'}}});
    next();
    active.set(id,setTimeout(()=>{ for(let i=0;i<512;i++) next(); }, 30));
    return;
  }
  if(text==='hang') {active.set(id,null);return;}
  if(text==='error') {send({id,type:'error',error:{status_code:422,code:'invalid_input',message:'bad input'}});return;}
  const data={event:'delta',delta:{content:typeof text==='string'?text:text.map(part=>part.text??'').join('')}};
  if(text==='tool') data.delta={tool_calls:[{index:0,id:'call-1',type:'function',function:{name:'weather',arguments:'{"city":"上海"}'}}]};
  const frame=Buffer.from(JSON.stringify({id,type:'event',data})+'\n');
  const middle=frame.indexOf(Buffer.from('好'))+1;
  if(middle>1) {process.stdout.write(frame.subarray(0,middle));process.stdout.write(frame.subarray(middle));}
  else process.stdout.write(frame);
  if(text==='uncancellable'){active.set(id,null);refuseCancel.add(id);return;}
  active.set(id,setTimeout(()=>{
    if(text!=='no_complete') send({id,type:'event',data:{event:'complete',finish_reason:text==='tool'?'tool_calls':'stop',metrics:{tokens_per_second:10}}});
    if(text==='late-marker') send({id,type:'event',data:{event:'delta',delta:{content:'<th'}}});
    send({id,type:'event',data:{event:'usage',usage:{prompt_tokens:1,completion_tokens:1,total_tokens:2}}});
    finish(id);
  },text==='slow'?2000:20));
 }
 else if(op==='request.cancel') {
  if(refuseCancel.has(params.target_id))return;
  if(active.has(params.target_id)) {
   clearTimeout(active.get(params.target_id));
   setTimeout(()=>finish(params.target_id),50);
  }
  if(id) send({id,type:'result',data:{cancelled:true}});
 }
 else if(op==='decide' && params.state==='hang') active.set(id,null);
 else if(op==='decide') send({id,type:'result',data:{decision:'yes',probability:0.9}});
 else if(op==='realtime.open') send({id,type:'result',data:{status:'ok'}});
 else if(op==='realtime.send') {
   if(JSON.parse(params.data).type==='worker-exit') process.exit(42);
   if(JSON.parse(params.data).type==='burst')
     for(let n=0;n<300;n++) send({id:params.target_id,type:'event',data:JSON.stringify({n})});
   send({id:params.target_id,type:'event',data:JSON.stringify({text:'heard',input:JSON.parse(params.data)})});
   send({id,type:'result',data:{status:'ok'}});
 }
 else if(op==='realtime.close') {
   send({id:params.target_id,type:'done'});
   send({id,type:'result',data:{status:'ok'}});
 }
 else if(op==='shutdown') process.exit(0);
 else send({id,type:'result',data:{status:'ok',...params}});
});
`;

async function fixture(options: Partial<ModelsOptions> = {}) {
  const directory = await realpath(await mkdtemp(join(tmpdir(), 'tylo-models-')));
  const executable = join(directory, 'engine.mjs');
  const path = join(directory, 'fixture.tq');
  await writeFile(executable, fakeEngine);
  await writeFile(path, 'weight');
  const database = new Database(':memory:');
  const models = new Models(database, {
    roots: [directory],
    executable: process.execPath,
    runtimeArguments: [executable],
    startupTimeoutMs: 2000,
    cancelTimeoutMs: 500,
    maxRequests: 2,
    ...options,
  });
  return {
    directory,
    executable,
    path,
    database,
    models,
    async close() {
      await models.close();
      database.close();
      await rm(directory, { recursive: true, force: true });
    },
  };
}

for (const cancelFirst of [true, false]) {
  void test(
    'cancelling the ' +
      (cancelFirst ? 'first' : 'second') +
      ' catalog reader leaves the shared scan running',
    { timeout: 5000 },
    async (t) => {
      const f = await fixture();
      t.after(() => f.close());
      const entered = Promise.withResolvers<void>();
      const release = Promise.withResolvers<void>();
      const inspect = t.mock.method(
        f.models,
        'inspect',
        async (...args: Parameters<Models['inspect']>) => {
          entered.resolve();
          await release.promise;
          args[3]?.throwIfAborted();
          return { config: { model_type: 'fixture' }, tensors: {} };
        },
      );
      const controller = new AbortController();
      const first = f.models.refresh(cancelFirst ? controller.signal : undefined);
      await entered.promise;
      const second = f.models.refresh(cancelFirst ? undefined : controller.signal);
      const rejected = assert.rejects(cancelFirst ? first : second, { name: 'AbortError' });
      controller.abort();
      release.resolve();
      await Promise.all([rejected, cancelFirst ? second : first]);
      assert.equal(inspect.mock.callCount(), 1);
      assert.equal((await f.models.list()).length, 1);
      assert.equal(getEventListeners(controller.signal, 'abort').length, 0);
    },
  );
}

void test('refresh waits through consecutive abandoned scans', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const first = Promise.withResolvers<void>(),
    second = Promise.withResolvers<void>();
  const scope = new RequestLifetime(AbortSignal.abort());
  f.models['refreshJob'] = { pending: first.promise, scope, readers: 0 };
  const live = f.models.refresh();
  f.models['refreshJob'] = { pending: second.promise, scope, readers: 0 };
  first.resolve();
  await delay(0);
  f.models['refreshJob'] = undefined;
  second.resolve();
  await live;
  assert.equal(f.database.connection.prepare('SELECT COUNT(*) AS n FROM models').get()?.n, 1);
});

void test(
  'the last catalog reader cancels a stalled inspection and a new refresh can retry',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const entered = Promise.withResolvers<AbortSignal>();
    const inspect = t.mock.method(f.models, 'inspect', () =>
      Promise.resolve({ config: { model_type: 'fixture' }, tensors: {} }),
    );
    inspect.mock.mockImplementationOnce(async (...args: Parameters<Models['inspect']>) => {
      const signal = args[3]!;
      entered.resolve(signal);
      await once(signal, 'abort');
      signal.throwIfAborted();
      throw new Error('Unreachable');
    });
    const readers = [new AbortController(), new AbortController()];
    const pending = readers.map((c) =>
      assert.rejects(f.models.refresh(c.signal), { name: 'AbortError' }),
    );
    const scan = await entered.promise;
    readers[0]!.abort();
    await pending[0];
    assert.equal(scan.aborted, false);
    readers[1]!.abort();
    await pending[1];
    assert.equal(scan.aborted, true);
    await f.models.refresh();
    assert.equal(inspect.mock.callCount(), 2);
    assert.equal((await f.models.list()).length, 1);
  },
);

void test(
  'cancelling a catalog refresh does not cancel a concurrent manual import',
  { timeout: 5000 },
  async (t) => {
    const host = new NativeHost();
    const f = await fixture({ host, roots: [] });
    t.after(() => f.close());
    const inspection = {
      config: { model_type: 'fixture' },
      tensors: { weight: { shape: [2, 2], nbytes: 4 } },
    };
    const inspect = t.mock.method(host, 'request', () => Promise.resolve(inspection));
    await f.models.register(f.path);
    const other = join(f.directory, 'independent.tq');
    await writeFile(other, 'second');
    await writeFile(f.path, 'changed weight');
    const scanning = Promise.withResolvers<void>();
    const importing = Promise.withResolvers<void>();
    const release = Promise.withResolvers<void>();
    inspect.mock.mockImplementation(async (...args: Parameters<NativeHost['request']>) => {
      if (args[1]?.path === other) importing.resolve();
      else scanning.resolve();
      await release.promise;
      args[4]?.throwIfAborted();
      return inspection;
    });
    const controller = new AbortController();
    const refresh = assert.rejects(f.models.refresh(controller.signal), { name: 'AbortError' });
    await scanning.promise;
    const imported = f.models.register(other);
    await importing.promise;
    controller.abort();
    release.resolve();
    const [, model] = await Promise.all([refresh, imported]);
    assert.equal(model.describe().name, 'independent');
  },
);

for (const action of ['replace', 'delete'] as const) {
  void test(
    'a stale catalog scan cannot undo a concurrent ' + action,
    { timeout: 8000 },
    async (t) => {
      const f = await fixture();
      t.after(() => f.close());
      const model = await f.models.get('fixture');
      await writeFile(f.path, 'old metadata');
      const entered = Promise.withResolvers<void>();
      const resume = Promise.withResolvers<void>();
      t.after(() => resume.resolve());
      t.mock.method(f.models, 'inspect').mock.mockImplementationOnce(async () => {
        entered.resolve();
        await resume.promise;
        return { config: { model_type: 'stale' }, tensors: {} };
      });
      const scan = f.models.refresh();
      await entered.promise;
      try {
        if (action === 'delete')
          await model.delete(((await model.deletion()) as { token: string }).token);
        else {
          await writeFile(f.path, 'updated checkpoint file');
          await f.models.register(f.path, 'new name');
        }
      } finally {
        resume.resolve();
      }
      await scan;
      const list = await f.models.list();
      if (action === 'delete') assert.deepEqual(list, []);
      else {
        assert.equal(list.length, 1);
        assert.equal(list[0]!.name, 'new name');
        assert.equal(list[0]!.bytes, (await stat(f.path)).size);
        assert.equal(list[0]!.summary?.architecture, 'fixture');
      }
    },
  );
}

void test(
  'an import keeps the latest checkpoint when a slower scan publishes first',
  { timeout: 8000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    await f.models.get('fixture');
    await writeFile(f.path, 'old metadata');
    const scanning = Promise.withResolvers<void>();
    const importing = Promise.withResolvers<void>();
    const inspect = t.mock.method(f.models, 'inspect');
    inspect.mock.mockImplementationOnce(async () => {
      scanning.resolve();
      await importing.promise;
      return { config: { model_type: 'stale' }, tensors: {} };
    });
    const scan = f.models.refresh();
    await scanning.promise;
    await writeFile(f.path, 'updated checkpoint file');
    inspect.mock.mockImplementationOnce(async () => {
      importing.resolve();
      await scan;
      return { config: { model_type: 'fixture' }, tensors: {} };
    });
    const model = await f.models.register(f.path, 'new name');
    assert.equal(model.describe().name, 'new name');
    assert.equal(model.describe().bytes, (await stat(f.path)).size);
    assert.equal(model.describe().summary?.architecture, 'fixture');
  },
);

for (const operation of ['load', 'loadPlan', 'analysis'] as const)
  void test(
    'projector replacement during companion resolution invalidates ' + operation,
    async (t) => {
      const f = await fixture();
      t.after(() => f.close());
      const model = await f.models.get('fixture');
      const row = f.database.connection
        .prepare('SELECT record FROM models WHERE id=?')
        .get(model.id);
      assert.ok(typeof row?.record === 'string');
      const record = parseJson<ModelRecord>(row.record);
      assert.ok(record.summary);
      const summary = record.summary;
      t.mock.method(f.models, 'companionArguments', () => {
        model.updateRecord({
          ...record,
          projector: { signature: 'changed', summary },
        });
        return Promise.resolve({ args: [], paths: [] });
      });
      await assert.rejects(model[operation](), { status: 409, code: 'model_changed' });
      assert.notEqual(model.describe().state, 'loaded');
    },
  );

void test(
  'a checkpoint replaced during worker startup cannot become ready',
  { timeout: 8000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const model = await f.models.get('fixture');
    t.mock.method(f.models.policy, 'applyWeightBudget').mock.mockImplementationOnce(async () => {
      await writeFile(f.path, 'replacement during startup');
      await f.models.refresh();
    });
    await assert.rejects(model.load(), { code: 'model_changed' });
    assert.equal(model.describe().bytes, (await stat(f.path)).size);
    await model.load();
    assert.equal(model.describe().state, 'loaded');
  },
);

void test('refresh upgrades a cached Qwen summary without inspecting it again on every scan', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  const db = f.database.connection;
  const row = db.prepare('SELECT record FROM models WHERE id=?').get(model.id) as {
    record: string;
  };
  assert.ok(typeof row?.record === 'string');
  const record = parseJson<ModelRecord>(row.record);
  assert.ok(record.summary);
  record.summary.architecture = 'qwen3_5_text';
  record.summary = withoutYarn(record.summary);
  db.prepare('UPDATE models SET record=? WHERE id=?').run(JSON.stringify(record), model.id);
  const inspect = t.mock.method(f.models, 'inspect', () =>
    Promise.resolve({
      config: {
        model_type: 'qwen3_5_text',
        max_position_embeddings: 8192,
        rope_parameters: {
          full_attention: {
            rope_type: 'yarn',
            original_max_position_embeddings: 8192,
            factor: 2,
          },
        },
      },
      tensors: {},
    }),
  );
  await f.models.refresh();
  assert.equal(model.describe().summary?.yarn?.maximum, 16384);
  await f.models.refresh();
  assert.equal(inspect.mock.callCount(), 1);
});

void test('inspector overload does not mark a checkpoint unreadable and the next registration can retry', async (t) => {
  const host = new NativeHost();
  const f = await fixture({ host, roots: [] });
  t.after(() => f.close());
  const inspect = t.mock.method(host, 'request', () =>
    Promise.resolve({
      config: { model_type: 'fixture' },
      tensors: { weight: { shape: [2, 2], nbytes: 4 } },
    }),
  );
  inspect.mock.mockImplementationOnce(() =>
    Promise.reject(new ServerError(429, 'inspection_busy', 'Try again')),
  );
  await assert.rejects(f.models.register(f.path), { status: 429, code: 'inspection_busy' });
  assert.equal((await f.models.list()).length, 0);
  const model = await f.models.register(f.path);
  assert.ok(model.describe().summary);
  inspect.mock.mockImplementationOnce(() =>
    Promise.reject(new ServerError(504, 'runtime_timeout', 'Timed out')),
  );
  await assert.rejects(model.analysis(), { status: 504, code: 'runtime_timeout' });
  assert.ok(model.describe().summary);
});

async function useCudaPlanner(f: Awaited<ReturnType<typeof fixture>>) {
  if (process.platform !== 'darwin') return;
  const cudaExecutable = join(f.directory, 'cuda-node');
  await symlink(process.execPath, cudaExecutable);
  f.models.options.executable = cudaExecutable;
}

const params = (content: string) => ({
  input: { messages: [{ role: 'user', content }] },
  stream: true,
});

void test('native frames support concurrent requests and UTF-8 split inside a character', async () => {
  const f = await fixture();
  const engine = new Engine({
    command: process.execPath,
    args: [f.executable],
    startupTimeoutMs: 2000,
  });
  try {
    const a: string[] = [],
      b: string[] = [];
    await Promise.all([
      (async () => {
        for await (const event of engine.stream('generate', params('你好')))
          if (event.event === 'delta') a.push((event.delta as { content: string }).content);
      })(),
      (async () => {
        for await (const event of engine.stream('generate', params('second')))
          if (event.event === 'delta') b.push((event.delta as { content: string }).content);
      })(),
    ]);
    assert.deepEqual(a, ['你好']);
    assert.deepEqual(b, ['second']);
    assert.equal((await engine.request('status')).active, 0);
  } finally {
    await engine.close();
    await f.close();
  }
});

void test('a burst of deltas drains in order without overflowing a responsive consumer', async () => {
  const f = await fixture();
  const engine = new Engine({
    command: process.execPath,
    args: [f.executable],
    maxPendingEvents: 32,
  });
  try {
    let count = 0;
    for await (const event of engine.stream('generate', params('burst')))
      assert.equal(event.index, count++);
    assert.equal(count, 512);
    assert.equal((await engine.request('status')).active, 0);
  } finally {
    await engine.close();
    await f.close();
  }
});

void test(
  'requests cancelled before dispatch never reach a starting worker',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const engine = new Engine({ command: process.execPath, args: [f.executable] });
    t.after(() => engine.close());
    const start = engine.start.bind(engine);
    const ready = Promise.withResolvers<void>();
    const gate = t.mock.method(engine, 'start', async () => {
      await start();
      await ready.promise;
    });
    const controller = new AbortController();
    const prompts = engine.stream('generate', params('crash'), controller.signal);
    const normal = engine.request('health');
    const cancelled = Promise.all([
      assert.rejects(prompts.next(), { name: 'AbortError' }),
      assert.rejects(engine.request('decide', {}, 1000, controller.signal), { name: 'AbortError' }),
    ]);
    assert.equal(gate.mock.callCount(), 3);
    controller.abort();
    try {
      await Promise.race([
        cancelled,
        delay(500, undefined, { ref: false }).then(() => assert.fail('stalled cancellation')),
      ]);
    } finally {
      ready.resolve();
      await Promise.allSettled([normal, cancelled]);
    }
    assert.equal((await normal).status, 'ok');
    assert.equal((await engine.request('status')).active, 0);
  },
);

void test('an abandoned engine stream stops the worker even if its consumer never pulls again', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const engine = new Engine({ command: process.execPath, args: [f.executable] });
  t.after(() => engine.close());
  const controller = new AbortController();
  const events = engine.stream('generate', params('slow'), controller.signal);
  await events.next();
  assert.equal((await engine.request('status')).active, 1);
  controller.abort();
  for (let i = 0; i < 50 && (await engine.request('status')).active !== 0; i++) await delay(10);
  assert.equal((await engine.request('status')).active, 0);
  await assert.rejects(events.next(), { code: 'cancelled', status: 499 });
});

void test('closing a generation waits for engine cancellation acknowledgement', async () => {
  const f = await fixture();
  const engine = new Engine({
    command: process.execPath,
    args: [f.executable],
    cancelTimeoutMs: 500,
  });
  try {
    const output = engine.stream('generate', params('slow'));
    assert.equal(((await output.next()).value as GenerationEvent | undefined)?.event, 'delta');
    const start = Date.now();
    await output.return(undefined);
    assert.ok(Date.now() - start >= 40);
    assert.equal((await engine.request('status')).active, 0);
  } finally {
    await engine.close();
    await f.close();
  }
});

void test('an engine that ignores cancellation is gone before the generation releases control', async () => {
  const f = await fixture(),
    engine = new Engine({ command: process.execPath, args: [f.executable], cancelTimeoutMs: 40 });
  try {
    const events = engine.stream('generate', params('uncancellable'));
    await events.next();
    const pid = engine.pid!;
    await events.return(undefined);
    assert.throws(() => process.kill(pid, 0), { code: 'ESRCH' });
  } finally {
    await engine.close();
    await f.close();
  }
});

void test('protocol failure and process exit reject active streams', async () => {
  const f = await fixture();
  try {
    for (const text of ['badjson', 'crash']) {
      const engine = new Engine({
        command: process.execPath,
        args: [f.executable],
        cancelTimeoutMs: 100,
      });
      await assert.rejects(
        async () => {
          for await (const _ of engine.stream('generate', params(text))) {
            // Drain partial events until the expected stream failure.
          }
        },
        (error: unknown) =>
          typeof error === 'object' &&
          error !== null &&
          'code' in error &&
          ['runtime_protocol', 'runtime_exited', 'runtime_eof'].includes(String(error.code)),
      );
      await engine.close();
      assert.equal(engine.alive, false);
    }
  } finally {
    await f.close();
  }
});

void test('completed, rejected and cancelled scopes release parent listeners and model slots', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  const parent = new AbortController();
  const count = () => getEventListeners(parent.signal, 'abort').length;
  for (const outcome of ['success', 'invalid', 'cancel']) {
    const client = new AbortController();
    {
      using scope = model.generationScope(parent.signal, client.signal);
      const output = scope.generate(
        outcome === 'invalid'
          ? []
          : [{ role: 'user', content: outcome === 'cancel' ? 'slow' : 'hello' }],
        {},
      );
      if (outcome === 'cancel') {
        await output.next();
        client.abort();
        await assert.rejects(output.next(), { code: 'cancelled' });
      } else if (outcome === 'invalid') {
        await assert.rejects(output.next(), { code: 'empty_messages' });
      } else {
        await Array.fromAsync(output);
        assert.equal(count(), 1);
      }
    }
    assert.equal(count(), 0);
    assert.equal(getEventListeners(client.signal, 'abort').length, 0);
    assert.equal(model.describe().activeRequests, 0);
  }
});

void test(
  'a stalled consumer releases its model slot on queue overflow without aborting siblings',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const model = await f.models.get('fixture');
    using scope = model.generationScope();
    const parked = scope.generate([{ role: 'user', content: 'flood' }], {});
    assert.equal(((await parked.next()).value as GenerationEvent | undefined)?.delta?.content, 'x');
    const ask = (content: string) => Array.fromAsync(model.generate([{ role: 'user', content }]));
    const sibling = await ask('sibling');
    assert.equal(sibling[0]?.delta?.content, 'sibling');
    for (let i = 0; i < 100 && model.describe().activeRequests; ++i) await delay(10);
    assert.equal(model.describe().activeRequests, 0);
    assert.equal(
      (scope.signal.reason as { code?: string } | undefined)?.code,
      'runtime_backpressure',
    );
    await assert.rejects(parked.next(), { code: 'runtime_backpressure' });
    assert.equal((await ask('retry'))[0]?.delta?.content, 'retry');
    assert.equal(model.describe().state, 'loaded');
  },
);

void test('polls racing unload see the lifecycle change without runtime errors or stale capabilities', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  await model.load();
  const status = model.status();
  const health = model.capabilities();
  const unload = model.unload();
  const [snapshot, capabilities] = await Promise.all([status, health, unload]);
  assert.ok(['unloading', 'unloaded'].includes(snapshot.state));
  assert.equal(snapshot.runtime, undefined);
  assert.deepEqual(capabilities, { loaded: false });
  await model.load();
  assert.equal((await model.status()).state, 'loaded');
  assert.equal((await model.capabilities()).status, 'ok');
  const cancelled = AbortSignal.abort();
  await assert.rejects(model.status(cancelled), { name: 'AbortError' });
  await assert.rejects(model.capabilities(cancelled), { name: 'AbortError' });
});

void test(
  'worker exit retires a paused stream and leaves the replacement usable',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const model = await f.models.get('fixture');
    const ask = (content: string) => model.generate([{ role: 'user', content }]);
    const parked = ask('slow');
    await parked.next();
    await assert.rejects(ask('crash').next(), /exited|closed/);
    for (let i = 0; i < 40 && model.describe().activeRequests; i++) await delay(10);
    assert.equal(model.describe().activeRequests, 0);
    assert.equal(model.describe().state, 'failed');
    const next = await Array.fromAsync(ask('reloaded'));
    assert.equal(next[0]?.delta?.content, 'reloaded');
    await assert.rejects(parked.next(), /exited|closed/);
    assert.equal(model.describe().state, 'loaded');
    await model.unload();
  },
);

void test('model defaults govern generation until explicitly overridden', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  f.models.configure({ defaults: { draftEnabled: false } });
  const model = await f.models.get('fixture');
  const stream = t.mock.method(Engine.prototype, 'stream');
  const request = () =>
    Array.fromAsync(model.generate([{ role: 'user', content: 'test' }], { enableMtp: true }));
  await request();
  assert.equal(model.describe().settings.draftEnabled, false);
  const sampling = stream.mock.calls.at(-1)!.arguments[1].sampling as SamplingSettings;
  assert.equal(sampling.enable_mtp, false);
  await model.configure({ draftEnabled: true });
  await request();
  assert.equal(
    (stream.mock.calls.at(-1)!.arguments[1].sampling as SamplingSettings).enable_mtp,
    true,
  );
});

void test('invalid worker sizing cannot evict an active model or become a saved load profile', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  await model.load({ prefillChunkSize: 8192 });
  const close = t.mock.method(Engine.prototype, 'close');
  for (const options of [{ prefillChunkSize: 8193 }, { deviceIds: ['0', '0'] }]) {
    const error = { status: 400, code: 'invalid_model_setting' };
    await assert.rejects(model.configure(options), error);
    await assert.rejects(model.loadPlan(options), error);
    assert.throws(() => f.models.configure({ defaults: options }), error);
    assert.equal(model.describe().state, 'loaded');
    assert.equal(f.models.settings(model.id).prefillChunkSize, 8192);
  }
  assert.equal(close.mock.callCount(), 0);
});

void test('empty device selection preserves CUDA visibility and explicit IDs override it', async (t) => {
  const f = await fixture({ runtimeEnvironment: { CUDA_VISIBLE_DEVICES: '2' } });
  t.after(() => f.close());
  await writeFile(
    f.executable,
    fakeEngine.replace('active:active.size', 'devices:process.env.CUDA_VISIBLE_DEVICES'),
  );
  const model = await f.models.get('fixture');
  await model.load({ deviceIds: [] });
  assert.equal((await model.status()).runtime?.devices, '2');
  await model.unload();
  await model.load({ deviceIds: ['1', '0'] });
  assert.equal((await model.status()).runtime?.devices, '1,0');
});

void test('Models reuses object identities and getting a model does not load it', async () => {
  const f = await fixture();
  try {
    const list = await f.models.list();
    assert.equal(list.length, 1);
    const model = await f.models.get(itemAt(list, 0).id);
    await f.models.setAlias('chat', model.id);
    const [a, b] = await Promise.all([f.models.get('chat'), f.models.get(model.id)]);
    assert.equal(a, b);
    assert.equal(a, model);
    assert.equal(model.describe().state, 'unloaded');
    assert.equal(f.models.resources().loadedModels, 0);
    await assert.rejects(f.models.get('missing'), /Unknown model/);
  } finally {
    await f.close();
  }
});

void test('global model budgets become real native reservations and global changes require an idle unloaded set', async () => {
  const f = await fixture();
  try {
    f.models.configure({
      maxModels: 2,
      maxRequests: 2,
      memoryBudgetBytes: 1024,
      defaults: { contextSize: 2048 },
    });
    const model = await f.models.get('fixture');
    assert.equal(model.describe().settings.contextSize, 2048);
    await model.load();
    assert.equal(f.models.resources().reservedMemoryBytes, 512);
    assert.throws(() => f.models.configure({ maxRequests: 1 }), { code: 'models_busy' });
    await model.unload();
    assert.equal(f.models.resources().reservedMemoryBytes, 0);
    await model.configure({ contextSize: 4096 });
    assert.equal(model.describe().settings.contextSize, 4096);
    await model.configure({});
    assert.equal(model.describe().settings.contextSize, 2048);
  } finally {
    await f.close();
  }
});

void test('directory discovery persists roots without inventing directory identities', async () => {
  const f = await fixture();
  try {
    const discovered = await f.models.discover(f.directory);
    assert.equal(discovered.length, 1);
    assert.equal(itemAt(discovered, 0).name, 'fixture');
    const second = new Models(f.database, { roots: [] });
    try {
      assert.equal((await second.list()).length, 1);
    } finally {
      await second.close();
    }
  } finally {
    await f.close();
  }
});

void test('discovery keeps independent checkpoints beside safetensors even during a partial download', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const folder = join(f.directory, 'mixed');
  await mkdir(folder);
  await writeFile(join(folder, 'config.json'), '{}');
  await writeFile(join(folder, 'tokenizer.gguf'), 'vocab');
  await writeFile(join(folder, 'weights.safetensors.index.json'), '{}');
  await writeFile(join(folder, 'other.gguf'), 'other');
  assert.deepEqual(
    (await f.models.discover(folder)).map((m) => m.name),
    ['other'],
  );
  await writeFile(join(folder, 'weights.safetensors'), 'weights');
  await writeFile(join(folder, 'incomplete-00001-of-00002.gguf'), 'incomplete');
  const models = await f.models.list({ refresh: true });
  assert.deepEqual(
    models.map((m) => m.name),
    ['fixture', 'mixed', 'other'],
  );
  assert.equal(itemAt(models, 1).bytes, 2 + 5 + 2 + 7);
  const model = await f.models.get('mixed');
  const files = (await model.files()) as { path: string; bytes: number }[];
  assert.equal(
    files.reduce((sum, file) => sum + file.bytes, 0),
    model.describe().bytes,
  );
  assert.ok(files.some((file) => file.path.endsWith('tokenizer.gguf')));
  assert.equal(
    files.some((file) => file.path.endsWith('other.gguf')),
    false,
  );
});

void test('discovery preserves versioned directory names and explicit aliases on refresh', async (t) => {
  const f = await fixture({ roots: [] });
  t.after(() => f.close());
  for (const name of ['Example3.5-Base', 'Example3.8-Base']) {
    const folder = join(f.directory, name);
    await mkdir(folder);
    await writeFile(join(folder, 'config.json'), '{}');
    await writeFile(join(folder, 'weights.safetensors'), 'weights');
  }
  await f.models.discover(f.directory);
  const names = (await f.models.list())
    .filter((m) => m.format === 'safetensors')
    .map((m) => m.name);
  assert.deepEqual(names.sort(), ['Example3.5-Base', 'Example3.8-Base']);
  const renamed = await f.models.register(join(f.directory, 'Example3.8-Base'), 'Preferred');
  await f.models.refresh();
  assert.equal((await f.models.get('Preferred')).id, renamed.id);
});

void test('importing a mixed folder registers complete checkpoints while a sibling shard is missing', async (t) => {
  const f = await fixture({ roots: [] });
  t.after(() => f.close());
  const first = join(f.directory, 'Example-00001-of-00002.gguf');
  const last = join(f.directory, 'Example-00002-of-00002.gguf');
  await writeFile(first, 'first');
  const found = await f.models.discover(f.directory);
  assert.deepEqual(
    found.map((model) => model.name),
    ['fixture'],
  );
  await assert.rejects(f.models.register(first), { code: 'model_shard_missing' });
  await writeFile(last, 'last');
  await f.models.refresh();
  assert.equal((await f.models.get('Example')).describe().bytes, 9);
});

void test('refresh forgets missing directories, their models and aliases, and missing individual files', async (t) => {
  const f = await fixture({ roots: [] });
  t.after(() => f.close());
  const folder = join(f.directory, 'imported');
  await mkdir(folder);
  await writeFile(join(folder, 'local.tq'), 'local');
  await f.models.discover(folder);
  const local = await f.models.get('local');
  await f.models.setAlias('favorite', local.id);
  await f.models.saveProfile({ name: 'test', modelId: local.id, options: {} });
  const single = await f.models.register(f.path);
  await rm(folder, { recursive: true });
  await f.models.refresh();
  assert.deepEqual(f.database.getSetting('modelRoots', null), []);
  assert.deepEqual(f.models.options.roots, []);
  assert.deepEqual(f.models.aliases(), []);
  assert.deepEqual(f.models.profiles(), []);
  assert.equal(local.describe().state, 'deleted');
  assert.deepEqual(
    (await f.models.list()).map((item) => item.id),
    [single.id],
  );
  await rm(f.path);
  await f.models.refresh();
  assert.deepEqual(await f.models.list(), []);
});

void test('a temporarily unavailable volume retains the model root, aliases and profiles', async (t) => {
  const f = await fixture({ roots: [] });
  t.after(() => f.close());
  const drive = join(f.directory, 'volume');
  const detached = join(f.directory, 'detached');
  const folder = join(drive, 'checkpoints');
  await mkdir(folder, { recursive: true });
  await writeFile(join(folder, 'portable.tq'), 'weights');
  await f.models.discover(folder);
  const local = await f.models.get('portable');
  await f.models.setAlias('favorite', local.id);
  await f.models.saveProfile({ name: 'test', modelId: local.id, options: {} });
  await rename(drive, detached);
  const reopened = new Models(f.database, { ...f.models.options, roots: [] });
  try {
    await reopened.refresh();
    assert.equal((await reopened.get('favorite')).id, local.id);
    assert.equal(reopened.profiles()[0]?.modelId, local.id);
    assert.equal(reopened.options.roots.length, 1);
    await assert.rejects((await reopened.get('favorite')).load(), { code: 'model_file_missing' });
    await rename(detached, drive);
    await reopened.refresh();
    const restored = await reopened.get('favorite');
    await restored.load();
    assert.equal(restored.describe().state, 'loaded');
  } finally {
    await reopened.close();
  }
});

void test('refresh skips incomplete downloads and waits for loaded models to unload before pruning', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  await writeFile(join(f.directory, 'Incomplete-00001-of-00002.gguf'), 'first');
  const model = await f.models.get('fixture');
  await model.load();
  await rm(f.path);
  await f.models.refresh();
  assert.equal((await f.models.get(model.id)).describe().state, 'loaded');
  await model.unload();
  await f.models.refresh();
  await assert.rejects(f.models.get(model.id), { code: 'model_not_found' });
});

void test('an imported split model requires every shard before starting a worker', async (t) => {
  const f = await fixture({ roots: [] });
  t.after(() => f.close());
  const first = join(f.directory, 'Split-00001-of-00002.gguf');
  const second = join(f.directory, 'Split-00002-of-00002.gguf');
  await writeFile(first, 'first');
  await writeFile(second, 'second');
  const model = await f.models.register(first);
  await rm(second);
  await f.models.refresh();
  await assert.rejects(model.load(), { code: 'model_shard_missing' });
  assert.equal(model.describe().state, 'unloaded');
  await writeFile(second, 'second');
  await model.load();
  assert.equal(model.describe().state, 'loaded');
});

void test('registering any GGUF shard imports one complete checkpoint without a shard suffix', async (t) => {
  const f = await fixture();
  try {
    const first = join(f.directory, 'Sample-Q4_K_M-00001-of-00002.gguf');
    const second = join(f.directory, 'Sample-Q4_K_M-00002-of-00002.gguf');
    await writeFile(first, 'first');
    await writeFile(second, 'second');
    const selectedSecond = await f.models.register(second);
    const selectedFirst = await f.models.register(first);
    assert.equal(selectedSecond.id, selectedFirst.id);
    assert.equal(selectedFirst.describe().name, 'Sample-Q4_K_M');
    assert.equal(selectedFirst.describe().bytes, 11);
    assert.deepEqual(
      (await f.models.files(second)).map((file) => file.path),
      [first, second],
    );
    const files = await f.models.files(f.directory);
    assert.deepEqual(
      files.filter((file) => file.path.endsWith('.gguf')).map((file) => file.path),
      [first, second],
    );
    const discovered = (await f.models.discover(f.directory)).filter(
      (model) => model.format === 'gguf',
    );
    assert.equal(discovered.length, 1);
    assert.equal(itemAt(discovered, 0).id, selectedFirst.id);
    const reads = t.mock.method(f.models, 'inspect');
    const custom = await f.models.register(second, 'Custom model name');
    assert.equal(custom.describe().name, 'Custom model name');
    assert.equal(reads.mock.callCount(), 0);
  } finally {
    await f.close();
  }
});

void test('raw GGUF parts register and refresh as one checkpoint, including unpadded numbers', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  for (let i = 1; i <= 10; ++i)
    await writeFile(join(f.directory, 'Example.gguf.part-' + i + '-of-10'), 'gg');
  const last = await f.models.register(join(f.directory, 'Example.gguf.part-10-of-10'));
  const discovered = (await f.models.discover(f.directory)).filter(
    (model) => model.format === 'gguf',
  );
  assert.equal(discovered.length, 1);
  assert.equal(itemAt(discovered, 0).id, last.id);
  assert.equal(last.describe().name, 'Example');
  assert.equal(last.describe().bytes, 20);
  assert.equal(last.describe().gguf?.shards, 10);
  const inspect = t.mock.method(f.models, 'inspect');
  await writeFile(join(f.directory, 'Example.gguf.part-7-of-10'), 'longer');
  await f.models.refresh();
  assert.equal(inspect.mock.callCount(), 1);
  assert.equal(last.describe().bytes, 24);
  await rm(join(f.directory, 'Example.gguf.part-5-of-10'));
  await assert.rejects(f.models.register(join(f.directory, 'Example.gguf.part-1-of-10')), {
    code: 'model_shard_missing',
  });
});

void test('registering a later GGUF shard rejects a missing first shard', async () => {
  const f = await fixture();
  try {
    const path = join(f.directory, 'Incomplete-00002-of-00002.gguf');
    await writeFile(path, 'second');
    await assert.rejects(f.models.register(path), { code: 'model_shard_missing' });
    assert.equal((await f.models.list()).filter((model) => model.format === 'gguf').length, 0);
  } finally {
    await f.close();
  }
});

void test(
  'a failed load progress subscriber does not kill the worker or silence other observers',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const model = await f.models.get('fixture');
    const stop = new AbortController();
    const progress: number[] = [];
    model.observeLoadProgress(() => {
      throw new Error('observer already disposed');
    }, stop.signal);
    model.observeLoadProgress((value) => progress.push(value.completed), stop.signal);
    await model.load();
    stop.abort();
    assert.deepEqual(progress, [1]);
    assert.equal(model.describe().state, 'loaded');
  },
);

void test(
  'a log storage error cannot crash the service while a worker is writing diagnostics',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const model = await f.models.get('fixture');
    await writeFile(
      f.executable,
      fakeEngine.replace(
        'const text = params.input.messages.at(-1).content;',
        "const text = params.input.messages.at(-1).content; process.stderr.write('worker message');",
      ),
    );
    f.database.connection.exec(`CREATE TEMP TRIGGER busy BEFORE INSERT ON model_logs
      BEGIN SELECT RAISE(ABORT,'log write unavailable'); END`);
    const generate = () => Array.fromAsync(model.generate([{ role: 'user', content: 'hello' }]));
    assert.ok((await generate()).some((item) => item.event === 'complete'));
    assert.equal(model.describe().state, 'loaded');
    f.database.connection.exec('DROP TRIGGER busy');
    await generate();
    assert.ok(f.models.logs(model.id).some((log) => log.message.includes('worker message')));
  },
);

void test('Model generates tool events and preserves independent concurrent inputs', async () => {
  const f = await fixture();
  try {
    const model = await f.models.get('fixture');
    const results = await Promise.all(
      ['tool', '你好'].map(async (content) => {
        const events: GenerationEvent[] = [];
        for await (const event of model.generate([{ role: 'user', content }])) events.push(event);
        return events;
      }),
    );
    assert.equal(results[0]?.[0]?.delta?.tool_calls?.[0]?.function?.name, 'weather');
    assert.equal(results[1]?.[0]?.delta?.content, '你好');
    assert.equal(model.describe().activeRequests, 0);
    assert.equal(f.models.metrics().length, 2);
    await model.unload();
    assert.equal(f.models.resources().loadedModels, 0);
  } finally {
    await f.close();
  }
});

void test('forced unload while awaiting input acknowledgement cancels the old generation', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  const entered = Promise.withResolvers<void>();
  const resume = Promise.withResolvers<void>();
  const output = model.generate([{ role: 'user', content: 'first' }], {}, async () => {
    entered.resolve();
    await resume.promise;
  });
  const pending = assert.rejects(output.next(), { code: 'cancelled', status: 499 });
  await entered.promise;
  await model.unload({ force: true });
  try {
    await Promise.race([
      pending,
      delay(1000, undefined, { ref: false }).then(() => assert.fail('stalled request')),
    ]);
  } finally {
    resume.resolve();
  }
  assert.equal(model.describe().activeRequests, 0);
  assert.equal(model.describe().state, 'unloaded');
  const next = await Array.fromAsync(model.generate([{ role: 'user', content: 'next' }]));
  assert.equal(next[0]?.delta?.content, 'next');
});

void test('aborted model requests remain tracked until engine cleanup without rejecting new work', async () => {
  const f = await fixture({ maxRequests: 1 });
  try {
    const model = await f.models.get('fixture');
    const controller = new AbortController();
    const output = model.generate([{ role: 'user', content: 'slow' }], {
      signal: controller.signal,
    });
    await output.next();
    controller.abort();
    assert.equal(model.describe().activeRequests, 1);
    const next = model.generate([{ role: 'user', content: 'next' }]);
    assert.equal(
      ((await next.next()).value as GenerationEvent | undefined)?.delta?.content,
      'next',
    );
    assert.equal(model.describe().activeRequests, 2);
    for await (const _ of next) {
      /* Drain the independent request. */
    }
    await assert.rejects(output.next(), /cancelled/);
    assert.equal(model.describe().activeRequests, 0);
    assert.equal(
      (await model.status()).runtime &&
        ((await model.status()).runtime as { active: number }).active,
      0,
    );
  } finally {
    await f.close();
  }
});

const queuedEngine = String.raw`
import readline from 'node:readline';
if (process.argv.includes('--inspect-model-json')) {
  console.log(JSON.stringify({config:{model_type:'fixture'},tensors:{}}));
  process.exit(0);
}
const name = process.argv[process.argv.indexOf('--model-name') + 1];
const limit = Number(process.argv[process.argv.indexOf('--continuous-batching') + 1]);
const active = new Map(), waiting = new Map();
const send = value => process.stdout.write(JSON.stringify(value)+'\n');
function finish(id) {
 clearTimeout(active.get(id));
 active.delete(id); waiting.delete(id); send({id,type:'done'}); pump();
}
function pump() {
 while(active.size < limit && waiting.size) {
  const [id,text] = waiting.entries().next().value;
  waiting.delete(id); active.set(id,null);
  send({id,type:'event',data:{event:'delta',delta:{content:text}}});
  if(text !== 'hold') active.set(id,setTimeout(()=>{
   send({id,type:'event',data:{event:'complete',finish_reason:'stop'}}); finish(id);
  },20));
 }
}
send({type:'ready'});
readline.createInterface({input:process.stdin}).on('line',line=>{
 const {id,op,params={}}=JSON.parse(line);
 if(op==='health') send({id,type:'result',data:{status:'ok',model:name,model_type:'fixture'}});
 else if(op==='status') send({id,type:'result',data:{active:active.size,queued:waiting.size,limit}});
 else if(op==='generate') {waiting.set(id,params.input.messages.at(-1).content); pump();}
 else if(op==='request.cancel') {
  const target=params.target_id;
  if(active.has(target)) {clearTimeout(active.get(target));setTimeout(()=>finish(target),50);}
  else if(waiting.has(target)) finish(target);
  if(id) send({id,type:'result',data:{cancelled:true}});
 } else if(op==='shutdown') process.exit(0);
});
`;

void test('requests above the execution limit reach the native queue and resume after cleanup', async (t) => {
  const f = await fixture({ maxRequests: 4 });
  t.after(() => f.close());
  await writeFile(f.executable, queuedEngine);
  const model = await f.models.get('fixture');
  await model.load({ maxConcurrentRequests: 1 });
  const first = model.generate([{ role: 'user', content: 'hold' }]);
  await first.next();
  const second = model.generate([{ role: 'user', content: 'next' }]);
  let emitted = false;
  const pending = second.next().then((value) => {
    emitted = true;
    return value;
  });
  for (let i = 0; i < 100 && (await model.status()).runtime?.queued !== 1; i++) await delay(10);
  assert.equal((await model.status()).runtime?.queued, 1);
  assert.equal((await model.status()).runtime?.limit, 1);
  assert.equal(emitted, false);
  const retiring = first.return(undefined);
  assert.equal(model.describe().activeRequests, 2);
  await retiring;
  assert.equal(((await pending).value as GenerationEvent | undefined)?.delta?.content, 'next');
  for await (const _ of second) {
    /* Drain completion. */
  }
  assert.equal(model.describe().activeRequests, 0);
});

void test(
  'aborting a paused consumer frees a worker slot without another read',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture({ maxRequests: 1 });
    t.after(() => f.close());
    await writeFile(f.executable, queuedEngine);
    const model = await f.models.get('fixture');
    await model.load({ maxConcurrentRequests: 1 });
    const controller = new AbortController();
    const first = model.generate([{ role: 'user', content: 'hold' }], {
      signal: controller.signal,
    });
    await first.next();
    const next = Array.fromAsync(model.generate([{ role: 'user', content: 'next' }]));
    for (let i = 0; i < 100 && (await model.status()).runtime?.queued !== 1; i++) await delay(10);
    assert.equal((await model.status()).runtime?.queued, 1);
    controller.abort();
    try {
      const resumed = await Promise.race([next, delay(1000, null, { ref: false })]);
      assert.equal(resumed?.[0]?.delta?.content, 'next');
      assert.equal((await model.status()).runtime?.active, 0);
      assert.equal(model.describe().activeRequests, 0);
      await model.unload();
      assert.equal(model.describe().state, 'unloaded');
    } finally {
      await assert.rejects(first.next(), { code: 'cancelled' });
      await next;
    }
    assert.equal(model.describe().activeRequests, 0);
  },
);

void test(
  'cancelling queued and paused work preserves the other streams',
  { timeout: 8000 },
  async (t) => {
    const f = await fixture({ maxRequests: 2 });
    t.after(() => f.close());
    await writeFile(f.executable, queuedEngine);
    const model = await f.models.get('fixture');
    await model.load({ maxConcurrentRequests: 2 });
    const run = (content: string, signal?: AbortSignal) =>
      model.generate([{ role: 'user', content }], { signal });
    for (const order of [
      [0, 2, 1],
      [2, 1, 0],
    ]) {
      const controls = Array.from({ length: 3 }, () => new AbortController());
      const paused = controls.slice(0, 2).map((c) => run('hold', c.signal));
      await Promise.all(paused.map((stream) => stream.next()));
      const queued = assert.rejects(run('hold', controls[2]!.signal).next(), { code: 'cancelled' });
      const names = ['alpha', 'beta', 'gamma'];
      const incoming = names.map((name) => Array.fromAsync(run(name)));
      for (let i = 0; i < 100 && (await model.status()).runtime?.queued !== 4; i++) await delay(10);
      assert.equal((await model.status()).runtime?.queued, 4);
      for (const index of order) controls[index]!.abort();
      await queued;
      const results = await Promise.all(incoming);
      assert.deepEqual(
        results.map((events) => events.map((e) => e.event)),
        names.map(() => ['delta', 'complete']),
      );
      assert.deepEqual(
        results.map((events) => events[0]?.delta?.content),
        names,
      );
      await Promise.all(
        paused.map((stream) => assert.rejects(stream.next(), { code: 'cancelled' })),
      );
      assert.equal(model.describe().activeRequests, 0);
      const status = (await model.status()).runtime;
      assert.equal(status?.active, 0);
      assert.equal(status?.queued, 0);
    }
  },
);

void test('queued requests can be cancelled and forced unload cancels all outstanding work', async (t) => {
  const f = await fixture({ maxRequests: 1 });
  t.after(() => f.close());
  await writeFile(f.executable, queuedEngine);
  const model = await f.models.get('fixture');
  const first = model.generate([{ role: 'user', content: 'hold' }]);
  await first.next();
  const controller = new AbortController();
  const second = model.generate([{ role: 'user', content: 'cancelled' }], {
    signal: controller.signal,
  });
  const cancelled = assert.rejects(second.next(), /cancelled/);
  for (let i = 0; i < 100 && (await model.status()).runtime?.queued !== 1; i++) await delay(10);
  assert.equal((await model.status()).runtime?.queued, 1);
  controller.abort();
  await cancelled;
  assert.equal((await model.status()).runtime?.active, 1);
  assert.equal((await model.status()).runtime?.queued, 0);
  const third = model.generate([{ role: 'user', content: 'unloaded' }]);
  const unloading = assert.rejects(third.next(), { code: 'cancelled', status: 499 });
  for (let i = 0; i < 100 && (await model.status()).runtime?.queued !== 1; i++) await delay(10);
  assert.equal((await model.status()).runtime?.queued, 1);
  await model.unload({ force: true });
  await unloading;
  await first.return(undefined);
  assert.equal(model.describe().activeRequests, 0);
  assert.equal(model.describe().state, 'unloaded');
});

for (const action of ['unload', 'close'] as const) {
  void test(
    action + ' cancels a pending model inspection before it starts a worker',
    { timeout: 5000 },
    async (t) => {
      const host = new NativeHost();
      const f = await fixture({ host, roots: [] });
      t.after(() => f.close());
      const entered = Promise.withResolvers<AbortSignal | undefined>();
      const release = Promise.withResolvers<void>();
      const inspect = t.mock.method(host, 'request', () =>
        Promise.resolve({
          config: { model_type: 'fixture' },
          tensors: { weight: { shape: [2, 2], nbytes: 4 } },
        }),
      );
      const model = await f.models.register(f.path);
      const reserve = t.mock.method(f.models, 'reserve');
      inspect.mock.mockImplementationOnce(async (...args: Parameters<NativeHost['request']>) => {
        const signal = args[4];
        entered.resolve(signal);
        await new Promise<void>((resolve) => {
          signal?.addEventListener(
            'abort',
            () => {
              resolve();
            },
            { once: true },
          );
          void release.promise.then(resolve);
        });
        signal?.throwIfAborted();
        throw new Error('Inspection was not cancelled');
      });
      if (action === 'close') await writeFile(f.path, 'changed weight');
      const started =
        action === 'close' ? f.models.refresh() : model.load({ automaticContext: true });
      const result = started.catch((error: unknown) => error);
      const signal = await entered.promise;
      const stopped = action === 'close' ? f.models.close() : model.unload({ force: true });
      release.resolve();
      await stopped;
      assert.equal(signal?.aborted, true);
      assert.equal(await result, signal?.reason);
      assert.equal(reserve.mock.callCount(), 0);
      assert.equal(model.describe().state, 'unloaded');
    },
  );
}

for (const step of ['profile', 'hardware'] as const) {
  void test(
    'unload does not wait for a stalled ' + step + ' probe',
    { timeout: 5000 },
    async (t) => {
      const entered = Promise.withResolvers<void>();
      const probe = Promise.withResolvers<never>();
      const f = await fixture({
        [step]: async () => {
          entered.resolve();
          return probe.promise;
        },
      });
      t.after(() => f.close());
      const model = await f.models.get('fixture');
      const started = model.load({ automaticContext: true }).catch((error: unknown) => error);
      await entered.promise;
      const stop = model.unload({ force: true });
      const stopped = await Promise.race([stop.then(() => true), delay(200, false)]);
      probe.reject(new Error('Probe returned late'));
      await stop;
      assert.equal(stopped, true);
      assert.equal(((await started) as { code?: string }).code, 'model_busy');
      assert.equal(model.describe().state, 'unloaded');
      assert.equal(f.models.resources().loadedModels, 0);
    },
  );
}

void test('abandoning one request during cold load keeps the other load waiter alive', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  const entered = Promise.withResolvers<void>();
  const release = Promise.withResolvers<void>();
  const original = f.models.companionArguments.bind(f.models);
  t.mock.method(f.models, 'companionArguments', async (...args: Parameters<typeof original>) => {
    entered.resolve();
    await release.promise;
    return original(...args);
  });
  const keep = model.load();
  await entered.promise;
  const controller = new AbortController();
  const output = model.generate([{ role: 'user', content: 'hello' }], {
    signal: controller.signal,
  });
  const stopped = Promise.all([
    assert.rejects(output.next(), { name: 'AbortError' }),
    assert.rejects(model.decide({}, { signal: controller.signal }), { name: 'AbortError' }),
  ]);
  await delay(0);
  controller.abort();
  await delay(0);
  const busy = model.describe().activeRequests;
  release.resolve();
  await Promise.all([stopped, keep]);
  assert.equal(busy, 0);
  assert.equal(model.describe().state, 'loaded');
});

void test(
  'startup timeout follows advancing load progress but ignores repeated frames',
  { timeout: 10000 },
  async (t) => {
    const f = await fixture({ startupTimeoutMs: 600 });
    t.after(() => f.close());
    const model = await f.models.get('fixture');
    const program = (stalled: boolean) =>
      fakeEngine.replace(
        "else send({type:'ready'});",
        `
    else {
      for (let n = 1; n <= 5; ++n)
        setTimeout(() => send({type: 'load_progress', phase: 'experts',
          completed: ${stalled ? '1' : 'n'}, total: 5}), n * 180);
      setTimeout(() => send({type: 'ready'}), 1150);
    }`,
      );
    await writeFile(f.executable, program(false));
    const loading = model.load();
    const result = loading.catch((error: unknown) => error);
    for (let i = 0; i < 60 && model.describe().loadProgress?.total !== 5; ++i) await delay(10);
    const progress = model.describe().loadProgress;
    assert.equal(await result, undefined);
    assert.equal(progress?.phase, 'experts');
    assert.equal(model.describe().state, 'loaded');
    await model.unload();
    await writeFile(f.executable, program(true));
    await assert.rejects(model.load(), { code: 'runtime_start_timeout' });
  },
);

void test('a live settings reload reapplies the weight budget to the replacement worker', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  await f.models.policy.configure({ weightBytes: 1024 ** 3 });
  await model.load({ contextSize: 2048 });
  const changed = await model.configure({ contextSize: 4096 });
  assert.equal(changed.state, 'loaded');
  assert.equal(changed.settings.contextSize, 4096);
  assert.equal(f.models.resources().loadedModels, 1);
  const stream = model.generate([{ role: 'user', content: 'ready' }]);
  try {
    assert.equal(
      ((await stream.next()).value as GenerationEvent | undefined)?.delta?.content,
      'ready',
    );
  } finally {
    await stream.return(undefined);
  }
});

void test('a settings write failure restores the previous worker without rewriting the database', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  await model.load({ contextSize: 128, maxConcurrentRequests: 2 });
  f.database.connection.exec('PRAGMA query_only=ON');
  try {
    await assert.rejects(model.configure({ contextSize: 256 }), { code: 'ERR_SQLITE_ERROR' });
    assert.equal(model.describe().state, 'loaded');
    assert.equal(model.describe().settings.contextSize, 128);
    const rows = await Array.fromAsync(
      model.generate([{ role: 'user', content: 'after rollback' }]),
    );
    assert.equal(rows[0]?.delta?.content, 'after rollback');
    await model.unload();
    await model.load();
    assert.equal(model.describe().state, 'loaded');
  } finally {
    f.database.connection.exec('PRAGMA query_only=OFF');
  }
  await model.configure({ contextSize: 256 });
  assert.equal(model.describe().settings.contextSize, 256);
});

void test('a load can reset saved manual KV without storing the reset flag', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  await model.configure({
    contextSize: 4096,
    kvPlacement: 'vram',
    kvAllocation: 'safe',
    kvRamPreallocated: true,
    kvVramPreallocated: true,
    reservePercent: 20,
  });
  await model.load({ resetKv: true, contextSize: 512 });
  assert.deepEqual(f.models.settings(model.id), { contextSize: 512 });
});

void test('a rejected initial weight budget does not persist a failed load configuration', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  await f.models.policy.configure({ weightBytes: 1024 ** 3 });
  await model.configure({ contextSize: 2048 });
  await writeFile(
    f.executable,
    fakeEngine.replace(
      "else if(op==='shutdown')",
      "else if(op==='memory.budget') send({id,type:'error',error:{status_code:422,code:'invalid_budget',message:'bad budget'}}); else if(op==='shutdown')",
    ),
  );
  await assert.rejects(model.load({ contextSize: 4096 }), /bad budget/);
  assert.equal(model.describe().settings.contextSize, 2048);
  assert.equal(f.models.resources().loadedModels, 0);
  await writeFile(f.executable, fakeEngine);
  await model.load();
  assert.equal(model.describe().state, 'loaded');
});

void test('a global cache change cannot strand another model during reconfiguration', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  f.models.configure({ maxModels: 2 });
  await writeFile(join(f.directory, 'second.tq'), 'weight');
  const first = await f.models.get('fixture');
  const second = await f.models.get('second');
  await first.load();
  await second.load({ contextSize: 128 });
  const release = Promise.withResolvers<void>();
  const status = first.status.bind(first);
  t.mock.method(first, 'status', async () => {
    await release.promise;
    return status();
  });
  const policy = f.models.policy.configure({ prefixRamBytes: 8192 });
  try {
    await assert.rejects(second.configure({ contextSize: 256 }), { code: 'configuration_busy' });
    await assert.rejects(second.decide({ state: 'example' }), { code: 'configuration_busy' });
    await assert.rejects(second.realtime(), { code: 'configuration_busy' });
    assert.equal(second.describe().activeRequests, 0);
    assert.equal(second.describe().state, 'loaded');
    assert.equal(second.describe().settings.contextSize, 128);
  } finally {
    release.resolve();
    await policy;
  }
  assert.equal(second.describe().settings.prefixCacheRamBytes, 4096);
  assert.equal((await second.decide({ state: 'example' })).decision, 'yes');
  const channel = await second.realtime();
  await channel.close();
  await channel.finished;
  const change = second.configure({ contextSize: 256 });
  await assert.rejects(f.models.policy.configure({ prefixRamBytes: 16384 }), {
    code: 'models_busy',
  });
  await change;
  assert.equal(second.describe().state, 'loaded');
  assert.equal(second.describe().settings.contextSize, 256);
  assert.equal((await second.capabilities()).status, 'ok');
});

void test(
  'a pending load plan is visible and prevents competing memory changes',
  { timeout: 5000 },
  async (t) => {
    const entered = Promise.withResolvers<void>();
    const probe = Promise.withResolvers<never>();
    const f = await fixture({
      hardware: async () => {
        entered.resolve();
        return probe.promise;
      },
    });
    t.after(() => f.close());
    const model = await f.models.get('fixture');
    const started = model.load({ automaticContext: true }).catch((error: unknown) => error);
    await entered.promise;
    try {
      await assert.rejects(f.models.policy.configure({ weightBytes: 1024 ** 3 }), {
        code: 'models_busy',
      });
      assert.equal((await model.status()).state, 'loading');
    } finally {
      await model.unload({ force: true });
      probe.reject(new Error('Probe returned late'));
      await started;
    }
    assert.equal(model.describe().state, 'unloaded');
    assert.equal(f.models.resources().loadedModels, 0);
  },
);

void test('a long idle timeout keeps a model loaded past the first timer tick', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  await model.load({ idleTimeoutSeconds: 30 * 24 * 60 * 60 });
  await delay(80);
  assert.equal(model.describe().state, 'loaded');
});

void test(
  'forced unload interrupts startup and a simultaneous settings reload cannot reopen the model',
  { timeout: 10000 },
  async (t) => {
    const f = await fixture({ startupTimeoutMs: 4000 });
    t.after(() => f.close());
    const model = await f.models.get('fixture');
    await writeFile(f.executable, fakeEngine.replace("else send({type:'ready'});", ''));
    const load = assert.rejects(model.load(), (error: Error) => {
      assert.doesNotMatch(error.message, /did not become ready/);
      return true;
    });
    for (let n = 0; n < 100 && !model.describe().loadProgress; ++n) await delay(10);
    assert.equal(model.describe().state, 'loading');
    await model.unload({ force: true });
    await load;
    assert.equal(model.describe().state, 'unloaded');
    await writeFile(f.executable, fakeEngine);
    await model.load();
    const changed = model.configure({ contextSize: 8192 });
    const closing = model.unload({ force: true });
    await Promise.allSettled([changed]);
    await closing;
    assert.equal(model.describe().state, 'unloaded');
    await model.load();
    assert.equal(model.describe().state, 'loaded');
  },
);

void test('a missing complete frame is not recorded as a successful generation', async () => {
  const f = await fixture();
  try {
    const model = await f.models.get('fixture');
    await assert.rejects(async () => {
      for await (const _ of model.generate([{ role: 'user', content: 'no_complete' }])) {
        // Missing completion is detected only at the end of the stream.
      }
    }, /completion event/);
    assert.equal(f.models.metrics().length, 0);
  } finally {
    await f.close();
  }
});

void test('native input preparation and output transformation are request scoped and cleaned', async () => {
  let cleanup = 0;
  const f = await fixture();
  try {
    const model = await f.models.get('fixture');
    model['prepareInput'] = (messages) =>
      Promise.resolve({
        messages,
        prompt: 'prepared',
        transform: (event) =>
          Promise.resolve(
            event.event === 'delta' ? [{ ...event, delta: { content: 'adapted' } }] : [event],
          ),
        cleanup: () => {
          cleanup++;
          return Promise.resolve();
        },
      });
    const events: GenerationEvent[] = [];
    for await (const event of model.generate([{ role: 'user', content: 'input' }]))
      events.push(event);
    assert.equal(itemAt(events, 0).delta!.content, 'adapted');
    assert.equal(cleanup, 1);
  } finally {
    await f.close();
  }
});

void test('directory deletion protects shared files and rejects a changed manifest', async (t) => {
  const f = await fixture({ roots: [] });
  t.after(() => f.close());
  const folder = join(f.directory, 'checkpoint');
  await mkdir(folder);
  await writeFile(join(folder, 'config.json'), '{}');
  await writeFile(join(folder, 'weights.safetensors'), 'weights');
  const model = await f.models.register(folder);
  const plan = (await model.deletion()) as { token: string };
  const nested = join(folder, 'other.tq');
  await writeFile(nested, 'other');
  await assert.rejects(model.delete(plan.token), { code: 'deletion_changed' });
  await f.models.register(nested);
  const current = (await model.deletion()) as { token: string };
  await assert.rejects(model.delete(current.token), { code: 'model_files_shared' });
  assert.equal(await readFile(nested, 'utf8'), 'other');
});

void test('stale deletion plans and loaded model deletion are rejected', async () => {
  const f = await fixture();
  try {
    const model = await f.models.get('fixture');
    const old = (await model.deletion()) as { token: string };
    await writeFile(f.path, 'new weights');
    await assert.rejects(model.delete(old.token), /stale/);
    await model.load();
    await assert.rejects(model.delete(old.token), /Unload/);
    await model.unload();
    const current = (await model.deletion()) as { token: string };
    await model.delete(current.token);
    await assert.rejects(stat(f.path));
    await assert.rejects(model.load(), /deleted/);
  } finally {
    await f.close();
  }
});

void test('analysis runs native inspector and realtime owns its model request slot', async () => {
  const f = await fixture();
  try {
    const model = await f.models.get('fixture');
    assert.deepEqual((await model.analysis()).config, { model_type: 'fixture' });
    const channel = await model.realtime();
    assert.equal(model.describe().activeRequests, 1);
    await assert.rejects(model.unload(), /active requests/);
    await channel.send({ type: 'input', text: 'hi' });
    const stream = channel.events();
    assert.deepEqual((await stream.next()).value, { type: 'session.queue_done' });
    assert.deepEqual((await stream.next()).value, {
      text: 'heard',
      input: { type: 'input', text: 'hi' },
    });
    await stream.return(undefined);
    await channel.finished;
    assert.equal(model.describe().activeRequests, 0);
  } finally {
    await f.close();
  }
});

void test(
  'an unread realtime burst releases the channel without unloading the worker',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const model = await f.models.get('fixture');
    const channel = await model.realtime();
    await channel.send({ type: 'burst' });
    await channel.finished;
    assert.equal(model.describe().activeRequests, 0);
    assert.equal(model.describe().state, 'loaded');
    const next = await model.realtime();
    await next.send({ type: 'input' });
    await next.close();
    assert.equal(model.describe().activeRequests, 0);
  },
);

void test(
  'disconnect before realtime acknowledgement closes only the pending channel',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    await writeFile(
      f.executable,
      fakeEngine
        .replace('const active = new Map();', 'let delayed = true; const active = new Map();')
        .replace(
          "else if(op==='realtime.open')",
          "else if(op==='realtime.open' && delayed) {delayed=false; console.error('pending-realtime');} else if(op==='realtime.open')",
        ),
    );
    const model = await f.models.get('fixture');
    const abort = new AbortController();
    const opening = model.realtime(abort.signal);
    const pending = () => model.logs().some((entry) => entry.message.includes('pending-realtime'));
    for (let i = 0; i < 200 && !pending(); ++i) await delay(10);
    assert.ok(pending());
    abort.abort();
    await assert.rejects(opening, { name: 'AbortError' });
    assert.equal(model.describe().activeRequests, 0);
    assert.equal(model.describe().state, 'loaded');
    const next = await model.realtime();
    await next.send({ type: 'input' });
    await next.close();
    assert.equal(model.describe().activeRequests, 0);
  },
);

void test(
  'disconnect while preparing a realtime adapter releases the slot and closes the late adapter once',
  { timeout: 5000 },
  async (t) => {
    const entered = Promise.withResolvers<void>();
    const ready = Promise.withResolvers<void>();
    const closed = Promise.withResolvers<void>();
    let closes = 0;
    const f = await fixture({
      async realtime() {
        entered.resolve();
        await ready.promise;
        return {
          input: (value) => Promise.resolve([value]),
          output: (value) => Promise.resolve([value]),
          close: () => {
            ++closes;
            closed.resolve();
            return Promise.resolve();
          },
        };
      },
    });
    t.after(() => f.close());
    const model = await f.models.get('fixture');
    const disconnect = new AbortController();
    const opening = model.realtime(disconnect.signal);
    await entered.promise;
    disconnect.abort();
    try {
      await Promise.race([
        assert.rejects(opening, { name: 'AbortError' }),
        delay(500, undefined, { ref: false }).then(() =>
          assert.fail('adapter kept a disconnected request active'),
        ),
      ]);
      assert.equal(model.describe().activeRequests, 0);
    } finally {
      ready.resolve();
    }
    await closed.promise;
    assert.equal(closes, 1);
    assert.equal(model.describe().state, 'loaded');
  },
);

for (const phase of ['input', 'output'] as const) {
  void test(
    'realtime close waits for pending ' + phase + ' preparation and prevents reuse after release',
    { timeout: 5000 },
    async (t) => {
      const entered = Promise.withResolvers<void>();
      const resume = Promise.withResolvers<void>();
      const order: string[] = [];
      const f = await fixture({
        realtime() {
          const convert = async (kind: string, data: Record<string, unknown>) => {
            if (kind === phase) {
              order.push('start');
              entered.resolve();
              await resume.promise;
              order.push('finish');
            }
            return [data];
          };
          return Promise.resolve({
            input: (data) => convert('input', data),
            output: (data) => convert('output', data),
            close: () => {
              order.push('close');
              return Promise.resolve();
            },
          });
        },
      });
      t.after(() => f.close());
      const model = await f.models.get('fixture');
      const channel = await model.realtime();
      const events = channel.events();
      await events.next();
      const operation =
        phase === 'input'
          ? assert.rejects(channel.send({ type: 'input' }), { code: 'realtime_closed' })
          : events.next().then((item) => assert.equal(item.done, true));
      if (phase === 'output') await channel.send({ type: 'input' });
      await entered.promise;
      const closing = channel.close();
      await delay(50);
      resume.resolve();
      await Promise.all([operation, closing]);
      await assert.rejects(channel.send({ type: 'input' }), { code: 'realtime_closed' });
      assert.deepEqual(order, ['start', 'finish', 'close']);
      assert.equal(model.describe().activeRequests, 0);
    },
  );
}

void test(
  'worker exit frees a realtime channel even if its consumer is not reading',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture();
    t.after(() => f.close());
    const model = await f.models.get('fixture');
    const channel = await model.realtime();
    await assert.rejects(channel.send({ type: 'worker-exit' }), /exited|closed/);
    await Promise.race([
      channel.finished,
      delay(1000, undefined, { ref: false }).then(() => assert.fail('stale realtime reservation')),
    ]);
    assert.equal(model.describe().activeRequests, 0);
    const next = await model.realtime();
    await next.close();
    assert.equal(model.describe().activeRequests, 0);
  },
);

void test('realtime adapter preserves input ordering, transforms output and closes before releasing its slot', async () => {
  let cleaned = false;
  const f = await fixture({
    realtime() {
      return Promise.resolve({
        input: (frame) =>
          Promise.resolve([
            { sequence: 1, ...frame },
            { sequence: 2, ...frame },
          ]),
        output: (event) => Promise.resolve([{ type: 'response.audio.delta', audio: event.input }]),
        async close() {
          await new Promise((resolve) => setTimeout(resolve, 20));
          cleaned = true;
        },
      });
    },
  });
  try {
    const model = await f.models.get('fixture'),
      channel = await model.realtime(),
      events = channel.events();
    assert.deepEqual((await events.next()).value, { type: 'session.queue_done' });
    await channel.send({ type: 'input' });
    assert.deepEqual((await events.next()).value, {
      type: 'response.audio.delta',
      audio: { sequence: 1, type: 'input' },
    });
    assert.deepEqual((await events.next()).value, {
      type: 'response.audio.delta',
      audio: { sequence: 2, type: 'input' },
    });
    await events.return(undefined);
    await channel.finished;
    assert.equal(cleaned, true);
    assert.equal(model.describe().activeRequests, 0);
    await model.unload();
    assert.equal(f.models.resources().loadedModels, 0);
  } finally {
    await f.close();
  }
});

void test('disabling local fallback still tries the next peer and never starts a local worker on a failed probe', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  f.models.configure({ preferRemote: true, localFallback: false });
  for (const name of ['one', 'two'])
    f.models.saveNode({
      name,
      url: 'http://127.0.0.1/' + name,
      enabled: true,
      models: { [model.id]: 'served' },
    });
  const unavailable = () => new Response(null, { status: 503 });
  const probe = t.mock.method(globalThis, 'fetch', () => Promise.resolve(unavailable()));
  probe.mock.mockImplementationOnce(
    () =>
      Promise.resolve(
        new Response('event: complete\ndata: {"event":"complete","finish_reason":"stop"}\n\n', {
          headers: { 'content-type': 'text/event-stream' },
        }),
      ),
    1,
  );
  const generate = () => Array.fromAsync(model.generate([{ role: 'user', content: 'request' }]));
  assert.equal((await generate()).at(-1)?.event, 'complete');
  assert.equal(probe.mock.callCount(), 2);
  await f.models.listNodes(true);
  await assert.rejects(generate(), { status: 503, code: 'no_healthy_node' });
  assert.equal(model.describe().activeRequests, 0);
  assert.equal(f.models.resources().loadedModels, 0);
  f.models.configure({ localFallback: true });
  assert.equal((await generate()).at(-1)?.event, 'usage');
  assert.equal(f.models.resources().loadedModels, 1);
});

void test('damaged peer replies fail cleanly without poisoning retries or cache counters', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const node = f.models.saveNode({ name: 'peer', url: 'http://127.0.0.1', enabled: true });
  const probe = t.mock.method(globalThis, 'fetch', () =>
    Promise.resolve(Response.json({ models: [{ id: 'a', name: 'peer-model' }] })),
  );
  await f.models.listNodes(true);
  const model = await f.models.get('peer-model');
  const run = () => Array.fromAsync(model.generate([{ role: 'user', content: 'example' }]));
  const stream = (data: string | Uint8Array<ArrayBuffer>) =>
    new Response(data, {
      headers: { 'content-type': 'text/event-stream' },
    });
  for (const body of ['event: delta\ndata: {broken}\n\n', Uint8Array.of(255)]) {
    probe.mock.mockImplementationOnce(() => Promise.resolve(stream(body)));
    await assert.rejects(run(), { status: 502, code: 'remote_protocol' });
    assert.equal(model.describe().activeRequests, 0);
  }
  for (const body of ['[1]', 'null', '{']) {
    probe.mock.mockImplementationOnce(() => Promise.resolve(new Response(body)));
    await assert.rejects(model.decide({ state: 'example' }), {
      status: 502,
      code: 'remote_protocol',
    });
  }
  const frame = (value: object) =>
    'event: complete\ndata: ' +
    JSON.stringify({ event: 'complete', finish_reason: 'stop', ...value }) +
    '\n\n';
  probe.mock.mockImplementationOnce(() =>
    Promise.resolve(stream(frame({ usage: { total_tokens: -1 } }))),
  );
  await assert.rejects(run(), { status: 502, code: 'generation_protocol' });
  for (const cached_tokens of ['invalid', -2, 20]) {
    probe.mock.mockImplementationOnce(() =>
      Promise.resolve(
        stream(
          frame({
            usage: {
              prompt_tokens: 3,
              completion_tokens: 2,
              total_tokens: 5,
              prompt_tokens_details: { cached_tokens },
            },
            metrics: { first_step_tokens: 1, prefill_ms: -1, ttft_ms: 'invalid', decode_ms: 12 },
          }),
        ),
      ),
    );
    const [end] = await run();
    assert.deepEqual(end?.metrics, { first_step_tokens: 1, decode_ms: 12 });
    assert.deepEqual(
      end?.usage?.prompt_tokens_details,
      cached_tokens === 20 ? { cached_tokens: 3 } : {},
    );
  }
  const totals = f.models.metricTotals();
  assert.equal(totals.requests, 3);
  assert.equal(totals.promptTokens, 9);
  assert.equal(totals.cachedTokens, 3);
  assert.equal(totals.decodeTokens, 3);
  assert.equal(totals.ttftMs, null);
  assert.equal(model.describe().activeRequests, 0);
  f.models.removeNode(node.id);
});

void test('node refresh never publishes partial catalogs or resurrects a removed node', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const node = f.models.saveNode({ name: 'peer', url: 'http://127.0.0.1', enabled: true });
  const initial = { id: 'a', name: 'saved' };
  const list = (...models: unknown[]) => Response.json({ models });
  const probe = t.mock.method(globalThis, 'fetch', () => Promise.resolve(list(initial)));
  await f.models.listNodes(true);
  const saved = await f.models.get('saved');
  const changed = { id: 'a', name: 'changed' };
  probe.mock.mockImplementationOnce(() =>
    Promise.resolve(list(changed, { id: 'b', name: 'partial' }, changed)),
  );
  assert.equal((await f.models.listNodes(true))[0]!.health?.healthy, false);
  assert.equal(saved.describe().name, initial.name);
  assert.deepEqual(
    (await f.models.list()).filter((m) => m.source === 'remote').map((m) => m.name),
    [initial.name],
  );

  const pending = Promise.withResolvers<Response>();
  probe.mock.mockImplementationOnce(() => pending.promise);
  const refreshing = f.models.listNodes(true);
  f.models.removeNode(node.id);
  pending.resolve(list(initial));
  assert.deepEqual(await refreshing, []);
  assert.equal((await f.models.list()).filter((m) => m.source === 'remote').length, 0);
  assert.equal(saved.describe().state, 'deleted');
});

void test('node deletion waits for decision requests and failed responses release their stream', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const node = f.models.saveNode({ name: 'peer', url: 'http://127.0.0.1', enabled: true });
  const probe = t.mock.method(globalThis, 'fetch', () =>
    Promise.resolve(Response.json({ models: [{ id: 'a', name: 'decider' }] })),
  );
  await f.models.listNodes(true);
  const model = await f.models.get('decider');
  const reply = Promise.withResolvers<Response>();
  probe.mock.mockImplementationOnce(() => reply.promise);
  const request = assert.rejects(model.decide({ state: 'test' }), {
    code: 'remote_decision_failed',
    status: 503,
  });
  let released = false;
  try {
    assert.throws(() => f.models.removeNode(node.id), { code: 'node_busy' });
  } finally {
    reply.resolve(
      new Response(
        new ReadableStream({
          cancel() {
            released = true;
          },
        }),
        { status: 503 },
      ),
    );
    await request;
  }
  assert.equal(released, true);
  f.models.removeNode(node.id);
  assert.equal(model.describe().state, 'deleted');
});

void test('new remote API requires a completed SSE stream and preserves remote identity', async () => {
  const largeBytes = 12 * 1024 * 1024;
  const video = { type: 'video', mediaId: 'c'.repeat(64) };
  let uploaded = 0,
    uploadStatus = 201;
  const server = createServer((request, response) => {
    if (request.url === '/api/models') {
      response.setHeader('content-type', 'application/json');
      response.end(JSON.stringify({ models: [{ id: 'remote-one', name: 'remote-chat' }] }));
      return;
    }
    if (request.url === '/api/media' && request.method === 'POST') {
      assert.equal(request.headers['content-type'], 'video/mp4');
      assert.equal(request.headers.authorization, 'Bearer remote-secret');
      request.on('data', (chunk) => {
        uploaded += (chunk as Buffer).length;
      });
      request.on('end', () =>
        response.writeHead(uploadStatus).end(JSON.stringify({ id: video.mediaId })),
      );
      return;
    }
    if (request.url === '/api/models/remote-one/decide') {
      response.setHeader('content-type', 'application/json');
      request.pipe(response);
      return;
    }
    if (request.url === '/api/models/remote-one/generate') {
      response.setHeader('content-type', 'text/event-stream');
      response.write(
        'event: delta\ndata: ' +
          JSON.stringify({ event: 'delta', delta: { content: 'remote' } }) +
          '\n\n',
      );
      response.end(
        'event: complete\ndata: ' +
          JSON.stringify({ event: 'complete', finish_reason: 'stop' }) +
          '\n\n',
      );
      return;
    }
    response.writeHead(404).end();
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const f = await fixture({
    media: {
      get: () => ({ mimeType: 'video/mp4', size: largeBytes }),
      read: () => Promise.resolve(Buffer.alloc(largeBytes)),
      extractDocument: () => Promise.resolve().then(() => assert.fail()),
    },
  });
  const previousKey = process.env.TYLO_TEST_REMOTE_KEY;
  try {
    const address = server.address() as { port: number };
    process.env.TYLO_TEST_REMOTE_KEY = 'remote-secret';
    f.models.saveNode({
      name: 'node',
      url: `http://127.0.0.1:${address.port}`,
      enabled: true,
      keyEnvironment: 'TYLO_TEST_REMOTE_KEY',
    });
    await f.models.listNodes(true);
    const model = await f.models.get('remote-chat');
    assert.equal(model.describe().source, 'remote');
    const decision = {
      state: 'Which color?',
      questions: { red: { type: 'noul' } },
      media: [
        { type: 'image_url', image_url: { url: 'data:image/png;base64,YQ==' } },
        { type: 'video_url', video_url: { url: 'data:video/mp4;base64,YQ==' } },
      ],
    };
    assert.deepEqual(await model.decide(decision), decision);
    const largeDecision = { ...decision, media: [video, video, itemAt(decision.media, 0)] };
    assert.deepEqual(await model.decide(largeDecision), largeDecision);
    assert.equal(uploaded, largeBytes);
    uploadStatus = 502;
    await assert.rejects(model.decide(largeDecision), {
      code: 'remote_media_upload_failed',
      status: 502,
    });
    const events: GenerationEvent[] = [];
    for await (const event of model.generate([{ role: 'user', content: 'hi' }])) events.push(event);
    assert.equal(itemAt(events, 0).delta!.content, 'remote');
    assert.equal(f.models.resources().loadedModels, 0);
    await assert.rejects(model.load(), /local load/);
  } finally {
    if (previousKey === undefined) delete process.env.TYLO_TEST_REMOTE_KEY;
    else process.env.TYLO_TEST_REMOTE_KEY = previousKey;
    await f.close();
    server.closeAllConnections();
    await new Promise<void>((resolve) =>
      server.close(() => {
        resolve();
      }),
    );
  }
});

void test('document extraction verifies stored content once per turn and preserves the message history', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const media = (f.models.options.media = new Media(f.database, join(f.directory, 'attachments')));
  const text = 'Actual document contents';
  const doc = await media.put(Buffer.from(text), { name: 'doc.txt', mimeType: 'text/plain' });
  const model = await f.models.get('fixture');
  const messages = [{ role: 'user' as const, content: [{ type: 'document', mediaId: doc.id }] }];
  const before = structuredClone(messages);
  const reads = t.mock.method(media, 'read');
  const reply = async () => {
    let output = '';
    for await (const event of model.generate(messages)) output += event.delta?.content ?? '';
    return output;
  };
  assert.equal(await reply(), text);
  assert.deepEqual(messages, before);
  assert.equal(reads.mock.callCount(), 1);
  await writeFile(join(media.directory, doc.id), 'x'.repeat(text.length));
  await assert.rejects(reply(), { code: 'media_corrupt' });
  assert.equal(model.describe().activeRequests, 0);
});

void test(
  'force unloading during document extraction frees the slot without waiting for the reader',
  { timeout: 5000 },
  async (t) => {
    const started = Promise.withResolvers<void>();
    const blocked = Promise.withResolvers<{ text: string }>();
    const f = await fixture({
      media: {
        get: () => ({ mimeType: 'text/plain', size: 5 }),
        read: () => Promise.resolve(Buffer.from('hello')),
        extractDocument: () => {
          started.resolve();
          return blocked.promise;
        },
      },
    });
    t.after(() => f.close());
    const model = await f.models.get('fixture');
    const message = { role: 'user' as const, content: [{ type: 'document', mediaId: 'doc' }] };
    const cancelled = assert.rejects(model.generate([message]).next(), { code: 'cancelled' });
    await started.promise;
    try {
      await model.unload({ force: true });
      await delay(0);
      assert.equal(model.describe().activeRequests, 0);
    } finally {
      blocked.resolve({ text: 'late' });
      await cancelled;
    }
    assert.equal(model.describe().state, 'unloaded');
    const next = await Array.fromAsync(model.generate([{ role: 'user', content: 'retry' }]));
    assert.equal(next.filter((event) => event.event === 'complete').length, 1);
  },
);

for (const backend of ['cpu', 'hip'] as const) {
  void test(
    backend + ' rejects a direct relative INT8 load before reserving a worker',
    async (t) => {
      const f = await fixture({
        hardware: () =>
          Promise.resolve({
            backend,
            cpuName: null,
            cpuCores: 1,
            memoryArchitecture: 'discrete',
            host: { totalBytes: null, availableBytes: null },
            devices: [],
          }),
      });
      t.after(() => f.close());
      await writeFile(
        f.executable,
        fakeEngine.replaceAll("model_type:'fixture'", "model_type:'inkling2_loop'"),
      );
      const model = await f.models.get('fixture');
      const reserve = t.mock.method(f.models, 'reserve');
      await assert.rejects(model.load({ kvQuantizationBits: 8 }), {
        status: 422,
        code: 'kv_quantization_unavailable',
      });
      assert.equal(reserve.mock.callCount(), 0);
    },
  );
}

void test('Metal relative attention plans unquantized KV with automatic context', async (t) => {
  const bytes = 4 * 2 ** 30;
  const f = await fixture({
    profile: profileFor,
    hardware: () =>
      Promise.resolve({
        backend: 'metal',
        cpuName: null,
        cpuCores: 1,
        memoryArchitecture: 'unified',
        host: { totalBytes: bytes, availableBytes: bytes },
        devices: [],
      }),
  });
  t.after(() => f.close());
  const config = {
    model_type: 'inkling2_loop',
    max_position_embeddings: 1024,
    num_hidden_layers: 1,
    num_key_value_heads: 2,
    head_dim: 64,
    layer_types: ['full_attention'],
  };
  t.mock.method(f.models, 'inspect', () =>
    Promise.resolve({ config, tensors: { weight: { nbytes: 4 } } }),
  );
  const model = await f.models.get('fixture');
  const settings = nativeCacheOptions(
    { automaticContext: true, kvQuantizationBits: 8 },
    false,
    config.model_type,
    false,
    'metal',
  );
  for (const options of [settings, { automaticContext: true }]) {
    const plan = await model.loadPlan(options);
    assert.equal(plan.usable, true);
    assert.equal(plan.precision, 16);
  }
  await assert.rejects(model.loadPlan({ kvQuantizationBits: 8 }), {
    code: 'kv_quantization_unavailable',
  });
});

void test('relative INT8 uses the native store for manual and automatic context and checks activation', async (t) => {
  const config = {
    model_type: 'inkling2_loop',
    max_position_embeddings: 1024,
    num_hidden_layers: 2,
    num_key_value_heads: 2,
    head_dim: 64,
    sliding_window: 128,
    layer_types: ['sliding_attention', 'full_attention'],
  };
  const f = await fixture({
    profile: () => Promise.resolve(cacheProfile(config, [], true)),
    hardware: () => {
      const bytes = 4 * 2 ** 30;
      return Promise.resolve({
        cpuName: null,
        cpuCores: 1,
        memoryArchitecture: 'discrete',
        host: { totalBytes: bytes, availableBytes: bytes },
        devices: [
          { id: '0', name: 'fixture', totalBytes: bytes, availableBytes: bytes, unified: false },
        ],
      });
    },
    runtimeEnvironment: { TYLOINFER_KV_DTYPE: 'fp16', TYLOINFER_KV_TURBOQUANT_BITS: '4' },
  });
  t.after(() => f.close());
  await useCudaPlanner(f);
  const script = fakeEngine.replace("model_type:'fixture'", "model_type:'inkling2_loop'").replace(
    'active:active.size,args:',
    `relative_kv_int8:Number(process.env.TYLOINFER_KV_DTYPE==='q8'&&
      process.env.TYLOINFER_KV_TURBOQUANT_BITS==='0'),args:`,
  );
  await writeFile(f.executable, script);
  const model = await f.models.get('fixture');
  const options = { automaticContext: true, kvPlacement: 'vram' as const };
  const plan = await model.loadPlan(options);
  const rows = 1024 + 128 + 7;
  assert.equal(plan.kvBytes, rows * 2 * (64 + 16) * 2);
  assert.equal(
    plan.kvBytes,
    plan.components.reduce((sum, entry) => sum + entry.bytes, 0),
  );
  assert.equal(
    (await model.loadPlan({ ...options, kvQuantizationBits: 0 })).kvBytes,
    rows * 2 * 64 * 4,
  );
  await assert.rejects(model.loadPlan({ ...options, kvQuantizationBits: 4 }), {
    code: 'kv_quantization_unavailable',
  });
  await assert.rejects(model.load({ kvQuantizationBits: 4 }), {
    code: 'kv_quantization_unavailable',
  });
  for (const settings of [
    options,
    { automaticContext: false, contextSize: 512, kvQuantizationBits: 8 as const },
  ]) {
    await model.load(settings);
    assert.equal((await model.status()).runtime?.relative_kv_int8, 1);
    await model.unload();
  }
  await writeFile(f.executable, fakeEngine);
  await assert.rejects(model.load({ kvQuantizationBits: 8 }), {
    code: 'kv_quantization_unavailable',
  });
});

void test('automatic context uses the global fair memory share before native loading', async () => {
  const f = await fixture({
    hardware: () =>
      Promise.resolve({
        cpuName: null,
        cpuCores: 1,
        memoryArchitecture: 'unified',
        host: { totalBytes: 200000, availableBytes: 200000 },
        devices: [],
      }),
    profile: () =>
      Promise.resolve({
        max_context: 10000,
        fixed_bytes: 0,
        fixed_components: [],
        components: [
          {
            name: 'raw_kv',
            bytes_per_row: 1,
            tokens_per_row: 1,
            allocation: 'exact',
            minimum_rows: 0,
            row_rounding: 'ceil',
            active_after: 0,
          },
        ],
      }),
  });
  try {
    f.models.configure({ maxModels: 2, memoryBudgetBytes: 10000 });
    const model = await f.models.get('fixture'),
      plan = await model.loadPlan({ automaticContext: true, reservePercent: 0 });
    assert.equal(plan.availableBytes, 5000);
    assert.equal(plan.settings.residentMemoryBytes, 5000);
    if (process.platform === 'darwin') {
      assert.equal(plan.contextSize, 4996);
      await model.load({ automaticContext: true, reservePercent: 0 });
      assert.equal(f.models.resources().reservedMemoryBytes, 5000);
      assert.equal(f.models.settings(model.id).residentMemoryBytes, undefined);
    } else assert.equal(plan.reason, 'memory_limit');
  } finally {
    await f.close();
  }
});

void test('Model loads QSA with payload RAM minus mandatory working memory without persisting derived budgets', async () => {
  const inspection = {
    config: {
      model_type: 'qwen4',
      num_hidden_layers: 4,
      full_attention_interval: 4,
      num_key_value_heads: 2,
      head_dim: 256,
      indexer_head_dim: 128,
      indexer_compress_ratio: 4,
    },
    tensors: { weight: { nbytes: 4 } },
    qsa_cache_layout: {
      tokens_per_block: 4,
      quantize_tokens: 2048,
      gpu_view_bytes: 72,
      host_block_metadata_bytes: 512,
      graph_query_capacity: 8,
      dense_shared_vram_cache_bytes: 0,
    },
  };
  const profile = {
    max_context: 65536,
    fixed_bytes: 0,
    fixed_components: [],
    components: [
      {
        group: 'QSA',
        name: 'raw_kv',
        layers: 1,
        kv_heads: 2,
        head_dimension: 256,
        bytes_per_row: 2048,
        tokens_per_row: 1,
        allocation: 'exact' as const,
        minimum_rows: 0,
        row_rounding: 'ceil' as const,
        active_after: 0,
      },
    ],
  };
  const tier = new KvBudget(inspection, profile).qsa(8192, { kvPlacement: 'auto_ssd' }, 'affine8');
  const f = await fixture({
    hardware: () =>
      Promise.resolve({
        cpuName: null,
        cpuCores: 1,
        memoryArchitecture: 'discrete',
        host: { totalBytes: 8 * 2 ** 30, availableBytes: 8 * 2 ** 30 },
        devices: [
          {
            id: '0',
            name: 'fixture',
            totalBytes: 8 * 2 ** 30,
            availableBytes: 8 * 2 ** 30,
            unified: false,
          },
        ],
      }),
    profile: () => Promise.resolve(profile),
  });
  try {
    await useCudaPlanner(f);
    f.models.options.cacheDirectory = join(f.directory, 'not-created', 'cache');
    await writeFile(
      f.executable,
      fakeEngine
        .replace(
          "{config:{model_type:'fixture'},tensors:{weight:{shape:[2,2],nbytes:4}}}",
          JSON.stringify(inspection),
        )
        .replace(
          'data:{active:active.size,args:process.env.TEST_PAIR?process.argv.slice(2):undefined}',
          'data:{active:active.size,gpu:process.env.TYLOINFER_KV_GPU_BUDGET_BYTES,ram:process.env.TYLOINFER_KV_RAM_LIMIT_BYTES,qsa:process.env.TYLOINFER_QSA_CACHE_MODE,directory:process.env.TYLOINFER_QSA_TQ_DIRECTORY}',
        ),
    );
    const model = await f.models.get('fixture');
    await model.configure({ contextSize: 4096 });
    const automaticPlan = await model.loadPlan({ automaticContext: true });
    assert.equal(automaticPlan.contextSize, profile.max_context);
    assert.equal(automaticPlan.settings.contextSize, undefined);
    await model.load({ automaticContext: true });
    assert.equal(model.describe().state, 'loaded');
    assert.equal(f.models.settings(model.id).contextSize, undefined);
    assert.equal((await model.status()).runtime?.qsa, undefined);
    await model.unload();
    const disabled = { automaticContext: false, contextSize: 4096, kvQuantizationBits: 0 } as const;
    assert.equal((await model.loadPlan(disabled)).cacheMode, 'legacy');
    await model.load(disabled);
    assert.equal((await model.status()).runtime?.qsa, 'legacy');
    await model.unload();
    await assert.rejects(model.load({ automaticContext: false, kvQuantizationBits: 8 }), {
      code: 'kv_quantization_unavailable',
    });
    const options = {
      automaticContext: false,
      contextSize: 8192,
      qsaMode: 'affine8' as const,
      kvPlacement: 'auto_ssd' as const,
      kvRamBudgetBytes: tier.ramRequiredBytes + 1234,
      reservePercent: 0,
    };
    const plan = await model.loadPlan(options);
    assert.ok(plan.ssdAvailableBytes! > plan.ssdRequiredBytes!);
    await model.load(options);
    const status = await model.status();
    assert.equal(status.runtime?.ram, '1234');
    assert.equal(status.runtime?.gpu, undefined);
    assert.equal(status.runtime?.qsa, 'affine8');
    assert.equal(status.runtime?.directory, join(f.models.options.cacheDirectory, 'qsa-kv'));
    assert.equal(f.models.settings(model.id).kvRamBudgetBytes, tier.ramRequiredBytes + 1234);
    assert.equal(f.models.settings(model.id).kvGpuBudgetBytes, undefined);
    assert.equal(f.models.settings(model.id).residentMemoryBytes, undefined);
  } finally {
    await f.close();
  }
});

void test('old LFM decision summaries are refreshed once without changing the checkpoint', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const inspection = {
    config: { text_config: { model_type: 'lfm3' } },
    tensors: {},
    structured_decisions: true,
  };
  const inspect = t.mock.method(f.models, 'inspect', () => Promise.resolve(inspection));
  const m = await f.models.register(f.path);
  f.database.connection
    .prepare(
      "UPDATE models SET record = json_remove(json_set(record, '$.summary.structuredDecisions', json('false')), '$.summary.decisionInspected') WHERE id=?",
    )
    .run(m.id);
  await f.models.refresh();
  assert.equal(m.describe().summary?.structuredDecisions, true);
  assert.equal(m.describe().summary?.decisionInspected, true);
  await f.models.refresh();
  assert.equal(inspect.mock.callCount(), 2);
});

void test('invalid manual KV settings fail before a worker reserves memory', async (t) => {
  for (const [kind, decision, options, code] of [
    [
      'hy_v4_flash',
      false,
      { kvQuantizationBits: 8, kvAllocation: 'dynamic' },
      'kv_dynamic_unavailable',
    ],
    ['lfm3', true, { kvQuantizationBits: 8 }, 'kv_quantization_unavailable'],
    ['fixture', false, { kvPlacement: 'ram', kvAllocation: 'dynamic' }, 'kv_dynamic_unavailable'],
  ] as const) {
    const f = await fixture({ executable: 'fixture-cuda-engine' });
    t.after(() => f.close());
    t.mock.method(f.models, 'inspect', () =>
      Promise.resolve({
        config: { model_type: kind },
        tensors: {},
        structured_decisions: decision,
      }),
    );
    const model = await f.models.register(f.path);
    const reserve = t.mock.method(f.models, 'reserve', () => {
      throw new Error('unexpected reservation');
    });
    await assert.rejects(model.load({ contextSize: 256, ...options }), { code });
    assert.equal(reserve.mock.callCount(), 0);
  }
});

void test('registration persists only the header summary and refreshes it after file changes', async (t) => {
  const f = await fixture({ roots: [] });
  t.after(() => f.close());
  const inspect = t.mock.method(f.models, 'inspect', () =>
    Promise.resolve({
      config: { text_config: { model_type: 'fixture', max_position_embeddings: 4096 } },
      tensors: {
        'model.block.0.mlp.experts.up.weight': { nbytes: 128, dtype: 'Q8' },
        'model.block.0.mlp.experts.0.up.weight': { nbytes: 64, dtype: 'Q8' },
        'model.block.0.attention.key': { nbytes: 16, dtype: 'F16' },
        'model.token_embedding.weight': { nbytes: 32, dtype: 'F16' },
        'model.block.0.engram.table': { nbytes: 256 },
        'predictor.block.0.key': { nbytes: 8 },
        tokenizer: { dtype: 'BLOB', nbytes: 1024 },
      },
    }),
  );
  const model = await f.models.register(f.path);
  const summary = model.describe().summary!;
  assert.equal(summary.contextCapacity, 4096);
  assert.equal(summary.hasNativeMtp, true);
  assert.equal(summary.tensorCount, 5);
  assert.deepEqual(summary.weights, { dense: 16, experts: 128, embedding: 32 });
  assert.equal(summary.pleBytes, 256);
  assert.deepEqual(summary.dtypes, ['Q8', 'F16']);
  assert.equal(itemAt(inspect.mock.calls, 0).arguments[1], false);
  assert.doesNotMatch(
    JSON.stringify(f.database.connection.prepare('SELECT record FROM models').all()),
    /model\.block|tensors/,
  );

  const reopened = new Models(f.database, f.models.options);
  try {
    const reads = t.mock.method(reopened, 'inspect');
    assert.deepEqual(itemAt(await reopened.list(), 0).summary?.weights, summary.weights);
    await writeFile(f.path, 'replacement weights');
    assert.equal(itemAt(await reopened.list(), 0).summary?.pleBytes, 256);
    assert.equal(reads.mock.callCount(), 0);
    await reopened.refresh();
    assert.equal(itemAt(await reopened.list(), 0).summary?.weights?.dense, 4);
    assert.equal(reads.mock.callCount(), 1);
  } finally {
    await reopened.close();
  }
});

void test('shutdown drains a running catalog refresh before releasing its database', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const entered = Promise.withResolvers<void>();
  const resume = Promise.withResolvers<void>();
  t.mock.method(f.models, 'inspect', async () => {
    entered.resolve();
    await resume.promise;
    return { config: { model_type: 'fixture' }, tensors: {} };
  });
  const refresh = f.models.refresh();
  await entered.promise;
  let closed = false;
  const closing = f.models.close().then(() => {
    closed = true;
  });
  await delay(0);
  const early = closed;
  resume.resolve();
  await Promise.all([refresh, closing]);
  assert.equal(early, false);
  await assert.rejects(f.models.refresh(), { code: 'models_closed' });
});

void test('an unreadable header is retried on refresh, never on a catalog read', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  await writeFile(f.executable, 'process.exit(1)');
  await f.models.refresh();
  await writeFile(f.executable, fakeEngine);
  assert.equal(
    itemAt(await f.models.list(), 0).inspectionError,
    'Model metadata could not be read',
  );
  const [model] = await f.models.list({ refresh: true });
  assert.ok(model);
  assert.equal(model.inspectionError, undefined);
  assert.equal(model.summary?.architecture, 'fixture');
});

void test('GGUF discovery groups auxiliary tensors without counting or loading them as models', async (t) => {
  const f = await fixture({ runtimeEnvironment: { TEST_PAIR: '1' } });
  t.after(() => f.close());
  await writeFile(
    f.executable,
    fakeEngine.replace(
      "{config:{model_type:'fixture'},tensors:{weight:{shape:[2,2],nbytes:4}}}",
      `(() => {
      const path = process.argv[process.argv.indexOf('--model') + 1];
      if (path.endsWith('camera.gguf') || path.endsWith('mmproj-Other.gguf')) return {tensors:{'mm.0.weight':{},'v.blk.0.key':{}}};
      const head = {'predictor.block.0.key':{}};
      if (path.endsWith('mtp-Orion-Q8_0.gguf')) return {tensors:head};
      const vision = process.argv.includes('--gguf-companion');
      if (vision && path.endsWith('Other.gguf')) throw new Error('incompatible projector');
      return {config:vision ? {vision_config:{depth:4}} : {}, tensors:{...head,'model.block.0.key':{nbytes:vision?16:8}}};
    })()`,
    ),
  );
  for (const dir of ['Q8_0', 'MTP']) await mkdir(join(f.directory, dir));
  const camera = join(f.directory, 'camera.gguf');
  for (const file of [
    'camera.gguf',
    'MTP/mtp-Orion-Q8_0.gguf',
    'Q8_0/Orion-Q8_0-00001-of-00002.gguf',
    'Q8_0/Orion-Q8_0-00002-of-00002.gguf',
  ])
    await writeFile(join(f.directory, file), 'weights');
  await f.models.discover(f.directory);
  const reads = t.mock.method(f.models, 'inspect');
  const catalog = await f.models.list({ refresh: true, includeComponents: true });
  const main = await f.models.get('Orion-Q8_0');
  assert.equal(reads.mock.callCount(), 0);
  assert.equal(main.describe().summary?.weights?.dense, 16);
  await writeFile(camera, 'replacement projector');
  await f.models.refresh();
  assert.equal(reads.mock.callCount(), 2);
  const head = catalog.find((m) => m.gguf?.component === 'mtp')!;
  const projector = catalog.find((m) => m.gguf?.component === 'mmproj')!;
  assert.deepEqual(main.describe().gguf, {
    shards: 2,
    hasNativeMtp: true,
    projectorId: projector.id,
    mtpIds: [head.id],
  });
  assert.deepEqual(
    (await f.models.list()).filter((m) => m.format === 'gguf').map((m) => m.id),
    [main.id],
  );
  assert.deepEqual(
    (await f.models.list({ includeComponents: false }))
      .filter((m) => m.format === 'gguf')
      .map((m) => m.id),
    [main.id],
  );
  for (const asset of [head, projector]) {
    const component = await f.models.get(asset.id);
    await assert.rejects(component.load(), { code: 'model_component' });
    await assert.rejects(component.loadPlan(), { code: 'model_component' });
  }
  await assert.rejects(main.load({ mtpModelId: head.id }), /already contains/);
  await assert.rejects(
    main.loadPlan({ companionPaths: [join(f.directory, 'MTP/mtp-Orion-Q8_0.gguf')] }),
    /already contains/,
  );
  await main.load();
  const args = (await main.status()).runtime!.args as string[];
  assert.equal(args[args.indexOf('--gguf-companion') + 1], await realpath(camera));
  await main.unload();
  await rename(camera, camera + '.offline');
  const weights = join(f.directory, 'Q8_0');
  await rename(weights, weights + '.offline');
  await assert.rejects(main.load(), { status: 404, code: 'model_file_missing' });
  const row = f.database.connection.prepare('SELECT record FROM models WHERE id=?').get(main.id);
  assert.ok(typeof row?.record === 'string');
  const saved = parseJson<ModelRecord>(row.record);
  assert.ok(saved.gguf);
  assert.ok(saved.projector);
  assert.equal(saved.gguf.projectorId, projector.id);
  assert.ok(saved.projector.signature);
  await rename(weights + '.offline', weights);
  for (const read of [() => main.loadPlan(), () => main.analysis()]) {
    await read();
    assert.equal(main.describe().gguf?.projectorId, undefined);
    await rename(camera + '.offline', camera);
    await f.models.refresh();
    assert.equal(main.describe().gguf?.projectorId, projector.id);
    await rename(camera, camera + '.offline');
  }
  await assert.rejects(main.loadPlan({ companionPaths: [camera] }), {
    status: 404,
    code: 'companion_missing',
  });
  await assert.rejects(main.load({ companionPaths: [camera] }), { code: 'companion_missing' });
  await main.load();
  assert.equal(
    ((await main.status()).runtime!.args as string[]).includes('--gguf-companion'),
    false,
  );
  assert.equal(main.describe().gguf?.projectorId, undefined);
  assert.equal(main.describe().summary?.weights?.dense, 8);
  await main.unload();
  await rename(camera + '.offline', camera);
  await f.models.refresh();
  assert.equal(main.describe().gguf?.projectorId, projector.id);
  await writeFile(join(f.directory, 'Other.gguf'), 'weights');
  await f.models.refresh();
  assert.equal(main.describe().gguf?.projectorId, undefined);
  assert.equal(main.describe().summary?.weights?.dense, 8);
  assert.deepEqual(main.describe().gguf?.mtpIds, [head.id]);
  const other = await f.models.get('Other');
  assert.equal(other.describe().gguf?.mtpIds, undefined);
  await writeFile(join(f.directory, 'mmproj-Other.gguf'), 'weights');
  await f.models.refresh();
  assert.equal(other.describe().gguf?.projectorId, undefined);
});

void test('deterministic mode is optional, validated and forwarded at load time', async (t) => {
  const f = await fixture({ runtimeEnvironment: { TYLOINFER_DETERMINISTIC: '0' } });
  t.after(() => f.close());
  await writeFile(
    f.executable,
    fakeEngine.replace(
      'active:active.size,args:',
      'deterministic:process.env.TYLOINFER_DETERMINISTIC,active:active.size,args:',
    ),
  );
  const model = await f.models.get('fixture');
  await assert.rejects(
    model.load({ deterministic: 'false' as unknown as boolean }),
    /deterministic must be boolean/,
  );
  for (const [settings, expected] of [
    [{}, '0'],
    [{ deterministic: true }, '1'],
    [{ deterministic: false }, '0'],
  ] as const) {
    await model.load(settings);
    assert.equal((await model.status()).runtime?.deterministic, expected);
    await model.unload();
  }
});

void test('native MTP companions are validated, forwarded and can replace an external draft', async (t) => {
  const f = await fixture({ runtimeEnvironment: { TEST_PAIR: '1' } });
  t.after(() => f.close());
  await writeFile(
    f.executable,
    fakeEngine.replace(
      "{config:{model_type:'fixture'},tensors:{weight:{shape:[2,2],nbytes:4}}}",
      "{config:{model_type:'fixture'},tensors:process.argv[process.argv.indexOf('--model')+1].endsWith('head.gguf')?{'predictor.block.0.attention.key.weight':{shape:[2,2],nbytes:4}}:{'model.block.0.attention.key.weight':{shape:[2,2],nbytes:4}}}",
    ),
  );
  for (const name of ['main.gguf', 'head.gguf', 'other.gguf'])
    await writeFile(join(f.directory, name), 'weights');
  const main = await f.models.get('main'),
    other = await f.models.get('other');
  const head = (await f.models.list({ includeComponents: true })).find(
    (item) => item.gguf?.component === 'mtp',
  );
  assert.ok(head);
  await assert.rejects(f.models.get(head.name), { code: 'model_not_found' });
  assert.equal((await f.models.get(head.id)).id, head.id);
  await assert.rejects(main.load({ mtpModelId: other.id }), /not a native MTP head/);
  await assert.rejects(
    main.load({ mtpModelId: head.id, draftModelId: other.id }),
    /either native MTP/,
  );
  await main.configure({ draftModelId: other.id });
  await main.load({ mtpModelId: head.id, draftModelId: null });
  const runtime = (await main.status()).runtime as { args: string[] };
  assert.equal(
    runtime.args[runtime.args.indexOf('--gguf-companion') + 1],
    await realpath(join(f.directory, 'head.gguf')),
  );
  assert.equal(runtime.args.includes('--dflash2-model'), false);
  assert.equal(main.describe().settings.mtpModelId, head.id);
  assert.equal(main.describe().settings.draftEnabled, undefined);
  await main.unload();
  await writeFile(
    f.executable,
    (await readFile(f.executable, 'utf8')).replace(
      'active:active.size,args:',
      'nativeMtpLoading:process.env.TYLOINFER_LOAD_NATIVE_MTP,active:active.size,args:',
    ),
  );
  await main.load({ mtpModelId: null, draftEnabled: false, loadNativeMtp: false });
  assert.equal(
    ((await main.status()).runtime as { args: string[] }).args.includes('--gguf-companion'),
    false,
  );
  assert.equal((await main.status()).runtime?.nativeMtpLoading, '0');
});

void test('a paired worker reports loading, forwards concurrency settings and survives a cancelled Jev decision', async (t) => {
  const f = await fixture({ runtimeEnvironment: { TEST_PAIR: '1' } });
  t.after(() => f.close());
  await writeFile(join(f.directory, 'jev.tq'), 'decision weights');
  const model = await f.models.get('fixture');
  await assert.rejects(model.load({ maxConcurrentRequests: 33 }), /1–32/);
  await assert.rejects(model.load({ jevModelId: 'fixture' }), /Jev/);
  const loading = model.load({
    maxConcurrentRequests: 3,
    kvAllocation: 'streaming',
    jevModelId: 'jev',
    jevPriority: 'jev',
  });
  for (let i = 0; i < 100 && !model.describe().loadProgress; i++) await delay(10);
  assert.deepEqual((await model.status()).loadProgress, { completed: 1, total: 2 });
  await loading;
  assert.equal(model.describe().loadProgress, undefined);
  const status = async () => (await model.status()).runtime as { args: string[]; active: number };
  const { args } = await status();
  assert.equal(args[args.indexOf('--continuous-batching') + 1], '3');
  assert.equal(args[args.indexOf('--kv-allocation') + 1], 'streaming');
  assert.equal(args[args.indexOf('--jev-model') + 1], await realpath(join(f.directory, 'jev.tq')));
  assert.equal(args[args.indexOf('--jev-priority') + 1], 'jev');
  assert.equal(args.includes('--jev-ctx-size'), false);
  const controller = new AbortController();
  const media = [
    { type: 'image_url', image_url: { url: 'data:image/png;base64,YQ==' } },
    { type: 'video_url', video_url: { url: 'data:video/mp4;base64,YQ==' } },
  ];
  let cleaned = false;
  model['prepareInput'] = (messages, inputs) => {
    assert.deepEqual(messages, [{ role: 'user', content: media }]);
    assert.equal(inputs.processor, 'paired');
    return Promise.resolve({
      messages: [{ role: 'user', content: '<image><video>' }],
      media: { processor: 'grid_vision' },
      cleanup() {
        cleaned = true;
        return Promise.resolve();
      },
    });
  };
  const decision = model.decide({ state: 'hang', media }, { signal: controller.signal });
  for (let i = 0; i < 100 && !(await status()).active; i++) await delay(10);
  assert.equal((await status()).active, 1);
  controller.abort();
  await assert.rejects(decision, { name: 'AbortError' });
  assert.equal(cleaned, true);
  assert.equal((await status()).active, 0);
  assert.equal((await model.decide({ state: 'ready' })).decision, 'yes');
});

void test('a paired Jev worker keeps its own context independent of the primary model', async (t) => {
  const f = await fixture({
    runtimeEnvironment: { TEST_PAIR: '1' },
    hardware: () =>
      Promise.resolve({
        cpuName: null,
        cpuCores: 1,
        memoryArchitecture: 'unified',
        devices: [],
        host: { totalBytes: 8 * 2 ** 30, availableBytes: 8 * 2 ** 30 },
      }),
    profile: (record) => {
      assert.match(record.path ?? '', /jev\.tq$/);
      return Promise.resolve({
        max_context: 262144,
        fixed_bytes: 0,
        fixed_components: [],
        components: [],
      });
    },
  });
  t.after(() => f.close());
  await writeFile(join(f.directory, 'jev.tq'), 'decision weights');
  const model = await f.models.get('fixture');
  const jev = await f.models.get('jev');
  for (const size of [65536, 262144]) {
    await jev.configure({ contextSize: size, yarn: size === 262144 });
    await model.load({ contextSize: 4096, jevModelId: jev.id });
    const { args } = (await model.status()).runtime as { args: string[] };
    assert.equal(args[args.indexOf('--ctx-size') + 1], '4096');
    assert.equal(args[args.indexOf('--jev-ctx-size') + 1], String(size));
    assert.equal(args.includes('--jev-yarn-context-extension'), size === 262144);
    assert.equal(args.includes('--yarn-context-extension'), false);
    await model.unload();
  }
  await jev.configure({ contextSize: 65536, maxContextSize: 32768 });
  await assert.rejects(model.load({ jevModelId: jev.id }), { code: 'context_limit' });
  await jev.configure({ automaticContext: true, maxContextSize: 131072 });
  await model.load({ jevModelId: jev.id });
  const { args } = (await model.status()).runtime as { args: string[] };
  assert.equal(args[args.indexOf('--jev-ctx-size') + 1], '131072');
});

void test('automatic context loads standalone and paired streamed weights larger than VRAM', async (t) => {
  const GiB = 2 ** 30;
  const f = await fixture({
    runtimeEnvironment: { TEST_PAIR: '1', TYLOINFER_LAYER_WEIGHT_STREAMING: '0' },
    hardware: () =>
      Promise.resolve({
        cpuName: null,
        cpuCores: 1,
        memoryArchitecture: 'discrete',
        host: { totalBytes: 16 * GiB, availableBytes: 16 * GiB },
        devices: [
          {
            id: '0',
            name: 'fixture',
            totalBytes: 8 * GiB,
            availableBytes: 8 * GiB,
            unified: false,
          },
        ],
      }),
    profile: () =>
      Promise.resolve({
        max_context: 262144,
        fixed_bytes: 0,
        fixed_components: [],
        components: [],
        weight_memory: {
          stream_vram_bytes: 2 * GiB,
          stream_ram_bytes: 40 * GiB,
          resident_vram_bytes: 40 * GiB,
        },
      }),
  });
  t.after(() => f.close());
  await useCudaPlanner(f);
  await writeFile(join(f.directory, 'jev.tq'), 'decision weights');
  const model = await f.models.get('fixture');
  const jev = await f.models.get('jev');
  await jev.configure({ automaticContext: true, maxContextSize: 262144 });
  await assert.rejects(jev.load(), { code: 'load_plan_unavailable' });
  // Paired workers explicitly stream even when standalone loading is configured as resident.
  await model.load({ contextSize: 4096, jevModelId: jev.id });
  const { args } = (await model.status()).runtime as { args: string[] };
  assert.equal(args[args.indexOf('--jev-ctx-size') + 1], '262144');
  await model.unload();
  f.models.options.runtimeEnvironment!.TYLOINFER_LAYER_WEIGHT_STREAMING = '1';
  await jev.load();
  assert.equal(jev.describe().state, 'loaded');
});

void test('DeepSeek separates reasoning and final text during generation', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  await writeFile(
    f.executable,
    fakeEngine.replaceAll("model_type:'fixture'", "model_type:'deepseek_v4'"),
  );
  const model = await f.models.get('fixture');
  const events = await Array.fromAsync(
    model.generate([{ role: 'user', content: 'reason</think>answer' }]),
  );
  assert.equal(events.map((event) => event.delta?.reasoning_content).join(''), 'reason');
  assert.equal(events.map((event) => event.delta?.content).join(''), 'answer');
});

void test('a parser cannot hide a late delta after completion from the runtime', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  await writeFile(
    f.executable,
    fakeEngine.replaceAll("model_type:'fixture'", "model_type:'deepseek_v4'"),
  );
  const model = await f.models.get('fixture');
  const run = (content: string) => Array.fromAsync(model.generate([{ role: 'user', content }]));
  await assert.rejects(run('late-marker'), { code: 'runtime_protocol' });
  assert.equal(model.describe().activeRequests, 0);
  const retry = await run('</think>ok');
  assert.equal(retry.map((event) => event.delta?.content).join(''), 'ok');
});

void test('Qwen returns structured tool calls during generation', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  await writeFile(
    f.executable,
    fakeEngine.replaceAll("model_type:'fixture'", "model_type:'qwen3_5'"),
  );
  const model = await f.models.get('fixture');
  const content =
    '<tool_call><function=weather><parameter=city>上海</parameter></function></tool_call>';
  const events = await Array.fromAsync(
    model.generate([{ role: 'user', content }], {
      tools: [{ type: 'function', function: { name: 'weather', parameters: { type: 'object' } } }],
      template: { enable_thinking: false },
    }),
  );
  const call = events.find((event) => event.delta?.tool_calls)?.delta?.tool_calls?.[0];
  assert.equal(call?.function?.name, 'weather');
  assert.ok(call.function.arguments);
  assert.deepEqual(JSON.parse(call.function.arguments), { city: '上海' });
  assert.equal(events.find((event) => event.event === 'complete')?.finish_reason, 'tool_calls');
});

void test('Qwen4 isolates malformed parallel calls and preserves tool text on retry', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  await writeFile(
    f.executable,
    fakeEngine.replaceAll("model_type:'fixture'", "model_type:'qwen4'"),
  );
  const model = await f.models.get('fixture');
  const tools = [
    {
      type: 'function',
      function: {
        name: 'write',
        parameters: {
          type: 'object',
          properties: { text: { type: 'string' } },
        },
      },
    },
  ];
  const text = '<think>literal</think>';
  const call =
    '<tool_call><function=write><parameter=text>' + text + '</parameter></function></tool_call>';
  const generate = (markup: string) =>
    Array.fromAsync(
      model.generate([{ role: 'user', content: '<think>plan</think>' + markup }], { tools }),
    );
  const [good] = await Promise.all([
    generate(call + call),
    assert.rejects(generate(call.replace('</parameter>', '') + call), { code: 'model_adapter' }),
  ]);
  for (const events of [good, await generate(call + call)]) {
    assert.equal(events.map((event) => event.delta?.reasoning_content).join(''), 'plan');
    const calls = events.flatMap((event) => event.delta?.tool_calls ?? []);
    assert.deepEqual(
      calls.map((item) => parseJson<{ text: string }>(item.function!.arguments!).text),
      [text, text],
    );
    assert.equal(events.find((event) => event.event === 'complete')?.finish_reason, 'tool_calls');
  }
  assert.equal(model.describe().activeRequests, 0);
});

void test('a text-only model rejects images and video before decoding', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  const image = [{ type: 'image_url', image_url: { url: 'data:image/png;base64,YWJj' } }];
  await assert.rejects(model.generate([{ role: 'user', content: image }]).next(), {
    code: 'image_unavailable',
  });
  const content = [{ type: 'video_url', video_url: { url: 'data:video/mp4;base64,YWJj' } }];
  await assert.rejects(model.generate([{ role: 'user', content }]).next(), {
    code: 'video_unavailable',
  });
  await assert.rejects(model.decide({ state: 'x', media: image }), { code: 'image_unavailable' });
  await assert.rejects(model.decide({ state: 'x', media: content }), { code: 'video_unavailable' });
  assert.equal(model.describe().activeRequests, 0);
});

void test(
  'preparation is bounded before cloning and cancellation frees waiting requests',
  { timeout: 8000 },
  async (t) => {
    const f = await fixture({ maxRequests: 1 });
    t.after(() => f.close());
    const model = await f.models.get('fixture');
    await model.load();
    const entered = Promise.withResolvers<void>();
    const hold = Promise.withResolvers<void>();
    const first = model.generate([{ role: 'user', content: 'first' }], {}, async () => {
      entered.resolve();
      await hold.promise;
    });
    const reading = first.next();
    await entered.promise;
    const controllers = Array.from({ length: 63 }, () => new AbortController());
    const queued = controllers.map((controller) =>
      model
        .generate([{ role: 'user', content: 'queued' }], { signal: controller.signal })
        .next()
        .catch((error: unknown) => error),
    );
    try {
      assert.equal(model.describe().activeRequests, 64);
      await assert.rejects(model.decide({ state: 'overflow' }), { code: 'runtime_busy' });
      await assert.rejects(model.generate([{ role: 'user', content: 'overflow' }]).next(), {
        code: 'runtime_busy',
      });
      assert.equal(model.describe().activeRequests, 64);
      for (const controller of controllers) controller.abort();
      const cancelled = await Promise.all(queued);
      assert.ok(
        cancelled.every((error) => {
          const value = error as { name?: string; code?: string };
          return value.name === 'AbortError' || value.code === 'cancelled';
        }),
      );
      assert.equal(model.describe().activeRequests, 1);
    } finally {
      hold.resolve();
      for (const controller of controllers) controller.abort();
      await reading;
      await first.return(undefined);
    }
    assert.equal((await model.decide({ state: 'after' })).decision, 'yes');
    assert.equal(model.describe().activeRequests, 0);
  },
);

void test('input byte reservations are shared and released on errors', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  const release = f.models.inputBudget.reserve(1024 ** 3 - 10);
  try {
    await assert.rejects(model.generate([{ role: 'user', content: 'busy' }]).next(), {
      code: 'runtime_busy',
    });
    await assert.rejects(model.decide({ state: 'busy' }), { code: 'runtime_busy' });
    assert.equal(model.describe().activeRequests, 0);
    assert.equal(model.describe().state, 'unloaded');
  } finally {
    release();
  }
  await assert.rejects(model.generate([]).next(), { code: 'empty_messages' });
  f.models.inputBudget.reserve(1024 ** 3)();
});

void test('a failed cache rollback isolates the worker and retries even for unchanged policy', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  f.models.configure({ maxModels: 2 });
  await writeFile(join(f.directory, 'second.tq'), 'weight');
  const first = await f.models.get('fixture');
  const second = await f.models.get('second');
  await first.load();
  await second.load();
  await f.models.policy.configure({ prefixRamBytes: 8192 });
  const changes: number[] = [];
  let cannotRestore = true;
  const status = first.status.bind(first);
  t.mock.method(first, 'status', async () => {
    const result = await status();
    return { ...result, runtime: { ...result.runtime, prefix_cache_ram_max_bytes: 4096 } };
  });
  t.mock.method(first, 'cache', (_action: string, p: Record<string, number>) => {
    changes.push(p.ram_target_bytes!);
    if (cannotRestore && p.ram_target_bytes === 4096) throw new Error('restore failed');
    return Promise.resolve({});
  });
  t.mock.method(second, 'cache', (_action: string, p: Record<string, number>) => {
    if (p.ram_target_bytes === 8192) throw new Error('update failed');
    return Promise.resolve({});
  });
  const policy = f.models.policy;
  await assert.rejects(policy.configure({ prefixRamBytes: 16384 }), {
    code: 'cache_rollback_failed',
  });
  assert.deepEqual(policy.snapshot().outOfSyncModels, [first.id]);
  assert.equal(policy.snapshot().prefixRamBytes, 8192);
  await assert.rejects(first.decide({}), { code: 'cache_out_of_sync' });
  assert.equal((await second.decide({})).decision, 'yes');
  await assert.rejects(policy.configure({ prefixRamBytes: 8192 }), {
    code: 'cache_rollback_failed',
  });
  cannotRestore = false;
  await policy.configure({ prefixRamBytes: 8192 });
  assert.deepEqual(changes, [8192, 4096, 4096, 4096]);
  assert.equal(policy.snapshot().outOfSyncModels, undefined);
  assert.equal((await first.decide({})).decision, 'yes');

  cannotRestore = true;
  await assert.rejects(policy.configure({ prefixRamBytes: 16384 }), {
    code: 'cache_rollback_failed',
  });
  await first.unload();
  await first.load();
  changes.length = 0;
  await policy.configure({ prefixRamBytes: 8192 });
  assert.deepEqual(changes, []);
  assert.equal(policy.snapshot().outOfSyncModels, undefined);
});

void test('a policy change protects the cache snapshot through rollback from direct writes', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  f.models.configure({ maxModels: 2 });
  await writeFile(join(f.directory, 'second.tq'), 'weight');
  const first = await f.models.get('fixture');
  const second = await f.models.get('second');
  await first.load();
  await second.load();
  const policy = f.models.policy;
  await policy.configure({ prefixRamBytes: 8192 });
  const started = Promise.withResolvers<void>();
  const resume = Promise.withResolvers<void>();
  t.mock.method(second, 'status', async () => {
    started.resolve();
    await resume.promise;
    throw new Error('second model unavailable');
  });
  const updating = assert.rejects(
    policy.configure({ prefixRamBytes: 16384 }),
    /second model unavailable/,
  );
  await started.promise;
  try {
    await assert.rejects(first.cache('budget', { ram_target_bytes: 6144 }), {
      code: 'configuration_busy',
    });
    await assert.rejects(first.memoryBudget({}), { code: 'configuration_busy' });
  } finally {
    resume.resolve();
  }
  await updating;
  assert.equal(policy.snapshot().prefixRamBytes, 8192);
  await first.cache('budget', { ram_target_bytes: 6144 });
});

void test('concurrent direct writes exclude policy changes and release the reservation on error', async (t) => {
  const f = await fixture();
  t.after(() => f.close());
  const model = await f.models.get('fixture');
  await model.load();
  const policy = f.models.policy;
  const resume = Promise.withResolvers<void>();
  const engine = (model as unknown as { engine: { request: () => Promise<unknown> } }).engine;
  t.mock.method(engine, 'request', () => resume.promise, { times: 1 });
  const writing = assert.rejects(model.cache('budget', { ram_target_bytes: 6144 }), /write failed/);
  try {
    await assert.rejects(policy.configure({ prefixRamBytes: 8192 }), {
      code: 'configuration_busy',
    });
    await assert.rejects(model.memoryBudget({}), { code: 'configuration_busy' });
  } finally {
    resume.reject(new Error('write failed'));
  }
  await writing;
  await policy.configure({ prefixRamBytes: 8192 });
});

void test('disabling KV quantization also clears the saved QSA codec', () => {
  assert.deepEqual(mergeLoadSettings({ qsaMode: 'tq4' }, { kvQuantizationBits: 0 }), {
    kvQuantizationBits: 0,
  });
});
