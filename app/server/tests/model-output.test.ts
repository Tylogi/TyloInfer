import assert from 'node:assert/strict';
import test from 'node:test';
import { ModelAdapter } from '../../shared/inference/model-adapter.ts';
import { modelOutput, outputDialect } from '../../shared/inference/model-output.ts';
import type { GenerationEvent } from '../../shared/inference/types.ts';

const tools = [
  {
    type: 'function',
    function: {
      name: 'write',
      parameters: {
        type: 'object',
        properties: { title: { type: 'string' }, count: { type: 'integer' } },
      },
    },
  },
];
const adapter = new ModelAdapter();
const record = { id: 'test', name: 'test', source: 'local' as const, bytes: 0 };
const complete: GenerationEvent = {
  event: 'complete',
  finish_reason: 'stop',
  metrics: { elapsed: 4 },
};
const delta = (content: string): GenerationEvent => ({ event: 'delta', delta: { content } });
const qwen =
  '<tool_call><function=write><parameter=title>1</parameter><parameter=count>3</parameter></function></tool_call>';
const glm =
  '<tool_call>write<arg_key>title</arg_key><arg_value>1</arg_value><arg_key>count</arg_key><arg_value>3</arg_value></tool_call>';
const invoke =
  '<｜DSML｜invoke name="write"><｜DSML｜parameter name="title" string="true">1</｜DSML｜parameter><｜DSML｜parameter name="count" string="false">3</｜DSML｜parameter></｜DSML｜invoke>';
const dsml = '<｜DSML｜tool_calls>' + invoke.repeat(2) + '</｜DSML｜tool_calls>';

for (const [architecture, markup] of Object.entries({
  qwen3_5_text: qwen.repeat(2),
  qwen4_moe: qwen.repeat(2),
  glm5_next: glm.repeat(2),
  glm_5_3: glm.repeat(2),
  deepseek_v4: dsml,
  deepseek_v41: dsml.replaceAll('tool_calls', 'calls').replaceAll('｜DSML｜', '｜DSML｜ '),
})) {
  test(
    architecture + ' handles split tags and parallel calls without a Python parser',
    async () => {
      const prepared = architecture.startsWith('deepseek')
        ? modelOutput(outputDialect(architecture)!, { tools })
        : await adapter.prepare({ ...record, architecture }, [{ role: 'user', content: 'hello' }], {
            tools,
          });
      assert.equal(prepared.reasoningFormat, architecture.startsWith('deepseek') ? 'none' : 'auto');
      const events: GenerationEvent[] = [];
      for (const char of '<think>想</think>ok' + markup + '!')
        events.push(...(await prepared.transform!(delta(char))));
      assert.equal(events.map((e) => e.delta?.reasoning_content).join(''), '想');
      assert.equal(events.map((e) => e.delta?.content).join(''), 'ok!');
      assert.ok(events.every((e) => !e.delta?.tool_calls));
      const [calls, done] = await prepared.transform!(complete);
      assert.deepEqual(done, { ...complete, finish_reason: 'tool_calls' });
      const callsList = calls!.delta!.tool_calls!;
      assert.deepEqual(
        callsList.map((call) => call.index),
        [0, 1],
      );
      assert.notEqual(callsList[0]?.id, callsList[1]?.id);
      for (const call of callsList) {
        assert.equal(call.function?.name, 'write');
        assert.deepEqual(JSON.parse(call.function!.arguments!), { title: '1', count: 3 });
      }
      if ('cleanup' in prepared) await prepared.cleanup();
    },
  );
}

test('native deltas and usage pass through without a second tool call', async () => {
  const { transform } = modelOutput('qwen', { tools });
  const native: GenerationEvent = {
    event: 'delta',
    request_id: 'id',
    delta: { reasoning_content: 'why', tool_calls: [{ index: 0, id: 'native' }] },
  };
  const usage: GenerationEvent = {
    event: 'usage',
    usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 },
  };
  assert.deepEqual(await transform(native), [native]);
  assert.deepEqual(await transform(delta('text' + qwen)), [delta('text')]);
  assert.deepEqual(await transform(usage), [usage]);
  assert.deepEqual(await transform(complete), [complete]);
});

test('XML string literals and large integer arguments survive streaming', async () => {
  const { transform } = modelOutput('qwen', { tools, template: { enable_thinking: false } });
  const title = 'a</parameter>b</tool_call>c';
  await transform(
    delta(qwen.replace('>1<', '>' + title + '<').replace('>3<', '>9007199254740993<')),
  );
  const [out] = await transform(complete);
  assert.equal(
    out?.delta?.tool_calls?.[0]?.function?.arguments,
    '{"title":"' + title + '","count":9007199254740993}',
  );
});

test('request state is isolated and honours cancellation and disabled parsing', async () => {
  const controller = new AbortController();
  const first = modelOutput('qwen', { tools, signal: controller.signal });
  const second = modelOutput('qwen', {
    tools,
    template: { enable_thinking: false },
    toolChoice: 'none',
  });
  assert.deepEqual(await first.transform(delta('why</thi')), [
    { event: 'delta', delta: { reasoning_content: 'why' } },
  ]);
  assert.deepEqual(await second.transform(delta(qwen)), [delta(qwen)]);
  assert.deepEqual(await first.transform(delta('nk>yes<thi')), [delta('yes')]);
  assert.deepEqual(await first.transform(complete), [complete]);
  controller.abort();
  await assert.rejects(first.transform(delta('late')), { name: 'AbortError' });
});

test('invalid tool definitions, unknown tools and incomplete arguments fail closed', async () => {
  assert.throws(() => modelOutput('glm', { tools: [{ function: { name: 'bad name' } }] }), {
    status: 422,
  });
  assert.throws(() => modelOutput('glm', { responseFormat: { type: 'bogus' } }), { status: 422 });
  for (const bad of [
    qwen.replace('write', 'unknown'),
    qwen.replace('count', 'title'),
    qwen.replace('>3<', '>x<'),
    '<tool_ca',
    qwen.slice(0, -1),
    dsml.replace(' string="true"', ''),
  ]) {
    const { transform } = modelOutput(bad.includes('DSML') ? 'dsml' : 'qwen', {
      tools,
      template: { enable_thinking: false },
    });
    await assert.rejects(
      async () => {
        await transform(delta(bad));
        await transform(complete);
      },
      { status: 422 },
    );
  }
});
