import assert from 'node:assert/strict';
import test from 'node:test';
import { modelOutput, outputDialect, ToolCallBatch } from '../../shared/inference/model-output.ts';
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
const complete: GenerationEvent = {
  event: 'complete',
  finish_reason: 'stop',
  metrics: { elapsed: 4 },
};
const delta = (content: string): GenerationEvent => ({ event: 'delta', delta: { content } });

function collect(events: GenerationEvent[], reason = 'tool_calls') {
  const batch = new ToolCallBatch();
  for (const event of events) batch.append(event.delta);
  return batch.finish(reason).map(({ call }) => call);
}

void test('native output stays visible before any reasoning tag and after empty thinking', async () => {
  for (const dialect of ['qwen', 'glm'] as const) {
    for (const prefix of ['', '<think></think>']) {
      const { transform } = modelOutput(dialect, {});
      const events: GenerationEvent[] = [];
      for (const part of prefix + 'plain answer') events.push(...(await transform(delta(part))));
      assert.equal(events.map((event) => event.delta?.content).join(''), 'plain answer');
      assert.ok(events.every((event) => !event.delta?.reasoning_content));
    }
  }
});

void test('disabled thinking preserves literal tags in the answer', async () => {
  for (const dialect of ['qwen', 'glm', 'dsml', 'dsml41'] as const) {
    const { transform } = modelOutput(dialect, { reasoningEffort: 'none' });
    const answer = delta('Example: <think>literal</think> keeps the rest.');
    assert.deepEqual(await transform(answer), [answer]);
    assert.deepEqual(await transform(delta('<think>unclosed')), [delta('<think>unclosed')]);
  }
});

void test('only enabled DSML assumes an implicit reasoning opener', async () => {
  for (const reasoningEffort of [undefined, 'none']) {
    const { transform } = modelOutput('dsml', { reasoningEffort });
    const text = 'first';
    assert.deepEqual(
      await transform(delta(text)),
      reasoningEffort === 'none'
        ? [delta(text)]
        : [{ event: 'delta', delta: { reasoning_content: text } }],
    );
  }
});

void test('normal completion flushes partial reasoning tags while truncation hides them', async () => {
  for (const suffix of ['<th', '<think', '</think']) {
    for (const reason of ['stop', 'length']) {
      const output = modelOutput(outputDialect('qwen4')!, {});
      const events = [
        ...(await output.transform(delta('<think>reason</think>visible' + suffix))),
        ...(await output.transform({ ...complete, finish_reason: reason })),
      ];
      assert.equal(
        events.map((e) => e.delta?.content).join(''),
        'visible' + (reason === 'stop' ? suffix : ''),
      );
    }
  }
});

const qwen =
  '<tool_call><function=write><parameter=title>1</parameter><parameter=count>3</parameter></function></tool_call>';
const glm =
  '<tool_call>write<arg_key>title</arg_key><arg_value>1</arg_value><arg_key>count</arg_key><arg_value>3</arg_value></tool_call>';
const invoke =
  '<｜DSML｜invoke name="write"><｜DSML｜parameter name="title" string="true">1</｜DSML｜parameter><｜DSML｜parameter name="count" string="false">3</｜DSML｜parameter></｜DSML｜invoke>';
const dsml = '<｜DSML｜tool_calls>' + invoke.repeat(2) + '</｜DSML｜tool_calls>';

for (const [architecture, markup] of Object.entries({
  qwen3_5_text: qwen.repeat(2),
  qwen4: qwen.repeat(2),
  qwen4_text: qwen.repeat(2),
  qwen4_exp: qwen.repeat(2),
  qwen4_moe: qwen.repeat(2),
  glm5_next: glm.repeat(2),
  glm_5_3: glm.repeat(2),
  deepseek_v4: dsml,
  deepseek_v41: dsml.replaceAll('tool_calls', 'calls').replaceAll('｜DSML｜', '｜DSML｜ '),
})) {
  void test(
    architecture + ' handles split tags and parallel calls without a Python parser',
    async () => {
      const dialect = outputDialect(architecture);
      assert.ok(dialect, architecture);
      const prepared = modelOutput(dialect, { tools });
      assert.equal(prepared.reasoningFormat, architecture.startsWith('deepseek') ? 'none' : 'auto');
      const events: GenerationEvent[] = [];
      for (const char of '<think>想</think>ok' + markup + '!')
        events.push(...(await prepared.transform(delta(char))));
      assert.equal(events.map((e) => e.delta?.reasoning_content).join(''), '想');
      assert.equal(events.map((e) => e.delta?.content).join(''), 'ok!');
      const fragments = events.flatMap((e) => e.delta?.tool_calls ?? []);
      assert.deepEqual(
        fragments.map((call) => call.index),
        [0, 0, 1, 1],
      );
      assert.equal(fragments[0]?.function?.name, 'write');
      assert.ok(fragments[1]?.function?.arguments);
      assert.deepEqual(await prepared.transform(complete), [
        { ...complete, finish_reason: 'tool_calls' },
      ]);
      const callsList = collect(events);
      assert.notEqual(callsList[0]?.id, callsList[1]?.id);
      for (const call of callsList) {
        assert.equal(call.function?.name, 'write');
        assert.deepEqual(JSON.parse(call.function.arguments), { title: '1', count: 3 });
      }
    },
  );
}

void test('native deltas and usage pass through without a second tool call', async () => {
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

void test('reasoning markers in tool parameters survive chunk boundaries and parallel calls', async () => {
  const title = 'before<think>literal</think>\nafter';
  for (const [dialect, markup] of [
    ['qwen', qwen],
    ['glm', glm],
    ['dsml', dsml],
  ] as const) {
    const calls = markup.replaceAll('>1<', '>' + title + '<');
    const source = '<think>plan</think>' + calls + 'visible' + calls;
    for (const chunks of [[source], [...source]]) {
      const parser = modelOutput(dialect, { tools });
      const out: GenerationEvent[] = [];
      for (const chunk of chunks) out.push(...(await parser.transform(delta(chunk))));
      out.push(...(await parser.transform(complete)));
      assert.equal(out.map((e) => e.delta?.reasoning_content).join(''), 'plan');
      assert.equal(out.map((e) => e.delta?.content).join(''), 'visible');
      const batch = collect(out);
      assert.equal(batch.length, dialect === 'dsml' ? 4 : 2);
      for (const call of batch) {
        const args = JSON.parse(call.function.arguments) as { title?: unknown };
        assert.equal(args.title, title);
      }
    }
  }
});

void test('XML string literals and large integer arguments survive streaming', async () => {
  const { transform } = modelOutput('qwen', { tools, reasoningEffort: 'none' });
  const title = 'a</parameter>b</tool_call>c';
  const [out] = await transform(
    delta(qwen.replace('>1<', '>' + title + '<').replace('>3<', '>9007199254740993<')),
  );
  await transform(complete);
  assert.equal(
    out?.delta?.tool_calls?.[0]?.function?.arguments,
    '{"title":"' + title + '","count":9007199254740993}',
  );
});

void test('request state is isolated and honours cancellation and disabled parsing', async () => {
  const controller = new AbortController();
  const first = modelOutput('qwen', { tools, signal: controller.signal });
  const second = modelOutput('qwen', {
    tools,
    reasoningEffort: 'none',
    toolChoice: 'none',
  });
  assert.deepEqual(await first.transform(delta('<think>why</thi')), [
    { event: 'delta', delta: { reasoning_content: 'why' } },
  ]);
  assert.deepEqual(await second.transform(delta(qwen)), [delta(qwen)]);
  assert.deepEqual(await first.transform(delta('nk>yes<thi')), [delta('yes')]);
  assert.deepEqual(await first.transform(complete), [delta('<thi'), complete]);
  controller.abort();
  await assert.rejects(first.transform(delta('late')), { name: 'AbortError' });
});

void test('interrupted tool batches never turn cancellation or token limits into tool actions', async () => {
  for (const [dialect, call] of [
    ['qwen', qwen],
    ['glm', glm],
    ['dsml', dsml],
  ] as const) {
    for (const finish_reason of ['cancelled', 'length']) {
      for (const suffix of ['', call.slice(0, -1)]) {
        const { transform } = modelOutput(dialect, { tools, reasoningEffort: 'none' });
        const terminal = { ...complete, finish_reason };
        const sent = await transform(delta('before' + call + suffix));
        assert.equal(sent[0]?.delta?.content, 'before');
        assert.ok(sent[0]?.delta?.tool_calls?.length);
        assert.deepEqual(collect(sent, finish_reason), []);
        assert.deepEqual(await transform(terminal), [terminal]);
      }
    }
  }
});

void test('a trailing comparison operator is text even with reasoning and tools enabled', async () => {
  for (const tagged of [true, false]) {
    for (const enabled of [true, false]) {
      const { transform } = modelOutput('qwen', {
        reasoningEffort: tagged ? 'on' : 'none',
        tools: enabled ? tools : [],
      });
      const chunks = [
        ...(await transform(delta((tagged ? '<think>reason</think>' : '') + 'value '))),
        ...(await transform(delta('<'))),
        ...(await transform(complete)),
      ];
      assert.equal(chunks.map((item) => item.delta?.content).join(''), 'value <');
      assert.deepEqual(chunks.at(-1), complete);
    }
  }
});

void test('a trailing comparison stays in ordinary output at stop or token limit', async () => {
  for (const end of ['<', '<t', '</']) {
    for (const finish_reason of ['stop', 'length']) {
      for (const enabled of [false, true]) {
        for (const tagged of [false, true]) {
          const wire = (tagged ? '<think>reason</think>' : '') + 'x' + end;
          for (const parts of [[wire], [...wire]]) {
            const { transform } = modelOutput('qwen', {
              reasoningEffort: tagged ? 'on' : 'none',
              tools: enabled ? tools : [],
            });
            const chunks: GenerationEvent[] = [];
            for (const part of parts) chunks.push(...(await transform(delta(part))));
            chunks.push(...(await transform({ ...complete, finish_reason })));
            assert.equal(chunks.map((item) => item.delta?.content).join(''), 'x' + end);
          }
        }
      }
    }
  }
});

void test('reasoning separators and answer newlines do not depend on frame boundaries', async () => {
  const text = '<think>working</think>\r\n\n  line one\n\nline two\n';
  const cases = Array.from({ length: text.length + 1 }, (_, i) => [
    text.slice(0, i),
    text.slice(i),
  ]);
  for (const chunks of [...cases, [...text]]) {
    const { transform } = modelOutput('qwen', { tools });
    const out: GenerationEvent[] = [];
    for (const chunk of chunks) out.push(...(await transform(delta(chunk))));
    out.push(...(await transform(complete)));
    assert.equal(out.map((e) => e.delta?.reasoning_content).join(''), 'working');
    assert.equal(out.map((e) => e.delta?.content).join(''), '  line one\n\nline two\n');
  }
});

void test('reasoning boundaries preserve ordinary text across every split point', async () => {
  for (const suffix of ['<threshold', '<this>', '</a>', '</thickness>', '<']) {
    const text = '<think>reason</think>value ' + suffix;
    for (let offset = 0; offset <= text.length; ++offset) {
      for (const finish_reason of ['length', 'stop']) {
        const { transform } = modelOutput('qwen', { tools });
        const chunks = [
          ...(await transform(delta(text.slice(0, offset)))),
          ...(await transform(delta(text.slice(offset)))),
          ...(await transform({ ...complete, finish_reason })),
        ];
        assert.equal(chunks.map((item) => item.delta?.content).join(''), 'value ' + suffix);
      }
    }
  }
});

void test('streaming tool values keep indentation, empty lines and trailing spaces', async () => {
  for (const value of [
    '    return 1\n',
    '  ',
    '\n\tfirst\r\n\r\n',
    '  line  ',
    '',
    '    <text>  ',
  ]) {
    const framed = '\n' + value + '\n';
    const inline = value.startsWith('\n') && value.endsWith('\n') ? framed : value;
    for (const [dialect, wire] of [
      ['qwen', qwen.replace('>1<', '>' + framed + '<')],
      ['qwen', qwen.replace('>1<', '>' + inline + '<')],
      ['glm', glm.replace('>1<', '>' + value + '<')],
      ['dsml', dsml.replaceAll('>1<', '>' + value + '<')],
    ] as const) {
      for (const parts of [[wire], [...wire]]) {
        const parser = modelOutput(dialect, { tools, reasoningEffort: 'none' });
        const events: GenerationEvent[] = [];
        for (const part of parts) events.push(...(await parser.transform(delta(part))));
        events.push(...(await parser.transform(complete)));
        const [call] = collect(events);
        assert.equal(call?.function?.name, 'write');
        const args = JSON.parse(call.function.arguments) as {
          title?: unknown;
          count?: unknown;
        };
        assert.equal(args.title, value);
        assert.equal(args.count, 3);
      }
    }
  }
});

void test('an incomplete tool argument cannot consume the following parallel call', async () => {
  for (const [dialect, call, end] of [
    ['qwen', qwen.replace(/<parameter=count>.*?<\/parameter>/, ''), '</parameter>'],
    ['glm', glm.replace(/<arg_key>count.*?<\/arg_value>/, ''), '</arg_value>'],
  ] as const) {
    for (const first of [call.replace(end, ''), call.slice(0, call.indexOf(end))]) {
      for (const pieces of [[first + call], [first, ...call]]) {
        const parser = modelOutput(dialect, { tools, reasoningEffort: 'none' });
        await assert.rejects(
          async () => {
            for (const part of pieces) await parser.transform(delta(part));
            await parser.transform(complete);
          },
          { code: 'model_adapter' },
        );
      }
    }
  }
});

void test('a truncated DSML value cannot absorb another call or parameter', async () => {
  for (const dialect of ['dsml', 'dsml41'] as const) {
    const tag = dialect === 'dsml' ? 'tool_calls' : 'calls';
    const prefix = dialect === 'dsml' ? '\uff5cDSML\uff5c' : '\uff5cDSML\uff5c ';
    const open = '<' + prefix + tag + '>';
    const unit = invoke.replaceAll('\uff5cDSML\uff5c', prefix);
    for (const next of [unit, unit.slice(unit.indexOf('<' + prefix + 'parameter'))]) {
      const text = open + unit.slice(0, unit.indexOf('</')) + next + '</' + open.slice(1);
      for (const parts of [[text], [...text]]) {
        const { transform } = modelOutput(dialect, { tools, reasoningEffort: 'none' });
        await assert.rejects(
          async () => {
            for (const part of parts) await transform(delta(part));
            await transform(complete);
          },
          { code: 'model_adapter' },
        );
      }
    }
  }
});

void test('function names and descriptions use the HTTP validation limits', () => {
  const name = '01 tool+新'.padEnd(256, 'x');
  modelOutput('glm', {
    tools: [
      {
        type: 'function',
        function: { name, description: 'x'.repeat(8193), parameters: null, strict: null },
      },
      { type: 'function', function: { name: 'another', description: null } },
    ],
  });
  for (const invalid of [' ', name + 'x', 'bad\0name'])
    assert.throws(
      () => modelOutput('glm', { tools: [{ type: 'function', function: { name: invalid } }] }),
      {
        status: 400,
        param: 'tools[0].function.name',
      },
    );
});

void test('invalid tool definitions, unknown tools and incomplete arguments fail closed', async () => {
  assert.throws(() => modelOutput('glm', { responseFormat: { type: 'bogus' } }), {
    status: 400,
    param: 'response_format',
  });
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
      reasoningEffort: 'none',
    });
    await assert.rejects(
      async () => {
        await transform(delta(bad));
        await transform(complete);
      },
      { status: 502 },
    );
  }
});
