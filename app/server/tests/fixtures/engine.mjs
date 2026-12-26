import { createInterface } from 'node:readline';
if (process.argv.includes('--runtime-info-json')) {
  console.log(JSON.stringify({ backend: 'metal' }));
  process.exit(0);
}
if (process.argv.includes('--inspect-model-json')) {
  console.log(
    JSON.stringify({
      config: { model_type: 'fixture' },
      tensors: { 'model.block.0.attention.q.weight': { nbytes: 32768, dtype: 'Q4_K' } },
    }),
  );
  process.exit(0);
}
const model = process.argv[process.argv.indexOf('--model-name') + 1];
const pending = new Set();
const send = (frame) => process.stdout.write(JSON.stringify(frame) + '\n');
if (process.argv.includes('--progressive-load')) {
  for (let n = 1; n <= 5; n++) {
    await new Promise((resolve) => setTimeout(resolve, 180));
    send({ type: 'load_progress', phase: 'experts', completed: n * 1000, total: 5000 });
  }
}
send({ type: 'ready' });
createInterface({ input: process.stdin }).on('line', (line) => {
  const { id, op, params = {} } = JSON.parse(line);
  if (op === 'health')
    send({
      id,
      type: 'result',
      data: {
        status: 'ok',
        model,
        model_type: 'fixture',
        vision_available: process.argv.includes('--fixture-vision'),
      },
    });
  else if (op === 'generate') {
    const input = params.input.messages.at(-1).content;
    const text = input === 'fixture:parallel-policy' ? String(params.parallel_tool_calls) : input;
    if (text === 'fixture:exit-worker') process.exit(1);
    if (text === 'fixture:exact-id') {
      send({
        id,
        type: 'event',
        data: {
          event: 'delta',
          delta: {
            tool_calls: [
              {
                index: 0,
                id: 'lookup',
                type: 'function',
                function: {
                  name: 'lookup',
                  arguments: '{"keys":[9007199254740993,-10000000000000001]}',
                },
              },
            ],
          },
        },
      });
      send({ id, type: 'event', data: { event: 'complete', finish_reason: 'tool_calls' } });
      send({ id, type: 'done' });
      return;
    }
    if (
      [
        'fixture:missing-tool-id',
        'fixture:invalid-tool-args',
        'fixture:missing-tool',
        'fixture:invalid-tool-type',
        'fixture:failed-finish',
      ].includes(text)
    ) {
      if (text !== 'fixture:missing-tool') {
        send({
          id,
          type: 'event',
          data: {
            event: 'delta',
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: 'ok',
                  type: 'function',
                  function: { name: 'read', arguments: '{}' },
                },
                {
                  index: 1,
                  id: text === 'fixture:missing-tool-id' ? undefined : 'bad',
                  type: text === 'fixture:invalid-tool-type' ? 'other' : 'function',
                  function: {
                    name: 'read',
                    arguments: text === 'fixture:invalid-tool-args' ? '{"key":' : '{}',
                  },
                },
              ],
            },
          },
        });
      }
      send({
        id,
        type: 'event',
        data: {
          event: 'complete',
          finish_reason: text === 'fixture:failed-finish' ? 'error' : 'tool_calls',
        },
      });
      send({ id, type: 'done' });
      return;
    }
    if (
      [
        'fixture:parallel-tools',
        'fixture:park-tools',
        'fixture:changed-id',
        'fixture:duplicate-id',
      ].includes(text)
    ) {
      const delta = (tool_calls) =>
        send({ id, type: 'event', data: { event: 'delta', delta: { tool_calls } } });
      delta([
        {
          index: 0,
          id: 'read-1',
          type: 'function',
          function: { name: 'read', arguments: '{"part":' },
        },
        {
          index: 1,
          id: text === 'fixture:duplicate-id' ? 'read-1' : 'read-2',
          type: 'function',
          function: { name: 'read', arguments: '{"part":' },
        },
      ]);
      if (text === 'fixture:park-tools') {
        pending.add(id);
        return;
      }
      delta([
        { index: 1, function: { arguments: '2}' } },
        {
          index: 0,
          ...(text === 'fixture:changed-id' ? { id: 'other' } : {}),
          function: { arguments: '1}' },
        },
      ]);
      send({ id, type: 'event', data: { event: 'complete', finish_reason: 'tool_calls' } });
      send({ id, type: 'done' });
      return;
    }
    if (text === 'fixture:tools' || text === 'fixture:truncated-tool') {
      send({
        id,
        type: 'event',
        data: { event: 'delta', delta: { reasoning_content: 'Thinking' } },
      });
      send({
        id,
        type: 'event',
        data: {
          event: 'delta',
          delta: {
            tool_calls: [
              {
                index: 0,
                id: 'call-1',
                type: 'function',
                function: { name: 'weather', arguments: '{"city":' },
              },
            ],
          },
        },
      });
      if (text === 'fixture:tools')
        send({
          id,
          type: 'event',
          data: {
            event: 'delta',
            delta: { tool_calls: [{ index: 0, function: { arguments: '"上海"}' } }] },
          },
        });
    } else
      send({
        id,
        type: 'event',
        data: { event: 'delta', delta: { content: typeof text === 'string' ? text : 'answer' } },
      });
    if (text === 'fixture:flood') {
      pending.add(id);
      for (let i = 0; i < 512; i++)
        send({ id, type: 'event', data: { event: 'delta', delta: { content: 'chunk' } } });
      return;
    }
    if (text === 'wait') {
      pending.add(id);
      return;
    }
    const finish =
      text === 'fixture:tools'
        ? 'tool_calls'
        : text === 'fixture:canceled'
          ? 'cancelled'
          : ['fixture:length', 'fixture:truncated-tool'].includes(text)
            ? 'length'
            : 'stop';
    send({ id, type: 'event', data: { event: 'complete', finish_reason: finish } });
    send({
      id,
      type: 'event',
      data: {
        event: 'usage',
        usage: {
          prompt_tokens: 2,
          completion_tokens: 3,
          total_tokens: 5,
          ...(text === 'fixture:tools' ? { prompt_tokens_details: { cached_tokens: 1 } } : {}),
        },
      },
    });
    send({ id, type: 'done' });
  } else if (op === 'request.cancel') {
    if (pending.delete(params.target_id)) send({ id: params.target_id, type: 'done' });
    if (id) send({ id, type: 'result', data: { cancelled: true } });
  } else if (op === 'shutdown') process.exit(0);
  else send({ id, type: 'result', data: { status: 'ok' } });
});
