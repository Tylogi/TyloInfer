import { createInterface } from 'node:readline';
if (process.argv.includes('--runtime-info-json')) {
  console.log(JSON.stringify({ backend: 'metal' }));
  process.exit(0);
}
if (process.argv.includes('--inspect-model-json')) {
  console.log(JSON.stringify({ config: { model_type: 'fixture' }, tensors: { 'model.block.0.attention.q.weight': { nbytes: 32768, dtype: 'Q4_K' } } }));
  process.exit(0);
}
const model = process.argv[process.argv.indexOf('--model-name') + 1];
const pending = new Set();
const send = frame => process.stdout.write(JSON.stringify(frame) + '\n');
if (process.argv.includes('--progressive-load')) {
  for (let n = 1; n <= 5; n++) {
    await new Promise(resolve => setTimeout(resolve, 180));
    send({ type: 'load_progress', phase: 'experts', completed: n * 1000, total: 5000 });
  }
}
send({ type: 'ready' });
createInterface({ input: process.stdin }).on('line', line => {
  const { id, op, params = {} } = JSON.parse(line);
  if (op === 'health') send({ id, type: 'result', data: { status: 'ok', model, model_type: 'fixture', vision_available: process.argv.includes('--fixture-vision') } });
  else if (op === 'generate') {
    const text = params.input.messages.at(-1).content;
    if (text === 'fixture:tools' || text === 'fixture:truncated-tool') {
      send({ id, type: 'event', data: { event: 'delta', delta: { reasoning_content: 'Thinking' } } });
      send({ id, type: 'event', data: { event: 'delta', delta: { tool_calls: [{ index: 0, id: 'call-1', type: 'function', function: { name: 'weather', arguments: '{"city":' } }] } } });
      if (text === 'fixture:tools') send({ id, type: 'event', data: { event: 'delta', delta: { tool_calls: [{ index: 0, function: { arguments: '"上海"}' } }] } } });
    } else send({ id, type: 'event', data: { event: 'delta', delta: { content: typeof text === 'string' ? text : 'answer' } } });
    if (text === 'wait') { pending.add(id); return; }
    const finish = text === 'fixture:tools' ? 'tool_calls' : text === 'fixture:canceled' ? 'cancelled' : ['fixture:length', 'fixture:truncated-tool'].includes(text) ? 'length' : 'stop';
    send({ id, type: 'event', data: { event: 'complete', finish_reason: finish } });
    send({ id, type: 'event', data: { event: 'usage', usage: { prompt_tokens: 2, completion_tokens: 3, total_tokens: 5, ...(text === 'fixture:tools' ? { prompt_tokens_details: { cached_tokens: 1 } } : {}) } } });
    send({ id, type: 'done' });
  } else if (op === 'request.cancel') {
    if (pending.delete(params.target_id)) send({ id: params.target_id, type: 'done' });
    if (id) send({ id, type: 'result', data: { cancelled: true } });
  } else if (op === 'shutdown') process.exit(0);
  else send({ id, type: 'result', data: { status: 'ok' } });
});
