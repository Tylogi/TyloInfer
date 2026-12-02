import { createInterface } from 'node:readline';
const model = process.argv[process.argv.indexOf('--model-name') + 1];
const pending = new Set();
const send = frame => process.stdout.write(JSON.stringify({ v: 1, ...frame }) + '\n');
send({ type: 'ready' });
createInterface({ input: process.stdin }).on('line', line => {
  const { id, op, params = {} } = JSON.parse(line);
  if (op === 'health') send({ id, type: 'result', data: { status: 'ok', model, model_type: 'fixture' } });
  else if (op === 'generate') {
    const text = params.input.messages.at(-1).content;
    send({ id, type: 'event', data: { event: 'delta', delta: { content: typeof text === 'string' ? text : 'answer' } } });
    if (text === 'wait') { pending.add(id); return; }
    send({ id, type: 'event', data: { event: 'complete', finish_reason: 'stop' } });
    send({ id, type: 'event', data: { event: 'usage', usage: { prompt_tokens: 2, completion_tokens: 3, total_tokens: 5 } } });
    send({ id, type: 'done' });
  } else if (op === 'request.cancel') {
    if (pending.delete(params.target_id)) send({ id: params.target_id, type: 'done' });
    if (id) send({ id, type: 'result', data: { cancelled: true } });
  } else if (op === 'shutdown') process.exit(0);
  else send({ id, type: 'result', data: { status: 'ok' } });
});
