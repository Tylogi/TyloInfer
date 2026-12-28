import { createHash } from 'node:crypto';
import { PROVIDER } from './engine.ts';

interface Agent {
  model: { current(): { provider: string } | undefined };
}
interface Execution {
  agent?: Agent;
  name: string;
  arguments: unknown;
  callId: string;
  rootCallId: string;
  toolStep?: object;
  signal: AbortSignal;
}

export interface LoopEvents {
  on(event: 'agent/status', listener: (change: { agent: Agent; status: string }) => void): void;
  on(
    event: 'tools/result',
    listener: (exec: Execution, result: { isError: boolean; content: unknown }) => void,
  ): void;
}

interface LoopContext extends LoopEvents {
  get(key: 'agents'): { get(sessionId: string): Agent | undefined } | undefined;
}

const repetitions = 3;
const maxPeriod = 6;
type Call = { tool: string; result: string; args: string };

function fingerprint(value: unknown) {
  return createHash('sha256')
    .update(JSON.stringify(value) ?? '')
    .digest('base64');
}

function repeating(calls: Call[]) {
  const last = calls.at(-1)!;
  for (let period = 1; period * repetitions <= calls.length; ++period) {
    const start = calls.length - period * repetitions;
    if (
      calls.slice(start + period).every((call, i) => {
        const prior = calls[start + i]!;
        return call.args === prior.args && call.result === prior.result;
      })
    )
      return true;
  }
  // Catch repeated checks separated by incidental reads or duplicate invocations.
  const recent = calls.slice(-maxPeriod);
  if (
    recent.filter((call) => call.args === last.args && call.result === last.result).length >
    repetitions
  )
    return true;
  // An intermittent third tool can break the cadence of an otherwise
  // identical pair. A changed argument or outcome resets that pair.
  const preceding = calls.at(-2);
  if (!preceding || preceding.tool === last.tool) return false;
  let matched = 0;
  for (let i = calls.length - 1; i >= 0; --i) {
    const call = calls[i]!;
    if (call.tool !== last.tool && call.tool !== preceding.tool) continue;
    const expected = matched % 2 === 0 ? last : preceding;
    if (call.args !== expected.args || call.result !== expected.result) return false;
    if (++matched === repetitions * 2) return true;
  }
  return false;
}

// Only retain fingerprints of model-visible outcomes within the current turn.
export function installLoopNotice(ctx: LoopContext) {
  const turns = new WeakMap<
    Agent,
    { calls: Call[]; lastStep?: object; notices: number; pending?: string }
  >();
  ctx.on('agent/status', ({ agent, status }) => {
    if (status === 'idle') turns.delete(agent);
  });
  ctx.on('tools/result', (exec, result) => {
    const agent = exec.agent;
    if (!agent || !exec.toolStep || exec.callId !== exec.rootCallId || exec.signal.aborted) return;
    if (agent.model.current()?.provider !== PROVIDER) {
      turns.delete(agent);
      return;
    }
    if (!turns.has(agent)) turns.set(agent, { calls: [], notices: 0 });
    const turn = turns.get(agent)!;
    // Parallel siblings are a single decision, not independent retries.
    turn.pending = undefined;
    if (turn.notices >= 2) return;
    if (turn.lastStep === exec.toolStep) {
      turn.calls.length = 0;
      return;
    }
    turn.lastStep = exec.toolStep;
    const calls = turn.calls;
    try {
      calls.push({
        tool: exec.name,
        args: fingerprint(exec.arguments),
        result: fingerprint([exec.name, result.isError, result.content]),
      });
    } catch {
      calls.length = 0;
      return;
    }
    if (calls.length > maxPeriod * repetitions) calls.shift();
    if (!repeating(calls)) return;
    calls.length = 0;
    turn.pending = exec.callId;
  });

  // Only annotate the next inference. Inserting this into the conversation
  // would replay the instruction on unrelated follow-ups.
  return (sessionId: string, callId: string | undefined) => {
    const agent = ctx.get('agents')?.get(sessionId);
    const turn = agent && turns.get(agent);
    if (!turn?.pending) return;
    const pending = turn.pending;
    turn.pending = undefined;
    if (pending !== callId) return;
    return turn.notices++ === 0
      ? 'Repeated tool calls returned unchanged results. Do not repeat the same actions. If the task is complete, reply now with the result. Otherwise identify the missing evidence and take a different action.'
      : 'The same actions repeated after the reminder. Give a concise progress report now using the results already available. State any remaining problem without repeating the same tool calls.';
  };
}
