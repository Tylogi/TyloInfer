import type { GenerationRecord, Message, Session } from '@shared/types/api';

export type GenerationFrame =
  | { type: 'accepted'; requestId: string; session: Session }
  | { type: 'delta'; delta: { content?: string; reasoning_content?: string; tool_calls?: Array<{ index: number; function?: { name?: string; arguments?: string } }> } }
  | { type: 'usage'; usage: Record<string, unknown> }
  | { type: 'complete'; request: GenerationRecord; session: Session; messages: Message[] }
  | { type: 'error'; error: { code: string; message: string } };

function record(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

export function validateGenerationFrame(value: unknown, eventName: string, sessionId: string, requestId: string): GenerationFrame {
  if (!record(value)) throw new Error('Server returned an invalid generation event');
  if (eventName === 'accepted' && value.requestId === requestId && record(value.session) && value.session.id === sessionId && Number.isSafeInteger(value.session.revision)) {
    return { type: 'accepted', requestId, session: value.session as unknown as Session };
  }
  if (eventName === 'delta' && record(value.delta)) {
    const delta = value.delta;
    if (delta.content !== undefined && typeof delta.content !== 'string' || delta.reasoning_content !== undefined && typeof delta.reasoning_content !== 'string') throw new Error('Server returned invalid generation text');
    if (delta.tool_calls !== undefined) {
      if (!Array.isArray(delta.tool_calls)) throw new Error('Server returned invalid tool calls');
      for (const call of delta.tool_calls) {
        if (!record(call) || !Number.isSafeInteger(call.index) || Number(call.index) < 0 || Number(call.index) >= 1024) throw new Error('Server returned an invalid tool call index');
        if (call.function !== undefined && (!record(call.function) || call.function.arguments !== undefined && typeof call.function.arguments !== 'string' || call.function.name !== undefined && typeof call.function.name !== 'string')) throw new Error('Server returned invalid tool call data');
      }
    }
    return { type: 'delta', delta: delta as Extract<GenerationFrame, { type: 'delta' }>['delta'] };
  }
  if (eventName === 'usage' && record(value.usage)) return { type: 'usage', usage: value.usage };
  if (eventName === 'complete' && record(value.request) && value.request.requestId === requestId && ['completed', 'failed', 'cancelled', 'interrupted'].includes(String(value.request.state)) && record(value.session) && value.session.id === sessionId && Array.isArray(value.messages)) {
    return { type: 'complete', request: value.request as unknown as GenerationRecord, session: value.session as unknown as Session, messages: value.messages as Message[] };
  }
  if (eventName === 'error' && record(value.error) && typeof value.error.code === 'string' && typeof value.error.message === 'string') return { type: 'error', error: { code: value.error.code, message: value.error.message } };
  throw new Error('Server returned an invalid generation event');
}
