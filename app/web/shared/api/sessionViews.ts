import type { ContentPart, Message, Session, ResponseResource, GenerationPresetResource } from '@shared/types/api';
import type { SessionSummary, StoredMessage, GenerationRecord, Preset } from '../../../server/sessions/types';
import type { Message as NativeMessage, MessagePart } from '../../../shared/inference/types';
import { record } from './nativeViews';
import { samplingView } from './nativeSampling';
export function sessionView(s: SessionSummary): Session {
  return { id: s.id, title: s.title, revision: s.revision, model: String(s.metadata.model ?? ''), mode: s.metadata.mode as Session['mode'] ?? 'text',
    state: 'idle', runtime_instance_id: null, metadata: s.metadata, created_at: s.createdAt, updated_at: s.updatedAt };
}
export function inputMessage(role: Message['role'], parts: ContentPart[]): NativeMessage {
  const content: MessagePart[] = [], calls: NonNullable<NativeMessage['tool_calls']> = []; let reasoning = '', callId: string | undefined;
  for (const p of parts) {
    if (p.type === 'reasoning') reasoning += p.text;
    else if (p.type === 'text' || p.type === 'transcript') content.push({ type: 'text', text: p.text });
    else if (p.type === 'tool_call') calls.push({ id: p.call_id, type: 'function', function: { name: p.name, arguments: JSON.stringify(p.arguments) } });
    else if (p.type === 'tool_result') { callId = p.call_id; content.push({ type: 'text', text: typeof p.result === 'string' ? p.result : JSON.stringify(p.result) }); }
    else content.push({ type: p.type === 'generated_audio' ? 'audio' : p.type, mediaId: p.media.id });
  }
  return { role, content, ...(reasoning ? { reasoning_content: reasoning } : {}), ...(calls.length ? { tool_calls: calls } : {}), ...(callId ? { tool_call_id: callId } : {}) };
}
export function messageView(m: StoredMessage, parent: string | null = null): Message {
  const parts: ContentPart[] = [];
  if (m.reasoning_content) parts.push({ type: 'reasoning', text: m.reasoning_content });
  if (typeof m.content === 'string') parts.push({ type: 'text', text: m.content });
  else if (Array.isArray(m.content)) for (const p of m.content) {
    if (p.type === 'text') parts.push({ type: 'text', text: p.text ?? '' });
    else parts.push({ ...p, media: { id: p.mediaId ?? '', sha256: p.mediaId ?? '', mime_type: '', byte_size: 0 } } as ContentPart);
  }
  for (const call of m.tool_calls ?? []) {
    let args: Record<string, unknown> = {}; try { args = JSON.parse(call.function.arguments); } catch { args = { arguments: call.function.arguments }; }
    parts.push({ type: 'tool_call', call_id: call.id, name: call.function.name, arguments: args });
  }
  return { id: m.id, role: m.role, parts, parent_id: parent, created_at: m.createdAt };
}
export function responseView(sessionId: string, r: GenerationRecord, messages: Message[] = []): ResponseResource {
  const m = messages.find(m => r.outputMessageIds.includes(m.id)), metrics = record(r.metrics);
  return { id: r.requestId, request_id: r.requestId, session_id: sessionId, status: r.state === 'interrupted' ? 'failed' : r.state,
    output_message_id: m?.id ?? null, output: m?.parts ?? [], created_at: r.createdAt, completed_at: r.finishedAt,
    usage: metrics.usage as ResponseResource['usage'] ?? null, performance: Object.keys(metrics).length ? metrics as unknown as ResponseResource['performance'] : null };
}
export function presetView(p: Preset): GenerationPresetResource {
  return { id: p.id, name: p.name, model: p.model ?? null, mode: p.metadata.mode ?? 'text', settings: { ...record(p.metadata.settings), sampling: samplingView(p.options), system_prompt: p.systemPrompt }, context_size: p.metadata.context_size ?? null,
    metadata: p.metadata, created_at: p.createdAt, updated_at: p.updatedAt } as unknown as GenerationPresetResource;
}
