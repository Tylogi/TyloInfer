import type {
  ContentPart,
  Message,
  Session,
  ResponseResource,
  GenerationPresetResource,
} from '@contracts/api';
import type {
  SessionSummary,
  StoredMessage,
  GenerationRecord,
  Preset,
} from '../../../server/sessions/types';
import type { Message as NativeMessage, MessagePart } from '@contracts/api/protocol';
import { record, text } from '@contracts/format/native';
import { samplingView } from './nativeSampling';
export function sessionView(s: SessionSummary): Session {
  return {
    id: s.id,
    title: s.title,
    revision: s.revision,
    model: text(s.metadata.model),
    mode: (s.metadata.mode as Session['mode']) ?? 'text',
    state: 'idle',
    runtime_instance_id: null,
    metadata: s.metadata,
    created_at: s.createdAt,
    updated_at: s.updatedAt,
  };
}
function attachment(part: Extract<ContentPart, { media: unknown }>): MessagePart {
  const { media } = part;
  if (media.inline) {
    const { data, detail } = media.inline;
    if (part.type === 'audio')
      return { type: 'input_audio', input_audio: { data, format: media.mime_type.slice(6) } };
    const url = `data:${media.mime_type};base64,${data}`;
    if (part.type === 'image')
      return { type: 'image_url', image_url: { url, ...(detail ? { detail } : {}) } };
    if (part.type === 'video') return { type: 'video_url', video_url: { url } };
  }
  return { type: part.type === 'generated_audio' ? 'audio' : part.type, mediaId: media.id };
}

function inlineView(part: MessagePart): ContentPart {
  const audio = part.input_audio;
  const type = audio ? 'audio' : part.image_url ? 'image' : 'video';
  const url = part.image_url?.url ?? part.video_url?.url ?? '';
  const data = audio?.data ?? url.slice(url.indexOf(',') + 1);
  const mime = audio ? 'audio/' + audio.format : url.slice(5, url.indexOf(';'));
  const size =
    Math.floor((data.length * 3) / 4) - (data.endsWith('==') ? 2 : data.endsWith('=') ? 1 : 0);
  return {
    type,
    media: {
      id: '',
      sha256: '',
      mime_type: mime,
      byte_size: size,
      inline: { data, detail: part.image_url?.detail },
    },
  };
}

function toolArguments(part: Extract<ContentPart, { type: 'tool_call' }>): string {
  const encoded = JSON.stringify(part.arguments);
  if (part.arguments_json !== undefined) {
    // Preserve numeric IDs beyond JS integer precision unless the arguments were edited.
    try {
      if (JSON.stringify(JSON.parse(part.arguments_json)) === encoded) return part.arguments_json;
    } catch {
      /* Use the structured arguments from the archive. */
    }
  }
  return encoded;
}

export function inputMessage(role: Message['role'], parts: ContentPart[]): NativeMessage {
  const content: MessagePart[] = [],
    calls: NonNullable<NativeMessage['tool_calls']> = [];
  let reasoning = '',
    callId: string | undefined;
  for (const p of parts) {
    if (p.type === 'reasoning') reasoning += p.text;
    else if (p.type === 'text' || p.type === 'transcript')
      content.push({ type: 'text', text: p.text });
    else if (p.type === 'tool_call')
      calls.push({
        id: p.call_id,
        type: 'function',
        function: { name: p.name, arguments: toolArguments(p) },
      });
    else if (p.type === 'tool_result') {
      callId = p.call_id;
      content.push({
        type: 'text',
        text: typeof p.result === 'string' ? p.result : JSON.stringify(p.result),
      });
    } else content.push(attachment(p));
  }
  return {
    role,
    content,
    ...(reasoning ? { reasoning_content: reasoning } : {}),
    ...(calls.length ? { tool_calls: calls } : {}),
    ...(callId ? { tool_call_id: callId } : {}),
  };
}
export function messageView(m: StoredMessage, parent: string | null = null): Message {
  const parts: ContentPart[] = [];
  if (m.reasoning_content) parts.push({ type: 'reasoning', text: m.reasoning_content });
  if (typeof m.content === 'string') parts.push({ type: 'text', text: m.content });
  else if (Array.isArray(m.content))
    for (const p of m.content) {
      if (p.type === 'text') parts.push({ type: 'text', text: p.text ?? '' });
      else if (p.input_audio || p.image_url || p.video_url) parts.push(inlineView(p));
      else
        parts.push({
          ...p,
          media: { id: p.mediaId ?? '', sha256: p.mediaId ?? '', mime_type: '', byte_size: 0 },
        } as ContentPart);
    }
  if (m.role === 'tool' && m.tool_call_id) {
    const index = parts.findIndex((p) => p.type === 'text');
    const result = index >= 0 ? (parts[index] as { text: string }).text : '';
    parts.splice(Math.max(index, 0), index >= 0 ? 1 : 0, {
      type: 'tool_result',
      call_id: m.tool_call_id,
      result,
      is_error: false,
    });
  }
  for (const call of m.tool_calls ?? []) {
    let args: Record<string, unknown>;
    try {
      const parsed: unknown = JSON.parse(call.function.arguments);
      args =
        parsed && typeof parsed === 'object' && !Array.isArray(parsed)
          ? Object.fromEntries(Object.entries(parsed))
          : { arguments: call.function.arguments };
    } catch {
      args = { arguments: call.function.arguments };
    }
    const raw = call.function.arguments;
    parts.push({
      type: 'tool_call',
      call_id: call.id,
      name: call.function.name,
      arguments: args,
      ...(JSON.stringify(args) !== raw ? { arguments_json: raw } : {}),
    });
  }
  return { id: m.id, role: m.role, parts, parent_id: parent, created_at: m.createdAt };
}
export function responseView(
  sessionId: string,
  r: GenerationRecord,
  messages?: ReadonlyMap<string, Message>,
): ResponseResource {
  const m = messages && r.outputMessageIds.map((id) => messages.get(id)).find(Boolean);
  const metrics = record(r.metrics);
  return {
    id: r.requestId,
    request_id: r.requestId,
    session_id: sessionId,
    status: r.state === 'interrupted' ? 'failed' : r.state,
    output_message_id: m?.id ?? null,
    output: m?.parts ?? [],
    created_at: r.createdAt,
    completed_at: r.finishedAt,
    usage: (metrics.usage as ResponseResource['usage']) ?? null,
    performance: Object.keys(metrics).length
      ? (metrics as unknown as ResponseResource['performance'])
      : null,
  };
}
export function presetView(p: Preset): GenerationPresetResource {
  return {
    id: p.id,
    name: p.name,
    model: p.model ?? null,
    mode: p.metadata.mode ?? 'text',
    settings: {
      ...record(p.metadata.settings),
      sampling: samplingView(p.options),
      system_prompt: p.systemPrompt,
    },
    context_size: p.metadata.context_size ?? null,
    metadata: p.metadata,
    created_at: p.createdAt,
    updated_at: p.updatedAt,
  } as unknown as GenerationPresetResource;
}
