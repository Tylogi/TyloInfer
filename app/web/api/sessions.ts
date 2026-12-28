import type {
  ContentPart,
  Message,
  Session,
  ResponseResource,
  SessionSummary,
  StoredMessage,
  GenerationRecord,
  SessionMode,
  MessageRole,
  SessionArchive,
  SessionStorageArchive,
} from '@contracts/api';
import type { Message as NativeMessage, MessagePart } from '@contracts/api/protocol';
import { record, text } from '@contracts/format/native';
import { request } from './client';

function sessionView(s: SessionSummary): Session {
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
function messageView(m: StoredMessage, parent: string | null = null): Message {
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
function responseView(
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

const endpoint = (id: string) => `/api/sessions/${encodeURIComponent(id)}`;
interface SessionUpdate {
  title?: string | null;
  mode?: SessionMode;
  metadata?: Record<string, unknown>;
}
export const sessionsApi = {
  listSessions: async (offset = 0): Promise<Session[]> => {
    return (
      await request<{ sessions: SessionSummary[] }>(`/api/sessions?limit=200&offset=${offset}`)
    ).sessions.map(sessionView);
  },
  createSession: async (
    model?: string,
    mode: SessionMode = 'text',
    title?: string,
    metadata: Record<string, unknown> = {},
  ): Promise<Session> => {
    return sessionView(
      await request<SessionSummary>('/api/sessions', {
        method: 'POST',
        body: JSON.stringify({ title, metadata: { ...metadata, model, mode } }),
      }),
    );
  },
  getSession: async (id: string, signal?: AbortSignal): Promise<Session> => {
    return sessionView(await request<SessionSummary>(endpoint(id), { signal }));
  },
  updateSession: async (id: string, update: SessionUpdate): Promise<Session> => {
    const before = await sessionsApi.getSession(id);
    return sessionView(
      await request<SessionSummary>(endpoint(id), {
        method: 'PATCH',
        body: JSON.stringify({
          ...(update.title != null ? { title: update.title } : {}),
          metadata: {
            ...before.metadata,
            ...update.metadata,
            ...(update.mode ? { mode: update.mode } : {}),
          },
        }),
      }),
    );
  },
  listMessages: async (id: string, signal?: AbortSignal): Promise<Message[]> => {
    const list = (
      await request<{ messages: StoredMessage[] }>(`${endpoint(id)}/messages`, { signal })
    ).messages;
    const messages = list.map((m, i) => messageView(m, list[i - 1]?.id ?? null));
    const ids = [
      ...new Set(
        messages.flatMap((m) =>
          m.parts.flatMap((p) => ('media' in p && !p.media.inline ? [p.media.id] : [])),
        ),
      ),
    ];
    const assets = new Map(
      await Promise.all(
        ids.map(async (id) => {
          const value = await request<{ mimeType: string; size: number }>(
            `/api/media/${encodeURIComponent(id)}/metadata`,
            { signal },
          );
          return [id, value] as const;
        }),
      ),
    );
    for (const message of messages)
      for (const part of message.parts)
        if ('media' in part && !part.media.inline) {
          const value = assets.get(part.media.id)!;
          part.media.mime_type = value.mimeType;
          part.media.byte_size = value.size;
        }
    return messages;
  },
  listResponses: async (
    id: string,
    signal?: AbortSignal,
    history?: Promise<Message[]>,
  ): Promise<ResponseResource[]> => {
    const [list, messages] = await Promise.all([
      request<{ requests: GenerationRecord[] }>(`${endpoint(id)}/requests`, { signal }),
      history ?? sessionsApi.listMessages(id, signal),
    ]);
    const byId = new Map(messages.map((message) => [message.id, message]));
    return list.requests.map((r) => responseView(id, r, byId));
  },
  cancelResponse: async (
    id: string,
    requestId: string,
    signal?: AbortSignal,
  ): Promise<ResponseResource> => {
    const path = `${endpoint(id)}/requests/${encodeURIComponent(requestId)}/cancel`;
    return responseView(id, await request<GenerationRecord>(path, { method: 'POST', signal }));
  },
  appendMessage: async (
    id: string,
    expectedRevision: number,
    role: MessageRole,
    parts: ContentPart[],
  ): Promise<{ session: Session; message: Message }> => {
    const r = await request<{ session: SessionSummary; messages: StoredMessage[] }>(
      `${endpoint(id)}/messages`,
      {
        method: 'POST',
        body: JSON.stringify({ expectedRevision, messages: [inputMessage(role, parts)] }),
      },
    );
    const [message] = r.messages;
    if (!message) throw new Error('Session response omitted the appended message');
    return { session: sessionView(r.session), message: messageView(message) };
  },
  forkSession: async (
    id: string,
    atMessageId: string | null,
    includeMessage = true,
    title?: string | null,
    model?: string,
  ): Promise<Session> => {
    const [before, list] = await Promise.all([
      sessionsApi.getSession(id),
      sessionsApi.listMessages(id),
    ]);
    const at = includeMessage
      ? atMessageId
      : (list[list.findIndex((m) => m.id === atMessageId) - 1]?.id ?? null);
    if (!at)
      return sessionsApi.createSession(
        model ?? before.model,
        before.mode,
        title ?? undefined,
        before.metadata,
      );
    const fork = sessionView(
      await request<SessionSummary>(`${endpoint(id)}/fork`, {
        method: 'POST',
        body: JSON.stringify({
          messageId: at,
          expectedRevision: before.revision,
          title: title ?? undefined,
        }),
      }),
    );
    return model ? sessionsApi.updateSession(fork.id, { metadata: { model } }) : fork;
  },
  rewindSession: async (
    id: string,
    expectedRevision: number,
    atMessageId: string,
    includeMessage = true,
  ): Promise<Session> => {
    const list = includeMessage ? [] : await sessionsApi.listMessages(id);
    return sessionView(
      await request<SessionSummary>(`${endpoint(id)}/rewind`, {
        method: 'POST',
        body: JSON.stringify({
          expectedRevision,
          messageId: includeMessage
            ? atMessageId
            : (list[list.findIndex((m) => m.id === atMessageId) - 1]?.id ?? null),
        }),
      }),
    );
  },
  deleteSession: async (id: string) => {
    await request(endpoint(id), { method: 'DELETE' });
  },
  exportSession: async (id: string): Promise<SessionArchive> => {
    const [archive, session, messages] = await Promise.all([
      request<SessionStorageArchive>(`${endpoint(id)}/export`),
      sessionsApi.getSession(id),
      sessionsApi.listMessages(id),
    ]);
    return {
      format: 'mfq-session-v1',
      session,
      messages,
      media: archive.media.map((m) => ({
        sha256: m.id,
        mime_type: m.mimeType,
        data_base64: m.data,
      })),
    };
  },
  importSession: async (
    archive: SessionArchive,
  ): Promise<{ session: Session; messages_imported: number; media_imported: number }> => {
    const converted: SessionStorageArchive = {
      format: 'tyloinfer.session',
      version: 1,
      session: {
        title: archive.session.title ?? '',
        metadata: {
          ...archive.session.metadata,
          model: archive.session.model,
          mode: archive.session.mode,
        },
      },
      messages: archive.messages.map((m) => inputMessage(m.role, m.parts)),
      media: archive.media.map((m) => ({
        id: m.sha256,
        name: 'attachment',
        mimeType: m.mime_type,
        data: m.data_base64,
      })),
    };
    return {
      session: sessionView(
        await request<SessionSummary>('/api/sessions/import', {
          method: 'POST',
          body: JSON.stringify(converted),
        }),
      ),
      messages_imported: archive.messages.length,
      media_imported: archive.media.length,
    };
  },
};
