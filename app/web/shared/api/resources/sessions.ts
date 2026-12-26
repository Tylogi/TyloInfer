import type {
  SessionMode,
  MessageRole,
  ContentPart,
  Session,
  SessionArchive,
  Message,
  ResponseResource,
} from '@shared/types/api';
import type {
  SessionSummary,
  StoredMessage,
  GenerationRecord,
  SessionArchive as NativeArchive,
} from '../../../../server/sessions/types';
import { request } from '../client';
import { sessionView, messageView, inputMessage, responseView } from '../sessionViews';
const endpoint = (id: string) => `/api/sessions/${encodeURIComponent(id)}`;
interface SessionUpdate {
  title?: string | null;
  mode?: SessionMode;
  metadata?: Record<string, unknown>;
}
export const sessionsApi = {
  async listSessions(offset = 0): Promise<Session[]> {
    return (
      await request<{ sessions: SessionSummary[] }>(`/api/sessions?limit=200&offset=${offset}`)
    ).sessions.map(sessionView);
  },
  async createSession(
    model?: string,
    mode: SessionMode = 'text',
    title?: string,
    metadata: Record<string, unknown> = {},
  ): Promise<Session> {
    return sessionView(
      await request<SessionSummary>('/api/sessions', {
        method: 'POST',
        body: JSON.stringify({ title, metadata: { ...metadata, model, mode } }),
      }),
    );
  },
  async getSession(id: string, signal?: AbortSignal): Promise<Session> {
    return sessionView(await request<SessionSummary>(endpoint(id), { signal }));
  },
  async updateSession(id: string, update: SessionUpdate): Promise<Session> {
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
  async listMessages(id: string, signal?: AbortSignal): Promise<Message[]> {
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
  async listResponses(
    id: string,
    signal?: AbortSignal,
    history?: Promise<Message[]>,
  ): Promise<ResponseResource[]> {
    const [list, messages] = await Promise.all([
      request<{ requests: GenerationRecord[] }>(`${endpoint(id)}/requests`, { signal }),
      history ?? sessionsApi.listMessages(id, signal),
    ]);
    const byId = new Map(messages.map((message) => [message.id, message]));
    return list.requests.map((r) => responseView(id, r, byId));
  },
  async cancelResponse(
    id: string,
    requestId: string,
    signal?: AbortSignal,
  ): Promise<ResponseResource> {
    const path = `${endpoint(id)}/requests/${encodeURIComponent(requestId)}/cancel`;
    return responseView(id, await request<GenerationRecord>(path, { method: 'POST', signal }));
  },
  async appendMessage(
    id: string,
    expectedRevision: number,
    role: MessageRole,
    parts: ContentPart[],
  ): Promise<{ session: Session; message: Message }> {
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
  async forkSession(
    id: string,
    atMessageId: string | null,
    includeMessage = true,
    title?: string | null,
    model?: string,
  ): Promise<Session> {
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
  async rewindSession(
    id: string,
    expectedRevision: number,
    atMessageId: string,
    includeMessage = true,
  ): Promise<Session> {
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
  async deleteSession(id: string) {
    await request(endpoint(id), { method: 'DELETE' });
  },
  async exportSession(id: string): Promise<SessionArchive> {
    const [archive, session, messages] = await Promise.all([
      request<NativeArchive>(`${endpoint(id)}/export`),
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
  async importSession(
    archive: SessionArchive,
  ): Promise<{ session: Session; messages_imported: number; media_imported: number }> {
    const converted: NativeArchive = {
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
