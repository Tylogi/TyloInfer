import type { GenerationRecord, SessionMode, SessionSummary, StoredMessage } from '@contracts/api';
import type { Message } from '@contracts/api/protocol';
import { apiConnectionRevision, assertApiConnection, request } from './client';

const endpoint = (id: string) => `/api/sessions/${encodeURIComponent(id)}`;

export function sessionMode(session: SessionSummary | null): SessionMode {
  const mode = session?.metadata.mode;
  return mode === 'voice' || mode === 'full_duplex' ? mode : 'text';
}

export const sessionsApi = {
  listSessions: async (offset = 0): Promise<SessionSummary[]> =>
    (await request<{ sessions: SessionSummary[] }>(`/api/sessions?limit=200&offset=${offset}`))
      .sessions,

  createSession: (
    model?: string,
    mode: SessionMode = 'text',
    title?: string,
    metadata: Record<string, unknown> = {},
  ): Promise<SessionSummary> =>
    request('/api/sessions', {
      method: 'POST',
      body: JSON.stringify({ title, metadata: { ...metadata, model, mode } }),
    }),

  getSession: (id: string, signal?: AbortSignal): Promise<SessionSummary> =>
    request(endpoint(id), { signal }),

  updateSession: async (
    id: string,
    update: Partial<Pick<SessionSummary, 'title' | 'metadata'>>,
  ): Promise<SessionSummary> => {
    let { metadata } = update;
    if (metadata) {
      const revision = apiConnectionRevision();
      const before = await sessionsApi.getSession(id);
      assertApiConnection(revision);
      metadata = { ...before.metadata, ...metadata };
    }
    return request(endpoint(id), {
      method: 'PATCH',
      body: JSON.stringify({ title: update.title, metadata }),
    });
  },

  listMessages: async (id: string, signal?: AbortSignal): Promise<StoredMessage[]> =>
    (await request<{ messages: StoredMessage[] }>(`${endpoint(id)}/messages`, { signal })).messages,

  listRequests: async (id: string, signal?: AbortSignal): Promise<GenerationRecord[]> =>
    (await request<{ requests: GenerationRecord[] }>(`${endpoint(id)}/requests`, { signal }))
      .requests,

  cancelRequest: (id: string, requestId: string, signal?: AbortSignal): Promise<GenerationRecord> =>
    request(`${endpoint(id)}/requests/${encodeURIComponent(requestId)}/cancel`, {
      method: 'POST',
      signal,
    }),

  appendMessage: async (id: string, expectedRevision: number, message: Message) => {
    const result = await request<{ session: SessionSummary; messages: StoredMessage[] }>(
      `${endpoint(id)}/messages`,
      { method: 'POST', body: JSON.stringify({ expectedRevision, messages: [message] }) },
    );
    if (!result.messages[0]) throw new Error('Session response omitted the appended message');
    return result;
  },

  forkSession: (
    id: string,
    expectedRevision: number,
    messageId: string,
    title?: string,
  ): Promise<SessionSummary> =>
    request(`${endpoint(id)}/fork`, {
      method: 'POST',
      body: JSON.stringify({ expectedRevision, messageId, title }),
    }),

  rewindSession: (
    id: string,
    expectedRevision: number,
    messageId: string | null,
  ): Promise<SessionSummary> =>
    request(`${endpoint(id)}/rewind`, {
      method: 'POST',
      body: JSON.stringify({ expectedRevision, messageId }),
    }),

  deleteSession: async (id: string): Promise<void> => {
    await request(endpoint(id), { method: 'DELETE' });
  },
};
