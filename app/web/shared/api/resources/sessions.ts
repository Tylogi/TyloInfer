import type { Session, SessionArchive, Message, MessageInput, GenerationRecord } from '@shared/types/api';
import { request } from '../client';

export const sessionsApi = {
  async listSessions(offset = 0): Promise<Session[]> {
    return (await request<{ sessions: Session[] }>(`/api/sessions?limit=200&offset=${offset}`)).sessions;
  },
  createSession(input: { title?: string; metadata?: Record<string, unknown> } = {}): Promise<Session> {
    return request('/api/sessions', { method: 'POST', body: JSON.stringify(input) });
  },
  getSession(id: string, signal?: AbortSignal): Promise<Session> {
    return request(`/api/sessions/${encodeURIComponent(id)}`, { signal });
  },
  updateSession(id: string, update: { title?: string; metadata?: Record<string, unknown> }): Promise<Session> {
    return request(`/api/sessions/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify(update) });
  },
  async listMessages(id: string, signal?: AbortSignal): Promise<Message[]> {
    return (await request<{ messages: Message[] }>(`/api/sessions/${encodeURIComponent(id)}/messages`, { signal })).messages;
  },
  async listGenerations(id: string, signal?: AbortSignal): Promise<GenerationRecord[]> {
    return (await request<{ requests: GenerationRecord[] }>(`/api/sessions/${encodeURIComponent(id)}/requests`, { signal })).requests;
  },
  cancelGeneration(id: string, requestId: string, signal?: AbortSignal): Promise<GenerationRecord> {
    return request(`/api/sessions/${encodeURIComponent(id)}/requests/${encodeURIComponent(requestId)}/cancel`, { method: 'POST', signal });
  },
  appendMessages(id: string, expectedRevision: number, messages: MessageInput[]): Promise<{ session: Session; messages: Message[] }> {
    return request(`/api/sessions/${encodeURIComponent(id)}/messages`, { method: 'POST', body: JSON.stringify({ expectedRevision, messages }) });
  },
  forkSession(id: string, messageId: string, expectedRevision: number, title?: string): Promise<Session> {
    return request(`/api/sessions/${encodeURIComponent(id)}/fork`, { method: 'POST', body: JSON.stringify({ messageId, expectedRevision, title }) });
  },
  rewindSession(id: string, expectedRevision: number, messageId: string | null): Promise<Session> {
    return request(`/api/sessions/${encodeURIComponent(id)}/rewind`, { method: 'POST', body: JSON.stringify({ expectedRevision, messageId }) });
  },
  async deleteSession(id: string): Promise<void> {
    await request(`/api/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' });
  },
  exportSession(id: string): Promise<SessionArchive> { return request(`/api/sessions/${encodeURIComponent(id)}/export`); },
  importSession(archive: SessionArchive): Promise<Session> {
    return request('/api/sessions/import', { method: 'POST', body: JSON.stringify(archive) });
  },
};
