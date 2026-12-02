import type { MediaRecord, DocumentRecord } from '@shared/types/api';
import { request, apiUrl, errorFromResponse, authorizedHeaders } from '../client';

export const mediaApi = {
  async uploadMedia(file: File, mimeType?: string): Promise<MediaRecord> {
    const response = await fetch(apiUrl('/api/media'), {
      method: 'POST',
      headers: authorizedHeaders({ 'Content-Type': mimeType || file.type || 'application/octet-stream', 'X-File-Name': encodeURIComponent(file.name) }),
      body: file,
    });
    if (!response.ok) throw await errorFromResponse(response);
    return await response.json() as MediaRecord;
  },
  metadata(id: string, signal?: AbortSignal): Promise<MediaRecord> {
    return request(`/api/media/${encodeURIComponent(id)}/metadata`, { signal });
  },
  mediaUrl(id: string): string { return apiUrl(`/api/media/${encodeURIComponent(id)}`); },
  async fetchMedia(id: string, signal?: AbortSignal): Promise<Blob> {
    const response = await fetch(apiUrl(`/api/media/${encodeURIComponent(id)}`), { headers: authorizedHeaders(), signal });
    if (!response.ok) throw await errorFromResponse(response);
    return response.blob();
  },
  createDocument(mediaId: string): Promise<DocumentRecord> {
    return request('/api/documents', { method: 'POST', body: JSON.stringify({ mediaId }) });
  },
};
