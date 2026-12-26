import type { MediaResource, DocumentResource } from '@shared/types/api';
import { request, apiUrl, errorFromResponse, authorizedHeaders } from '../client';

export const mediaApi = {
  async uploadMedia(file: File, mimeType?: string): Promise<MediaResource> {
    const response = await fetch(apiUrl('/api/media'), {
      method: 'POST',
      headers: authorizedHeaders({
        'Content-Type': mimeType || file.type || 'application/octet-stream',
        'X-File-Name': encodeURIComponent(file.name),
      }),
      body: file,
    });
    if (!response.ok) throw await errorFromResponse(response);
    const value = await response.json();
    return {
      media: { id: value.id, sha256: value.id, mime_type: value.mimeType, byte_size: value.size },
      created_at: value.createdAt,
    };
  },

  mediaUrl(id: string): string {
    return apiUrl(`/api/media/${id}`);
  },

  async fetchMedia(id: string, signal?: AbortSignal): Promise<Blob> {
    const response = await fetch(apiUrl(`/api/media/${id}`), {
      headers: authorizedHeaders(),
      signal,
    });
    if (!response.ok) throw await errorFromResponse(response);
    return response.blob();
  },

  async createDocument(mediaId: string, name: string): Promise<DocumentResource> {
    const document = await request<{ text: string; createdAt: string }>('/api/documents', {
      method: 'POST',
      body: JSON.stringify({ mediaId }),
    });
    const media = await request<{ id: string; mimeType: string; size: number }>(
      `/api/media/${mediaId}/metadata`,
    );
    return {
      media: { id: media.id, sha256: media.id, mime_type: media.mimeType, byte_size: media.size },
      name,
      text: document.text,
      extractor: 'native',
      created_at: document.createdAt,
    };
  },
};
