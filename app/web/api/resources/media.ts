import type { MediaResource, DocumentResource } from '@contracts/api';
import { request, apiUrl, errorFromResponse, authorizedHeaders } from '../client';

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}

function stringField(value: Record<string, unknown>, key: string): string {
  const field = value[key];
  if (typeof field !== 'string') throw new Error('Invalid media response field: ' + key);
  return field;
}

function numberField(value: Record<string, unknown>, key: string): number {
  const field = value[key];
  if (typeof field !== 'number' || !Number.isFinite(field))
    throw new Error('Invalid media response field: ' + key);
  return field;
}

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
    const raw: unknown = await response.json();
    if (!isRecord(raw)) throw new Error('Invalid media response');
    const id = stringField(raw, 'id');
    return {
      media: {
        id,
        sha256: id,
        mime_type: stringField(raw, 'mimeType'),
        byte_size: numberField(raw, 'size'),
      },
      created_at: stringField(raw, 'createdAt'),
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
