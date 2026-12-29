import { isRecord } from '@contracts/api/protocol';
import type { MediaResource, DocumentResource } from '@contracts/api';
import {
  request,
  apiUrl,
  requestResponse,
  apiConnectionRevision,
  assertApiConnection,
} from './client';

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
  uploadMedia: async (file: File, mimeType?: string): Promise<MediaResource> => {
    const raw = await request<unknown>('/api/media', {
      method: 'POST',
      headers: {
        'Content-Type': mimeType || file.type || 'application/octet-stream',
        'X-File-Name': encodeURIComponent(file.name),
      },
      body: file,
    });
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

  mediaUrl: (id: string): string => {
    return apiUrl(`/api/media/${id}`);
  },

  fetchMedia: async (id: string, signal?: AbortSignal): Promise<Blob> => {
    const revision = apiConnectionRevision();
    const blob = await (await requestResponse(`/api/media/${id}`, { signal })).blob();
    assertApiConnection(revision, signal);
    return blob;
  },

  createDocument: async (mediaId: string, name: string): Promise<DocumentResource> => {
    const revision = apiConnectionRevision();
    const document = await request<{ text: string; createdAt: string }>('/api/documents', {
      method: 'POST',
      body: JSON.stringify({ mediaId }),
    });
    assertApiConnection(revision);
    const media = await request<{ id: string; mimeType: string; size: number }>(
      `/api/media/${mediaId}/metadata`,
    );
    assertApiConnection(revision);
    return {
      media: { id: media.id, sha256: media.id, mime_type: media.mimeType, byte_size: media.size },
      name,
      text: document.text,
      extractor: 'native',
      created_at: document.createdAt,
    };
  },
};
