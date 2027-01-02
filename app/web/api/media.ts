import { isRecord } from '@contracts/api/protocol';
import type { MediaRecord } from '@contracts/api';
import { request, requestResponse, apiConnectionRevision, assertApiConnection } from './client';

function validateMediaRecord(value: MediaRecord): MediaRecord {
  if (
    !isRecord(value) ||
    typeof value.id !== 'string' ||
    typeof value.name !== 'string' ||
    typeof value.mimeType !== 'string' ||
    !Number.isFinite(value.size) ||
    typeof value.createdAt !== 'string'
  )
    throw new Error('Invalid media response');
  return value;
}

export const mediaApi = {
  uploadMedia: async (file: File, mimeType?: string): Promise<MediaRecord> => {
    const raw = await request<MediaRecord>('/api/media', {
      method: 'POST',
      headers: {
        'Content-Type': mimeType || file.type || 'application/octet-stream',
        'X-File-Name': encodeURIComponent(file.name),
      },
      body: file,
    });
    return validateMediaRecord(raw);
  },

  fetchMedia: async (id: string, signal?: AbortSignal): Promise<Blob> => {
    const revision = apiConnectionRevision();
    const blob = await (
      await requestResponse(`/api/media/${encodeURIComponent(id)}`, { signal })
    ).blob();
    assertApiConnection(revision, signal);
    return blob;
  },

  getMetadata: async (id: string, signal?: AbortSignal): Promise<MediaRecord> => {
    const revision = apiConnectionRevision();
    const metadata = validateMediaRecord(
      await request<MediaRecord>(`/api/media/${encodeURIComponent(id)}/metadata`, { signal }),
    );
    assertApiConnection(revision, signal);
    return metadata;
  },

  createDocument: async (mediaId: string): Promise<void> => {
    const revision = apiConnectionRevision();
    await request('/api/documents', {
      method: 'POST',
      body: JSON.stringify({ mediaId }),
    });
    assertApiConnection(revision);
  },
};
