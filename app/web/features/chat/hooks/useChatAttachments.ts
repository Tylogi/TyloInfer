import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { apiConnectionRevision, assertApiConnection } from '../../../api/client';
import { mediaApi } from '../../../api/media';
import type { ContentPart } from '@contracts/api';
import {
  isTextDocument,
  MAX_DOCUMENT_BYTES,
  documentMimeType,
  mediaMetadata,
  type PendingAttachment,
} from '../attachments';

function revokePreviews(items: PendingAttachment[]) {
  for (const item of items) {
    if (item.previewUrl) URL.revokeObjectURL(item.previewUrl);
  }
}

export function useChatAttachments(
  sessionId: string | null,
  connectionRevision: number,
  onError: (message: string) => void,
) {
  const attachmentKey = `${sessionId ?? ''}:${connectionRevision}`;
  const [source, setSource] = useState(attachmentKey);
  const [attachments, setAttachments] = useState<PendingAttachment[]>([]);
  if (source !== attachmentKey) {
    setSource(attachmentKey);
    setAttachments([]);
  }
  const latest = useRef(attachments);
  const currentKey = useRef(attachmentKey);
  useLayoutEffect(() => {
    currentKey.current = attachmentKey;
    return () => {
      currentKey.current = '';
    };
  }, [attachmentKey]);
  useEffect(() => () => revokePreviews(latest.current), [attachmentKey]);
  useEffect(() => {
    latest.current = attachments;
  }, [attachments]);

  const clearAttachments = useCallback(() => {
    revokePreviews(latest.current);
    latest.current = [];
    setAttachments([]);
  }, []);

  const selectAttachments = useCallback(
    (files: ArrayLike<File> | null) => {
      if (!files) return;
      const next: PendingAttachment[] = [];
      for (const file of Array.from(files).slice(0, Math.max(0, 8 - latest.current.length))) {
        const kind = file.type.startsWith('image/')
          ? 'image'
          : file.type.startsWith('video/')
            ? 'video'
            : file.type.startsWith('audio/')
              ? 'audio'
              : isTextDocument(file)
                ? 'document'
                : null;
        if (!kind) {
          onError(`Unsupported attachment: ${file.name}`);
          continue;
        }
        if (kind === 'document' && file.size > MAX_DOCUMENT_BYTES) {
          onError(`Document exceeds 64 MiB: ${file.name}`);
          continue;
        }
        next.push({
          id: crypto.randomUUID(),
          file,
          kind,
          previewUrl: kind === 'document' ? '' : URL.createObjectURL(file),
        });
      }
      setAttachments((current) => [...current, ...next]);
    },
    [onError],
  );

  const removeAttachment = useCallback((id: string) => {
    const removed = latest.current.find((item) => item.id === id);
    if (removed?.previewUrl) URL.revokeObjectURL(removed.previewUrl);
    setAttachments((current) => current.filter((item) => item.id !== id));
  }, []);

  const uploadAttachments = useCallback(() => {
    const revision = apiConnectionRevision();
    const check = () => {
      assertApiConnection(revision);
      if (currentKey.current !== attachmentKey)
        throw new DOMException('Attachment source changed', 'AbortError');
    };
    check();
    return Promise.all(
      latest.current.map(async (attachment): Promise<ContentPart> => {
        if (attachment.kind === 'document') {
          const uploaded = await mediaApi.uploadMedia(
            attachment.file,
            documentMimeType(attachment.file),
          );
          check();
          const document = await mediaApi.createDocument(uploaded.media.id, attachment.file.name);
          return { type: 'document', media: document.media, name: document.name };
        }
        const metadata = await mediaMetadata(attachment.file, attachment.kind);
        check();
        const resource = await mediaApi.uploadMedia(attachment.file);
        return { type: attachment.kind, media: resource.media, ...metadata };
      }),
    );
  }, [attachmentKey]);
  const getAttachments = useCallback(() => latest.current, []);
  return {
    attachments,
    getAttachments,
    selectAttachments,
    removeAttachment,
    clearAttachments,
    uploadAttachments,
  };
}
