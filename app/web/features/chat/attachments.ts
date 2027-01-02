export interface PendingAttachment {
  id: string;
  file: File;
  previewUrl: string;
  kind: 'image' | 'video' | 'audio' | 'document';
}

export const DOCUMENT_ACCEPT = [
  '.txt',
  '.md',
  '.markdown',
  '.json',
  '.jsonl',
  '.csv',
  '.tsv',
  '.yaml',
  '.yml',
  '.xml',
  '.html',
  '.css',
  '.py',
  '.js',
  '.jsx',
  '.ts',
  '.tsx',
  '.c',
  '.cc',
  '.cpp',
  '.h',
  '.hpp',
  '.rs',
  '.go',
  '.java',
  '.sh',
  '.toml',
  '.ini',
  '.log',
  '.pdf',
  '.docx',
].join(',');

export const MAX_DOCUMENT_BYTES = 64 * 1024 * 1024;

export function isTextDocument(file: File): boolean {
  const extension = /\.[^.]+$/.exec(file.name.toLowerCase())?.[0] ?? '';
  return (
    file.type.startsWith('text/') ||
    ['application/json', 'application/xml', 'application/yaml'].includes(file.type) ||
    DOCUMENT_ACCEPT.split(',').includes(extension)
  );
}

export async function validateMedia(
  file: File,
  kind: Exclude<PendingAttachment['kind'], 'document'>,
) {
  if (kind === 'image') {
    const bitmap = await createImageBitmap(file);
    bitmap.close();
    return;
  }
  if (kind === 'audio') {
    const context = new AudioContext();
    try {
      await context.decodeAudioData(await file.arrayBuffer());
    } finally {
      await context.close();
    }
    return;
  }
  const url = URL.createObjectURL(file);
  try {
    await new Promise<void>((resolve, reject) => {
      const video = document.createElement('video');
      const finish = (valid: boolean) => {
        window.clearTimeout(timeout);
        video.onloadedmetadata = null;
        video.onerror = null;
        video.removeAttribute('src');
        video.load();
        if (valid) resolve();
        else reject(new Error('Unable to read video metadata'));
      };
      const timeout = window.setTimeout(() => finish(false), 15_000);
      video.preload = 'metadata';
      video.onloadedmetadata = () => {
        finish(video.videoWidth > 0 && video.videoHeight > 0 && Number.isFinite(video.duration));
      };
      video.onerror = () => finish(false);
      video.src = url;
      video.load();
    });
  } finally {
    URL.revokeObjectURL(url);
  }
}

export function documentMimeType(file: File): string {
  if (file.type) return file.type;
  const extension = /\.[^.]+$/.exec(file.name.toLowerCase())?.[0] ?? '';
  if (extension === '.pdf') return 'application/pdf';
  if (extension === '.docx') {
    return 'application/vnd.openxmlformats-officedocument.wordprocessingml.document';
  }
  if (extension === '.json' || extension === '.jsonl') return 'application/json';
  if (extension === '.xml') return 'application/xml';
  return 'text/plain';
}
