import type { JobResource } from '../types/api';
import type { Download } from '../types/contracts/downloads';

export function selectDownloadFiles(paths: string[], patterns: string[]): string[] {
  const expressions = patterns.map(pattern => new RegExp('^' + [...pattern].map(char =>
    char === '*' ? '.*' : char === '?' ? '.' : char.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('') + '$'));
  return paths.filter(path => expressions.some(expression => expression.test(path)));
}

export function downloadJob(d: Download): JobResource {
  return { id: d.id, kind: `download.${d.source?.provider ?? 'huggingface'}`, payload: { repo_id: d.source?.repository, destination: d.directory, include: d.files.map(f => f.path) },
    status: d.status === 'completed' ? 'succeeded' : d.status === 'downloading' ? 'running' : d.status === 'canceled' ? 'cancelled' : d.status,
    progress: d.totalBytes ? d.bytesDownloaded / d.totalBytes : 0,
    progress_data: { downloaded_bytes: d.bytesDownloaded, total_bytes: d.totalBytes, bytes_per_second: d.bytesPerSecond },
    cancel_requested: d.status === 'canceled', created_at: d.createdAt, updated_at: d.updatedAt,
    error: d.error ? { code: 'download_failed', message: d.error, retryable: true, details: {} } : null };
}
