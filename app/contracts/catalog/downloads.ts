import type { JobResource } from '../api/index.ts';
import type { DownloadSnapshot, DownloadRequest } from '../api/downloads.ts';

export function downloadTarget(kind: string, payload: Record<string, unknown>) {
  const provider = kind.slice('download.'.length);
  if (!kind.startsWith('download.') || (provider !== 'huggingface' && provider !== 'modelscope'))
    throw new Error('Unknown download source.');
  const { repo_id: repository, destination, revision } = payload;
  if (typeof repository !== 'string' || !repository)
    throw new Error('Missing download repository.');
  if (destination != null && typeof destination !== 'string')
    throw new Error('Invalid download directory.');
  const input: DownloadRequest = {
    provider,
    repository,
    directory: destination ?? repository.replace('/', '--'),
    ...(typeof revision === 'string' && revision ? { revision } : {}),
  };
  const include = payload.include ?? [];
  if (
    !Array.isArray(include) ||
    !include.every((pattern): pattern is string => typeof pattern === 'string')
  )
    throw new Error('Invalid download file patterns.');
  return { input, include };
}

export function matchingDownloadFiles(files: { path: string }[], patterns: string[]) {
  const selected = selectDownloadFiles(
    files.map((file) => file.path),
    patterns,
  );
  if (!selected.length) throw new Error('No matching files in this repository.');
  return selected;
}

export function selectDownloadFiles(paths: string[], patterns: string[]): string[] {
  const expressions = patterns.map(
    (pattern) =>
      new RegExp(
        '^' +
          [...pattern]
            .map((char) =>
              char === '*'
                ? '.*'
                : char === '?'
                  ? '.'
                  : char.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'),
            )
            .join('') +
          '$',
      ),
  );
  return paths.filter((path) => expressions.some((expression) => expression.test(path)));
}

export function downloadJob(d: DownloadSnapshot): JobResource {
  return {
    id: d.id,
    kind: `download.${d.source?.provider ?? 'huggingface'}`,
    payload: {
      repo_id: d.source?.repository,
      destination: d.directory,
      include: d.files.map((f) => f.path),
    },
    status:
      d.status === 'completed'
        ? 'succeeded'
        : d.status === 'downloading'
          ? 'running'
          : d.status === 'canceled'
            ? 'cancelled'
            : d.status,
    progress: d.totalBytes ? d.bytesDownloaded / d.totalBytes : 0,
    progress_data: {
      downloaded_bytes: d.bytesDownloaded,
      total_bytes: d.totalBytes,
      bytes_per_second: d.bytesPerSecond,
    },
    cancel_requested: d.status === 'canceled',
    created_at: d.createdAt,
    updated_at: d.updatedAt,
    error: d.error
      ? { code: 'download_failed', message: d.error, retryable: true, details: {} }
      : null,
  };
}
