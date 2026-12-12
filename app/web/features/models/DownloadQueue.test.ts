import { expect, it } from 'vitest';
import type { Download } from '@shared/types/contracts/downloads';
import { isActiveDownload, downloadProgress, downloadEtaSeconds } from './DownloadQueue';

function download(overrides: Partial<Download> = {}): Download {
  return { id: 'download', directory: 'model', status: 'downloading', bytesDownloaded: 20, bytesPerSecond: 10, totalBytes: 100, createdAt: '', updatedAt: '', files: [], error: null, ...overrides };
}
it('derives progress and remaining time from download bytes', () => {
  expect(downloadProgress(download())).toBe(0.2);
  expect(downloadEtaSeconds(download())).toBe(8);
  expect(isActiveDownload(download())).toBe(true);
});
it('does not report an ETA without known size or speed, or after completion', () => {
  expect(downloadEtaSeconds(download({ totalBytes: null }))).toBeNull();
  expect(downloadEtaSeconds(download({ bytesPerSecond: 0 }))).toBeNull();
  expect(downloadEtaSeconds(download({ status: 'completed' }))).toBeNull();
  expect(downloadProgress(download({ bytesDownloaded: 200 }))).toBe(1);
  expect(isActiveDownload(download({ status: 'canceled' }))).toBe(false);
});
