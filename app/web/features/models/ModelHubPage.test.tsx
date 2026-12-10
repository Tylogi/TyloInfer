import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, afterEach, expect, it, vi } from 'vitest';
import type { Download } from '@shared/types/contracts/downloads';
import { downloadsApi } from '../../shared/api/resources/downloads';
import { useDownloadStore } from '../../stores/downloadStore';
import { ModelHubPage } from './ModelHubPage';

vi.mock('../../shared/api/resources/downloads', () => ({ downloadsApi: { list: vi.fn(), directory: vi.fn(), events: vi.fn(), setDirectory: vi.fn(), cancel: vi.fn(), retry: vi.fn(), remove: vi.fn(), create: vi.fn(), reuse: vi.fn() } }));
vi.mock('./ModelBrowser', () => ({ ModelBrowser: (props: any) => <div>{props.downloadDirectoryControl}{props.downloadQueue}</div> }));
vi.mock('../../app/RuntimeProvider', () => ({ useRuntime: () => ({ connectionRevision: 1 }) }));
vi.mock('../settings/SettingsProvider', () => ({ useSettings: () => ({ tr: (_zh: string, en: string) => en }) }));
vi.mock('../../app/useConnectionScope', () => ({ useConnectionScope: () => () => () => true }));
function download(overrides: Partial<Download> = {}): Download { return { id: 'download-1', directory: 'owner/model', source: { provider: 'huggingface', repository: 'owner/model' }, status: 'queued', bytesDownloaded: 0, bytesPerSecond: 0, totalBytes: 100, files: [{ path: 'Q4/model.gguf', size: 100, downloaded: 0, complete: false }], error: null, createdAt: '2026-01-01', updatedAt: '2026-01-01', ...overrides }; }
beforeEach(() => { useDownloadStore.getState().setDownloads([]); vi.mocked(downloadsApi.list).mockResolvedValue([download()]); vi.mocked(downloadsApi.directory).mockResolvedValue({ path: '/models', availableBytes: 1000 }); vi.mocked(downloadsApi.events).mockImplementation(async (_id, _after, _event, signal) => { await new Promise<void>(resolve => signal.addEventListener('abort', () => resolve(), { once: true })); }); });
afterEach(() => { vi.clearAllMocks(); useDownloadStore.getState().setDownloads([]); });

it('cancels and retries the selected Download without creating another record', async () => {
  vi.mocked(downloadsApi.cancel).mockResolvedValue(download({ status: 'canceled', updatedAt: '2026-01-02' }));
  vi.mocked(downloadsApi.retry).mockResolvedValue(download({ updatedAt: '2026-01-03' }));
  render(<ModelHubPage />);
  fireEvent.click(await screen.findByRole('button', { name: 'Cancel' }));
  expect(await screen.findByText('Canceled')).toBeVisible();
  expect(downloadsApi.cancel).toHaveBeenCalledExactlyOnceWith('download-1');
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  await waitFor(() => expect(screen.getByText('Queued')).toBeVisible());
  expect(downloadsApi.retry).toHaveBeenCalledExactlyOnceWith('download-1');
  expect(useDownloadStore.getState().downloads).toHaveLength(1);
});

it('shows byte progress from download events and removes only finished history', async () => {
  vi.mocked(downloadsApi.list).mockResolvedValue([download({ status: 'downloading' })]);
  render(<ModelHubPage />);
  await screen.findByText('Downloading');
  const listener = vi.mocked(downloadsApi.events).mock.calls[0]![2];
  act(() => listener({ sequence: 1, type: 'progress', time: '2026-01-02', download: download({ status: 'downloading', updatedAt: '2026-01-02', bytesDownloaded: 50, bytesPerSecond: 10 }) }));
  expect(screen.getByLabelText('Download progress')).toHaveAttribute('value', '0.5');
  expect(screen.getByLabelText('Estimated time remaining')).toHaveTextContent('5s remaining');
  act(() => listener({ sequence: 2, type: 'completed', time: '2026-01-03', download: download({ status: 'completed', updatedAt: '2026-01-03', bytesDownloaded: 100 }) }));
  vi.mocked(downloadsApi.remove).mockResolvedValue(undefined);
  fireEvent.click(screen.getByRole('button', { name: 'Delete download record' }));
  await waitFor(() => expect(useDownloadStore.getState().downloads).toHaveLength(0));
  expect(downloadsApi.remove).toHaveBeenCalledExactlyOnceWith('download-1');
});

it('changes the download directory with a direct configuration request', async () => {
  vi.mocked(downloadsApi.list).mockResolvedValue([]);
  vi.mocked(downloadsApi.setDirectory).mockResolvedValue({ path: '/new-models', availableBytes: 5000 });
  render(<ModelHubPage />);
  fireEvent.click(await screen.findByRole('button', { name: 'Change' }));
  fireEvent.change(screen.getByLabelText('Download directory'), { target: { value: '/new-models' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  expect(await screen.findByText('/new-models')).toBeVisible();
  expect(downloadsApi.setDirectory).toHaveBeenCalledExactlyOnceWith('/new-models');
});
