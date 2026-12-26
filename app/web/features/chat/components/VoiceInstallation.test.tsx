import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, useLocation } from 'react-router';
import { beforeEach, expect, it, vi } from 'vitest';
import { VoiceInstallation } from './VoiceInstallation';
import { voiceApi } from '../../../shared/api/resources/voice';
import { useDownloadStore } from '../../../stores/downloadStore';

const refreshRuntime = vi.fn();
vi.mock('../../../app/RuntimeProvider', () => ({
  useRuntime: () => ({ connectionRevision: 1, refreshRuntime }),
}));
vi.mock('../../../app/useConnectionScope', () => ({ useConnectionScope: () => () => () => true }));
vi.mock('../../settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (_zh: string, en: string) => en }),
}));
vi.mock('../../../shared/api/resources/voice', () => ({
  voiceApi: { status: vi.fn(), download: vi.fn() },
}));
function Fixture() {
  const location = useLocation();
  return (
    <>
      <VoiceInstallation />
      <output>
        {location.pathname}
        {location.search}
      </output>
    </>
  );
}
beforeEach(() => {
  vi.clearAllMocks();
  useDownloadStore.getState().setDownloads([]);
});

it('installs voice as a Download and opens its progress queue', async () => {
  vi.mocked(voiceApi.status).mockResolvedValue({ state: 'missing', totalBytes: 1024 });
  const download = {
    id: 'voice-download',
    directory: 'voice',
    status: 'queued' as const,
    bytesDownloaded: 0,
    bytesPerSecond: 0,
    totalBytes: 1024,
    files: [],
    error: null,
    createdAt: '',
    updatedAt: '',
  };
  vi.mocked(voiceApi.download).mockResolvedValue(download);
  render(
    <MemoryRouter initialEntries={['/chat']}>
      <Fixture />
    </MemoryRouter>,
  );
  fireEvent.click(await screen.findByRole('button', { name: 'Install voice output' }));
  await waitFor(() => {
    expect(screen.getByRole('status')).toHaveTextContent('/model-hub?tab=downloads');
  });
  expect(voiceApi.download).toHaveBeenCalledOnce();
  expect(useDownloadStore.getState().downloads).toEqual([download]);
});

it('restores an existing download without submitting another one', async () => {
  vi.mocked(voiceApi.status).mockResolvedValue({
    state: 'downloading',
    downloadId: 'voice-download',
    totalBytes: 1024,
  });
  render(
    <MemoryRouter>
      <Fixture />
    </MemoryRouter>,
  );
  fireEvent.click(await screen.findByRole('button', { name: 'View voice download' }));
  expect(screen.getByRole('status')).toHaveTextContent('/model-hub?tab=downloads');
  expect(voiceApi.download).not.toHaveBeenCalled();
});

it('refreshes model capabilities when the component is ready', async () => {
  vi.mocked(voiceApi.status).mockResolvedValue({
    state: 'ready',
    downloadId: 'voice-download',
    totalBytes: 1024,
  });
  render(
    <MemoryRouter>
      <VoiceInstallation />
    </MemoryRouter>,
  );
  await waitFor(() => {
    expect(refreshRuntime).toHaveBeenCalledOnce();
  });
  expect(screen.queryByLabelText('Voice output component')).not.toBeInTheDocument();
});

it('retries a failed voice download', async () => {
  vi.mocked(voiceApi.status).mockResolvedValue({
    state: 'failed',
    downloadId: 'voice-download',
    totalBytes: 1024,
    error: 'Download failed',
  });
  vi.mocked(voiceApi.download).mockResolvedValue({
    id: 'voice-download',
    directory: 'voice',
    status: 'queued',
    bytesDownloaded: 0,
    bytesPerSecond: 0,
    totalBytes: 1024,
    files: [],
    error: null,
    createdAt: '',
    updatedAt: '',
  });
  render(
    <MemoryRouter>
      <Fixture />
    </MemoryRouter>,
  );
  fireEvent.click(await screen.findByRole('button', { name: 'Retry voice download' }));
  await waitFor(() => {
    expect(useDownloadStore.getState().downloads[0]?.id).toBe('voice-download');
  });
  expect(voiceApi.download).toHaveBeenCalledOnce();
});
