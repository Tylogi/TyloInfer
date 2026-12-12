import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import { ConnectionsPage } from './ConnectionsPage';
import { modelObjects } from '../../shared/api/resources/modelObjects';
import { request } from '../../shared/api/client';
vi.mock('../../app/RuntimeProvider', () => ({
  useRuntime: () => ({
    models: [{ id: 'one', name: 'Example' }],
    selected: null,
    selectedModel: 'one',
    setSelectedModel: vi.fn(),
    reloadService: vi.fn(),
    refreshRuntime: vi.fn(),
    connectionRevision: 1,
  }),
}));
vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (_zh: string, en: string) => en }),
}));
vi.mock('../../shared/api/client', () => ({
  request: vi.fn(),
  getApiBaseUrl: () => '',
  getApiToken: () => '',
  setApiToken: vi.fn(),
  setBrowserServiceUrl: vi.fn(),
}));
vi.mock('../../shared/api/resources/modelObjects', () => ({
  modelObjects: {
    nodes: vi.fn().mockResolvedValue([]),
    aliases: vi.fn().mockResolvedValue([]),
    profiles: vi.fn().mockResolvedValue([]),
    setAlias: vi.fn(),
    saveNode: vi.fn(),
  },
}));
beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(request).mockImplementation(async (path) =>
    path.startsWith('/api/optimizations') ? { data: [] } : path === '/api/server'
      ? { id: 's', version: '1', authentication: true, listener: { host: '127.0.0.1', port: 8090 } }
      : path === '/api/keys'
        ? { keys: [] }
        : ({} as never),
  );
});
it('sets aliases against a stable model ID', async () => {
  render(<ConnectionsPage />);
  await screen.findByRole('heading', { name: 'Listener' });
  fireEvent.change(screen.getByLabelText('Alias'), { target: { value: 'chat' } });
  fireEvent.click(screen.getByRole('button', { name: 'Add alias' }));
  await waitFor(() => expect(modelObjects.setAlias).toHaveBeenCalledWith('chat', 'one'));
});
it('registers a node using its explicit new contract', async () => {
  render(<ConnectionsPage />);
  await screen.findByRole('heading', { name: 'Listener' });
  fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Other server' } });
  fireEvent.change(screen.getByLabelText('URL'), { target: { value: 'http://127.0.0.1:9000' } });
  fireEvent.click(screen.getByRole('button', { name: 'Add node' }));
  await waitFor(() =>
    expect(modelObjects.saveNode).toHaveBeenCalledWith(
      expect.objectContaining({
        name: 'Other server',
        url: 'http://127.0.0.1:9000',
        enabled: true,
      }),
    ),
  );
});
