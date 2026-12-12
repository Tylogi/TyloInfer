import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import { ModelsPage } from './ModelsPage';
import { modelObjects, type ModelDescription } from '../../shared/api/resources/modelObjects';

const state = vi.hoisted(() => ({
  models: [] as ModelDescription[],
  refreshRuntime: vi.fn().mockResolvedValue(true),
  connectionRevision: 1,
}));
vi.mock('../../app/RuntimeProvider', () => ({ useRuntime: () => state }));
vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (_zh: string, en: string) => en }),
}));
vi.mock('../../shared/api/resources/modelObjects', () => ({
  modelObjects: {
    status: vi.fn().mockResolvedValue({ id: 'model-id' }),
    load: vi.fn(),
    unload: vi.fn(),
    register: vi.fn(),
    list: vi.fn(),
    deletion: vi.fn(),
    remove: vi.fn(),
    configure: vi.fn(),
  },
}));
const model: ModelDescription = {
  id: 'model-id',
  name: 'Example',
  source: 'local',
  format: 'tq',
  bytes: 10,
  state: 'unloaded',
  activeRequests: 0,
  settings: {},
};
beforeEach(() => {
  vi.clearAllMocks();
  state.connectionRevision = 1;
  state.models = [{ ...model }];
  state.refreshRuntime.mockResolvedValue(true);
  vi.mocked(modelObjects.load).mockResolvedValue({ ...model, state: 'loaded' });
});

it('loads a Model by its ID and refreshes after completion', async () => {
  render(<ModelsPage />);
  fireEvent.click(screen.getByRole('button', { name: 'Load' }));
  await waitFor(() => expect(modelObjects.load).toHaveBeenCalledWith('model-id'));
  await waitFor(() => expect(state.refreshRuntime).toHaveBeenCalledWith(false));
});
it('shows model load failures without fabricating a background operation', async () => {
  vi.mocked(modelObjects.load).mockRejectedValueOnce(new Error('GPU memory exhausted'));
  render(<ModelsPage />);
  fireEvent.click(screen.getByRole('button', { name: 'Load' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('GPU memory exhausted');
  expect(state.refreshRuntime).not.toHaveBeenCalled();
});
it('deletion uses the reviewed file list token', async () => {
  vi.mocked(modelObjects.deletion).mockResolvedValue({
    token: 'review-token',
    files: [{ path: '/models/example.tq', bytes: 10, modified: 1, inode: 1 }],
    bytes: 10,
  });
  vi.mocked(modelObjects.remove).mockResolvedValue({ deleted: 'model-id' });
  render(<ModelsPage />);
  fireEvent.click(screen.getByRole('button', { name: 'Delete files' }));
  expect(await screen.findByText('/models/example.tq')).toBeVisible();
  expect(modelObjects.remove).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Permanently delete listed files' }));
  await waitFor(() => expect(modelObjects.remove).toHaveBeenCalledWith('model-id', 'review-token'));
});
it('requires confirmation to abort active requests and blocks deletion', async () => {
  state.models = [{ ...model, state: 'loaded', activeRequests: 1 }];
  render(<ModelsPage />);
  expect(screen.getByRole('button', { name: 'Delete files' })).toBeDisabled();
  fireEvent.click(screen.getByRole('button', { name: 'Unload' }));
  expect(modelObjects.unload).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Cancel requests and unload' }));
  await waitFor(() => expect(modelObjects.unload).toHaveBeenCalledWith('model-id', true));
});
it('does not show a stale deletion plan after switching servers', async () => {
  let finish!: (value: Awaited<ReturnType<typeof modelObjects.deletion>>) => void;
  vi.mocked(modelObjects.deletion).mockReturnValueOnce(
    new Promise((resolve) => {
      finish = resolve;
    }),
  );
  const view = render(<ModelsPage />);
  fireEvent.click(screen.getByRole('button', { name: 'Delete files' }));
  state.connectionRevision = 2;
  view.rerender(<ModelsPage />);
  finish({
    token: 'old-server-token',
    files: [{ path: '/old-server/model.tq', bytes: 10, modified: 1, inode: 1 }],
    bytes: 10,
  });
  await waitFor(() => expect(screen.getByRole('button', { name: 'Delete files' })).toBeEnabled());
  expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  expect(modelObjects.remove).not.toHaveBeenCalled();
});
it('submits model configuration using the object API', async () => {
  vi.mocked(modelObjects.configure).mockResolvedValue(model);
  render(<ModelsPage />);
  fireEvent.click(screen.getByRole('button', { name: 'Configure' }));
  fireEvent.change(screen.getByLabelText('Context length'), { target: { value: '4096' } });
  fireEvent.click(screen.getByRole('button', { name: 'Apply configuration' }));
  await waitFor(() =>
    expect(modelObjects.configure).toHaveBeenCalledWith('model-id', { contextSize: 4096 }),
  );
});
