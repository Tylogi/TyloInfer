import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import { ModelsConfiguration } from '../features/models/ModelsConfiguration';
import {
  modelObjects,
  type ModelsConfiguration as Configuration,
} from '../shared/api/resources/modelObjects';

const state = vi.hoisted(() => ({
  models: [] as Array<{ id: string; state: string; activeRequests: number }>,
  connectionRevision: 1,
  refreshRuntime: vi.fn(),
}));
vi.mock('../app/RuntimeProvider', () => ({ useRuntime: () => state }));
vi.mock('../features/settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (_zh: string, en: string) => en }),
}));
vi.mock('../shared/api/resources/modelObjects', () => ({
  modelObjects: { configuration: vi.fn(), configureModels: vi.fn() },
}));
const policy: Configuration = {
  defaults: { contextSize: 4096, prefixCacheRamBytes: 1024 },
  maxModels: 2,
  maxRequests: 3,
  memoryBudgetBytes: null,
  preferRemote: true,
  localFallback: true,
};
beforeEach(() => {
  vi.clearAllMocks();
  state.models = [];
  vi.mocked(modelObjects.configuration).mockResolvedValue(policy);
  vi.mocked(modelObjects.configureModels).mockImplementation(async (value) => ({
    ...policy,
    ...value,
  }));
});
it('saves global defaults and actual native memory policy through the new configuration', async () => {
  render(<ModelsConfiguration />);
  await screen.findByLabelText('Concurrent loaded models');
  fireEvent.change(screen.getByLabelText('Total model memory budget (MiB)'), {
    target: { value: '2048' },
  });
  fireEvent.change(screen.getByLabelText('Context length'), { target: { value: '8192' } });
  fireEvent.click(screen.getByRole('button', { name: 'Apply global configuration', hidden: true }));
  await waitFor(() =>
    expect(modelObjects.configureModels).toHaveBeenCalledWith({
      ...policy,
      memoryBudgetBytes: 2147483648,
      defaults: { ...policy.defaults, contextSize: 8192 },
    }),
  );
  await waitFor(() => expect(state.refreshRuntime).toHaveBeenCalled());
});
it('requires unloading before a global change instead of silently applying it to only some models', async () => {
  state.models = [{ id: 'one', state: 'loaded', activeRequests: 0 }];
  render(<ModelsConfiguration />);
  await screen.findByLabelText('Concurrent loaded models');
  expect(
    screen.getByRole('button', { name: 'Apply global configuration', hidden: true }),
  ).toBeDisabled();
  expect(modelObjects.configureModels).not.toHaveBeenCalled();
});
it('shows a failed native configuration and keeps the edit available', async () => {
  vi.mocked(modelObjects.configureModels).mockRejectedValue(new Error('Models are busy'));
  render(<ModelsConfiguration />);
  await screen.findByLabelText('Concurrent loaded models');
  fireEvent.click(screen.getByRole('button', { name: 'Apply global configuration', hidden: true }));
  await waitFor(() =>
    expect(screen.getByRole('alert', { hidden: true })).toHaveTextContent('Models are busy'),
  );
  expect(state.refreshRuntime).not.toHaveBeenCalled();
});
