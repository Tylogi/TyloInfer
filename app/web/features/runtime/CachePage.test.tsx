import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { CachePage } from './CachePage';
import { modelObjects } from '../../shared/api/resources/modelObjects';
import { studioConfirm } from '../../studio';
vi.mock('../../app/RuntimeProvider', () => ({
  useRuntime: () => ({
    models: [{ id: 'one', name: 'Example', state: 'loaded' }],
    selected: {
      id: 'one',
      name: 'Example',
      state: 'loaded',
      source: 'local',
      settings: {},
      activeRequests: 0,
    },
    selectedModel: 'one',
    setSelectedModel: vi.fn(),
    runtime: { prefix_cache_bytes: 2048 },
    refreshRuntime: vi.fn(),
    connectionRevision: 1,
  }),
}));
vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (_zh: string, en: string) => en }),
}));
vi.mock('../../studio', () => ({ studioConfirm: vi.fn().mockResolvedValue(true) }));
vi.mock('../../shared/api/resources/modelObjects', () => ({
  modelObjects: {
    resources: vi
      .fn()
      .mockResolvedValue({
        loadedModels: 1,
        maxModels: 2,
        reservedMemoryBytes: 10,
        unbudgetedModels: 0,
        memoryBudgetBytes: null,
      }),
    cache: vi.fn().mockResolvedValue({ status: 'ok' }),
    configuration: vi
      .fn()
      .mockResolvedValue({
        defaults: {},
        maxModels: 2,
        maxRequests: 1,
        memoryBudgetBytes: null,
        preferRemote: true,
        localFallback: true,
      }),
    cacheEntries: vi
      .fn()
      .mockResolvedValue({
        bytes: 0,
        count: 0,
        namespaces: [],
        entries: [],
        matched: 0,
        offset: 0,
        limit: 50,
        textSearchUnavailable: false,
      }),
  },
}));
it('clears only the selected model cache after confirmation', async () => {
  render(<CachePage />);
  fireEvent.click(screen.getByRole('button', { name: 'Clear computation cache' }));
  await waitFor(() => expect(studioConfirm).toHaveBeenCalled());
  await waitFor(() => expect(modelObjects.cache).toHaveBeenCalledWith('one', 'clear', {}));
});
