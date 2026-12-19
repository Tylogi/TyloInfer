import { act, render, renderHook, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { ModelsContent } from '../../plugins/client/models-page';
import { SharedPresenters } from '../../plugins/client/shared-presenters';
import { usePageRead } from '../../plugins/client/page-kit';

it('reads the plugin model page on entry and explicit refresh only', async () => {
  vi.useFakeTimers();
  try {
    const api = { page: vi.fn().mockResolvedValue({}) };
    const { rerender } = renderHook(key => usePageRead(api, 'models', {}, key), { initialProps: 0 });
    await act(async () => { await vi.advanceTimersByTimeAsync(15000); });
    expect(api.page).toHaveBeenCalledTimes(1);
    await act(async () => rerender(1));
    expect(api.page).toHaveBeenCalledTimes(2);
  } finally { vi.useRealTimers(); }
});

it('keeps the catalog visible during refresh and clears it when the query changes', async () => {
  const catalog = { catalog: { value: { data: [{ id: 'model-id' }] } } };
  const first = Promise.withResolvers<object>();
  const refresh = Promise.withResolvers<object>();
  const api = { page: vi.fn().mockReturnValueOnce(first.promise).mockReturnValueOnce(refresh.promise) };
  const { result, rerender } = renderHook(({ view, key }) => usePageRead(api, view, {}, key), {
    initialProps: { view: 'models', key: 0 },
  });
  await act(async () => first.resolve(catalog));
  rerender({ view: 'models', key: 1 });
  expect(result.current).toEqual({ loading: true, values: catalog });
  const updated = { ...catalog, instances: { value: { data: [{ state: 'ready' }] } } };
  await act(async () => refresh.resolve(updated));
  expect(result.current).toEqual({ loading: false, values: updated });
  const next = Promise.withResolvers<object>();
  api.page.mockReturnValueOnce(next.promise);
  rerender({ view: 'analysis', key: 1 });
  expect(result.current).toEqual({ loading: true, values: {} });
  await act(async () => next.resolve({}));
});

it('shows the empty or detailed library only after the plugin receives the catalog', () => {
  const tr = (_zh: string, en: string) => en;
  const model = { id: 'model-id', name: 'Fixture', source: 'local', state: 'loaded', settings: {} };
  const page = (values: object) => <SharedPresenters tr={tr}>
    <ModelsContent tr={tr} values={values} state={{ models: [model] }} write={{}} directoryOpen={false} />
  </SharedPresenters>;
  const { rerender, container } = render(page({}));
  expect(screen.queryByText('No local models yet')).toBeNull();
  expect(container.querySelector('.model-row')).toBeNull();
  rerender(page({ catalog: { value: { data: [] } } }));
  expect(screen.getByText('No local models yet')).toBeVisible();
  expect(screen.getByPlaceholderText('Search model names')).toBeVisible();
  rerender(page({ catalog: { value: { data: [{ ...model, total_bytes: 1024, shard_count: 1, loadable: true }] } } }));
  expect(container.querySelectorAll('.model-row')).toHaveLength(1);
  expect(container.querySelector('.model-library-panel .model-state.active')).toBeVisible();
  expect(screen.getByRole('button', { name: 'Unload' })).toBeEnabled();
  expect(screen.getByRole('button', { name: 'Configure model: Fixture' })).toBeEnabled();
});
