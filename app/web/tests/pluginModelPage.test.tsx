import { itemAt } from '../../contracts/tests/itemAt.ts';
import * as fixture from '../../plugins/client/tests/page-fixtures';
import type { PageView, PageValues } from '../../plugins/client/page-api';
import { artifactView } from '@contracts/format/native';
import { act, fireEvent, render, renderHook, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { ModelsContent } from '../../plugins/client/models-page';
import { SharedPresenters } from '../../plugins/client/shared-presenters';
import { createPageApi, PAGE_REFRESH_MS } from '../../plugins/client/page-api';
import { RpcError } from '../../plugins/client/model-api';
import { CoreError, usePageRead, useWrite } from '../../plugins/client/page-kit';

it('dismisses only the current error and translates the next RPC failure', () => {
  const notice = (error: Error) => (
    <SharedPresenters tr={fixture.page.tr}>
      <CoreError error={error} floating />
    </SharedPresenters>
  );
  const { rerender } = render(notice(new Error('Offline')));
  fireEvent.click(screen.getByRole('button', { name: 'Dismiss notification' }));
  rerender(notice(new Error('Offline')));
  expect(screen.queryByRole('alert')).toBeNull();
  rerender(
    notice(
      new RpcError('tyloinfer/core-rejected', 'Rejected', {
        core_error: {
          code: 'listener_port_in_use',
          message: 'Port conflict',
          details: { port: 8990 },
        },
      }),
    ),
  );
  expect(screen.getByRole('alert')).toHaveTextContent('Port 8990 is already in use');
  rerender(notice(new Error('Offline')));
  expect(screen.getByRole('alert')).toHaveTextContent('Offline');
});

it('blocks a second write until an unknown result has been refreshed and acknowledged', async () => {
  const refresh = vi.fn();
  const { result, rerender } = renderHook((key) => useWrite(refresh, key), { initialProps: 0 });
  const next = vi.fn().mockResolvedValue(true);
  const pending = Promise.withResolvers<void>();
  act(() => {
    void result.current.run(() => pending.promise);
  });
  rerender(1);
  await act(() => {
    pending.reject(new RpcError('tyloinfer/outcome-unknown', 'Timeout'));
    return Promise.resolve();
  });
  act(() => {
    result.current.acknowledge();
  });
  await act(async () => {
    await result.current.run(next);
  });
  expect(next).not.toHaveBeenCalled();
  rerender(2);
  act(() => {
    result.current.acknowledge();
  });
  await act(async () => {
    await result.current.run(next);
  });
  expect(next).toHaveBeenCalledOnce();
  expect(refresh).toHaveBeenCalledOnce();
});

it('reads the plugin model page on entry and explicit refresh only', async () => {
  vi.useFakeTimers();
  try {
    const api = { ...fixture.api };
    vi.spyOn(api, 'page').mockResolvedValue({});
    const { rerender } = renderHook((key) => usePageRead(api, 'models', key), { initialProps: 0 });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(15000);
    });
    expect(api.page).toHaveBeenCalledTimes(1);
    await act(() => {
      rerender(1);
      return Promise.resolve();
    });
    expect(api.page).toHaveBeenCalledTimes(2);
  } finally {
    vi.useRealTimers();
  }
});

it('ignores a late response after switching models', async () => {
  const first = Promise.withResolvers<PageValues>();
  const api = { ...fixture.api };
  const page = vi
    .spyOn(api, 'page')
    .mockReturnValueOnce(first.promise)
    .mockResolvedValueOnce({
      status: {
        value: {
          model: 'second',
          source: 'native-instances',
          active_requests: 0,
          mtp_service_enabled: true,
        },
      },
    });
  const { result, rerender } = renderHook((model) => usePageRead(api, 'overview', 0, model), {
    initialProps: 'first',
  });
  const signal = itemAt(page.mock.calls, 0)[2];
  await act(() => {
    rerender('second');
    return Promise.resolve();
  });
  expect(signal?.aborted).toBe(true);
  expect(page).toHaveBeenLastCalledWith(
    'overview',
    { status: { model: 'second' } },
    expect.any(AbortSignal),
  );
  await act(() => {
    first.resolve({});
    return Promise.resolve();
  });
  expect(result.current.values.status?.value?.model).toBe('second');
});

it('shares the catalog across pages and shows it while the next read is pending', async () => {
  const catalog = { directory: '/models', data: [{ id: 'model-id', name: 'Fixture' }] };
  const next = Promise.withResolvers<typeof catalog>();
  const call = vi.fn((_channel: string, _method: string, payload: Record<string, unknown>) =>
    Promise.resolve({
      ok: true as const,
      value:
        payload.resource === 'catalog'
          ? catalog
          : payload.resource === 'status'
            ? { source: 'native-instances', active_requests: 0, mtp_service_enabled: true }
            : { data: [] },
    }),
  );
  const api = createPageApi({ rpc: { call } });
  let refreshKey = 0;
  const { result, rerender } = renderHook((view: PageView) => usePageRead(api, view, refreshKey), {
    initialProps: 'models',
  });
  await act(() => Promise.resolve());
  expect(result.current.values.catalog?.value).toBe(catalog);
  await act(() => {
    rerender('analysis');
    return Promise.resolve();
  });
  expect(call).toHaveBeenCalledTimes(3);
  expect(result.current.values).toEqual({ catalog: { value: catalog } });

  vi.spyOn(Date, 'now').mockReturnValue(Date.now() + PAGE_REFRESH_MS);
  call.mockImplementationOnce(async () => ({ ok: true as const, value: await next.promise }));
  rerender('models');
  expect(result.current.loading).toBe(true);
  expect(result.current.values.catalog?.value).toBe(catalog);
  const updated = { directory: '/models', data: [] };
  await act(() => {
    next.resolve(updated);
    return Promise.resolve();
  });
  expect(result.current.loading).toBe(false);
  expect(result.current.values.catalog?.value).toBe(updated);

  api.invalidate();
  refreshKey++;
  rerender('models');
  expect(result.current.values.catalog?.value).toBe(updated);
  await act(() => Promise.resolve());
  expect(result.current.values.catalog?.value).toBe(catalog);
});

it('shows the empty or detailed library only after the plugin receives the catalog', () => {
  const { tr } = fixture.page;
  const model = {
    id: 'model-id',
    name: 'Fixture',
    source: 'local',
    state: 'loaded',
    bytes: 1024,
    activeRequests: 0,
    settings: {},
  } as const;
  const page = (values: PageValues) => (
    <SharedPresenters tr={tr}>
      <ModelsContent
        {...fixture.page}
        values={values}
        state={{ ...fixture.state, models: [model] }}
      />
    </SharedPresenters>
  );
  const { rerender, container } = render(page({}));
  expect(screen.queryByText('No local models yet')).toBeNull();
  expect(container.querySelector('.model-row')).toBeNull();
  rerender(page({ catalog: { value: { directory: '', data: [] } } }));
  expect(screen.getByText('No local models yet')).toBeVisible();
  expect(screen.getByPlaceholderText('Search model names')).toBeVisible();
  rerender(page({ catalog: { value: { directory: '', data: [artifactView(model)] } } }));
  expect(container.querySelectorAll('.model-row')).toHaveLength(1);
  expect(container.querySelector('.model-library-panel .model-state.active')).toBeVisible();
  expect(screen.getByRole('button', { name: 'Unload' })).toBeEnabled();
  expect(screen.getByRole('button', { name: 'Configure model: Fixture' })).toBeEnabled();
});
