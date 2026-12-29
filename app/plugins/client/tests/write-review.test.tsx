import { useSyncExternalStore } from 'react';
import { act, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { isRecord } from '@contracts/api/protocol';
import { OUTCOME_UNKNOWN } from '@contracts/rpc/outcomes';
import { createModelManager, type ModelManager } from '../model-manager';
import { usePageRead, useWrite, WriteStatus } from '../page-kit';
import { SharedPresenters } from '../shared-presenters';
import { ServiceContent } from '../service-page';
import type { RpcConnection } from '../types';
import { model, page, pageValue } from './page-fixtures';

function Panel({
  manager,
  view = 'service',
}: {
  manager: ModelManager;
  view?: 'service' | 'models';
}) {
  const state = useSyncExternalStore(manager.subscribe, manager.getSnapshot);
  const write = useWrite(state, manager.actions);
  const current = usePageRead(
    manager.pageApi,
    view,
    state.revision,
    view === 'service' ? model.id : '',
  );
  const props = {
    ...page,
    ...current,
    state,
    models: state.models,
    actions: manager.actions,
    api: manager.pageApi,
    optimizations: manager.optimizations,
    write,
    refreshKey: state.revision,
  };
  return (
    <SharedPresenters tr={page.tr}>
      <WriteStatus {...props} />
      {view === 'service' && <ServiceContent {...props} />}
    </SharedPresenters>
  );
}

function service() {
  let enabled = false;
  let budget = 12;
  let failure = '';
  const call = vi.fn<RpcConnection['rpc']['call']>((_channel, endpoint, payload) => {
    if (!isRecord(payload)) throw new Error('Expected RPC input');
    const resource = payload.resource ?? endpoint;
    if (resource === 'memory_policy')
      return Promise.resolve({
        ok: true,
        value: {
          model_limit_bytes: budget * 2 ** 30,
          prefix_limit_bytes: null,
          prefix_ram_limit_bytes: (budget + 1) * 2 ** 30,
        },
      } as const);
    if (resource === 'downloads/configure-directory') return new Promise(() => {});
    if (resource === 'optimizations/configure') {
      enabled = true;
      return Promise.resolve({ ok: true, value: null } as const);
    }
    if (
      (failure === 'cache' && resource === 'models/cache-entries') ||
      (failure === 'status' && resource === 'status' && payload.model === model.id)
    )
      return Promise.resolve({
        ok: false,
        error: { code: 'offline', message: 'Offline', details: {} },
      } as const);
    const value =
      resource === 'models'
        ? { models: [model] }
        : resource === 'optimizations/list'
          ? { data: [{ id: 'cuda', installed: true, enabled, compatible: true, loaded: false }] }
          : pageValue(resource, 0, payload.model);
    return Promise.resolve({ ok: true, value } as const);
  });
  return {
    call,
    manager: createModelManager({ rpc: { call } }, sessionStorage),
    setBudget: (value: number) => {
      budget = value;
    },
    fail: (name: string) => {
      failure = name;
    },
  };
}
const confirm = () => screen.getByRole('button', { name: 'I verified the state' });

it('does not allow a failed model status or cache inventory to be bypassed by navigation', async ({
  onTestFinished,
}) => {
  sessionStorage.setItem('tyloinfer.write-review', 'true');
  const { manager, fail } = service();
  onTestFinished(manager.dispose);
  const view = render(<Panel manager={manager} />);
  for (const name of ['status', 'cache']) {
    fail(name);
    await act(() => manager.refresh('', model.id));
    expect(manager.getSnapshot().error?.message).toBe('Offline');
    expect(confirm()).toBeDisabled();
    view.rerender(<Panel manager={manager} view="models" />);
    await waitFor(() => expect(manager.pageApi.cachedPage('models').status?.value).toBeDefined());
    expect(confirm()).toBeDisabled();
    fireEvent.click(confirm());
    expect(sessionStorage.getItem('tyloinfer.write-review')).toBe('true');
    view.rerender(<Panel manager={manager} />);
  }
  fail('');
  await act(() => manager.refresh('', model.id));
  expect(confirm()).toBeEnabled();
  fireEvent.click(confirm());
  expect(sessionStorage.getItem('tyloinfer.write-review')).toBeNull();
});

it('shows the confirmed optimization state after a lost response before allowing acknowledgement', async ({
  onTestFinished,
}) => {
  const { manager, call } = service();
  onTestFinished(manager.dispose);
  await manager.refresh();
  render(<Panel manager={manager} />);
  fireEvent.click(screen.getByRole('tab', { name: 'Optimizations' }));
  const toggle = await screen.findByRole('switch', { name: 'Enable cuda' });
  expect(toggle).not.toBeChecked();
  fireEvent.click(toggle);
  await waitFor(() => expect(confirm()).toBeDisabled());
  await act(() => manager.refresh('', model.id));
  expect(screen.getByRole('switch', { name: 'Enable cuda' })).toBeChecked();
  expect(confirm()).toBeEnabled();
  expect(call.mock.calls.filter(([, method]) => method === 'optimizations/configure')).toHaveLength(
    1,
  );
  expect(call.mock.calls.filter(([, method]) => method === 'optimizations/list')).toHaveLength(2);
});

it('times out a hung directory write and requires a fresh review without retrying', async ({
  onTestFinished,
}) => {
  vi.useFakeTimers();
  onTestFinished(() => {
    vi.useRealTimers();
  });
  const { manager, call } = service();
  onTestFinished(manager.dispose);
  render(<Panel manager={manager} view="models" />);
  await act(async () => {
    const writing = manager.actions.run(() =>
      manager.pageApi.configureDownloadDirectory({ path: '/models' }),
    );
    expect(manager.getSnapshot().busy).toBe(true);
    await vi.advanceTimersByTimeAsync(10001);
    await writing;
  });
  expect(manager.getSnapshot()).toMatchObject({
    busy: false,
    writeError: { code: OUTCOME_UNKNOWN },
  });
  expect(confirm()).toBeDisabled();
  await act(() => manager.refresh());
  fireEvent.click(confirm());
  expect(manager.getSnapshot().uncertainty).toBeNull();
  expect(
    call.mock.calls.filter(([, method]) => method === 'downloads/configure-directory'),
  ).toHaveLength(1);
});

it('rereads both cache budgets during review while writes stay disabled', async ({
  onTestFinished,
}) => {
  const { manager, setBudget } = service();
  onTestFinished(manager.dispose);
  await manager.refresh();
  render(<Panel manager={manager} />);
  fireEvent.click(screen.getByRole('tab', { name: 'Cache' }));
  fireEvent.click(screen.getByText('Budget limits and cache policy'));
  const modelInput = () => screen.getByLabelText(/model .*budget limit/i);
  const prefixInput = () => screen.getByLabelText('RAM prefix cache limit');
  await waitFor(() => expect(modelInput()).toHaveValue(12));
  expect(prefixInput()).toHaveValue(13);
  await act(async () => {
    await manager.optimizations.configureOptimization('cuda', true).catch(() => {});
  });
  expect(confirm()).toBeDisabled();
  setBudget(24);
  await act(() => manager.refresh('', model.id));
  await waitFor(() => expect(modelInput()).toHaveValue(24));
  expect(prefixInput()).toHaveValue(25);
  expect(modelInput()).toBeDisabled();
  expect(prefixInput()).toBeDisabled();
  expect(confirm()).toBeEnabled();
  fireEvent.click(confirm());
  expect(modelInput()).toBeEnabled();
  expect(prefixInput()).toBeEnabled();
});

it.for(['known', 'unknown'])(
  'discards pre-write page replies after a %s failure',
  async (mode, { onTestFinished }) => {
    const { manager } = service();
    onTestFinished(manager.dispose);
    const pending = Promise.withResolvers<Awaited<ReturnType<typeof manager.pageApi.page>>>();
    const pageRead = vi.spyOn(manager.pageApi, 'page').mockReturnValueOnce(pending.promise);
    const view = renderHook(() => {
      const state = useSyncExternalStore(manager.subscribe, manager.getSnapshot);
      return usePageRead(manager.pageApi, 'service', state.revision);
    });
    const signal = pageRead.mock.calls[0]?.[2];
    await act(async () => {
      if (mode === 'unknown')
        await manager.optimizations.configureOptimization('cuda', true).catch(() => {});
      else await manager.actions.run(() => Promise.reject(new Error('failed')));
    });
    expect(signal?.aborted).toBe(true);
    await waitFor(() => expect(view.result.current.values.status?.value?.active_requests).toBe(0));
    await act(async () => {
      pending.resolve({});
      await pending.promise;
    });
    expect(view.result.current.values.status?.value?.active_requests).toBe(0);
  },
);
