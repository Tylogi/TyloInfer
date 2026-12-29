import { expect, it, vi } from 'vitest';
import { createModelManager } from '../model-manager';
import { createModelApi, RpcError } from '../model-api';
import type { RpcConnection } from '../types';

type Call = RpcConnection['rpc']['call'];
const model = {
  id: 'model',
  name: 'Model',
  source: 'local',
  state: 'unloaded',
  bytes: 100,
  activeRequests: 0,
  settings: {},
};
const loaded = { ...model, state: 'loaded' };
const catalog = { ok: true, value: { models: [model] } } as const;

it('serializes writes and ignores a stale catalog after loading', async ({ onTestFinished }) => {
  const read = Promise.withResolvers<Awaited<ReturnType<Call>>>();
  const write = Promise.withResolvers<Awaited<ReturnType<Call>>>();
  const call = vi
    .fn<Call>()
    .mockResolvedValueOnce(catalog)
    .mockReturnValueOnce(read.promise)
    .mockReturnValueOnce(write.promise);
  const manager = createModelManager({ rpc: { call } });
  onTestFinished(manager.dispose);
  await manager.refresh();
  expect(await manager.load('missing')).toBeNull();
  const stale = manager.refresh();
  const pending = manager.load('model', { contextSize: 4096 });
  expect(manager.getSnapshot().pending).toBe('model');
  expect(await manager.unload('model')).toBeNull();
  expect(call).toHaveBeenCalledTimes(3);
  expect(call).toHaveBeenLastCalledWith(
    '/tyloinfer',
    'models/load',
    { id: 'model', options: { contextSize: 4096 } },
    expect.any(AbortSignal),
  );
  write.resolve({ ok: true, value: loaded });
  expect(await pending).toEqual(loaded);
  read.resolve(catalog);
  await stale;
  expect(manager.getSnapshot()).toMatchObject({ pending: null, models: [loaded] });
});

it('blocks another write until a successful read and explicit review, even after reopening', async ({
  onTestFinished,
}) => {
  const call = vi
    .fn<Call>()
    .mockResolvedValueOnce(catalog)
    .mockRejectedValueOnce(new Error('Disconnected'))
    .mockRejectedValueOnce(new Error('Offline'))
    .mockResolvedValueOnce(catalog)
    .mockResolvedValueOnce({ ok: true, value: loaded });
  const manager = createModelManager({ rpc: { call } }, sessionStorage);
  await manager.refresh();
  await manager.load('model');
  expect(manager.getSnapshot().uncertainty).toEqual({ reviewed: false });
  manager.dispose();
  const reopened = createModelManager({ rpc: { call } }, sessionStorage);
  onTestFinished(reopened.dispose);
  vi.spyOn(reopened.pageApi, 'review').mockResolvedValue({ data: [] });
  await reopened.refresh();
  reopened.acknowledge();
  expect(reopened.getSnapshot().uncertainty).toEqual({ reviewed: false });
  await reopened.refresh();
  expect(reopened.getSnapshot().uncertainty).toMatchObject({ reviewed: true });
  expect(await reopened.load('model')).toBeNull();
  expect(call).toHaveBeenCalledTimes(4);
  reopened.acknowledge();
  expect(sessionStorage.length).toBe(0);
  expect(await reopened.load('model')).toEqual(loaded);
});

it.each([
  null,
  { ok: 'yes', value: loaded },
  { ok: true, value: { operation_id: 'old' } },
  { ok: true, value: { ...loaded, id: 'other' } },
])('rejects invalid RPC replies (%j)', async (reply) => {
  const rpc: RpcConnection['rpc'] = { call: () => Promise.resolve(catalog) };
  // Inject a raw transport result before the SDK's typed boundary.
  const transport: { call: (...args: Parameters<Call>) => Promise<unknown> } = rpc;
  vi.spyOn(transport, 'call').mockResolvedValue(reply);
  const api = createModelApi({ rpc });
  await expect(api.list()).rejects.toMatchObject({ code: 'tyloinfer/core-invalid-response' });
  await expect(api.load('model')).rejects.toMatchObject({ code: 'tyloinfer/outcome-unknown' });
});

it('keeps model identity in unload and configuration requests', async () => {
  const call = vi.fn<Call>().mockResolvedValue({ ok: true, value: model });
  const api = createModelApi({ rpc: { call } });
  await api.unload('model', true);
  await api.configure('model', { pinned: true });
  expect(call.mock.calls.map(([, method, payload]) => [method, payload])).toEqual([
    ['models/unload', { id: 'model', force: true }],
    ['models/configure', { id: 'model', options: { pinned: true } }],
  ]);
});

it.for(['install', 'configure'])(
  'serializes optimization %s with model and page writes and never retries after a timeout',
  async (action, { onTestFinished }) => {
    const pending = Promise.withResolvers<Awaited<ReturnType<Call>>>();
    const call = vi
      .fn<Call>()
      .mockResolvedValueOnce(catalog)
      .mockReturnValueOnce(pending.promise)
      .mockResolvedValue(catalog);
    const manager = createModelManager({ rpc: { call } }, sessionStorage);
    onTestFinished(manager.dispose);
    await manager.refresh();
    const request =
      action === 'install'
        ? manager.optimizations.installOptimization('cuda', '1.0')
        : manager.optimizations.configureOptimization('cuda', true);
    expect(sessionStorage.getItem('tyloinfer.write-review')).toBe('true');
    const next = vi.fn().mockResolvedValue(true);
    expect(await manager.actions.run(next)).toBeNull();
    expect(await manager.load('model')).toBeNull();
    await manager.refresh();
    expect(call).toHaveBeenCalledTimes(2);
    pending.reject(new Error('Timed out'));
    await expect(request).rejects.toMatchObject({ code: 'tyloinfer/outcome-unknown' });
    const review = vi.spyOn(manager.pageApi, 'review').mockResolvedValue({ data: [] });
    const stop = manager.watch();
    await vi.waitFor(() => expect(manager.getSnapshot().loading).toBe(false));
    stop();
    expect(review).not.toHaveBeenCalled();
    manager.acknowledge();
    expect(await manager.actions.run(next)).toBeNull();
    await expect(manager.optimizations.installOptimization('cuda', '1.1')).rejects.toThrow();
    expect(call).toHaveBeenCalledTimes(3);
    review.mockRejectedValueOnce(new Error('Failed to read downloads'));
    await manager.refresh();
    manager.acknowledge();
    expect(manager.getSnapshot().uncertainty).toEqual({ reviewed: false });
    expect(await manager.load('model')).toBeNull();
    await manager.refresh();
    expect(manager.getSnapshot().uncertainty).toMatchObject({ reviewed: true });
    expect(await manager.actions.run(next)).toBeNull();
    expect(next).not.toHaveBeenCalled();
    manager.acknowledge();
    expect(sessionStorage.length).toBe(0);
    expect(await manager.actions.run(next)).toBe(true);
    expect(next).toHaveBeenCalledOnce();
  },
);

it('keeps the lock in memory without storage and ignores a superseded review', async ({
  onTestFinished,
}) => {
  const call = vi.fn<Call>().mockResolvedValue(catalog);
  const denied = () => {
    throw new Error('Storage denied');
  };
  const manager = createModelManager(
    { rpc: { call } },
    { getItem: denied, setItem: denied, removeItem: denied },
  );
  onTestFinished(manager.dispose);
  await manager.refresh();
  const pending = Promise.withResolvers<void>();
  const change = manager.actions.run(() => pending.promise);
  await expect(manager.optimizations.configureOptimization('cuda', true)).rejects.toThrow();
  expect(await manager.unload('model')).toBeNull();
  pending.reject(new RpcError('tyloinfer/outcome-unknown', 'Disconnected'));
  await change;
  const stale = Promise.withResolvers<{ data: [] }>();
  const review = vi
    .spyOn(manager.pageApi, 'review')
    .mockReturnValueOnce(stale.promise)
    .mockRejectedValueOnce(new Error('Offline'));
  const first = manager.refresh();
  await vi.waitFor(() => expect(review).toHaveBeenCalledOnce());
  await manager.refresh();
  stale.resolve({ data: [] });
  await first;
  manager.acknowledge();
  expect(manager.getSnapshot().uncertainty).toEqual({ reviewed: false });
  expect(await manager.unload('model')).toBeNull();
});

it.for(['install', 'configure'])(
  'keeps optimization %s alive after its panel unmounts',
  async (action, { onTestFinished }) => {
    const pending = Promise.withResolvers<Awaited<ReturnType<Call>>>();
    const call = vi.fn<Call>().mockReturnValue(pending.promise);
    const manager = createModelManager({ rpc: { call } });
    onTestFinished(manager.dispose);
    const panel = new AbortController();
    const writing =
      action === 'install'
        ? manager.optimizations.installOptimization('cuda', '1', panel.signal)
        : manager.optimizations.configureOptimization('cuda', true, panel.signal);
    panel.abort();
    expect(call.mock.calls[0]?.[3]?.aborted).toBe(false);
    pending.resolve({
      ok: true,
      value: action === 'install' ? { id: 'job', status: 'queued' } : { id: 'cuda', enabled: true },
    });
    await writing;
    expect(manager.getSnapshot()).toMatchObject({ busy: false, uncertainty: null });
  },
);

it('restarts only one poll after remount while the old request is pending', async ({
  onTestFinished,
}) => {
  vi.useFakeTimers();
  onTestFinished(() => {
    vi.useRealTimers();
  });
  const old = Promise.withResolvers<Awaited<ReturnType<Call>>>();
  const call = vi.fn<Call>().mockReturnValueOnce(old.promise).mockResolvedValue(catalog);
  const manager = createModelManager({ rpc: { call } });
  onTestFinished(manager.dispose);
  manager.watch()();
  const stop = manager.watch();
  await vi.advanceTimersByTimeAsync(1000);
  old.resolve(catalog);
  await vi.advanceTimersByTimeAsync(10000);
  expect(call).toHaveBeenCalledTimes(4);
  stop();
  expect(vi.getTimerCount()).toBe(0);
});
