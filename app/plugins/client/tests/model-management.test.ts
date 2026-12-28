import { expect, it, vi } from 'vitest';
import { createModelManager } from '../model-manager';
import { createModelApi } from '../model-api';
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
  await reopened.refresh();
  reopened.acknowledge();
  expect(reopened.getSnapshot().uncertainty).toEqual({ reviewed: false });
  await reopened.refresh();
  expect(reopened.getSnapshot().uncertainty).toEqual({ reviewed: true });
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
  await expect(api.get('model')).rejects.toMatchObject({ code: 'tyloinfer/core-invalid-response' });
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
