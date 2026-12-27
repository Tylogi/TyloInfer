import { beforeEach, expect, it, vi } from 'vitest';
import { runtimeApi } from '../api/resources/runtime';
import { modelObjects } from '../api/resources/modelObjects';
import { invalidateNativeState } from '../api/nativeState';
import { setApiBaseUrl, setApiToken } from '../api/client';
import type { ModelStatus } from '@contracts/api/native';

beforeEach(() => {
  vi.restoreAllMocks();
  invalidateNativeState();
  setApiBaseUrl('');
  setApiToken('');
});
const model: ModelStatus = {
  id: 'instance-a',
  name: 'Sample',
  source: 'local',
  state: 'loaded',
  bytes: 0,
  activeRequests: 0,
  settings: { kvQuantizationBits: 8 },
};
it('reloads the selected model while retaining its other settings', async () => {
  vi.spyOn(modelObjects, 'list').mockResolvedValue([model]);
  vi.spyOn(modelObjects, 'configure').mockResolvedValue(model);
  vi.spyOn(modelObjects, 'status').mockResolvedValue({ ...model, runtime: { max_context: 8192 } });
  vi.stubGlobal(
    'fetch',
    vi.fn<typeof fetch>((url: string | URL | Request) =>
      Promise.resolve(
        new Response(
          JSON.stringify(
            url === '/api/hardware' ? { host: {}, devices: [] } : { mtpEnabled: true },
          ),
        ),
      ),
    ),
  );
  const result = await runtimeApi.reloadRuntime(8192, 'instance-a');
  expect(modelObjects.configure).toHaveBeenCalledExactlyOnceWith('instance-a', {
    kvQuantizationBits: 8,
    contextSize: 8192,
  });
  expect(result.model).toBe('Sample');
});
it('propagates a rejected configuration without retry or fabricated model ID', async () => {
  vi.spyOn(modelObjects, 'list').mockResolvedValue([model]);
  vi.spyOn(modelObjects, 'configure').mockRejectedValue(new Error('invalid context'));
  await expect(runtimeApi.reloadRuntime(0)).rejects.toThrow('invalid context');
  expect(modelObjects.configure).toHaveBeenCalledExactlyOnceWith('instance-a', {
    kvQuantizationBits: 8,
    contextSize: 0,
  });
});
