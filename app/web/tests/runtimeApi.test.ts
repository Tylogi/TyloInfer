import { beforeEach, expect, it, vi } from 'vitest';
import { runtimeApi } from '../shared/api/resources/runtime';
import { modelObjects } from '../shared/api/resources/modelObjects';
import { invalidateNativeState } from '../shared/api/nativeState';
import { setApiBaseUrl, setApiToken } from '../shared/api/client';

beforeEach(() => {
  vi.restoreAllMocks();
  invalidateNativeState();
  setApiBaseUrl('');
  setApiToken('');
});
const model = {
  id: 'instance-a',
  name: 'Sample',
  source: 'local',
  state: 'loaded',
  activeRequests: 0,
  settings: { kvQuantizationBits: 8 },
} as any;
it('reloads the selected model while retaining its other settings', async () => {
  vi.spyOn(modelObjects, 'list').mockResolvedValue([model]);
  vi.spyOn(modelObjects, 'configure').mockResolvedValue(model);
  vi.spyOn(modelObjects, 'status').mockResolvedValue({ ...model, runtime: { max_context: 8192 } });
  vi.stubGlobal(
    'fetch',
    vi.fn(
      async (url: string) =>
        new Response(
          JSON.stringify(
            url === '/api/hardware' ? { host: {}, devices: [] } : { mtpEnabled: true },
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
