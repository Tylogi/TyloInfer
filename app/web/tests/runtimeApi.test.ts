import { afterEach, expect, it, vi } from 'vitest';
import { modelObjects } from '../shared/api/resources/modelObjects';
import { setApiBaseUrl, setApiToken } from '../shared/api/client';

afterEach(() => {
  setApiBaseUrl('');
  setApiToken('');
  vi.unstubAllGlobals();
});
it('loads a model by its ID with one direct request and preserves the resulting model', async () => {
  const model = {
    id: 'model-a',
    name: 'Model A',
    state: 'loaded',
    source: 'local',
    bytes: 20,
    activeRequests: 0,
    settings: { contextSize: 8192 },
  };
  const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(model)));
  vi.stubGlobal('fetch', fetchMock);
  setApiBaseUrl('https://test.invalid');
  setApiToken('test-token');
  await expect(modelObjects.load('model-a', { contextSize: 8192 })).resolves.toEqual(model);
  const [url, init] = fetchMock.mock.calls[0]!;
  expect(url).toBe('https://test.invalid/api/models/model-a/load');
  expect(init.method).toBe('POST');
  expect(JSON.parse(init.body)).toEqual({ contextSize: 8192 });
  expect(init.headers.get('Authorization')).toBe('Bearer test-token');
  expect(fetchMock).toHaveBeenCalledOnce();
});
it('does not retry rejected model settings', async () => {
  const fetchMock = vi
    .fn()
    .mockResolvedValue(
      new Response(
        JSON.stringify({
          error: { code: 'invalid_model_setting', message: 'Context must be positive' },
        }),
        { status: 400 },
      ),
    );
  vi.stubGlobal('fetch', fetchMock);
  await expect(modelObjects.configure('one', { contextSize: 0 })).rejects.toThrow(
    'Context must be positive',
  );
  expect(fetchMock).toHaveBeenCalledOnce();
  expect(JSON.parse(fetchMock.mock.calls[0]![1]!.body)).toEqual({ contextSize: 0 });
});
