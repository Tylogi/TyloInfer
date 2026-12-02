
import { afterEach, expect, it, vi } from 'vitest';
import { browserServiceUrl, getApiToken, onAuthenticationRequired, onServerInstanceChanged, request, runtimeRealtimeUrl, realtimeProtocols, setApiBaseUrl, setApiToken, setApiServerInstance, setBrowserServiceUrl, verifyApiToken } from '../shared/api/client';

afterEach(() => {
  vi.restoreAllMocks();
  setBrowserServiceUrl('');
  setApiBaseUrl('');
  setApiToken('');
  setApiServerInstance('');
});

it('binds requests to the confirmed server instance and reports a replacement', async () => {
  const changed = vi.fn();
  const stop = onServerInstanceChanged(changed);
  setApiServerInstance('confirmed-instance');
  expect(new URL(runtimeRealtimeUrl('model-id')).pathname).toBe('/api/models/model-id/realtime');
  expect(new URL(runtimeRealtimeUrl('model-id')).search).toBe('');
  const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ error: {
    code: 'server_changed', message: 'Reconnect',
  } }), { status: 409 }));
  vi.stubGlobal('fetch', fetchMock);
  await expect(request('/api/server')).rejects.toMatchObject({ code: 'server_changed' });
  expect(fetchMock.mock.calls[0]![1]!.headers.get('X-TyloInfer-Server')).toBe('confirmed-instance');
  expect(changed).toHaveBeenCalledOnce();
  stop();
});

it('支持 Headers 实例和 AbortSignal，保留业务头并添加鉴权', async () => {
  const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ ok: true })));
  vi.stubGlobal('fetch', fetchMock);
  setApiBaseUrl('https://test.invalid/');
  setApiToken('test-token');
  const headers = new Headers({ 'X-Request-ID': 'request-a' });
  const controller = new AbortController();
  await expect(request('/api/server', { headers, signal: controller.signal })).resolves.toEqual({
    ok: true,
  });
  const [url, init] = fetchMock.mock.calls[0]!;
  expect(url).toBe('https://test.invalid/api/server');
  expect(init.signal).toBe(controller.signal);
  expect(init.headers.get('X-Request-ID')).toBe('request-a');
  expect(init.headers.get('Authorization')).toBe('Bearer test-token');
  expect(headers.has('Authorization')).toBe(false);
  expect(localStorage.length).toBe(0);
});

it.each(['endpoint', 'credential', 'aborted'])('ignores stale 401 responses after the %s changes', async (change) => {
  const listener = vi.fn();
  const stop = onAuthenticationRequired(listener);
  let finish!: (response: Response) => void;
  vi.stubGlobal('fetch', vi.fn(() => new Promise<Response>((resolve) => { finish = resolve; })));
  const controller = new AbortController();
  const pending = request('/api/server', { signal: controller.signal });
  if (change === 'endpoint') setApiBaseUrl('https://new.invalid');
  else if (change === 'credential') setApiToken('new-fixture-key');
  else controller.abort();
  finish(new Response('{}', { status: 401 }));
  await expect(pending).rejects.toMatchObject({ status: 401 });
  expect(listener).not.toHaveBeenCalled();
  stop();
});

it('verifies an explicit key without overwriting the current credential or emitting a session-expired event', async () => {
  const listener = vi.fn();
  const stop = onAuthenticationRequired(listener);
  setApiToken('previous-fixture-key');
  const fetchMock = vi.fn().mockResolvedValue(new Response('{}', { status: 401 }));
  vi.stubGlobal('fetch', fetchMock);
  await expect(verifyApiToken(' new-fixture-key ')).rejects.toMatchObject({ status: 401 });
  expect(fetchMock.mock.calls[0]![1]!.headers.get('Authorization')).toBe('Bearer new-fixture-key');
  expect(getApiToken()).toBe('previous-fixture-key');
  expect(listener).not.toHaveBeenCalled();
  stop();
});

it('keeps browser connections usable when storage cannot be read or written', () => {
  vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => { throw new DOMException('Blocked', 'SecurityError'); });
  expect(browserServiceUrl()).toBe('');
  vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new DOMException('Full', 'QuotaExceededError'); });
  expect(() => setBrowserServiceUrl('http://127.0.0.1:8091')).not.toThrow();
  expect(browserServiceUrl()).toBe('http://127.0.0.1:8091');
  vi.spyOn(Storage.prototype, 'removeItem').mockImplementation(() => { throw new DOMException('Blocked', 'SecurityError'); });
  expect(() => setBrowserServiceUrl('')).not.toThrow();
  expect(browserServiceUrl()).toBe('');
});

it('ignores invalid stored service URLs and credential-bearing URLs', () => {
  for (const value of ['not a URL', 'file:///private/model', 'https://user:password@example.invalid']) {
    localStorage.setItem('tyloinfer.studio.service-url', value);
    expect(browserServiceUrl()).toBe('');
  }
  localStorage.setItem('tyloinfer.studio.service-url', 'https://server.invalid');
  expect(browserServiceUrl()).toBe('https://server.invalid');
});

it('sends UTF-8 realtime credentials in subprotocols and keeps them out of the URL', () => {
  expect(realtimeProtocols()).toEqual(['tyloinfer']);
  setApiToken('密钥-token');
  expect(realtimeProtocols()).toEqual(['tyloinfer', `auth.${Buffer.from('密钥-token').toString('base64url')}`]);
  expect(runtimeRealtimeUrl('model-id')).not.toContain('token');
});
