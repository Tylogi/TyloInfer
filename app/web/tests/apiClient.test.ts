import { mediaApi } from '../api/media';
import { itemAt } from './itemAt.ts';

import { afterEach, expect, it, vi } from 'vitest';
import {
  browserServiceUrl,
  getApiToken,
  onAuthenticationRequired,
  onServerInstanceChanged,
  request,
  runtimeRealtimeUrl,
  setApiBaseUrl,
  setApiToken,
  setApiServerInstance,
  setBrowserServiceUrl,
  verifyApiToken,
} from '../api/client';
import { jobsApi } from '../api/jobs';

type TestFetch = (
  input: RequestInfo | URL,
  init: RequestInit & { headers: Headers },
) => Promise<Response>;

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
  expect(new URL(runtimeRealtimeUrl('model-a')).pathname).toBe('/api/models/model-a/realtime');
  const fetchMock = vi.fn<TestFetch>().mockResolvedValue(
    new Response(
      JSON.stringify({
        error: {
          code: 'server_instance_changed',
          message: 'Reconnect',
          retryable: false,
          details: {},
        },
      }),
      { status: 409 },
    ),
  );
  vi.stubGlobal('fetch', fetchMock);
  await expect(request('/api/v1/runtime/status')).rejects.toMatchObject({
    code: 'server_instance_changed',
  });
  expect(itemAt(fetchMock.mock.calls, 0)[1].headers.get('X-TyloInfer-Server')).toBe(
    'confirmed-instance',
  );
  expect(changed).toHaveBeenCalledOnce();
  stop();
});

it('支持 Headers 实例和 AbortSignal，保留业务头并添加鉴权', async () => {
  const fetchMock = vi
    .fn<TestFetch>()
    .mockResolvedValue(new Response(JSON.stringify({ ok: true })));
  vi.stubGlobal('fetch', fetchMock);
  setApiBaseUrl('https://test.invalid/');
  setApiToken('test-token');
  const headers = new Headers({ 'X-Request-ID': 'request-a' });
  const controller = new AbortController();
  await expect(request('/api/v1/status', { headers, signal: controller.signal })).resolves.toEqual({
    ok: true,
  });
  const [url, init] = itemAt(fetchMock.mock.calls, 0);
  expect(url).toBe('https://test.invalid/api/v1/status');
  expect(init.signal).toBe(controller.signal);
  expect(init.headers.get('X-Request-ID')).toBe('request-a');
  expect(init.headers.get('Authorization')).toBe('Bearer test-token');
  expect(headers.has('Authorization')).toBe(false);
  expect(localStorage.length).toBe(0);
});

it.each(['endpoint', 'credential', 'instance', 'reconnected', 'aborted'])(
  'ignores stale 401 responses after the %s changes',
  async (change) => {
    const listener = vi.fn();
    const stop = onAuthenticationRequired(listener);
    let finish!: (response: Response) => void;
    vi.stubGlobal(
      'fetch',
      vi.fn<TestFetch>(
        () =>
          new Promise<Response>((resolve) => {
            finish = resolve;
          }),
      ),
    );
    const controller = new AbortController();
    const pending = request('/api/v1/runtime/status', { signal: controller.signal });
    if (change === 'endpoint') setApiBaseUrl('https://new.invalid');
    else if (change === 'credential') setApiToken('new-fixture-key');
    else if (change === 'instance') setApiServerInstance('replacement');
    else if (change === 'reconnected') {
      setApiServerInstance('replacement');
      setApiServerInstance('');
    } else controller.abort();
    finish(new Response('{}', { status: 401 }));
    await expect(pending).rejects.toMatchObject({ status: 401 });
    expect(listener).not.toHaveBeenCalled();
    stop();
  },
);

it('verifies an explicit key without overwriting the current credential or emitting a session-expired event', async () => {
  const listener = vi.fn();
  const stop = onAuthenticationRequired(listener);
  setApiToken('previous-fixture-key');
  const fetchMock = vi.fn<TestFetch>().mockResolvedValue(new Response('{}', { status: 401 }));
  vi.stubGlobal('fetch', fetchMock);
  await expect(verifyApiToken(' new-fixture-key ')).rejects.toMatchObject({ status: 401 });
  expect(itemAt(fetchMock.mock.calls, 0)[1].headers.get('Authorization')).toBe(
    'Bearer new-fixture-key',
  );
  expect(getApiToken()).toBe('previous-fixture-key');
  expect(listener).not.toHaveBeenCalled();
  stop();
});

it('keeps browser connections usable when storage cannot be read or written', () => {
  vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
    throw new DOMException('Blocked', 'SecurityError');
  });
  expect(browserServiceUrl()).toBe('');
  vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
    throw new DOMException('Full', 'QuotaExceededError');
  });
  expect(() => {
    setBrowserServiceUrl('http://127.0.0.1:8091');
  }).not.toThrow();
  expect(browserServiceUrl()).toBe('http://127.0.0.1:8091');
  vi.spyOn(Storage.prototype, 'removeItem').mockImplementation(() => {
    throw new DOMException('Blocked', 'SecurityError');
  });
  expect(() => {
    setBrowserServiceUrl('');
  }).not.toThrow();
  expect(browserServiceUrl()).toBe('');
});

it('ignores invalid stored service URLs and credential-bearing URLs', () => {
  for (const value of [
    'not a URL',
    'file:///private/model',
    'https://user:password@example.invalid',
  ]) {
    localStorage.setItem('tyloinfer.studio.service-url', value);
    expect(browserServiceUrl()).toBe('');
  }
  localStorage.setItem('tyloinfer.studio.service-url', 'https://server.invalid');
  expect(browserServiceUrl()).toBe('https://server.invalid');
});

it('reads native download event history with cancellation', async () => {
  const fetchMock = vi.fn<TestFetch>().mockResolvedValue(
    new Response(
      JSON.stringify({
        events: [
          {
            sequence: 1005,
            type: 'progress',
            time: '2026-10-06T00:00:01Z',
            download: { bytesDownloaded: 40, totalBytes: 100, error: null },
          },
        ],
      }),
    ),
  );
  vi.stubGlobal('fetch', fetchMock);
  setApiBaseUrl('https://test.invalid');
  const controller = new AbortController();
  expect(await jobsApi.jobEvents('job-a', controller.signal)).toEqual([
    {
      sequence: 1005,
      level: 'info',
      message: 'progress',
      fields: { downloaded_bytes: 40, total_bytes: 100 },
      created_at: '2026-10-06T00:00:01Z',
    },
  ]);
  expect(itemAt(fetchMock.mock.calls, 0)[0]).toBe(
    'https://test.invalid/api/downloads/job-a/events',
  );
  expect(itemAt(fetchMock.mock.calls, 0)[1].signal).toBe(controller.signal);
});

it('broadcasts media authentication and server replacement errors through the shared client', async ({
  onTestFinished,
}) => {
  const auth = vi.fn(),
    changed = vi.fn();
  onTestFinished(onAuthenticationRequired(auth));
  onTestFinished(onServerInstanceChanged(changed));
  const fetchMock = vi
    .fn<TestFetch>()
    .mockResolvedValueOnce(new Response(null, { status: 401 }))
    .mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          error: {
            code: 'server_instance_changed',
            message: 'Replaced',
            details: {},
            retryable: false,
          },
        }),
        { status: 409 },
      ),
    );
  vi.stubGlobal('fetch', fetchMock);
  await expect(
    mediaApi.uploadMedia(new File(['a'], 'a.png', { type: 'image/png' })),
  ).rejects.toMatchObject({ status: 401 });
  expect(auth).toHaveBeenCalledOnce();
  await expect(mediaApi.fetchMedia('image')).rejects.toMatchObject({
    code: 'server_instance_changed',
  });
  expect(changed).toHaveBeenCalledOnce();
});

it('does not reset authentication when a cancelled job poll receives a late 401', async ({
  onTestFinished,
}) => {
  const auth = vi.fn();
  onTestFinished(onAuthenticationRequired(auth));
  const controller = new AbortController();
  const response = Promise.withResolvers<Response>();
  const fetchMock = vi.fn<TestFetch>().mockReturnValue(response.promise);
  vi.stubGlobal('fetch', fetchMock);
  const pending = jobsApi.streamJobEvents('job', vi.fn(), controller.signal);
  await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledOnce());
  expect(itemAt(fetchMock.mock.calls, 0)[1].signal).toBe(controller.signal);
  controller.abort();
  response.resolve(new Response(null, { status: 401 }));
  await expect(pending).rejects.toThrow();
  expect(auth).not.toHaveBeenCalled();
});
