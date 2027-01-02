// @vitest-environment node
import { itemAt } from './itemAt.ts';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  ApiError,
  onAuthenticationRequired,
  onServerInstanceChanged,
  setApiServerInstance,
} from '../api/client';
import { streamResponse, type GenerationRequest, type SessionEvent } from '../api/responses';
import { selectModel } from '../api/state';
import type { ModelDescription } from '@contracts/api/native';

vi.mock('../api/state', () => ({ selectModel: vi.fn() }));
const request: GenerationRequest = {
  requestId: 'request-1',
  expectedRevision: 0,
  model: 'Model A',
  messages: [{ role: 'user', content: [{ type: 'text', text: 'Hello' }] }],
  options: {
    maxTokens: 128,
    enableMtp: false,
    includeReasoningHistory: false,
    systemPrompt: 'Be concise.',
  },
  stream: true,
};
const session = {
  id: 'session-1',
  revision: 1,
  metadata: {},
  createdAt: '',
  updatedAt: '',
  archived: false,
  title: 'Chat',
};
const accepted = { event: 'accepted', data: { session, requestId: request.requestId } };
const delta = {
  event: 'delta',
  data: {
    event: 'delta',
    delta: {
      content: 'answer',
      reasoning_content: 'Thinking',
      tool_calls: [{ index: 0, function: { arguments: '{}' } }],
    },
  },
};
const completed = {
  event: 'complete',
  data: {
    request: {
      requestId: request.requestId,
      state: 'completed',
      model: 'model-a',
      createdAt: '',
      inputMessageIds: [],
      outputMessageIds: ['answer'],
    },
    session: { ...session, revision: 2 },
    messages: [{ id: 'answer', role: 'assistant', content: 'answer', createdAt: '' }],
    result: { finishReason: 'stop' },
  },
};
const failure = { event: 'error', data: { error: { code: 'model_busy', message: 'model busy' } } };
const selectedModel: ModelDescription = {
  id: 'model-a',
  name: 'Model A',
  source: 'local',
  bytes: 0,
  state: 'loaded',
  activeRequests: 0,
  settings: {},
};
function respondWith(events: { event: string; data: unknown }[]) {
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue(
      new Response(
        events
          .map(({ event, data }) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)
          .join(''),
        {
          headers: { 'content-type': 'text/event-stream' },
        },
      ),
    ),
  );
}
beforeEach(() => {
  vi.mocked(selectModel).mockResolvedValue(selectedModel);
});

describe('native session generation', () => {
  it('forwards the named events unchanged and accepts once before the first event', async () => {
    const events = [accepted, delta, completed];
    respondWith(events);
    const receive = vi.fn<(event: SessionEvent) => void>();
    const onAccepted = vi.fn();
    await streamResponse(session.id, request, receive, new AbortController().signal, onAccepted);
    expect(onAccepted).toHaveBeenCalledOnce();
    expect(onAccepted).toHaveBeenCalledBefore(receive);
    expect(receive.mock.calls.map(([event]) => event)).toEqual(events);
    expect(fetch).toHaveBeenCalledOnce();
    const [url, init] = itemAt(vi.mocked(fetch).mock.calls, 0);
    expect(url).toContain('/api/sessions/session-1/generate');
    if (typeof init?.body !== 'string') throw new Error('Expected a JSON request');
    expect(JSON.parse(init.body)).toEqual({ ...request, model: selectedModel.id });
  });

  it('accepts a delta-first stream once before forwarding output', async () => {
    respondWith([delta, completed]);
    const receive = vi.fn();
    const onAccepted = vi.fn();
    await streamResponse(session.id, request, receive, new AbortController().signal, onAccepted);
    expect(onAccepted).toHaveBeenCalledOnce();
    expect(onAccepted).toHaveBeenCalledBefore(receive);
    expect(receive).toHaveBeenNthCalledWith(1, delta);
  });

  it('accepts a replayed terminal event without resubmitting', async () => {
    const replay = {
      ...completed,
      data: {
        ...completed.data,
        request: { ...completed.data.request, state: 'interrupted', outputMessageIds: [] },
      },
    };
    respondWith([replay]);
    const receive = vi.fn();
    const onAccepted = vi.fn();
    await streamResponse(session.id, request, receive, new AbortController().signal, onAccepted);
    expect(onAccepted).toHaveBeenCalledOnce();
    expect(onAccepted).toHaveBeenCalledBefore(receive);
    expect(receive).toHaveBeenCalledExactlyOnceWith(replay);
    expect(fetch).toHaveBeenCalledOnce();
  });
  it('does not accept an HTTP 200 HTML page as a generation stream', async () => {
    const page = new Response('<html>Login</html>', { headers: { 'content-type': 'text/html' } });
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(page));
    const onAccepted = vi.fn();
    await expect(
      streamResponse(session.id, request, vi.fn(), new AbortController().signal, onAccepted),
    ).rejects.toThrow('invalid streaming response');
    expect(onAccepted).not.toHaveBeenCalled();
  });
  it.each(['running', 'unknown'])(
    'rejects a completion with state %s before accepting',
    async (state) => {
      respondWith([
        {
          event: 'complete',
          data: { ...completed.data, request: { ...completed.data.request, state } },
        },
      ]);
      const receive = vi.fn();
      const onAccepted = vi.fn();
      await expect(
        streamResponse(session.id, request, receive, new AbortController().signal, onAccepted),
      ).rejects.toThrow('Invalid completion event');
      expect(onAccepted).not.toHaveBeenCalled();
      expect(receive).not.toHaveBeenCalled();
    },
  );
  it('does not accept or retry an HTTP rejection', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ error: { code: 'busy', message: 'model busy' } }), {
          status: 503,
        }),
      ),
    );
    const onAccepted = vi.fn();
    await expect(
      streamResponse('session-1', request, vi.fn(), new AbortController().signal, onAccepted),
    ).rejects.toThrow('model busy');
    expect(onAccepted).not.toHaveBeenCalled();
    expect(fetch).toHaveBeenCalledOnce();
  });
  it.each([
    ['truncated stream', [accepted, delta], 'before response completion'],
    [
      'other accepted session',
      [{ event: 'accepted', data: { ...accepted.data, session: { id: 'other' } } }],
      'different session',
    ],
    [
      'other completed session',
      [{ event: 'complete', data: { ...completed.data, session: { id: 'other' } } }],
      'different session',
    ],
    [
      'other accepted request',
      [{ event: 'accepted', data: { ...accepted.data, requestId: 'other' } }],
      'different request',
    ],
    [
      'other completed request',
      [{ event: 'complete', data: { ...completed.data, request: { requestId: 'other' } } }],
      'different request',
    ],
    [
      'other delta request',
      [{ event: 'delta', data: { ...delta.data, requestId: 'other' } }],
      'different request',
    ],
    ['delta after completion', [completed, delta], 'after completion'],
    ['delta after error', [failure, delta], 'after completion'],
    [
      'invalid tool index',
      [accepted, { event: 'delta', data: { delta: { tool_calls: [{ index: -1 }] } } }],
      'invalid delta',
    ],
    [
      'invalid revision',
      [{ event: 'accepted', data: { ...accepted.data, session: { ...session, revision: -1 } } }],
      'Invalid accepted',
    ],
  ])('rejects %s', async (_name, events, message) => {
    respondWith(events);
    await expect(
      streamResponse('session-1', request, vi.fn(), new AbortController().signal),
    ).rejects.toThrow(message);
    expect(fetch).toHaveBeenCalledOnce();
  });
  it('stops reading as soon as the server changes', async ({ onTestFinished }) => {
    onTestFinished(() => setApiServerInstance(''));
    respondWith([accepted, delta, completed]);
    const receive = vi.fn(() => setApiServerInstance('new'));
    await expect(
      streamResponse(session.id, request, receive, new AbortController().signal),
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(receive).toHaveBeenCalledOnce();
  });

  it('preserves an immediate native error without accepting or resubmitting', async () => {
    respondWith([failure]);
    const onAccepted = vi.fn();
    const receive = vi.fn();
    const promise = streamResponse(
      session.id,
      request,
      receive,
      new AbortController().signal,
      onAccepted,
    );
    await expect(promise).rejects.toBeInstanceOf(ApiError);
    await expect(promise).rejects.toThrow('model busy');
    expect(onAccepted).not.toHaveBeenCalled();
    expect(receive).toHaveBeenCalledExactlyOnceWith(failure);
    expect(fetch).toHaveBeenCalledOnce();
  });
});

it('broadcasts authentication and instance failures before accepting the stream', async ({
  onTestFinished,
}) => {
  const auth = vi.fn(),
    changed = vi.fn(),
    accept = vi.fn();
  onTestFinished(onAuthenticationRequired(auth));
  onTestFinished(onServerInstanceChanged(changed));
  for (const status of [401, 409]) {
    const error = {
      code: status === 401 ? 'unauthorized' : 'server_instance_changed',
      message: 'Reconnect',
      details: {},
      retryable: false,
    };
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(new Response(JSON.stringify({ error }), { status })),
    );
    await expect(
      streamResponse('s', request, vi.fn(), new AbortController().signal, accept),
    ).rejects.toMatchObject({ status });
  }
  expect(auth).toHaveBeenCalledOnce();
  expect(changed).toHaveBeenCalledOnce();
  expect(accept).not.toHaveBeenCalled();
});
