import { itemAt } from './itemAt.ts';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, onAuthenticationRequired, onServerInstanceChanged } from '../api/client';
import { streamResponse } from '../api/responses';
import { selectModel } from '../api/state';
import type { StreamRequest } from '@contracts/api';
import type { ModelDescription } from '@contracts/api/native';
import type { ResponseFrame } from '../api/responseProtocol';

vi.mock('../api/state', () => ({ selectModel: vi.fn() }));
const request: StreamRequest = {
  request_id: 'request-1',
  expected_revision: 0,
  input: [{ type: 'text', text: 'Hello' }],
  sampling: {
    max_tokens: 128,
    temperature: 0.7,
    top_p: 0.9,
    top_k: 40,
    presence_penalty: 0,
    frequency_penalty: 0,
    repetition_penalty: 1,
    enable_vision: false,
    enable_mtp: false,
  },
  include_reasoning_history: false,
  stream: true,
};
const accepted = { session: { id: 'session-1', revision: 1 }, requestId: 'request-1' };
const delta = { requestId: 'request-1', delta: { content: 'answer' } };
const completed = {
  request: { requestId: 'request-1', state: 'completed' },
  session: { id: 'session-1', revision: 2 },
  result: { finishReason: 'stop' },
};
const selectedModel: ModelDescription = {
  id: 'model-a',
  name: 'Model A',
  source: 'local',
  bytes: 0,
  state: 'loaded',
  activeRequests: 0,
  settings: {},
};
function respondWith(events: unknown[]) {
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue(
      new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''), {
        headers: { 'content-type': 'text/event-stream' },
      }),
    ),
  );
}
beforeEach(() => {
  vi.mocked(selectModel).mockResolvedValue(selectedModel);
});

describe('native session generation', () => {
  it('adapts accepted, delta and complete frames and submits only once', async () => {
    respondWith([accepted, delta, completed]);
    const frames = vi.fn<(frame: ResponseFrame) => void>(),
      onAccepted = vi.fn();
    await streamResponse('session-1', request, frames, new AbortController().signal, onAccepted);
    expect(onAccepted).toHaveBeenCalledOnce();
    expect(frames.mock.calls.map(([f]) => f.payload.type)).toEqual([
      'session.state',
      'response.text.delta',
      'response.completed',
    ]);
    expect(fetch).toHaveBeenCalledOnce();
    const [url, init] = itemAt(vi.mocked(fetch).mock.calls, 0);
    expect(url).toContain('/api/sessions/session-1/generate');
    if (typeof init?.body !== 'string') throw new Error('Expected a JSON request');
    expect(JSON.parse(init.body)).toMatchObject({
      model: 'model-a',
      requestId: 'request-1',
      expectedRevision: 0,
      options: { maxTokens: 128, enableMtp: false },
      messages: [{ role: 'user', content: [{ type: 'text', text: 'Hello' }] }],
    });
  });
  it('preserves reasoning and tool argument deltas', async () => {
    respondWith([
      accepted,
      {
        delta: {
          reasoning_content: 'Thinking',
          tool_calls: [{ index: 0, function: { arguments: '{}' } }],
        },
      },
      completed,
    ]);
    const frames = vi.fn<(frame: ResponseFrame) => void>();
    await streamResponse('session-1', request, frames, new AbortController().signal);
    expect(frames.mock.calls.map(([f]) => f.payload.type)).toContain('response.tool_call.delta');
    const reasoning = itemAt(frames.mock.calls, 1)[0];
    if (reasoning.payload.type !== 'response.reasoning.delta')
      throw new Error('Expected a reasoning delta');
    expect(reasoning.payload.delta).toBe('Thinking');
  });
  it('handles interruption as a terminal state', async () => {
    respondWith([{ ...completed, request: { requestId: 'request-1', state: 'interrupted' } }]);
    const frames = vi.fn<(frame: ResponseFrame) => void>();
    await streamResponse('session-1', request, frames, new AbortController().signal);
    expect(itemAt(frames.mock.calls, 0)[0].payload.type).toBe('response.interrupted');
  });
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
    ['other session', [{ ...accepted, session: { id: 'other' } }], 'different session'],
    ['other request', [{ ...delta, requestId: 'other' }], 'different request'],
    ['late delta', [completed, delta], 'after completion'],
    [
      'invalid tool index',
      [{ delta: { tool_calls: [{ index: -1 }] } }],
      'invalid response payload',
    ],
  ])('rejects %s', async (_name, events, message) => {
    respondWith(events);
    await expect(
      streamResponse('session-1', request, vi.fn(), new AbortController().signal),
    ).rejects.toThrow(message);
    expect(fetch).toHaveBeenCalledOnce();
  });
  it('omits blank system_prompt and forwards non-empty system_prompt', async () => {
    respondWith([accepted, delta, completed]);
    await streamResponse(
      'session-1',
      { ...request, system_prompt: '   ' },
      vi.fn(),
      new AbortController().signal,
    );
    const firstInit = itemAt(vi.mocked(fetch).mock.calls, 0)[1];
    if (typeof firstInit?.body !== 'string') throw new Error('Expected a JSON request');
    const firstBody = JSON.parse(firstInit.body) as { options: Record<string, unknown> };
    expect(firstBody.options).not.toHaveProperty('systemPrompt');

    respondWith([accepted, delta, completed]);
    await streamResponse(
      'session-1',
      { ...request, system_prompt: 'Be concise.' },
      vi.fn(),
      new AbortController().signal,
    );
    const secondInit = itemAt(vi.mocked(fetch).mock.calls, 0)[1];
    if (typeof secondInit?.body !== 'string') throw new Error('Expected a JSON request');
    const secondBody = JSON.parse(secondInit.body) as { options: Record<string, unknown> };
    expect(secondBody.options.systemPrompt).toBe('Be concise.');
  });

  it('preserves a native error without automatic resubmission', async () => {
    respondWith([{ error: { code: 'model_busy', message: 'model busy' } }]);
    const promise = streamResponse('session-1', request, vi.fn(), new AbortController().signal);
    await expect(promise).rejects.toBeInstanceOf(ApiError);
    await expect(promise).rejects.toThrow('model busy');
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
