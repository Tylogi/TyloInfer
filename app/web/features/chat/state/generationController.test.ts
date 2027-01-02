// @vitest-environment node
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { GenerationState } from '@contracts/api';
import { GenerationController, type ConversationSnapshot } from './generationController';
import type { GenerationRequest, SessionEvent } from '../../../api/responses';

const request: GenerationRequest = {
  requestId: 'request-a',
  expectedRevision: 0,
  model: 'model-a',
  messages: [],
  options: {},
  stream: true,
};

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((success, failure) => {
    resolve = success;
    reject = failure;
  });
  return { promise, resolve, reject };
}

function persisted(state: GenerationState = 'completed'): ConversationSnapshot {
  return {
    session: {
      id: 'session-a',
      revision: 2,
      title: 'Chat',
      metadata: {},
      createdAt: '',
      updatedAt: '',
      archived: false,
    },
    messages:
      state === 'completed'
        ? [{ id: 'answer', role: 'assistant', content: 'Hello', createdAt: '' }]
        : [],
    requests: [
      {
        requestId: request.requestId,
        model: request.model,
        state,
        inputMessageIds: [],
        outputMessageIds: state === 'completed' ? ['answer'] : [],
        createdAt: '',
      },
    ],
  };
}

function delta(text: string): SessionEvent {
  return { event: 'delta', data: { event: 'delta', delta: { content: text } } };
}

function setup() {
  const transport = deferred<void>();
  const history = deferred<ConversationSnapshot>();
  let receive!: (frame: SessionEvent) => void;
  const onSynchronized = vi.fn();
  const onSessionUpdated = vi.fn();
  const stream = vi.fn(
    (
      _id: string,
      _body: GenerationRequest,
      callback: (frame: SessionEvent) => void,
      signal: AbortSignal,
      _onAccepted?: () => void,
    ) => {
      receive = callback;
      signal.addEventListener(
        'abort',
        () => {
          transport.reject(new DOMException('Aborted', 'AbortError'));
        },
        { once: true },
      );
      return transport.promise;
    },
  );
  const synchronize = vi.fn(() => history.promise);
  const cancel = vi.fn(async () => {
    await Promise.resolve();
  });
  const controller = new GenerationController(
    { onSynchronized, onSessionUpdated },
    { stream, synchronize, cancel },
  );
  return {
    controller,
    transport,
    history,
    receive: (frame: SessionEvent) => {
      receive(frame);
    },
    onSynchronized,
    onSessionUpdated,
    stream,
    synchronize,
    cancel,
  };
}

afterEach(() => vi.useRealTimers());

describe('GenerationController', () => {
  it('批量提交增量且保持已发布快照不可变，终态前刷新最后的文本', async () => {
    vi.useFakeTimers();
    const ctx = setup();
    const running = ctx.controller.start('session-a', request);
    const initial = ctx.controller.getSnapshot();
    const listener = vi.fn();
    ctx.controller.subscribe(listener);
    for (let i = 0; i < 100; i++) ctx.receive(delta('a'));
    expect(initial.live?.text).toBe('');
    expect(ctx.controller.getSnapshot().live?.text).toBe('');
    await vi.advanceTimersByTimeAsync(32);
    expect(ctx.controller.getSnapshot().live?.text).toBe('a'.repeat(100));
    expect(listener).toHaveBeenCalledTimes(2);
    ctx.receive(delta('last'));
    ctx.transport.resolve();
    await Promise.resolve();
    expect(ctx.controller.getSnapshot().live?.text).toBe('a'.repeat(100) + 'last');
    ctx.history.resolve(persisted());
    await running;
    expect(ctx.controller.getSnapshot().live).toBeNull();
    expect(ctx.controller.getPhase()).toBe('completed');
  });

  it('历史同步完成前保留回答且禁止再次发送', async () => {
    const ctx = setup();
    const running = ctx.controller.start('session-a', request);
    ctx.receive(delta('Hello'));
    ctx.transport.resolve();
    await Promise.resolve();
    expect(ctx.controller.getPhase()).toBe('syncing');
    expect(ctx.controller.getSnapshot().live?.text).toBe('Hello');
    await expect(ctx.controller.start('session-a', request)).rejects.toThrow('synchronize');
    ctx.history.resolve(persisted());
    await running;
    expect(ctx.onSynchronized).toHaveBeenCalledOnce();
  });

  it('同步失败保留回答，恢复操作只读历史且不重复生成', async () => {
    const ctx = setup();
    const running = ctx.controller.start('session-a', request);
    ctx.receive(delta('Hello'));
    ctx.transport.resolve();
    ctx.history.reject(new Error('offline'));
    await running;
    expect(ctx.controller.getSnapshot()).toMatchObject({
      phase: 'failed',
      recoveryNeeded: true,
      live: { text: 'Hello' },
    });
    await expect(ctx.controller.start('session-a', request)).rejects.toThrow('synchronize');
    ctx.synchronize.mockResolvedValueOnce(persisted());
    await ctx.controller.retrySynchronization();
    expect(ctx.stream).toHaveBeenCalledOnce();
    expect(ctx.controller.getSnapshot()).toMatchObject({
      phase: 'completed',
      recoveryNeeded: false,
      live: null,
    });
  });

  it('生成 POST 被明确拒绝且历史无对应响应时不确认输入', async () => {
    const ctx = setup();
    const onAccepted = vi.fn();
    const running = ctx.controller.start('session-a', request, onAccepted);
    ctx.transport.reject(new Error('HTTP 503'));
    ctx.history.resolve({ ...persisted('failed'), messages: [], requests: [] });
    await running;
    expect(onAccepted).not.toHaveBeenCalled();
    expect(ctx.controller.getSnapshot()).toMatchObject({ phase: 'failed', recoveryNeeded: false });
  });

  it('流事件和历史同步都确认请求时只通知一次接受', async () => {
    const ctx = setup();
    const onAccepted = vi.fn();
    ctx.stream.mockImplementationOnce((_id, _body, _onFrame, _signal, accepted) => {
      accepted?.();
      return ctx.transport.promise;
    });
    const running = ctx.controller.start('session-a', request, onAccepted);
    expect(onAccepted).toHaveBeenCalledOnce();
    ctx.transport.resolve();
    ctx.history.resolve(persisted());
    await running;
    expect(onAccepted).toHaveBeenCalledOnce();
  });

  it('响应已存在但初次同步失败时，重试同步确认后清理输入且不重发 POST', async () => {
    const ctx = setup();
    const onAccepted = vi.fn();
    const running = ctx.controller.start('session-a', request, onAccepted);
    ctx.transport.reject(new Error('network interrupted'));
    ctx.history.reject(new Error('sync unavailable'));
    await running;
    expect(onAccepted).not.toHaveBeenCalled();
    ctx.synchronize.mockResolvedValueOnce(persisted('failed'));
    await ctx.controller.retrySynchronization();
    expect(onAccepted).toHaveBeenCalledOnce();
    await ctx.controller.retrySynchronization();
    expect(onAccepted).toHaveBeenCalledOnce();
    expect(ctx.stream).toHaveBeenCalledOnce();
  });

  it('重置后旧同步结果不得回写，新请求控制器保持有效', async () => {
    const ctx = setup();
    const old = ctx.controller.start('session-a', request);
    ctx.transport.resolve();
    await Promise.resolve();
    ctx.controller.reset();
    const nextTransport = deferred<void>();
    ctx.stream.mockImplementationOnce(() => nextTransport.promise);
    const next = ctx.controller.start('session-b', { ...request, requestId: 'request-b' });
    ctx.history.resolve(persisted());
    await old;
    expect(ctx.onSynchronized).not.toHaveBeenCalled();
    expect(ctx.controller.getSnapshot()).toMatchObject({
      phase: 'submitting',
      sessionId: 'session-b',
    });
    ctx.controller.reset();
    nextTransport.resolve();
    await next;
  });

  it('取消接口失败也会终止读取，同步后保留未持久化的部分回答', async () => {
    const ctx = setup();
    ctx.cancel.mockRejectedValueOnce(new Error('cancel failed'));
    const running = ctx.controller.start('session-a', request);
    ctx.receive(delta('partial'));
    await ctx.controller.stop();
    ctx.history.resolve(persisted('cancelled'));
    await running;
    expect(ctx.cancel).toHaveBeenCalledOnce();
    expect(ctx.controller.getSnapshot()).toMatchObject({
      phase: 'cancelled',
      recoveryNeeded: false,
      live: { text: 'partial' },
      error: 'cancel failed',
    });
  });

  it('服务端仍运行时阻止再次发送，防止超时取消造成并发请求', async () => {
    const ctx = setup();
    const running = ctx.controller.start('session-a', request);
    ctx.transport.reject(new Error('disconnected'));
    ctx.history.resolve(persisted('running'));
    await running;
    expect(ctx.controller.getSnapshot()).toMatchObject({ phase: 'failed', recoveryNeeded: true });
    await expect(ctx.controller.start('session-a', request)).rejects.toThrow('synchronize');
  });

  it('无终态断流时保留可恢复文本并标识失败', async () => {
    const ctx = setup();
    const running = ctx.controller.start('session-a', request);
    ctx.receive(delta('partial'));
    ctx.transport.reject(new Error('stream ended before response completion'));
    ctx.history.resolve(persisted('failed'));
    await running;
    expect(ctx.controller.getSnapshot()).toMatchObject({
      phase: 'failed',
      recoveryNeeded: false,
      live: { text: 'partial' },
    });
  });
});

it('applies the accepted revision and preserves mixed native deltas until all history is visible', async () => {
  const ctx = setup();
  const running = ctx.controller.start('session-a', request);
  const { session, messages, requests } = persisted();
  const accepted = { ...session, revision: 1 };
  ctx.receive({ event: 'accepted', data: { session: accepted, requestId: request.requestId } });
  expect(ctx.onSessionUpdated).toHaveBeenCalledExactlyOnceWith(accepted);
  for (const text of ['a', 'b'])
    ctx.receive({
      event: 'delta',
      data: {
        event: 'delta',
        delta: {
          content: text,
          reasoning_content: text,
          tool_calls: [{ index: 0, function: { arguments: text } }],
        },
      },
    });
  ctx.receive({ event: 'complete', data: { session, messages, request: requests[0]! } });
  ctx.transport.resolve();
  ctx.history.resolve({ session, messages, requests: [] });
  await running;
  expect(ctx.controller.getSnapshot()).toMatchObject({
    live: { text: 'ab', reasoning: 'ab', tools: ['ab'] },
    recoveryNeeded: true,
  });
  expect(ctx.onSynchronized).not.toHaveBeenCalled();
  ctx.synchronize.mockResolvedValueOnce(persisted());
  await ctx.controller.retrySynchronization();
  expect(ctx.controller.getPhase()).toBe('completed');
  expect(ctx.stream).toHaveBeenCalledOnce();
});

it('keeps the replayed session revision even if the subsequent history read fails', async () => {
  const ctx = setup();
  const running = ctx.controller.start('session-a', request);
  const { session, messages, requests } = persisted();
  ctx.receive({ event: 'complete', data: { session, messages, request: requests[0]! } });
  ctx.transport.resolve();
  ctx.history.reject(new Error('offline'));
  await running;
  expect(ctx.onSessionUpdated).toHaveBeenCalledExactlyOnceWith(session);
  expect(ctx.controller.getSnapshot().recoveryNeeded).toBe(true);
});

it('reports interrupted generations as failures and keeps partial output', async () => {
  const ctx = setup();
  const running = ctx.controller.start('session-a', request);
  const history = persisted('interrupted');
  ctx.receive(delta('partial'));
  ctx.receive({
    event: 'complete',
    data: { session: history.session, messages: [], request: history.requests[0]! },
  });
  ctx.transport.resolve();
  ctx.history.resolve(history);
  await running;
  expect(ctx.controller.getSnapshot()).toMatchObject({
    phase: 'failed',
    live: { text: 'partial' },
    recoveryNeeded: false,
  });
});
