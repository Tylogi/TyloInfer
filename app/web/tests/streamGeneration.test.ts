import { describe, expect, it, vi } from 'vitest';
import { streamGeneration } from '../shared/api/generations';
import type { GenerationRequest } from '@shared/types/api';

const request: GenerationRequest = { requestId: 'request-1', model: 'model-1', expectedRevision: 0, messages: [{ role: 'user', content: 'hello' }], options: { maxTokens: 128 }, stream: true };
const accepted = { requestId: 'request-1', session: { id: 'session-1', revision: 1 } };
const completed = { request: { requestId: 'request-1', state: 'completed' }, session: { id: 'session-1', revision: 2 }, messages: [] };
function respondWith(events: Array<[string, unknown]>) {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(events.map(([name, data]) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`).join(''), { headers: { 'content-type': 'text/event-stream' } })));
}

describe('生成流协议', () => {
  it('读取对象生成事件，只提交一次请求并在接受事件后确认输入', async () => {
    respondWith([['accepted', accepted], ['delta', { event: 'delta', delta: { content: 'answer' } }], ['complete', completed]]);
    const onFrame = vi.fn(); const onAccepted = vi.fn();
    await streamGeneration('session-1', request, onFrame, new AbortController().signal, onAccepted);
    expect(onAccepted).toHaveBeenCalledOnce();
    expect(onFrame.mock.calls.map(([event]) => event.type)).toEqual(['accepted', 'delta', 'complete']);
    expect(fetch).toHaveBeenCalledExactlyOnceWith(expect.stringContaining('/api/sessions/session-1/generate'), expect.objectContaining({ method: 'POST', body: JSON.stringify(request) }));
  });
  it('接受已完成请求的 JSON 回放', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify(completed), { headers: { 'content-type': 'application/json' } })));
    const onFrame = vi.fn();
    await streamGeneration('session-1', request, onFrame, new AbortController().signal);
    expect(onFrame).toHaveBeenCalledWith(expect.objectContaining({ type: 'complete' }));
    expect(fetch).toHaveBeenCalledOnce();
  });
  it('取消是有效业务终态', async () => {
    respondWith([['complete', { ...completed, request: { requestId: 'request-1', state: 'cancelled' } }]]);
    await expect(streamGeneration('session-1', request, vi.fn(), new AbortController().signal)).resolves.toBeUndefined();
  });
  it('HTTP 拒绝不会确认输入', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({ error: { code: 'rejected', message: 'request rejected' } }), { status: 503, headers: { 'content-type': 'application/json' } })));
    const accepted = vi.fn();
    await expect(streamGeneration('session-1', request, vi.fn(), new AbortController().signal, accepted)).rejects.toThrow('request rejected');
    expect(accepted).not.toHaveBeenCalled();
  });
  it.each([
    ['终态缺失', [['delta', { delta: { content: 'partial' } }]], 'before generation completion'],
    ['会话不匹配', [['complete', { ...completed, session: { id: 'other' } }]], 'invalid generation event'],
    ['请求不匹配', [['complete', { ...completed, request: { requestId: 'other', state: 'completed' } }]], 'invalid generation event'],
    ['终态后增量', [['complete', completed], ['delta', { delta: { content: 'late' } }]], 'after completion'],
    ['非法增量', [['delta', { delta: { content: 123 } }]], 'invalid generation text'],
    ['非法工具序号', [['delta', { delta: { tool_calls: [{ index: -1 }] } }]], 'invalid tool call index'],
  ])('拒绝%s', async (_name, events, message) => {
    respondWith(events as Array<[string, unknown]>);
    await expect(streamGeneration('session-1', request, vi.fn(), new AbortController().signal)).rejects.toThrow(String(message));
  });
  it('报告业务错误且不自动重试', async () => {
    respondWith([['error', { error: { code: 'model_busy', message: 'model busy' } }]]);
    await expect(streamGeneration('session-1', request, vi.fn(), new AbortController().signal)).rejects.toThrow('model busy');
    expect(fetch).toHaveBeenCalledOnce();
  });
});
