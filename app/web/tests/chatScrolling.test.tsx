import { itemAt } from '../../contracts/tests/itemAt.ts';

import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import { useChatAutoScroll } from '../features/chat/hooks/useChatAutoScroll';
import { SavedMessageList } from '../features/chat/SavedMessageList';
import { StreamingMessage } from '../features/chat/components/StreamingMessage';
import { GenerationController } from '../features/chat/state/generationController';
import { TooltipProvider } from '@ui/primitives/Tooltip';
import type { Message } from '@contracts/api';

const observers: {
  resize: () => void;
  observe: ReturnType<typeof vi.fn>;
  disconnect: ReturnType<typeof vi.fn>;
}[] = [];
const frames = new Map<number, FrameRequestCallback>();
let nextFrame = 0;
type ScrollState = ReturnType<typeof useChatAutoScroll>;
let scroll!: ScrollState;

function ScrollSurface({
  sessionId = 'a',
  enabled = true,
  capture,
}: {
  sessionId?: string;
  enabled?: boolean;
  capture: (value: ScrollState) => void;
}) {
  const value = useChatAutoScroll(sessionId, enabled);
  capture(value);
  const { scrollerRef, handleScroll } = value;
  return (
    <div data-testid="scroller" ref={scrollerRef} onScroll={handleScroll}>
      <div>messages</div>
    </div>
  );
}

function flushFrames() {
  act(() => {
    const pending = [...frames.values()];
    frames.clear();
    pending.forEach((callback) => {
      callback(0);
    });
  });
}

beforeEach(() => {
  frames.clear();
  observers.length = 0;
  nextFrame = 0;
  vi.stubGlobal(
    'requestAnimationFrame',
    vi.fn((callback: FrameRequestCallback) => {
      frames.set(++nextFrame, callback);
      return nextFrame;
    }),
  );
  vi.stubGlobal(
    'cancelAnimationFrame',
    vi.fn((id: number) => frames.delete(id)),
  );
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe = vi.fn();
      disconnect = vi.fn();
      constructor(resize: () => void) {
        observers.push({ resize, observe: this.observe, disconnect: this.disconnect });
      }
    },
  );
});

it('仅距尾部 80px 内跟随，内容增长合帧，向上阅读时不抢滚动位置', () => {
  render(<ScrollSurface capture={(value) => (scroll = value)} />);
  const scroller = screen.getByTestId('scroller');
  Object.defineProperties(scroller, {
    scrollHeight: { configurable: true, value: 1000 },
    clientHeight: { value: 200 },
  });
  expect(itemAt(observers, 0).observe.mock.calls).toEqual([
    [scroller],
    [scroller.firstElementChild],
  ]);
  flushFrames();
  expect(scroller.scrollTop).toBe(1000);
  scroller.scrollTop = 719;
  fireEvent.scroll(scroller);
  act(() => {
    itemAt(observers, 0).resize();
  });
  expect(scroll.following).toBe(false);
  expect(frames.size).toBe(0);
  expect(scroller.scrollTop).toBe(719);
  scroller.scrollTop = 720;
  fireEvent.scroll(scroller);
  expect(scroll.following).toBe(true);
  act(() => {
    itemAt(observers, 0).resize();
    itemAt(observers, 0).resize();
  });
  expect(frames.size).toBe(1);
  flushFrames();
  expect(scroller.scrollTop).toBe(1000);
});

it('待执行帧尊重用户暂停，回到底部恢复后续跟随', () => {
  render(<ScrollSurface capture={(value) => (scroll = value)} />);
  const scroller = screen.getByTestId('scroller');
  Object.defineProperties(scroller, {
    scrollHeight: { configurable: true, value: 1000 },
    clientHeight: { value: 200 },
  });
  scroller.scrollTop = 100;
  fireEvent.scroll(scroller);
  flushFrames();
  expect(scroller.scrollTop).toBe(100);
  act(() => {
    scroll.scrollToBottom();
  });
  expect(scroll.following).toBe(true);
  expect(scroller.scrollTop).toBe(1000);
  Object.defineProperty(scroller, 'scrollHeight', { value: 1200 });
  act(() => {
    itemAt(observers, 0).resize();
  });
  flushFrames();
  expect(scroller.scrollTop).toBe(1200);
});

it('切会话、禁用和卸载断开观察并取消待执行帧，重新启用恢复跟随', () => {
  const capture = (value: ScrollState) => (scroll = value);
  const view = render(<ScrollSurface enabled={false} capture={capture} />);
  expect(observers).toHaveLength(0);
  view.rerender(<ScrollSurface capture={capture} />);
  expect(frames.size).toBe(1);
  view.rerender(<ScrollSurface sessionId="b" capture={capture} />);
  expect(itemAt(observers, 0).disconnect).toHaveBeenCalledOnce();
  expect(cancelAnimationFrame).toHaveBeenCalledWith(1);
  expect(frames.size).toBe(1);
  view.rerender(<ScrollSurface sessionId="b" enabled={false} capture={capture} />);
  expect(itemAt(observers, 1).disconnect).toHaveBeenCalledOnce();
  expect(frames.size).toBe(0);
  view.rerender(<ScrollSurface sessionId="b" capture={capture} />);
  expect(scroll.following).toBe(true);
  view.unmount();
  expect(itemAt(observers, 2).disconnect).toHaveBeenCalledOnce();
  expect(frames.size).toBe(0);
});

it('历史消息编辑展示草稿与保存入口，助手消息提供重新生成', () => {
  const user = {
    id: 'user',
    role: 'user',
    parts: [{ type: 'text', text: 'original' }],
    created_at: '',
  } as Message;
  const assistant = { ...user, id: 'assistant', role: 'assistant' } as Message;
  const setEditDraft = vi.fn();
  const actions = { saveEdit: vi.fn(), copyMessage: vi.fn(), regenerate: vi.fn() };
  const props = {
    messages: [user, assistant],
    responses: {},
    busy: false,
    tr: (_zh: string, en: string) => en,
    setEditDraft,
    actions,
  };
  const view = render(
    <TooltipProvider>
      <SavedMessageList {...props} editDraft={null} />
    </TooltipProvider>,
  );
  expect(screen.getAllByRole('button', { name: 'Edit' })).toHaveLength(1);
  expect(screen.getAllByRole('button', { name: 'Regenerate' })).toHaveLength(1);
  fireEvent.click(screen.getByRole('button', { name: 'Edit' }));
  expect(setEditDraft).toHaveBeenCalledWith({ messageId: user.id, text: 'original' });
  fireEvent.click(screen.getByRole('button', { name: 'Regenerate' }));
  expect(actions.regenerate).toHaveBeenCalledWith(assistant);
  view.rerender(
    <TooltipProvider>
      <SavedMessageList {...props} editDraft={{ messageId: user.id, text: 'revised' }} />
    </TooltipProvider>,
  );
  expect(screen.getByRole('textbox', { name: 'Message' })).toHaveValue('revised');
  expect(screen.queryByRole('button', { name: 'Save as branch' })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  expect(actions.saveEdit).toHaveBeenCalledWith(user);
});

it('历史推理默认折叠，流式推理默认展开且只显示当前会话', () => {
  const controller = new GenerationController({ onSynchronized: vi.fn(), onSessionState: vi.fn() });
  vi.spyOn(controller, 'getSnapshot').mockReturnValue({
    phase: 'streaming',
    sessionId: 'a',
    live: { reasoning: 'live reasoning', text: '', tools: [] },
    error: null,
    recoveryNeeded: false,
  });
  const message = {
    id: 'answer',
    role: 'assistant',
    parts: [{ type: 'reasoning', text: 'saved reasoning' }],
    created_at: '',
  } as Message;
  const tr = (_zh: string, en: string) => en;
  const view = render(
    <TooltipProvider>
      <SavedMessageList
        messages={[message]}
        responses={{}}
        busy={false}
        tr={tr}
        editDraft={null}
        setEditDraft={vi.fn()}
        actions={{ saveEdit: vi.fn(), copyMessage: vi.fn(), regenerate: vi.fn() }}
      />
      <StreamingMessage controller={controller} sessionId="a" tr={tr} />
    </TooltipProvider>,
  );
  expect(screen.getByText('Reasoning').closest('details')).not.toHaveAttribute('open');
  expect(screen.getByText('Thinking').closest('details')).toHaveAttribute('open');
  view.rerender(<StreamingMessage controller={controller} sessionId="b" tr={tr} />);
  expect(screen.queryByText('Thinking')).not.toBeInTheDocument();
});

it('聊天容器拥有垂直滚动，推理正文不引入独立限高滚动区', () => {
  const style = document.createElement('style');
  style.textContent = readFileSync(
    resolve(import.meta.dirname, '../features/chat/chat.css'),
    'utf8',
  );
  document.head.append(style);
  try {
    const rules = Array.from(style.sheet!.cssRules).filter(
      (rule): rule is CSSStyleRule => rule instanceof CSSStyleRule,
    );
    const declarations = (selector: string) =>
      rules.filter((rule) => rule.selectorText === selector).map((rule) => rule.style);
    expect(declarations('.chat-view').length).toBeGreaterThan(0);
    expect(declarations('.message-list').length).toBeGreaterThan(0);
    expect(
      declarations('.message-scroller').some(
        (rule) => rule.getPropertyValue('overflow-y') === 'auto',
      ),
    ).toBe(true);
    expect(declarations('.reasoning .rich-text').length).toBeGreaterThan(0);
    for (const selector of ['.reasoning', '.reasoning .rich-text']) {
      expect(declarations(selector).length).toBeGreaterThan(0);
      for (const rule of declarations(selector)) {
        expect(rule.getPropertyValue('max-height')).toBe('');
        expect(rule.getPropertyValue('overflow-y')).toBe('');
        expect(rule.getPropertyValue('overflow')).toBe('');
      }
    }
  } finally {
    style.remove();
  }
});
