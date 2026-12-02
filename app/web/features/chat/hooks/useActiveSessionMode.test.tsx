
import { act, renderHook } from '@testing-library/react';
import { beforeEach, expect, it } from 'vitest';
import type { Session } from '@shared/types/api';
import { useConversationStore } from '../state/conversationStore';
import { useActiveSessionMode } from './useActiveSessionMode';

beforeEach(() => useConversationStore.getState().reset());

it('未加载会话时使用文本模式，加载及切换后读取实际模式', () => {
  const { result } = renderHook(useActiveSessionMode);
  expect(result.current).toBe('text');

  const voice = { id: 'voice', metadata: { mode: 'voice' } } as Session;
  const duplex = { id: 'duplex', metadata: { mode: 'full_duplex' } } as Session;
  act(() => {
    const store = useConversationStore.getState();
    store.loadSessions(store.epoch, [voice, duplex]);
  });
  expect(result.current).toBe('voice');

  act(() => useConversationStore.getState().setActiveId('duplex'));
  expect(result.current).toBe('full_duplex');

  act(() => useConversationStore.getState().reset());
  expect(result.current).toBe('text');
});
