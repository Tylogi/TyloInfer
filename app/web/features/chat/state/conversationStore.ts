
import { create } from 'zustand';
import type { Dispatch, SetStateAction } from 'react';
import type { Message, GenerationRecord, Session } from '@shared/types/api';

type Generations = Record<string, GenerationRecord>;


export interface ConversationState {
  sessions: Session[];
  activeId: string | null;
  messages: Message[];
  generations: Generations;
  historyLoadedId: string | null;
  epoch: number;

  reset: () => void;

  setSessions: Dispatch<SetStateAction<Session[]>>;

  setActiveId: Dispatch<SetStateAction<string | null>>;

  setMessages: Dispatch<SetStateAction<Message[]>>;

  setGenerations: Dispatch<SetStateAction<Generations>>;

  loadSessions: (epoch: number, sessions: Session[]) => boolean;

  beginHistory: (id: string) => void;

  applyHistory: (
    epoch: number,
    id: string,
    messages: Message[],
    generations: GenerationRecord[],
  ) => void;

  applySynchronized: (session: Session, messages: Message[], generations: GenerationRecord[]) => void;
}


function indexGenerations(generations: GenerationRecord[]): Generations {
  return Object.fromEntries(
    generations.flatMap((generation) => generation.outputMessageIds.map((id) => [id, generation])),
  );
}


export const useConversationStore = create<ConversationState>()((set) => ({
  sessions: [],
  activeId: null,
  messages: [],
  generations: {},
  historyLoadedId: null,
  epoch: 0,
  reset: () =>
    set((state) => ({
      sessions: [],
      activeId: null,
      messages: [],
      generations: {},
      historyLoadedId: null,
      epoch: state.epoch + 1,
    })),
  setSessions: (value) =>
    set((state) => ({
      sessions: typeof value === 'function' ? value(state.sessions) : value,
    })),
  setActiveId: (value) =>
    set((state) => {
      const activeId = typeof value === 'function' ? value(state.activeId) : value;
      return activeId === state.activeId
        ? state
        : {
            activeId,
            messages: [],
            generations: {},
            historyLoadedId: null,
          };
    }),
  setMessages: (value) =>
    set((state) => ({
      messages: typeof value === 'function' ? value(state.messages) : value,
    })),
  setGenerations: (value) =>
    set((state) => ({
      generations: typeof value === 'function' ? value(state.generations) : value,
    })),
  loadSessions: (epoch, sessions) => {
    if (useConversationStore.getState().epoch !== epoch) return false;
    set({
      sessions,
      activeId: sessions[0]?.id ?? null,
      messages: [],
      generations: {},
      historyLoadedId: null,
    });
    return true;
  },
  beginHistory: (id) =>
    set((state) =>
      state.activeId === id ? { messages: [], generations: {}, historyLoadedId: null } : state,
    ),
  applyHistory: (epoch, id, messages, generations) =>
    set((state) =>
      state.epoch === epoch && state.activeId === id
        ? { messages, generations: indexGenerations(generations), historyLoadedId: id }
        : state,
    ),
  applySynchronized: (session, messages, generations) =>
    set((state) => ({
      sessions: state.sessions.map((item) => (item.id === session.id ? session : item)),
      ...(state.activeId === session.id ? { messages, generations: indexGenerations(generations) } : {}),
    })),
}));


export function useConversationSelector<T>(selector: (state: ConversationState) => T): T {
  return useConversationStore(selector);
}


export const conversationActions = {
  reset: useConversationStore.getState().reset,
  applySynchronized: useConversationStore.getState().applySynchronized,
  applySync: useConversationStore.getState().applySynchronized,
  setSessions: useConversationStore.getState().setSessions,
  setActiveId: useConversationStore.getState().setActiveId,
  setMessages: useConversationStore.getState().setMessages,
  setGenerations: useConversationStore.getState().setGenerations,
};
