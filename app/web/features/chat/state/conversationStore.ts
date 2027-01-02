import { create } from 'zustand';
import type { Dispatch, SetStateAction } from 'react';
import type { StoredMessage, GenerationRecord, SessionSummary } from '@contracts/api';
import type { ConversationSnapshot } from './generationController';

type Requests = Record<string, GenerationRecord>;

export interface ConversationState {
  sessions: SessionSummary[];
  activeId: string | null;
  messages: StoredMessage[];
  requests: Requests;
  historyLoadedId: string | null;
  epoch: number;

  reset: () => void;

  setSessions: Dispatch<SetStateAction<SessionSummary[]>>;

  setActiveId: Dispatch<SetStateAction<string | null>>;

  setMessages: Dispatch<SetStateAction<StoredMessage[]>>;

  setRequests: Dispatch<SetStateAction<Requests>>;

  loadSessions: (epoch: number, sessions: SessionSummary[]) => void;

  beginHistory: (id: string) => void;

  applyHistory: (
    epoch: number,
    id: string,
    messages: StoredMessage[],
    requests: GenerationRecord[],
  ) => void;

  applySynchronized: (snapshot: ConversationSnapshot) => void;
}

function indexRequests(requests: GenerationRecord[]): Requests {
  return Object.fromEntries(
    requests.flatMap((request) => request.outputMessageIds.map((id) => [id, request])),
  );
}

export const useConversationStore = create<ConversationState>()((set) => ({
  sessions: [],
  activeId: null,
  messages: [],
  requests: {},
  historyLoadedId: null,
  epoch: 0,
  reset: () => {
    set((state) => ({
      sessions: [],
      activeId: null,
      messages: [],
      requests: {},
      historyLoadedId: null,
      epoch: state.epoch + 1,
    }));
  },
  setSessions: (value) => {
    set((state) => ({
      sessions: typeof value === 'function' ? value(state.sessions) : value,
    }));
  },
  setActiveId: (value) => {
    set((state) => {
      const activeId = typeof value === 'function' ? value(state.activeId) : value;
      return activeId === state.activeId
        ? state
        : {
            activeId,
            messages: [],
            requests: {},
            historyLoadedId: null,
          };
    });
  },
  setMessages: (value) => {
    set((state) => ({
      messages: typeof value === 'function' ? value(state.messages) : value,
    }));
  },
  setRequests: (value) => {
    set((state) => ({
      requests: typeof value === 'function' ? value(state.requests) : value,
    }));
  },
  loadSessions: (epoch, sessions) => {
    if (useConversationStore.getState().epoch !== epoch) return;
    set({
      sessions,
      activeId: sessions[0]?.id ?? null,
      messages: [],
      requests: {},
      historyLoadedId: null,
    });
  },
  beginHistory: (id) => {
    set((state) =>
      state.activeId === id ? { messages: [], requests: {}, historyLoadedId: null } : state,
    );
  },
  applyHistory: (epoch, id, messages, requests) => {
    set((state) =>
      state.epoch === epoch && state.activeId === id
        ? { messages, requests: indexRequests(requests), historyLoadedId: id }
        : state,
    );
  },
  applySynchronized: ({ session, messages, requests }) => {
    set((state) => ({
      sessions: state.sessions.map((item) => (item.id === session.id ? session : item)),
      ...(state.activeId === session.id ? { messages, requests: indexRequests(requests) } : {}),
    }));
  },
}));
