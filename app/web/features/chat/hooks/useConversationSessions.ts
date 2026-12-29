import { useCallback, useEffect, useRef, useState } from 'react';
import { apiConnectionRevision } from '../../../api/client';
import { sessionsApi } from '../../../api/sessions';
import type { SessionMode } from '@contracts/api';
import { useRuntime } from '../../../app/RuntimeProvider';
import { errorMessage } from '@contracts/format/numbers';
import { useConversationStore } from '../state/conversationStore';
import { useDraftStore } from '../state/draftStore';

export function useConversationSessions(enabled: boolean, generationBusy: boolean) {
  const { ready, connectionRevision, selectedModel, models, instances } = useRuntime();
  const sessions = useConversationStore((state) => state.sessions);
  const activeId = useConversationStore((state) => state.activeId);
  const messages = useConversationStore((state) => state.messages);
  const responses = useConversationStore((state) => state.responses);
  const historyLoadedId = useConversationStore((state) => state.historyLoadedId);
  const setSessions = useConversationStore((state) => state.setSessions);
  const setActiveId = useConversationStore((state) => state.setActiveId);
  const setMessages = useConversationStore((state) => state.setMessages);
  const setResponses = useConversationStore((state) => state.setResponses);
  const [transitionState, setTransitionState] = useState({
    revision: connectionRevision,
    value: false,
  });
  const [importRevision, setImportRevision] = useState(0);
  const [errorState, setErrorState] = useState<{
    revision: number;
    value: string | null;
  }>({ revision: connectionRevision, value: null });
  const transitioning =
    transitionState.revision === connectionRevision ? transitionState.value : false;
  const error = errorState.revision === connectionRevision ? errorState.value : null;
  const setTransitioning = useCallback(
    (value: boolean) => {
      setTransitionState({ revision: connectionRevision, value });
    },
    [connectionRevision],
  );
  const setError = useCallback(
    (value: string | null) => {
      setErrorState({ revision: connectionRevision, value });
    },
    [connectionRevision],
  );
  const version = useRef(0);
  const invalidate = useCallback(() => {
    ++version.current;
  }, []);
  const isActiveSession = useCallback(
    (id: string) => useConversationStore.getState().activeId === id,
    [],
  );
  const active = sessions.find((session) => session.id === activeId) ?? null;
  const modelAvailable =
    models.some((model) => model.id === selectedModel) ||
    instances.some(
      (instance) => instance.model === selectedModel && ['ready', 'busy'].includes(instance.state),
    );
  useEffect(() => {
    const refresh = () => {
      setImportRevision((current) => current + 1);
    };
    window.addEventListener('mfq:sessions-imported', refresh);
    return () => {
      window.removeEventListener('mfq:sessions-imported', refresh);
    };
  }, []);

  useEffect(() => {
    const request = ++version.current;
    const store = useConversationStore.getState();
    store.reset();
    const epoch = useConversationStore.getState().epoch;
    if (!ready || !enabled) return;
    void sessionsApi
      .listSessions()
      .then((next) => {
        if (
          request !== version.current ||
          !useConversationStore.getState().loadSessions(epoch, next)
        )
          return;
      })
      .catch((cause) => {
        if (request === version.current) setError(errorMessage(cause));
      });
    return () => {
      invalidate();
    };
  }, [ready, enabled, connectionRevision, importRevision, invalidate, setError, setTransitioning]);

  useEffect(() => {
    if (!activeId) return;
    const store = useConversationStore.getState();
    if (store.activeId !== activeId) return;
    const epoch = store.epoch;
    store.beginHistory(activeId);
    const controller = new AbortController();
    const history = sessionsApi.listMessages(activeId, controller.signal);
    void Promise.all([history, sessionsApi.listResponses(activeId, controller.signal, history)])
      .then(([nextMessages, nextResponses]) => {
        if (controller.signal.aborted) return;
        useConversationStore.getState().applyHistory(epoch, activeId, nextMessages, nextResponses);
      })
      .catch((cause) => {
        if (
          !controller.signal.aborted &&
          epoch === useConversationStore.getState().epoch &&
          activeId === useConversationStore.getState().activeId
        )
          setError(errorMessage(cause));
      });
    return () => {
      controller.abort();
    };
  }, [activeId, connectionRevision, setError]);

  const selectSession = useCallback(
    (id: string) => {
      const session = useConversationStore
        .getState()
        .sessions.find((candidate) => candidate.id === id);
      if (!session || transitioning) return;
      setActiveId(id);
    },
    [transitioning, setActiveId],
  );

  const createSession = useCallback(
    async (mode: SessionMode = 'text') => {
      if (!ready || transitioning || generationBusy) return;
      const request = version.current;
      const epoch = useConversationStore.getState().epoch;
      setTransitioning(true);
      try {
        const created = await sessionsApi.createSession(undefined, mode);
        if (request !== version.current || epoch !== useConversationStore.getState().epoch) return;
        setSessions((current) => [created, ...current]);
        setActiveId(created.id);
      } catch (cause) {
        if (request === version.current && epoch === useConversationStore.getState().epoch)
          setError(errorMessage(cause));
      } finally {
        if (request === version.current) setTransitioning(false);
      }
    },
    [ready, generationBusy, transitioning, setSessions, setActiveId, setError, setTransitioning],
  );

  const removeSessions = useCallback(
    (ids: string[]) => {
      const deleted = new Set(ids);
      const state = useConversationStore.getState();
      const remaining = state.sessions.filter((session) => !deleted.has(session.id));
      setSessions(remaining);
      for (const id of ids) useDraftStore.getState().setDraft(id, '');
      if (state.activeId && deleted.has(state.activeId)) {
        const next = remaining[0];
        setActiveId(next?.id ?? null);
      }
    },
    [setSessions, setActiveId],
  );

  const deleteSession = useCallback(
    async (id: string): Promise<boolean> => {
      if (
        generationBusy ||
        transitioning ||
        !useConversationStore.getState().sessions.some((session) => session.id === id)
      )
        return false;
      const request = version.current;
      const epoch = useConversationStore.getState().epoch;
      setTransitioning(true);
      setError(null);
      try {
        await sessionsApi.deleteSession(id);
        if (request !== version.current || epoch !== useConversationStore.getState().epoch)
          return false;
        removeSessions([id]);
        return true;
      } catch (cause) {
        if (request === version.current && epoch === useConversationStore.getState().epoch)
          setError(errorMessage(cause));
        return false;
      } finally {
        if (request === version.current) setTransitioning(false);
      }
    },
    [generationBusy, transitioning, removeSessions, setError, setTransitioning],
  );

  const deleteAllSessions = useCallback(async (): Promise<string[]> => {
    if (generationBusy || transitioning || !useConversationStore.getState().sessions.length)
      return [];
    const request = version.current;
    const epoch = useConversationStore.getState().epoch;
    const connection = apiConnectionRevision();
    const isCurrent = () =>
      connection === apiConnectionRevision() &&
      request === version.current &&
      epoch === useConversationStore.getState().epoch;
    const deleted: string[] = [];
    setTransitioning(true);
    setError(null);
    try {
      const ids = new Set<string>();
      let offset = 0;
      while (isCurrent()) {
        const page = await sessionsApi.listSessions(offset);
        if (!isCurrent()) return [];
        for (const session of page) ids.add(session.id);
        if (page.length < 200) break;
        offset += page.length;
      }
      for (const id of ids) {
        if (!isCurrent()) return [];
        await sessionsApi.deleteSession(id);
        if (!isCurrent()) return [];
        deleted.push(id);
      }
    } catch (cause) {
      if (isCurrent()) setError(errorMessage(cause));
    } finally {
      if (isCurrent()) {
        if (deleted.length) removeSessions(deleted);
        setTransitioning(false);
      }
    }
    return isCurrent() ? deleted : [];
  }, [generationBusy, transitioning, removeSessions, setError, setTransitioning]);

  const renameSession = useCallback(
    async (id: string, title: string): Promise<boolean> => {
      const name = title.trim();
      const session = useConversationStore.getState().sessions.find((item) => item.id === id);
      if (generationBusy || transitioning || !session || !name || name.length > 512) return false;
      if (name === session.title) return true;
      const request = version.current;
      const epoch = useConversationStore.getState().epoch;
      setTransitioning(true);
      setError(null);
      try {
        const updated = await sessionsApi.updateSession(id, { title: name });
        if (request !== version.current || epoch !== useConversationStore.getState().epoch)
          return false;
        setSessions((current) => current.map((item) => (item.id === id ? updated : item)));
        return true;
      } catch (cause) {
        if (request === version.current && epoch === useConversationStore.getState().epoch)
          setError(errorMessage(cause));
        return false;
      } finally {
        if (request === version.current) setTransitioning(false);
      }
    },
    [generationBusy, transitioning, setSessions, setError, setTransitioning],
  );

  return {
    sessions,
    setSessions,
    active,
    activeId,
    setActiveId,
    isActiveSession,
    messages,
    setMessages,
    responses,
    setResponses,
    transitioning,
    error,
    setError,
    selectSession,
    createSession,
    deleteSession,
    deleteAllSessions,
    renameSession,
    historyReady: Boolean(!transitioning && active && historyLoadedId === activeId),
    conversationReady: Boolean(
      !transitioning && active && modelAvailable && historyLoadedId === activeId,
    ),
    modelAvailable,
  };
}
