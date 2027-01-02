import { useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import { GenerationController } from '../state/generationController';
import { useConversationStore } from '../state/conversationStore';

export function useChatGeneration() {
  const [controller] = useState(() => {
    const { setSessions, applySynchronized } = useConversationStore.getState();
    return new GenerationController({
      onSessionUpdated: (updated) => {
        setSessions((current) =>
          current.map((session) => (session.id === updated.id ? updated : session)),
        );
      },
      onSynchronized: applySynchronized,
    });
  });
  const phase = useSyncExternalStore(controller.subscribe, controller.getPhase);
  useEffect(
    () => () => {
      controller.reset();
    },
    [controller],
  );
  return useMemo(() => ({ controller, phase }), [controller, phase]);
}
