import { useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import { GenerationController, type GenerationCallbacks } from '../state/generationController';

export function useChatGeneration(callbacks: GenerationCallbacks) {
  const [controller] = useState(() => new GenerationController(callbacks));
  useEffect(() => {
    controller.setCallbacks(callbacks);
  }, [callbacks, controller]);
  const phase = useSyncExternalStore(controller.subscribe, controller.getPhase);
  useEffect(
    () => () => {
      controller.reset();
    },
    [controller],
  );
  return useMemo(() => ({ controller, phase }), [controller, phase]);
}
