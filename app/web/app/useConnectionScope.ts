import { useCallback, useEffect, useRef } from 'react';
import { apiConnectionRevision } from '../api/client';
import { useRuntime } from './RuntimeProvider';

export function useConnectionScope() {
  const { connectionRevision } = useRuntime();
  const current = useRef({ active: true, revision: connectionRevision });
  useEffect(() => {
    const state = current.current;
    state.revision = connectionRevision;
    state.active = true;
    return () => {
      state.active = false;
    };
  }, [connectionRevision]);
  return useCallback(() => {
    const revision = current.current.revision;
    const connection = apiConnectionRevision();
    return () =>
      current.current.active &&
      current.current.revision === revision &&
      apiConnectionRevision() === connection;
  }, []);
}
