import { useEffect, useState } from 'react';
import { useRuntime } from '../../app/RuntimeProvider';
import { errorMessage } from '@contracts/format/numbers';
import { useSettings } from '../settings/SettingsProvider';
import { runtimeApi } from '../../shared/api/resources/runtime';
import type { RuntimeResources } from '@contracts/api';
import { ResourceMonitorView } from '@shared/features/runtime/ResourceMonitorView';

export function ResourceMonitorPanel() {
  const { ready, connectionRevision, runtime } = useRuntime();
  const { tr } = useSettings();
  const source = `${ready ? 'ready' : 'not-ready'}:${connectionRevision}`;
  const [snapshot, setSnapshot] = useState<{
    source: string;
    resources: RuntimeResources | null;
    error: string;
  }>({ source, resources: null, error: '' });
  useEffect(() => {
    let disposed = false;
    let polling = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const controller = new AbortController();
    async function poll() {
      if (disposed || polling) return;
      clearTimeout(timer);
      if (document.hidden) {
        timer = setTimeout(() => void poll(), 2000);
        return;
      }
      polling = true;
      try {
        const next = await runtimeApi.runtimeResources(controller.signal);
        if (!disposed) {
          setSnapshot({ source, resources: next, error: '' });
        }
      } catch (cause) {
        if (!disposed) {
          setSnapshot({ source, resources: null, error: errorMessage(cause) });
        }
      } finally {
        polling = false;
        if (!disposed) timer = setTimeout(() => void poll(), 2000);
      }
    }
    function visible() {
      if (!document.hidden) void poll();
    }
    if (ready) {
      document.addEventListener('visibilitychange', visible);
      void poll();
    }
    return () => {
      disposed = true;
      controller.abort();
      clearTimeout(timer);
      document.removeEventListener('visibilitychange', visible);
    };
  }, [ready, connectionRevision, source]);
  const current = snapshot.source === source;
  return (
    <ResourceMonitorView
      resources={current ? snapshot.resources : null}
      runtime={runtime}
      error={current ? snapshot.error : ''}
      tr={tr}
    />
  );
}
