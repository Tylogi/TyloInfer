import { useEffect, useEffectEvent, useState } from 'react';
import { useRuntime } from '../../app/RuntimeProvider';
import { errorMessage } from '@contracts/format/numbers';
import { modelsApi } from '../../api/models';
import type { CacheProfile } from '@contracts/api/native';
import { useSettings } from '../settings/SettingsProvider';

export function useModelCacheProfiles(models: string[], enabled = true) {
  const { ready, connectionRevision } = useRuntime();
  const { tr } = useSettings();
  const unavailable = useEffectEvent(() =>
    tr('模型缓存结构信息不可用', 'Model cache metadata is unavailable'),
  );
  const names = JSON.stringify([...new Set(models)].sort());
  const [cacheProfiles, setCacheProfiles] = useState<Record<string, CacheProfile | null>>({});
  const [cacheErrors, setCacheErrors] = useState<Record<string, string>>({});
  const [modelIds, setModelIds] = useState<Record<string, string>>({});
  const key = ready && enabled ? `${connectionRevision}:${names}` : '';
  const [source, setSource] = useState(key);
  if (source !== key) {
    setSource(key);
    setCacheProfiles({});
    setCacheErrors({});
    setModelIds({});
  }
  useEffect(() => {
    if (!ready || !enabled || names === '[]') return;
    const controller = new AbortController();
    void modelsApi
      .modelArtifacts()
      .then(async (artifacts) => {
        if (controller.signal.aborted) return;
        await Promise.allSettled(
          (JSON.parse(names) as string[]).map(async (name) => {
            try {
              const artifact = artifacts.find((candidate) => candidate.name === name);
              if (!artifact) throw new Error(unavailable());
              if (!controller.signal.aborted)
                setModelIds((current) => ({ ...current, [name]: artifact.id }));
              const profile = await modelsApi.modelCacheProfile(artifact.id, controller.signal);
              if (!controller.signal.aborted)
                setCacheProfiles((current) => ({ ...current, [name]: profile }));
            } catch (cause) {
              if (!controller.signal.aborted)
                setCacheErrors((current) => ({ ...current, [name]: errorMessage(cause) }));
            }
          }),
        );
      })
      .catch((cause) => {
        if (!controller.signal.aborted)
          setCacheErrors(
            Object.fromEntries(
              (JSON.parse(names) as string[]).map((name) => [name, errorMessage(cause)]),
            ),
          );
      });
    return () => {
      controller.abort();
    };
  }, [ready, names, enabled, connectionRevision]);
  return { cacheProfiles, cacheErrors, modelIds };
}
