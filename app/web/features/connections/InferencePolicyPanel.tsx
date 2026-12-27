import { useEffect, useEffectEvent, useState } from 'react';
import { errorMessage } from '@contracts/format/numbers';
import { useConnectionScope } from '../../app/useConnectionScope';
import { useRuntime } from '../../app/RuntimeProvider';
import { runtimeApi } from '../../shared/api/resources/runtime';
import { InferencePolicyView } from '@shared/features/connections/InferencePolicyView';
import { toast } from '../../stores/toastStore';
import { useSettings } from '../settings/SettingsProvider';

export function InferencePolicyPanel() {
  const { ready, connectionRevision } = useRuntime();
  return <PolicySettings key={connectionRevision + ':' + String(ready)} />;
}
function PolicySettings() {
  const { ready, refreshRuntime } = useRuntime();
  const { settings, updateSettings, tr } = useSettings();
  const [busy, setBusy] = useState(false);
  const [enabled, setEnabled] = useState<boolean>();
  const connectionScope = useConnectionScope();
  const reportFailure = useEffectEvent((cause: unknown) => toast.error(errorMessage(cause, tr)));
  useEffect(() => {
    let disposed = false;
    if (ready)
      void runtimeApi
        .inferencePolicy()
        .then((policy) => {
          if (!disposed) setEnabled(policy.mtp_enabled);
        })
        .catch((cause) => {
          if (!disposed) reportFailure(cause);
        });
    return () => {
      disposed = true;
    };
  }, [ready]);

  async function changeMtp(next: boolean) {
    if (busy || !ready || typeof enabled !== 'boolean') return;
    const current = connectionScope();
    setBusy(true);
    try {
      const policy = await runtimeApi.configureInferencePolicy(next);
      if (!current()) return;
      setEnabled(policy.mtp_enabled);
      await refreshRuntime();
      if (current()) toast.success(tr('服务 MTP 设置已保存', 'Service MTP setting saved'));
    } catch (cause) {
      if (current()) toast.error(errorMessage(cause, tr));
    } finally {
      if (current()) setBusy(false);
    }
  }

  return (
    <InferencePolicyView
      enabled={enabled}
      ready={ready}
      busy={busy}
      changeMtp={(next) => void changeMtp(next)}
      visionEnabled={settings.enableVision}
      changeVision={(next) => {
        updateSettings({ enableVision: next, inheritModelDefaults: false });
      }}
      tr={tr}
    />
  );
}
