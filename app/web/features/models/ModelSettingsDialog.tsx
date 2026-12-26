import { useEffect, useState } from 'react';
import { useRuntime } from '../../app/RuntimeProvider';
import { useConnectionScope } from '../../app/useConnectionScope';
import { runtimeApi } from '../../shared/api/resources/runtime';
import { jobsApi } from '../../shared/api/resources/jobs';
import { getApiBaseUrl } from '../../shared/api/client';
import { ModelContextSettings } from '../runtime/ModelContextSettings';
import { jevEndpoint } from '../runtime/endpoint';
import { ModelLoadContext } from './ModelLoadContext';
import { activeInstanceFor } from '@shared/features/models/ModelLoadProgress';
import { ModelSettingsDialogView } from '@shared/features/models/ModelSettingsDialogView';
import {
  MtpAccelerationControls,
  flashNextDraft,
} from '@shared/features/models/MtpAccelerationControls';
import { useNavigate } from 'react-router';
import { STUDIO_PATHS } from '../../navigation';
import { useJobStore } from '../../stores/jobStore';
import { useSettings } from '../settings/SettingsProvider';
import type { useModelCatalog } from './useModelCatalog';
interface ModelSettingsDialogProps {
  catalog: ReturnType<typeof useModelCatalog>;
}

export function ModelSettingsDialog({ catalog }: ModelSettingsDialogProps) {
  const { refreshRuntime, studio } = useRuntime();
  const connectionScope = useConnectionScope();
  const artifact = catalog.artifacts.find((model) => model.id === catalog.settingsModel);
  const instance = activeInstanceFor(catalog.instances, artifact?.id);
  const { tr } = useSettings();
  const addJob = useJobStore((state) => state.addJob);
  const downloadPending = useJobStore((state) =>
    state.jobs.some(
      (job) =>
        job.kind === 'download.huggingface' &&
        job.payload?.repo_id === flashNextDraft.repo_id &&
        ['queued', 'running', 'cancelling'].includes(job.status),
    ),
  );
  const navigate = useNavigate();
  const [loadReady, setLoadReady] = useState(true);
  useEffect(() => {
    setLoadReady(true);
  }, [artifact?.id]);
  return (
    <ModelSettingsDialogView
      key={catalog.settingsModel ?? ''}
      catalog={catalog}
      loadReady={loadReady}
      onSave={catalog.saveModelSettings}
      refreshRuntime={() => refreshRuntime(false)}
      connectionScope={connectionScope}
      configureInstance={runtimeApi.configureInstance}
      apiEndpoint={
        jevEndpoint(studio?.service_url || getApiBaseUrl() || window.location.origin) ?? undefined
      }
      dflash2={
        artifact && (
          <MtpAccelerationControls
            key={artifact.id}
            model={artifact}
            artifacts={catalog.artifacts}
            instance={instance}
            backend={catalog.runtime?.backend}
            serviceEnabled={catalog.runtime?.mtp_service_enabled}
            disabled={catalog.busy}
            downloadPending={downloadPending}
            tr={tr}
            onDownload={async () => {
              const current = connectionScope();
              const job = await jobsApi.createJob('download.huggingface', flashNextDraft);
              if (current()) {
                addJob(job);
                catalog.setSettingsModel(null);
                navigate(STUDIO_PATHS.modelHub + '?tab=downloads');
              }
              return job;
            }}
            selection={catalog.loadDraftSelection}
            onChange={catalog.setLoadDraftSelection}
            onToggle={
              instance
                ? async (enabled) => {
                    const updated = await runtimeApi.configureInstance(instance.id, {
                      mtp_enabled: enabled,
                    });
                    await refreshRuntime(false);
                    return updated;
                  }
                : undefined
            }
          />
        )
      }
      renderContext={(name) => <ModelContextSettings scope="model" modelName={name} />}
      renderLoadContext={() => (
        <ModelLoadContext
          value={catalog.loadContext}
          onChange={catalog.setLoadContext}
          onReadyChange={setLoadReady}
          disabled={catalog.busy || !!instance}
          models={artifact ? [artifact] : []}
          runtime={catalog.runtime}
          deviceIds={catalog.loadDeviceIds}
        />
      )}
    />
  );
}
