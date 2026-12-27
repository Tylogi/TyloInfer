import { kvBackend } from '@contracts/rules/kv';
import { normalizeNativeLoad } from '@shared/normalizeNativeLoad';
import type { ModelDescription } from '../../contracts/api/native.ts';
import type { PageProps } from './client';
import type { ModelCatalog } from '@shared/features/models/catalog';
import type { ModelDraftSelection } from '@contracts/api/load';
import type { ModelDeletionPlan, ModelDirectoryList } from '@contracts/api';
import { useCallback, useEffect, useRef, useState } from 'react';
import { LocalCheckpoints } from '@shared/features/models/LocalCheckpoints';
import { ModelLibrarySummary } from '@shared/features/models/ModelLibrarySummary';
import { ModelDirectoryDialog } from '@shared/features/models/ModelDirectoryDialog';
import { ModelSettingsDialogView } from '@shared/features/models/ModelSettingsDialogView';
import { ModelLoadContextView } from '@shared/features/models/ModelLoadContextView';
import { ModelLoadMemoryEstimateView } from '@shared/features/models/ModelLoadMemoryEstimateView';
import { ModelUnloadDialogView } from '@shared/features/models/ModelUnloadDialogView';
import { activeInstanceFor, ModelLoadProgress } from '@shared/features/models/ModelLoadProgress';
import {
  MtpAccelerationControls,
  flashNextDraft,
} from '@shared/features/models/MtpAccelerationControls';
import { draftLoadOptions } from '@shared/features/models/draftSelection';
import { loadOptions, nativeLoadPolicy, nativeLoadSettings } from '@contracts/format/native';
import { instanceView } from '@contracts/format/runtime';
import { loadContext } from './model-presentation.ts';
import { CoreError } from './page-kit.tsx';
import { ConfirmationDialog } from './shared-primitives';

export function ModelsContent({
  state,
  actions,
  api,
  write,
  refresh,
  tr,
  directoryOpen,
  onDirectoryChange,
  values,
  go,
}: PageProps) {
  const [query, setQuery] = useState('');
  const [selection, setSelection] = useState<string | null>(null);
  const [context, setContext] = useState(() => loadContext());
  const [ready, setReady] = useState(true);
  const [pinned, setPinned] = useState(false);
  const [ttl, setTtl] = useState<number | null>(null);
  const [devices, setDevices] = useState<string[]>([]);
  const [draftSelection, setDraftSelection] = useState<ModelDraftSelection>({
    mtpId: null,
    draftId: null,
    enabled: true,
  });
  const [companions, setCompanions] = useState<string[]>([]);
  const [draftChanged, setDraftChanged] = useState(false);
  const [downloadingDraft, setDownloadingDraft] = useState(false);
  const [pendingLoadId, setPendingLoadId] = useState<string | null>(null);
  const [confirmReload, setConfirmReload] = useState(false);
  const [unload, setUnload] = useState<ModelDescription | null>(null);
  const [force, setForce] = useState(false);
  const [deletion, setDeletion] = useState<ModelDeletionPlan | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [browser, setBrowser] = useState<ModelDirectoryList | null>(null);
  const [path, setPath] = useState('');
  const [folder, setFolder] = useState('');
  const [browsing, setBrowsing] = useState(false);
  const [browserError, setBrowserError] = useState('');
  const [filesMode, setFilesMode] = useState(false);
  const trigger = useRef<HTMLElement>(null);
  const lifetime = useRef(0);
  const browseRevision = useRef(0);
  useEffect(
    () => () => {
      lifetime.current++;
      browseRevision.current++;
    },
    [],
  );
  const artifacts = values.catalog?.value?.data ?? [];
  const instances =
    values.instances?.value?.data ??
    state.models.filter((m) => !['unloaded', 'deleted'].includes(m.state)).map(instanceView);
  const runtime = values.status?.value ?? null;
  const blocked = Boolean(state.pending || state.uncertainty || write.busy || write.unknown);
  const selected = state.models.find((model) => model.id === selection);
  const artifact = artifacts.find((model) => model.id === selection);
  const loaded = selected?.state === 'loaded';
  const rememberTrigger = () => {
    trigger.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  };
  function select(id: string, companionPaths: string[] = [], draftId?: string) {
    const model = state.models.find((item) => item.id === id);
    if (!model) return;
    rememberTrigger();
    setError(null);
    setContext(loadContext(model.settings));
    setReady(true);
    setPinned(model.settings.pinned ?? false);
    setTtl(model.settings.idleTimeoutSeconds || null);
    setDevices(model.settings.deviceIds ?? []);
    setCompanions(companionPaths.length ? companionPaths : (model.settings.companionPaths ?? []));
    setDraftSelection({
      draftId: draftId ?? model.settings.draftModelId ?? null,
      mtpId: draftId ? null : (model.settings.mtpModelId ?? null),
      enabled:
        Boolean(draftId || model.settings.draftModelId) || model.settings.loadNativeMtp !== false,
    });
    setDraftChanged(Boolean(draftId));
    setSelection(id);
  }
  const browse = useCallback(
    async (directory?: string | null, model?: string) => {
      const revision = ++browseRevision.current;
      setBrowsing(true);
      setBrowserError('');
      try {
        const value = await (model
          ? api.modelDirectory(model)
          : api.directory(directory || undefined));
        if (revision === browseRevision.current) {
          setBrowser(value);
          setPath(value.current_path || '');
        }
      } catch (cause) {
        if (revision === browseRevision.current)
          setBrowserError(cause instanceof Error ? cause.message : String(cause));
      } finally {
        if (revision === browseRevision.current) setBrowsing(false);
      }
    },
    [api],
  );
  useEffect(() => {
    if (!directoryOpen || browser || browsing) return;
    const task = window.setTimeout(() => void browse(), 0);
    return () => window.clearTimeout(task);
  }, [directoryOpen, browser, browsing, browse]);
  async function register(file?: string) {
    const directory = browser?.current_path;
    if (!directory) return;
    const result = await write.run(async () =>
      file ? api.register(`${directory.replace(/[\\/]$/, '')}/${file}`) : api.discover(directory),
    );
    if (result) {
      setFolder(directory);
      onDirectoryChange(false);
    }
  }
  async function options(selected: ModelDescription) {
    const result = nativeLoadSettings(
      selected.settings,
      {
        ...nativeLoadPolicy(context, artifact?.structured_decisions),
        context_size: context.context_size,
        pin: pinned,
        idle_ttl_seconds: pinned ? null : ttl,
        device_ids: devices,
        gguf_companions: companions.length ? companions : undefined,
      },
      artifact ?? {},
    );
    if (draftChanged) Object.assign(result, draftLoadOptions(draftSelection));
    return normalizeNativeLoad(
      result,
      artifact ?? {},
      kvBackend(runtime?.backend),
      () => Promise.resolve(state.models),
      async (id) => (await api.files(id)).files,
    );
  }
  async function submit(load: boolean) {
    if (!selected || blocked || !ready) return;
    setError(null);
    if (load) setPendingLoadId(selected.id);
    try {
      const settings = await options(selected);
      const result = await (load
        ? actions.load(selected.id, settings)
        : actions.configure(selected.id, settings));
      if (result) {
        if (!load) setSelection(null);
        refresh();
      }
    } catch (cause) {
      setError(cause);
    } finally {
      if (load) setPendingLoadId(null);
    }
  }
  const readProfile = useCallback(
    (id: string, signal?: AbortSignal) => api.cacheProfile(id, signal),
    [api],
  );
  const catalog: ModelCatalog = {
    openStudioPage: () => {
      go('models');
    },
    connectionRevision: 0,
    runtime,
    artifacts,
    busy: blocked,
    pendingLoadId,
    instances,
    modelFilter: query,
    setModelFilter: setQuery,
    filteredArtifacts: artifacts.filter((m) => m.name.toLowerCase().includes(query.toLowerCase())),
    loadPinned: pinned,
    setLoadPinned: setPinned,
    loadIdleTtl: ttl,
    setLoadIdleTtl: setTtl,
    loadContext: context,
    setLoadContext: setContext,
    loadContextForModel: (model) =>
      loadContext(state.models.find((m) => m.id === model.id)?.settings),
    loadDeviceIds: devices,
    setLoadDeviceIds: setDevices,
    settingsModel: selection,
    setSettingsModel: setSelection,
    modelSettingsTriggerRef: trigger,
    openModelSettings: select,
    loadArtifact: (id, paths, draftId) => {
      select(id, paths, draftId);
      return Promise.resolve();
    },
    unloadInstance: (id) => {
      rememberTrigger();
      setUnload(state.models.find((m) => m.id === id) ?? null);
      setForce(false);
      return Promise.resolve();
    },
    chooseModelDirectory: async () => {
      rememberTrigger();
      setFilesMode(false);
      onDirectoryChange(true);
      await browse();
    },
    openModelFiles: async (id) => {
      rememberTrigger();
      setFilesMode(true);
      onDirectoryChange(true);
      await browse(undefined, id);
    },
    modelDeletion: deletion,
    deletionTriggerRef: trigger,
    cancelModelDeletion: () => {
      setDeletion(null);
    },
    prepareModelDeletion: async (id) => {
      rememberTrigger();
      try {
        const value = await api.deletion(id);
        setDeletion({
          model_id: id,
          name: artifacts.find((m) => m.id === id)?.name ?? id,
          files: value.files.map((f) => f.path),
          total_bytes: value.bytes,
          token: value.token,
        });
      } catch (cause) {
        setError(cause);
      }
    },
    confirmModelDeletion: async () => {
      if (deletion && (await write.run(() => api.deleteModel(deletion.model_id, deletion.token))))
        setDeletion(null);
    },
    modelBrowser: browser,
    modelBrowserOpen: directoryOpen,
    setModelBrowserOpen: (open) => {
      onDirectoryChange(open);
      if (!open) setFilesMode(false);
    },
    modelBrowserError: browserError,
    modelBrowserLoading: browsing,
    modelFilesMode: filesMode,
    modelBrowserTriggerRef: trigger,
    modelDirectoryPath: path,
    setModelDirectoryPath: setPath,
    modelFolderPath: folder,
    openModelDirectory: async (id) => browse(id),
    jumpToModelDirectory: async (event) => {
      event.preventDefault();
      await browse(path);
    },
    registerCurrentModelDirectory: async () => register(),
    openCurrentDirectory: () => Promise.resolve(),
  };
  const renderContext = () => (
    <>
      <ModelLoadContextView
        key={selection}
        value={context}
        onChange={setContext}
        disabled={blocked}
        models={artifact ? [artifact] : []}
        runtime={runtime}
        onReadyChange={setReady}
        renderEstimate={(value, valid, onSparseChange) => (
          <ModelLoadMemoryEstimateView
            models={artifact ? [artifact] : []}
            runtime={runtime}
            deviceIds={devices}
            value={value}
            valid={valid}
            disabled={blocked}
            readProfile={readProfile}
            onSparseChange={onSparseChange}
          />
        )}
      />
      <ModelLoadProgress model={selected?.name ?? ''} artifactId={selected?.id} />
      {loaded && (
        <div className="model-settings-actions">
          <button
            type="button"
            disabled={blocked || !ready || selected.activeRequests > 0}
            onClick={() => {
              setConfirmReload(true);
            }}
          >
            {tr('应用并重载', 'Apply and reload')}
          </button>
        </div>
      )}
    </>
  );
  return (
    <>
      {state.writeError && <CoreError error={state.writeError} floating />}
      {Boolean(error) && <CoreError error={error} floating />}
      {values.catalog?.error && <CoreError error={values.catalog.error} />}
      {state.uncertainty && (
        <div role="alert">
          <p>{tr('请刷新并核实模型状态。', 'Refresh and verify the model state.')}</p>
          <button
            type="button"
            disabled={!state.uncertainty.reviewed || state.loading}
            onClick={actions.acknowledge}
          >
            {tr('已核实状态', 'I verified the state')}
          </button>
        </div>
      )}
      {values.catalog?.value && (
        <>
          <ModelLibrarySummary
            artifacts={artifacts}
            instances={instances}
            folderPath={folder || values.catalog?.value?.directory}
            onChooseFolder={() => void catalog.chooseModelDirectory()}
            busy={blocked}
            tr={tr}
          />
          <LocalCheckpoints
            catalog={catalog}
            capabilities={{ files: true, settings: true, modelDeletion: true, companions: true }}
            companionMode="both"
          />
        </>
      )}
      <ModelDirectoryDialog
        catalog={catalog}
        showNativeOpen={false}
        registerModelFile={filesMode ? undefined : (file) => register(file)}
        registering={blocked}
      />
      <ModelSettingsDialogView
        key={selection ?? ''}
        catalog={catalog}
        disabled={blocked}
        loadReady={ready}
        onLoad={() => submit(true)}
        onSave={() => submit(false)}
        refreshRuntime={() => Promise.resolve(refresh())}
        connectionScope={() => {
          const revision = lifetime.current;
          return () => lifetime.current === revision;
        }}
        configureInstance={async (id, settings) => {
          const model = await actions.configure(id, {
            ...state.models.find((m) => m.id === id)?.settings,
            ...loadOptions(settings),
          });
          return model && instanceView(model);
        }}
        renderContext={renderContext}
        renderLoadContext={renderContext}
        dflash2={
          artifact && (
            <MtpAccelerationControls
              key={artifact.id}
              model={artifact}
              artifacts={artifacts}
              instance={activeInstanceFor(instances, selected?.id)}
              backend={runtime?.backend === 'unknown' ? undefined : runtime?.backend}
              serviceEnabled={runtime?.mtp_service_enabled}
              disabled={blocked}
              selection={draftSelection}
              downloadPending={downloadingDraft}
              tr={tr}
              onDownload={async () => {
                setDownloadingDraft(true);
                try {
                  const job = await api.downloadDraft(flashNextDraft);
                  if (job) {
                    setSelection(null);
                    refresh();
                    go('downloads', 'downloads');
                  }
                  return job;
                } finally {
                  setDownloadingDraft(false);
                }
              }}
              onChange={(value) => {
                setDraftSelection(value);
                setDraftChanged(true);
              }}
              onToggle={
                loaded
                  ? async (enabled) => {
                      const result = await actions.configure(selected.id, {
                        ...selected.settings,
                        draftEnabled: enabled,
                      });
                      if (result) refresh();
                      return result;
                    }
                  : undefined
              }
            />
          )
        }
      />
      {unload && (
        <ModelUnloadDialogView
          model={unload.name}
          force={force}
          onForceChange={setForce}
          disabled={blocked}
          pending={!!state.pending}
          onClose={() => {
            setUnload(null);
          }}
          triggerRef={trigger}
          tr={tr}
          onSubmit={async (event) => {
            event.preventDefault();
            if (await actions.unload(unload.id, force)) {
              setUnload(null);
              refresh();
            }
          }}
        />
      )}
      <ConfirmationDialog
        open={confirmReload}
        tr={tr}
        title={tr('应用模型设置', 'Apply model settings')}
        description={tr(
          '重载此模型以应用上下文和 KV 设置，当前会话 KV 将被释放。',
          'Reload this model to apply context and KV settings. Active session KV will be released.',
        )}
        confirmLabel={tr('应用并重载', 'Apply and reload')}
        disabled={blocked || (selected?.activeRequests ?? 0) > 0}
        onCancel={() => {
          setConfirmReload(false);
        }}
        onConfirm={async () => {
          setConfirmReload(false);
          await submit(false);
        }}
      />
    </>
  );
}
