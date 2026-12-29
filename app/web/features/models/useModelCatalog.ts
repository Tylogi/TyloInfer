import {
  type FormEvent,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { useNavigate } from 'react-router';
import { activeInstanceFor } from '@ui/features/models/ModelLoadProgress';
import { nativeLoadPolicy } from '@contracts/format/native';
import { modelsApi } from '../../api/models';
import { operationList } from '../../api/operations';
import { invalidateNativeState } from '../../api/state';
import { ApiError } from '../../api/client';
import type { ModelArtifact, ModelDeletionPlan, ModelDirectoryList } from '@contracts/api';
import type { ModelDraftSelection } from '@contracts/api/load';
import { useRuntime } from '../../app/RuntimeProvider';
import { useConnectionScope } from '../../app/useConnectionScope';
import { useSettings } from '../settings/SettingsProvider';
import { errorMessage } from '@contracts/format/numbers';
import { isStudio, selectLocalModelDirectory } from '../../platform/studio';
import { STUDIO_PATHS, labPath } from '../../navigation';
import { toast } from '../../stores/toastStore';
import { useJobStore } from '../../stores/jobStore';
import { readModelDirectory, saveModelDirectory } from './modelDirectoryPreference';
import {
  readLoadContext,
  readStoredLoadContext,
  saveLoadContext,
  type LoadContextDefaults,
} from './loadContextDefaults';

interface LoadPreferences {
  context: LoadContextDefaults;
  pinned: boolean;
  deviceIds: string[];
  idleTtl: number | null;
  draft?: ModelDraftSelection;
}
const defaultPreferences = (model?: ModelArtifact): LoadPreferences => ({
  context: readLoadContext(model?.id, model?.name),
  pinned: false,
  deviceIds: [],
  idleTtl: null,
});

export function useModelCatalog() {
  const {
    runtime,
    instances,
    studio,
    setSelectedModel,
    refreshRuntime,
    addJob,
    ready,
    connectionRevision,
  } = useRuntime();
  const connectionScope = useConnectionScope();
  const jobs = useJobStore((state) => state.jobs);
  const { tr } = useSettings();
  const translate = useRef(tr);
  useEffect(() => {
    translate.current = tr;
  }, [tr]);
  const navigate = useNavigate();
  const [listing, setListing] = useState<{ artifacts?: ModelArtifact[]; error?: string }>({});
  const artifacts = useMemo(() => listing.artifacts ?? [], [listing.artifacts]);
  const artifactRequest = useRef(0);
  const invalidateArtifactRequest = useCallback(() => {
    ++artifactRequest.current;
  }, []);
  const [busy, setBusy] = useState(false);
  const [pendingLoadId, setPendingLoadId] = useState<string | null>(null);
  const [modelDeletion, setModelDeletion] = useState<ModelDeletionPlan | null>(null);
  const deletionTriggerRef = useRef<HTMLElement | null>(null);
  const [finishingLoads, setFinishingLoads] = useState(new Map<string, string>());
  const observedActiveLoadJobIds = useRef(new Set<string>());
  const reportedFailedJobIds = useRef(new Set<string>());
  const reportError = useCallback(
    (cause: unknown) => {
      toast.error(errorMessage(cause, translate.current));
    },
    [translate],
  );
  const [modelFilter, setModelFilter] = useState('');
  const [settingsModel, setSettingsModel] = useState<string | null>(null);
  const [loadPreferences, setLoadPreferences] = useState<Record<string, LoadPreferences>>({});
  const modelSettingsTriggerRef = useRef<HTMLElement | null>(null);
  const selectedArtifact = artifacts.find((model) => model.id === settingsModel);
  const preferences =
    (settingsModel && loadPreferences[settingsModel]) || defaultPreferences(selectedArtifact);
  const {
    pinned: loadPinned,
    deviceIds: loadDeviceIds,
    idleTtl: loadIdleTtl,
    context: loadContext,
  } = preferences;
  const loadDraftSelection = preferences.draft ?? {
    mtpId: selectedArtifact?.native_mtp_draft ?? null,
    draftId: selectedArtifact?.dflash2_draft ?? null,
    enabled:
      Boolean(selectedArtifact?.dflash2_draft) || selectedArtifact?.native_mtp_loading !== false,
  };
  const loadContextForModel = (model: ModelArtifact) =>
    loadPreferences[model.id]?.context ?? readLoadContext(model.id, model.name);
  function changePreferences(change: Partial<LoadPreferences>) {
    if (settingsModel)
      setLoadPreferences((current) => ({
        ...current,
        [settingsModel]: {
          ...(current[settingsModel] ?? defaultPreferences(selectedArtifact)),
          ...change,
        },
      }));
  }
  const setLoadPinned = (pinned: boolean) => {
    changePreferences({ pinned });
  };
  const setLoadDeviceIds = (deviceIds: string[]) => {
    changePreferences({ deviceIds });
  };
  const setLoadIdleTtl = (idleTtl: number | null) => {
    changePreferences({ idleTtl });
  };
  const setLoadDraftSelection = (draft: ModelDraftSelection) => {
    changePreferences({ draft });
  };
  function setLoadContext(value: LoadContextDefaults) {
    changePreferences({ context: value });
    if (settingsModel) saveLoadContext(value, settingsModel);
  }
  function openModelSettings(id: string) {
    modelSettingsTriggerRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setSettingsModel(id);
  }
  const [modelBrowser, setModelBrowser] = useState<ModelDirectoryList | null>(null);
  const [modelBrowserOpen, updateModelBrowserOpen] = useState(false);
  const [modelFolderPath, setModelFolderPath] = useState(readModelDirectory);
  const [modelBrowserError, setModelBrowserError] = useState('');
  const [modelBrowserLoading, setModelBrowserLoading] = useState(false);
  const directoryRequest = useRef(0);
  const [modelFilesMode, setModelFilesMode] = useState(false);
  const [modelDirectoryPath, setModelDirectoryPath] = useState(readModelDirectory);
  const modelBrowserTriggerRef = useRef<HTMLElement | null>(null);
  const canUseNativeModelPicker = isStudio() && studio?.config.mode !== 'remote';
  const openStudioPage = (_view: string, page: 'models') => void navigate(labPath(page));
  function setModelBrowserOpen(open: boolean) {
    if (!open) {
      directoryRequest.current += 1;
      if (modelBrowserLoading) {
        setBusy(false);
        setModelBrowserLoading(false);
      }
    }
    updateModelBrowserOpen(open);
  }
  function rememberModelDirectory(path: string) {
    saveModelDirectory(path);
    setModelFolderPath(path);
  }
  useEffect(() => {
    directoryRequest.current += 1;
    const path = readModelDirectory();
    setModelFolderPath(path);
    setModelDirectoryPath(path);
    setModelBrowser(null);
    setModelBrowserError('');
    setModelBrowserLoading(false);
    setListing({});
    setPendingLoadId(null);
    updateModelBrowserOpen(false);
    setBusy(false);
    setModelDeletion(null);
    setSettingsModel(null);
    setLoadPreferences({});
  }, [connectionRevision]);
  const readArtifacts = useCallback(
    async (refresh = false) => {
      const current = connectionScope();
      const request = ++artifactRequest.current;
      try {
        const items = await modelsApi.modelArtifacts(refresh, true);
        if (!current() || request !== artifactRequest.current) return;
        setListing({ artifacts: items });
        return items;
      } catch (cause) {
        if (!current() || request !== artifactRequest.current) return;
        setListing((previous) => ({ ...previous, error: errorMessage(cause, translate.current) }));
      }
    },
    [connectionScope, translate],
  );
  useEffect(() => {
    if (!ready) return;
    void refreshRuntime(true);
    void readArtifacts();
    return () => {
      invalidateArtifactRequest();
    };
  }, [ready, connectionRevision, invalidateArtifactRequest, readArtifacts, refreshRuntime]);
  useLayoutEffect(() => {
    observedActiveLoadJobIds.current.clear();
    setFinishingLoads(new Map());
  }, [connectionRevision]);
  useLayoutEffect(() => {
    setFinishingLoads((pending) => {
      const ids = instances
        .filter((item) => item.state !== 'failed')
        .map((item) => item.artifact_id ?? item.id);
      if (!ids.some((id) => pending.has(id))) return pending;
      const next = new Map(pending);
      for (const id of ids) next.delete(id);
      return next;
    });
  }, [instances]);
  useLayoutEffect(() => {
    for (const job of jobs) {
      if (job.kind !== 'model.load') continue;
      if (job.status === 'queued' || job.status === 'running' || job.status === 'cancelling') {
        observedActiveLoadJobIds.current.add(job.id);
        continue;
      }
      if (job.status === 'failed' && !job.error?.message) continue;
      const wasActive = observedActiveLoadJobIds.current.delete(job.id);
      const id = job.payload.model_id;
      if (
        wasActive &&
        job.status === 'succeeded' &&
        typeof id === 'string' &&
        !activeInstanceFor(instances, id)
      ) {
        const current = connectionScope();
        setFinishingLoads((previous) => new Map(previous).set(id, job.id));
        void refreshRuntime()
          .catch((cause) => {
            if (current()) reportError(cause);
          })
          .finally(() => {
            if (current())
              setFinishingLoads((previous) => {
                if (previous.get(id) !== job.id) return previous;
                const next = new Map(previous);
                next.delete(id);
                return next;
              });
          });
      }
      if (
        wasActive &&
        (job.status === 'failed' || job.status === 'interrupted') &&
        !reportedFailedJobIds.current.has(job.id)
      ) {
        reportedFailedJobIds.current.add(job.id);
        toast.error(
          job.status === 'interrupted'
            ? translate.current(
                '模型加载已中断，请重新加载。',
                'Model loading was interrupted. Please load the model again.',
              )
            : errorMessage(new ApiError(400, { error: job.error! }), translate.current),
        );
      }
    }
  }, [jobs, instances, refreshRuntime, connectionScope, reportError, translate]);
  const filteredArtifacts = useMemo(
    () =>
      artifacts.filter((item) =>
        item.name.toLowerCase().includes(modelFilter.trim().toLowerCase()),
      ),
    [artifacts, modelFilter],
  );
  async function loadArtifact(
    id: string,
    companions?: string[],
    draftId?: string,
    mtpId?: string | null,
  ) {
    const current = connectionScope();
    if (busy) return;
    setBusy(true);
    try {
      const artifact = artifacts.find((item) => item.id === id);
      if (!artifact)
        throw new Error(tr('无法找到模型文件。', 'The model artifact is unavailable.'));
      if (artifact.asset_kind && artifact.asset_kind !== 'model') {
        throw new Error(
          tr(
            '配套资产不能单独作为模型加载。',
            'Companion assets cannot be loaded as standalone models.',
          ),
        );
      }
      await requestLoad(artifact, current, companions, draftId, mtpId);
    } catch (cause) {
      if (current()) reportError(cause);
    } finally {
      if (current()) setBusy(false);
    }
  }

  function loadPolicy(
    artifact: ModelArtifact,
    options: LoadPreferences | undefined,
    context = options?.context,
    companions?: string[],
    draftId?: string,
    mtpId?: string | null,
  ) {
    return {
      ...(context && nativeLoadPolicy(context, artifact.structured_decisions)),
      ...(options && {
        pin: options.pinned,
        device_ids: options.deviceIds,
        idle_ttl_seconds: options.idleTtl,
      }),
      ...(companions?.length ? { gguf_companions: companions } : {}),
      ...(options?.draft
        ? {
            mtp_artifact_id: options.draft.enabled === false ? null : options.draft.mtpId,
            dflash2_artifact_id: options.draft.enabled === false ? null : options.draft.draftId,
            mtp_enabled: options.draft.enabled !== false,
            load_native_mtp: options.draft.enabled !== false && !options.draft.draftId,
          }
        : {}),
      ...(draftId ? { dflash2_artifact_id: draftId, mtp_artifact_id: null } : {}),
      ...(mtpId !== undefined ? { mtp_artifact_id: mtpId, dflash2_artifact_id: null } : {}),
    };
  }
  async function requestLoad(
    artifact: ModelArtifact,
    current: () => boolean,
    companions?: string[],
    draftId?: string,
    mtpId?: string | null,
  ) {
    const options =
      loadPreferences[artifact.id] ?? (settingsModel === artifact.id ? preferences : undefined);
    const context = options?.context ?? readStoredLoadContext(artifact.id, artifact.name);
    setPendingLoadId(artifact.id);
    try {
      const { operation_id } = await modelsApi.loadModel(
        artifact.id,
        context?.context_size,
        'auto',
        loadPolicy(artifact, options, context, companions, draftId, mtpId),
      );
      if (!current()) return;
      const job = operationList().find((item) => item.id === operation_id);
      if (job) addJob(job);
      setModelBrowserOpen(false);
      void navigate(STUDIO_PATHS.models);
      await refreshRuntime(false);
      if (current()) setSelectedModel(artifact.name);
    } finally {
      if (current()) setPendingLoadId(null);
    }
  }
  async function saveModelSettings() {
    if (busy || !settingsModel) return;
    const current = connectionScope();
    const artifact = selectedArtifact;
    if (!artifact) return;
    const options = preferences;
    setBusy(true);
    try {
      await modelsApi.saveModelSettings(
        artifact.id,
        options.context.context_size,
        loadPolicy(artifact, options),
      );
      if (current()) {
        setSettingsModel(null);
        await Promise.all([readArtifacts(), refreshRuntime(false)]);
      }
    } catch (cause) {
      if (current()) reportError(cause);
    } finally {
      if (current()) setBusy(false);
    }
  }

  async function finishModelRegistration(names: string[], current: () => boolean) {
    if (!current()) return;
    invalidateNativeState();
    const nextArtifacts = await readArtifacts();
    if (!current() || !nextArtifacts) return;
    const selected = nextArtifacts.filter((item) => names.includes(item.name));
    const registered = selected.filter((item) => !item.asset_kind || item.asset_kind === 'model');
    if (!selected.length) {
      throw new Error(
        tr(
          '所选目录中的模型没有出现在模型目录中。',
          'Models from the selected folder were not registered in the catalog.',
        ),
      );
    }
    const artifact = registered.length === 1 ? registered[0] : undefined;
    if (artifact) {
      if (!artifact.loadable) {
        throw new Error(
          artifact.error ||
            tr(
              '所选模型不完整或无法加载。',
              'The selected model is incomplete or cannot be loaded.',
            ),
        );
      }
      const loaded = instances.some(
        (item) => (item.artifact_id ?? item.id) === artifact.id && item.state !== 'failed',
      );
      if (!loaded && !artifact.gguf_companion_required) {
        return requestLoad(artifact, current);
      }
    }
    setModelBrowserOpen(false);
    void navigate(STUDIO_PATHS.models);
    await refreshRuntime(false);
    if (!current()) return;
    if (artifact && !artifact.gguf_companion_required) setSelectedModel(artifact.name);
  }

  async function openModelDirectory(directoryId?: string | null, path?: string | null) {
    const current = connectionScope();
    if (busy) return;
    const previousBrowser = modelBrowser;
    const previousPath = modelBrowser?.current_path || modelFolderPath || '/';
    const request = ++directoryRequest.current;
    setModelBrowserError('');
    setModelBrowser(null);
    if (path != null) setModelDirectoryPath(path);
    setModelBrowserOpen(true);
    setModelBrowserLoading(true);
    setBusy(true);
    try {
      const listing = await modelsApi.modelDirectories(directoryId, path);
      if (!current() || request !== directoryRequest.current) return;
      setModelBrowser(listing);
      setModelDirectoryPath(listing.current_path ?? '');
    } catch (cause) {
      if (current() && request === directoryRequest.current) {
        setModelBrowser(previousBrowser);
        setModelDirectoryPath(previousPath);
        setModelBrowserError(errorMessage(cause, tr));
      }
    } finally {
      if (current() && request === directoryRequest.current) {
        setBusy(false);
        setModelBrowserLoading(false);
      }
    }
  }

  async function jumpToModelDirectory(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const path = modelDirectoryPath.trim();
    if (!path) return;
    await openModelDirectory(null, path);
  }

  async function chooseModelDirectory() {
    const current = connectionScope();
    if (busy) return;
    setModelFilesMode(false);
    modelBrowserTriggerRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    if (!canUseNativeModelPicker) {
      await openModelDirectory(null, modelFolderPath);
      return;
    }
    setBusy(true);
    try {
      const selected = await selectLocalModelDirectory(modelFolderPath);
      if (!current()) return;
      if (selected) {
        rememberModelDirectory(selected.path);
        await finishModelRegistration(selected.names, current);
      }
    } catch (cause) {
      if (current()) reportError(cause);
    } finally {
      if (current()) setBusy(false);
    }
  }

  async function openModelFiles(modelId: string) {
    const current = connectionScope();
    if (busy) return;
    modelBrowserTriggerRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const request = ++directoryRequest.current;
    setBusy(true);
    try {
      const listing = await modelsApi.modelArtifactDirectory(modelId);
      if (!current() || request !== directoryRequest.current) return;
      setModelBrowser(listing);
      setModelBrowserError('');
      setModelDirectoryPath(listing.current_path ?? '');
      setModelFilesMode(true);
      setModelBrowserOpen(true);
    } catch (cause) {
      if (current() && request === directoryRequest.current) reportError(cause);
    } finally {
      if (current() && request === directoryRequest.current) setBusy(false);
    }
  }

  async function registerCurrentModelDirectory() {
    const current = connectionScope();
    if (busy || !modelBrowser?.current_id) return;
    setBusy(true);
    try {
      const registered = await modelsApi.registerModelDirectory(modelBrowser.current_id);
      if (!current()) return;
      if (modelBrowser.current_path) rememberModelDirectory(modelBrowser.current_path);
      await finishModelRegistration(
        registered.map((item) => item.name),
        current,
      );
    } catch (cause) {
      if (current()) reportError(cause);
    } finally {
      if (current()) setBusy(false);
    }
  }

  async function openCurrentDirectory() {
    const current = connectionScope();
    if (
      busy ||
      !modelBrowser?.current_id ||
      !(modelBrowser.can_open_directory ?? modelBrowser.can_open_in_finder)
    )
      return;
    setBusy(true);
    try {
      await modelsApi.openModelDirectory(modelBrowser.current_id);
    } catch (cause) {
      if (current()) reportError(cause);
    } finally {
      if (current()) setBusy(false);
    }
  }

  async function prepareModelDeletion(modelId: string) {
    const current = connectionScope();
    if (busy) return;
    deletionTriggerRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setBusy(true);
    try {
      const plan = await modelsApi.modelDeletionPlan(modelId);
      if (current()) setModelDeletion(plan);
    } catch (cause) {
      if (current()) reportError(cause);
    } finally {
      if (current()) setBusy(false);
    }
  }

  function cancelModelDeletion() {
    if (!busy) setModelDeletion(null);
  }

  async function confirmModelDeletion() {
    const current = connectionScope();
    if (busy || !modelDeletion) return;
    const plan = modelDeletion;
    setBusy(true);
    try {
      await modelsApi.deleteModel(plan.model_id, plan.token);
      if (!current()) return;
      setListing({ artifacts: artifacts.filter((item) => item.id !== plan.model_id) });
      setModelDeletion(null);
      await readArtifacts();
    } catch (cause) {
      if (current()) reportError(cause);
    } finally {
      if (current()) setBusy(false);
    }
  }

  async function unloadInstance(id: string, force = false) {
    const current = connectionScope();
    if (busy) return false;
    setBusy(true);
    try {
      await modelsApi.unloadModel(id, force);
      if (!current()) return false;
      void navigate(STUDIO_PATHS.models);
      await refreshRuntime(false);
      return true;
    } catch (cause) {
      if (current()) reportError(cause);
      return false;
    } finally {
      if (current()) setBusy(false);
    }
  }

  return {
    connectionRevision,
    runtime,
    artifacts,
    busy,
    pendingLoadId,
    finishingLoads,
    catalogReady: listing.artifacts !== undefined,
    catalogError: listing.error,
    refreshCatalog: async () => {
      if (!ready || busy) return;
      const current = connectionScope();
      setBusy(true);
      try {
        if ((await readArtifacts(true)) && current()) await refreshRuntime(false);
      } finally {
        if (current()) setBusy(false);
      }
    },
    instances,
    modelFilter,
    setModelFilter,
    filteredArtifacts,
    loadPinned,
    loadContext,
    loadContextForModel,
    loadDraftSelection,
    setLoadDraftSelection,
    saveModelSettings,
    setLoadContext,
    loadDeviceIds,
    setLoadDeviceIds,
    setLoadPinned,
    loadIdleTtl,
    setLoadIdleTtl,
    modelBrowser,
    modelBrowserOpen,
    modelFolderPath,
    modelBrowserError,
    modelBrowserLoading,
    modelFilesMode,
    setModelBrowserOpen,
    modelDirectoryPath,
    setModelDirectoryPath,
    modelBrowserTriggerRef,
    openStudioPage,
    chooseModelDirectory,
    jumpToModelDirectory,
    openModelDirectory,
    openModelFiles,
    openCurrentDirectory,
    registerCurrentModelDirectory,
    unloadInstance,
    loadArtifact,
    modelDeletion,
    deletionTriggerRef,
    prepareModelDeletion,
    cancelModelDeletion,
    confirmModelDeletion,
    settingsModel,
    setSettingsModel,
    openModelSettings,
    modelSettingsTriggerRef,
  };
}
