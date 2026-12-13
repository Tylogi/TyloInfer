import { FormEvent, useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router';
import { modelsApi } from '../../shared/api/resources/models';
import { ApiError } from '../../shared/api/client';
import type { ModelArtifact, ModelDeletionPlan, ModelDirectoryList } from '@shared/types/api';
import type { ModelDraftSelection } from '@shared/types/catalog';
import { useRuntime } from '../../app/RuntimeProvider';
import { useConnectionScope } from '../../app/useConnectionScope';
import { useSettings } from '../settings/SettingsProvider';
import { errorMessage, formatNumber } from '@shared/formatters';
import { isStudio, selectLocalModelDirectory } from '../../studio';
import { runtimeModelNames } from '@shared/features/runtime/modelSelection';
import { STUDIO_PATHS, labPath } from '../../navigation';
import { toast } from '../../stores/toastStore';
import { useJobStore } from '../../stores/jobStore';
import { readModelDirectory, saveModelDirectory } from './modelDirectoryPreference';
import { readLoadContext, saveLoadContext, type LoadContextDefaults } from './loadContextDefaults';

type LoadPreferences = { context: LoadContextDefaults; pinned: boolean; deviceIds: string[]; idleTtl: number | null; draft?: ModelDraftSelection };
const defaultPreferences = (name: string): LoadPreferences => ({ context: readLoadContext(name), pinned: false, deviceIds: [], idleTtl: null });

export function useModelCatalog() {
  const {
    runtime,
    models,
    instances,
    studio,
    setSelectedModel,
    refreshRuntime,
    ready,
    connectionRevision,
  } = useRuntime();
  const connectionScope = useConnectionScope();
  const jobs = useJobStore((state) => state.jobs);
  const { tr } = useSettings();
  const navigate = useNavigate();
  const [artifacts, setArtifacts] = useState<ModelArtifact[]>([]);
  const artifactRequest = useRef(0);
  const [busy, setBusy] = useState(false);
  const [modelDeletion, setModelDeletion] = useState<ModelDeletionPlan | null>(null);
  const deletionTriggerRef = useRef<HTMLElement | null>(null);
  const observedActiveLoadJobIds = useRef(new Set<string>());
  const reportedFailedJobIds = useRef(new Set<string>());
  const reportError = (cause: unknown) => {
    toast.error(errorMessage(cause, tr));
  };
  const [modelFilter, setModelFilter] = useState('');
  const [settingsModel, setSettingsModel] = useState<string | null>(null);
  const [loadPreferences, setLoadPreferences] = useState<Record<string, LoadPreferences>>({});
  const modelSettingsTriggerRef = useRef<HTMLElement | null>(null);
  const preferences = settingsModel ? loadPreferences[settingsModel] ?? defaultPreferences(settingsModel) : defaultPreferences('');
  const { pinned: loadPinned, deviceIds: loadDeviceIds, idleTtl: loadIdleTtl, context: loadContext } = preferences;
  const selectedArtifact = artifacts.find(model => model.name === settingsModel);
  const loadDraftSelection = preferences.draft ?? { mtpId: selectedArtifact?.native_mtp_draft ?? null, draftId: selectedArtifact?.dflash2_draft ?? null,
    enabled: Boolean(selectedArtifact?.dflash2_draft) || selectedArtifact?.native_mtp_loading !== false };
  const loadContextForModel = (name: string) => loadPreferences[name]?.context ?? readLoadContext(name);
  function changePreferences(change: Partial<LoadPreferences>) {
    if (settingsModel) setLoadPreferences(current => ({ ...current, [settingsModel]: { ...current[settingsModel] ?? defaultPreferences(settingsModel), ...change } }));
  }
  const setLoadPinned = (pinned: boolean) => changePreferences({ pinned });
  const setLoadDeviceIds = (deviceIds: string[]) => changePreferences({ deviceIds });
  const setLoadIdleTtl = (idleTtl: number | null) => changePreferences({ idleTtl });
  const setLoadDraftSelection = (draft: ModelDraftSelection) => changePreferences({ draft });
  function setLoadContext(value: LoadContextDefaults) {
    changePreferences({ context: value });
    if (settingsModel) saveLoadContext(value, settingsModel);
  }
  function openModelSettings(name: string) {
    modelSettingsTriggerRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setSettingsModel(name);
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
  const availableModelNames = runtimeModelNames(models, instances);
  const openStudioPage = (_view: string, page: 'models') =>
    navigate(labPath(page));
  const artifactRevision = jobs.map((job) => job.id + ':' + job.status).join(',');
  function setModelBrowserOpen(open: boolean) {
    if (!open) {
      directoryRequest.current += 1;
      if (modelBrowserLoading) { setBusy(false); setModelBrowserLoading(false); }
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
    setArtifacts([]);
    updateModelBrowserOpen(false);
    setBusy(false);
    setModelDeletion(null);
    setSettingsModel(null);
    setLoadPreferences({});
  }, [connectionRevision]);
  useEffect(() => {
    if (!ready) return;
    let disposed = false;
    let polling = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    async function update() {
      if (disposed || polling) return;
      clearTimeout(timer);
      polling = true;
      try {
        if (!document.hidden) await refreshRuntime(true);
      } finally {
        polling = false;
        if (!disposed) timer = setTimeout(() => void update(), 5000);
      }
    }
    function visible() { if (!document.hidden) void update(); }
    document.addEventListener('visibilitychange', visible);
    void update();
    return () => { disposed = true; clearTimeout(timer); document.removeEventListener('visibilitychange', visible); };
  }, [ready, connectionRevision, refreshRuntime]);
  useEffect(() => {
    if (!ready) return;
    let active = true;
    let polling = false;
    let reported = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    async function update() {
      if (!active || polling) return;
      clearTimeout(timer);
      if (document.hidden) return;
      polling = true;
      const request = ++artifactRequest.current;
      try {
        const items = await modelsApi.modelArtifacts(true, true);
        if (active && request === artifactRequest.current) { setArtifacts(items); reported = false; }
      } catch (cause) {
        if (active && request === artifactRequest.current && !reported) { reportError(cause); reported = true; }
      } finally {
        polling = false;
        if (active) timer = setTimeout(() => void update(), 5000);
      }
    }
    function visible() { if (!document.hidden) void update(); }
    document.addEventListener('visibilitychange', visible);
    window.addEventListener('focus', visible);
    void update();
    return () => {
      active = false;
      clearTimeout(timer);
      document.removeEventListener('visibilitychange', visible);
      window.removeEventListener('focus', visible);
    };
  }, [ready, connectionRevision, artifactRevision]);
  useEffect(() => {
    for (const job of jobs) {
      if (job.kind !== 'model.load') continue;
      if (job.status === 'queued' || job.status === 'running' || job.status === 'cancelling') {
        observedActiveLoadJobIds.current.add(job.id);
        continue;
      }
      if (job.status === 'failed' && !job.error?.message) continue;
      const wasActive = observedActiveLoadJobIds.current.delete(job.id);
      if (wasActive && (job.status === 'failed' || job.status === 'interrupted') && !reportedFailedJobIds.current.has(job.id)) {
        reportedFailedJobIds.current.add(job.id);
        toast.error(job.status === 'interrupted'
          ? tr('模型加载已中断，请重新加载。', 'Model loading was interrupted. Please load the model again.')
          : errorMessage(new ApiError(400, { error: job.error! }), tr));
      }
    }
  }, [jobs]);
  const filteredInstances = instances;
  const filteredArtifacts = useMemo(
    () =>
      artifacts.filter((item) =>
        item.name.toLowerCase().includes(modelFilter.trim().toLowerCase()),
      ),
    [artifacts, modelFilter],
  );
  async function loadArtifact(name: string, companions?: string[], draftId?: string, mtpId?: string | null) {
    const current = connectionScope();
    if (busy) return;
    setBusy(true);
    try {
      const artifact = artifacts.find(item => item.name === name);
      if (!artifact) throw new Error(tr('无法找到模型文件。', 'The model artifact is unavailable.'));
      if (artifact.asset_kind && artifact.asset_kind !== 'model') {
        throw new Error(tr('配套资产不能单独作为模型加载。', 'Companion assets cannot be loaded as standalone models.'));
      }
      const options = loadPreferences[name] ?? defaultPreferences(name);
      await requestLoad(artifact, options, companions, draftId, mtpId);
      if (!current()) return;
      navigate(STUDIO_PATHS.models);
      await refreshRuntime(false);
      if (!current()) return;
      setSelectedModel(name);
    } catch (cause) {
      if (current()) reportError(cause);
    } finally {
      if (current()) setBusy(false);
    }
  }

  function loadPolicy(artifact: ModelArtifact, options: LoadPreferences, companions?: string[], draftId?: string, mtpId?: string | null) {
    const { context } = options;
    return {
      ...(artifact.structured_decisions ? { jev_weights: context.jev_weights, jev_priority: context.jev_priority } : {}),
      pin: options.pinned, device_ids: options.deviceIds, idle_ttl_seconds: options.idleTtl,
      ...(!context.automatic ? { context_management: context } : {}),
      ...(context.continuous_batching !== undefined ? { continuous_batching: context.continuous_batching } : {}),
      ...(context.kv_allocation ? { kv_allocation: context.kv_allocation } : {}),
      ...(context.yarn_enabled !== undefined ? { yarn_enabled: context.yarn_enabled } : {}),
      ...(companions?.length ? { gguf_companions: companions } : {}),
      ...(options.draft ? { mtp_artifact_id: options.draft.enabled === false ? null : options.draft.mtpId,
        dflash2_artifact_id: options.draft.enabled === false ? null : options.draft.draftId,
        mtp_enabled: options.draft.enabled !== false, load_native_mtp: options.draft.enabled !== false && !options.draft.draftId } : {}),
      ...(draftId ? { dflash2_artifact_id: draftId, mtp_artifact_id: null } : {}),
      ...(mtpId !== undefined ? { mtp_artifact_id: mtpId, dflash2_artifact_id: null } : {}),
    };
  }
  function requestLoad(artifact: ModelArtifact, options: LoadPreferences, companions?: string[], draftId?: string, mtpId?: string | null) {
    return modelsApi.loadModel(artifact.id, options.context.context_size, 'auto', loadPolicy(artifact, options, companions, draftId, mtpId));
  }
  async function saveModelSettings() {
    if (busy || !settingsModel) return;
    const current = connectionScope();
    const artifact = artifacts.find(item => item.name === settingsModel);
    if (!artifact) return;
    const options = loadPreferences[settingsModel] ?? defaultPreferences(settingsModel);
    setBusy(true);
    try {
      await modelsApi.saveModelSettings(artifact.id, options.context.context_size, loadPolicy(artifact, options));
      if (current()) { setSettingsModel(null); await refreshRuntime(false); }
    } catch (cause) { if (current()) reportError(cause); }
    finally { if (current()) setBusy(false); }
  }

  async function finishModelRegistration(names: string[], current: () => boolean) {
    if (!current()) return;
    const request = ++artifactRequest.current;
    const nextArtifacts = await modelsApi.modelArtifacts(true, true);
    if (!current()) return;
    if (request === artifactRequest.current) setArtifacts(nextArtifacts);
    const selected = nextArtifacts.filter((item) => names.includes(item.name));
    const registered = selected.filter(item => !item.asset_kind || item.asset_kind === 'model');
    if (!selected.length) {
      throw new Error(
        tr(
          '所选目录中的模型没有出现在模型目录中。',
          'Models from the selected folder were not registered in the catalog.',
        ),
      );
    }
    if (registered.length === 1) {
      const artifact = registered[0];
      if (!artifact.loadable) {
        throw new Error(
          artifact.error ||
            tr(
              '所选模型不完整或无法加载。',
              'The selected model is incomplete or cannot be loaded.',
            ),
        );
      }
      const loaded =
        instances.some((item) => item.model === artifact.name && item.state !== 'failed') ||
        runtime?.model === artifact.name;
      if (!loaded && !artifact.gguf_companion_required) {
        const options = loadPreferences[artifact.name] ?? defaultPreferences(artifact.name);
        await requestLoad(artifact, options);
        if (!current()) return;
      }
    }
    setModelBrowserOpen(false);
    navigate(STUDIO_PATHS.models);
    await refreshRuntime(false);
    if (!current()) return;
    if (registered.length === 1 && !registered[0].gguf_companion_required) setSelectedModel(registered[0].name);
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
        setModelBrowser(previousBrowser); setModelDirectoryPath(previousPath);
        setModelBrowserError(errorMessage(cause, tr));
      }
    } finally {
      if (current() && request === directoryRequest.current) { setBusy(false); setModelBrowserLoading(false); }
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
    modelBrowserTriggerRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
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
      await finishModelRegistration(registered.map((item) => item.name), current);
    } catch (cause) {
      if (current()) reportError(cause);
    } finally {
      if (current()) setBusy(false);
    }
  }

  async function openCurrentDirectory() {
    const current = connectionScope();
    if (busy || !modelBrowser?.current_id || !(modelBrowser.can_open_directory ?? modelBrowser.can_open_in_finder)) return;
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
    deletionTriggerRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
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
    ++artifactRequest.current;
    try {
      await modelsApi.deleteModel(plan.model_id, plan.token);
      if (!current()) return;
      ++artifactRequest.current;
      setArtifacts(items => items.filter(item => item.id !== plan.model_id));
      setModelDeletion(null);
      const request = ++artifactRequest.current;
      const next = await modelsApi.modelArtifacts(true, true);
      if (current() && request === artifactRequest.current) setArtifacts(next);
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
      navigate(STUDIO_PATHS.models);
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
    ready,
    instances,
    availableModelNames,
    modelFilter,
    setModelFilter,
    filteredInstances,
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
