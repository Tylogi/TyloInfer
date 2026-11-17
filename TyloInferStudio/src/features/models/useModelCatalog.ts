import { FormEvent, useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router';
import { modelsApi } from '../../shared/api/resources/models';
import { ApiError } from '../../shared/api/client';
import type { ModelArtifact, ModelDeletionPlan, ModelDirectoryList } from '../../shared/api/types';
import { useRuntime } from '../../app/RuntimeProvider';
import { useConnectionScope } from '../../app/useConnectionScope';
import { useSettings } from '../settings/SettingsProvider';
import { errorMessage, formatNumber } from '../../app/formatters';
import { isStudio, selectLocalModelDirectory } from '../../studio';
import { runtimeModelNames } from '../runtime/modelSelection';
import { STUDIO_PATHS, labPath } from '../../navigation';
import { toast } from '../../stores/toastStore';
import { useJobStore } from '../../stores/jobStore';
import { readModelDirectory, saveModelDirectory } from './modelDirectoryPreference';
import { readLoadContext, saveLoadContext, type LoadContextDefaults } from './loadContextDefaults';

type LoadPreferences = { context: LoadContextDefaults; pinned: boolean; deviceIds: string[]; idleTtl: number | null };
const defaultPreferences = (name: string): LoadPreferences => ({ context: readLoadContext(name), pinned: false, deviceIds: [], idleTtl: null });

/** Manage model registration, artifact loads and per-model browser preferences. */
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
  const loadContextForModel = (name: string) => loadPreferences[name]?.context ?? readLoadContext(name);
  function changePreferences(change: Partial<LoadPreferences>) {
    if (settingsModel) setLoadPreferences(current => ({ ...current, [settingsModel]: { ...current[settingsModel] ?? defaultPreferences(settingsModel), ...change } }));
  }
  const setLoadPinned = (pinned: boolean) => changePreferences({ pinned });
  const setLoadDeviceIds = (deviceIds: string[]) => changePreferences({ deviceIds });
  const setLoadIdleTtl = (idleTtl: number | null) => changePreferences({ idleTtl });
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
        [item.name, item.dflash2_target].some(name => name?.toLowerCase().includes(modelFilter.trim().toLowerCase())),
      ),
    [artifacts, modelFilter],
  );
  /** Resolve the selected display name to a catalog ID and submit its explicit load preferences. */
  async function loadArtifact(name: string, companions?: string[], draft?: { id: string; instanceId?: string }) {
    const current = connectionScope();
    if (busy) return;
    setBusy(true);
    try {
      if (artifacts.some(item => item.name === name && item.asset_kind && item.asset_kind !== 'model')) {
        throw new Error(tr('配套资产不能单独作为模型加载。', 'Companion assets cannot be loaded as standalone models.'));
      }
      const options = loadPreferences[name] ?? defaultPreferences(name);
      const artifact = artifacts.find(item => item.name === name);
      if (!artifact) throw new Error(tr('模型已不在本地目录中，请刷新。', 'The model is no longer in the catalog. Refresh and try again.'));
      await modelsApi.loadModel(artifact.id, options.context.context_size, 'auto', {
        pin: options.pinned,
        ...(artifact.structured_decisions ? { jev_weights: options.context.jev_weights } : {}),
        device_ids: options.deviceIds,
        idle_ttl_seconds: options.idleTtl,
        context_management: options.context,
        ...(companions?.length ? { gguf_companions: companions } : {}),
        ...(draft ? { dflash2_artifact_id: draft.id, replace_instance_id: draft.instanceId } : {}),
      });
      if (!current()) return;
      navigate(STUDIO_PATHS.models);
      await refreshRuntime(false);
      if (!current()) return;
      setSelectedModel(name);
      setSettingsModel(null);
    } catch (cause) {
      if (current()) reportError(cause);
    } finally {
      if (current()) setBusy(false);
    }
  }

  /** Refresh registered artifacts and automatically load a single supported model by ID. */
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
          artifact.support_error || artifact.error ||
            tr(
              '所选模型不完整或无法加载。',
              'The selected model is incomplete or cannot be loaded.',
            ),
        );
      }
      const loaded = instances.some((item) => item.model === artifact.name && item.state !== 'failed');
      if (!loaded && !artifact.gguf_companion_required) {
        const options = loadPreferences[artifact.name] ?? defaultPreferences(artifact.name);
        await modelsApi.loadModel(artifact.id, options.context.context_size, 'auto', {
          pin: options.pinned,
          device_ids: options.deviceIds,
          idle_ttl_seconds: options.idleTtl,
          context_management: options.context,
        });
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

  async function unloadInstance(id: string) {
    const current = connectionScope();
    if (busy) return;
    setBusy(true);
    try {
      await modelsApi.unloadModel(id);
      if (!current()) return;
      navigate(STUDIO_PATHS.models);
      await refreshRuntime(false);
    } catch (cause) {
      if (current()) reportError(cause);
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
