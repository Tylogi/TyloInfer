import React, { useCallback, useEffect, useRef, useState } from 'react';
import { LocalCheckpoints } from '@shared/features/models/LocalCheckpoints';
import { LoadedModels } from '@shared/features/models/LoadedModels';
import { ModelLibrarySummary } from '@shared/features/models/ModelLibrarySummary';
import { ModelDirectoryDialog } from '@shared/features/models/ModelDirectoryDialog';
import { ModelSettingsDialogView } from '@shared/features/models/ModelSettingsDialogView';
import { ModelLoadContextView } from '@shared/features/models/ModelLoadContextView';
import { ModelLoadMemoryEstimateView } from '@shared/features/models/ModelLoadMemoryEstimateView';
import { ModelUnloadDialogView } from '@shared/features/models/ModelUnloadDialogView';
import { ModelLoadProgress } from '@shared/features/models/ModelLoadProgress';
import { MtpAccelerationControls, flashNextDraft } from '@shared/features/models/MtpAccelerationControls';
import { draftLoadOptions } from '@shared/features/models/draftSelection';
import { artifactView, loadOptions } from '@shared/views/nativeViews';
import { instanceView } from '@shared/views/runtimeViews';
import { loadContext } from './model-presentation.ts';
import { CoreError } from './page-kit.tsx';
import { ConfirmationDialog } from './shared-primitives';

export function ModelsContent({ state, actions, api, write, refresh, tr, directoryOpen, onDirectoryChange, values, go }) {
  const [query, setQuery] = useState(''); const [selection, setSelection] = useState(null);
  const [context, setContext] = useState(() => loadContext()); const [ready, setReady] = useState(true);
  const [pinned, setPinned] = useState(false); const [ttl, setTtl] = useState(null); const [devices, setDevices] = useState([]);
  const [draftSelection, setDraftSelection] = useState({ mtpId: null, draftId: null, enabled: true }); const [companions, setCompanions] = useState([]);
  const [draftChanged, setDraftChanged] = useState(false);
  const [downloadingDraft, setDownloadingDraft] = useState(false);
  const [confirmReload, setConfirmReload] = useState(false);
  const [unload, setUnload] = useState(null); const [force, setForce] = useState(false);
  const [deletion, setDeletion] = useState(null); const [error, setError] = useState(null);
  const [browser, setBrowser] = useState(null); const [path, setPath] = useState(''); const [folder, setFolder] = useState('');
  const [browsing, setBrowsing] = useState(false); const [browserError, setBrowserError] = useState(''); const [filesMode, setFilesMode] = useState(false);
  const trigger = useRef(null); const lifetime = useRef(0); const browseRevision = useRef(0);
  useEffect(() => () => { lifetime.current++; browseRevision.current++; }, []);
  const artifacts = values.catalog?.value?.data ?? state.models.filter(m => m.source === 'local').map(m => ({ ...artifactView(m), loadable: false }));
  const instances = values.instances?.value?.data ?? state.models.filter(m => !['unloaded', 'deleted'].includes(m.state)).map(instanceView);
  const runtime = values.status?.value;
  const blocked = Boolean(state.pending || state.uncertainty || write.busy || write.unknown);
  const selected = state.models.find(model => model.name === selection);
  const artifact = artifacts.find(model => model.name === selection);
  const loaded = selected?.state === 'loaded';
  const rememberTrigger = () => { trigger.current = document.activeElement; };
  function select(name, companionPaths = [], draftId) {
    const model = state.models.find(item => item.name === name); if (!model) return;
    rememberTrigger(); setError(null); setContext(loadContext(model.settings)); setReady(true);
    setPinned(model.settings.pinned ?? false); setTtl(model.settings.idleTimeoutSeconds || null); setDevices(model.settings.deviceIds ?? []);
    setCompanions(companionPaths.length ? companionPaths : model.settings.companionPaths ?? []);
    setDraftSelection({ draftId: draftId ?? model.settings.draftModelId ?? null, mtpId: draftId ? null : model.settings.mtpModelId ?? null,
      enabled: Boolean(draftId || model.settings.draftModelId) || model.settings.loadNativeMtp !== false }); setDraftChanged(Boolean(draftId)); setSelection(name);
  }
  async function browse(directory, model) {
    const revision = ++browseRevision.current; setBrowsing(true); setBrowserError('');
    try {
      const value = await (model ? api.modelDirectory(model) : api.directory(directory || undefined));
      if (revision === browseRevision.current) { setBrowser(value); setPath(value.current_path || ''); }
    } catch (cause) { if (revision === browseRevision.current) setBrowserError(cause.message); }
    finally { if (revision === browseRevision.current) setBrowsing(false); }
  }
  useEffect(() => { if (directoryOpen && !browser && !browsing) void browse(); }, [directoryOpen]);
  async function register(file) {
    const directory = browser?.current_path; if (!directory) return;
    const result = await write.run(() => file ? api.register(`${directory.replace(/[\\/]$/, '')}/${file}`) : api.discover(directory));
    if (result) { setFolder(directory); onDirectoryChange(false); refresh(); }
  }
  async function options() {
    const managed = { ...context, ssd_kv: context.automatic ? Boolean(artifact?.sparse_attention) : context.ssd_kv,
      kv_quantization: context.automatic ? { enabled: true, bits: 8, algorithm: 'turboquant' } : context.kv_quantization };
    const result = { ...selected.settings, qsaMode: undefined, ...loadOptions({ ...context,
      jev_weights: artifact?.structured_decisions ? context.jev_weights : undefined,
      jev_priority: artifact?.structured_decisions ? context.jev_priority : undefined,
      context_management: managed, pin: pinned, idle_ttl_seconds: pinned ? null : ttl, device_ids: devices,
      gguf_companions: companions }), ...(draftChanged ? draftLoadOptions(draftSelection) : {}) };
    if (context.context_size == null) result.contextSize = Math.min(artifact?.default_context_size ?? 32768, artifact?.context_capacity || Infinity);
    if (artifact?.qsa_cache_layout_version === 1 && result.kvPlacement !== 'vram' && result.kvAllocation !== 'dynamic') {
      if (!result.qsaMode || result.qsaMode === 'legacy') result.qsaMode = result.kvQuantizationBits === 4 ? 'tq4' : 'affine8';
      delete result.kvQuantizationBits;
    }
    if (result.companionPaths?.length) result.companionPaths = (await Promise.all(result.companionPaths.map(async path =>
      state.models.some(model => model.id === path) ? (await api.files(path)).files.map(file => file.path) : [path]))).flat();
    return result;
  }
  async function submit(load) {
    if (!selected || blocked || !ready) return;
    setError(null);
    try { const settings = await options(); const result = await (load ? actions.load(selected.id, settings) : actions.configure(selected.id, settings)); if (result) { if (!load) setSelection(null); refresh(); } }
    catch (cause) { setError(cause); }
  }
  const readProfile = useCallback((id, signal) => api.cacheProfile(id, signal), [api]);
  const catalog = {
    connectionRevision: 0, runtime, artifacts, busy: blocked, ready: !!values.catalog?.value, instances,
    availableModelNames: artifacts.filter(m => m.loadable).map(m => m.name), modelFilter: query, setModelFilter: setQuery,
    filteredArtifacts: artifacts.filter(m => m.name.toLowerCase().includes(query.toLowerCase())), filteredInstances: instances,
    loadPinned: pinned, setLoadPinned: setPinned, loadIdleTtl: ttl, setLoadIdleTtl: setTtl,
    loadContext: context, setLoadContext: setContext, loadContextForModel: name => loadContext(state.models.find(m => m.name === name)?.settings),
    loadDeviceIds: devices, setLoadDeviceIds: setDevices, settingsModel: selection, setSettingsModel: setSelection, modelSettingsTriggerRef: trigger,
    openModelSettings: select, loadArtifact: async (name, paths, draftId) => select(name, paths, draftId),
    unloadInstance: async id => { rememberTrigger(); setUnload(state.models.find(m => m.id === id)); setForce(false); },
    chooseModelDirectory: async () => { rememberTrigger(); setFilesMode(false); onDirectoryChange(true); await browse(); },
    openModelFiles: async id => { rememberTrigger(); setFilesMode(true); onDirectoryChange(true); await browse(undefined, id); },
    modelDeletion: deletion, deletionTriggerRef: trigger, cancelModelDeletion: () => setDeletion(null),
    prepareModelDeletion: async id => { rememberTrigger(); try { const value = await api.deletion(id); setDeletion({ model_id: id, name: artifacts.find(m => m.id === id)?.name, files: value.files.map(f => f.path), total_bytes: value.bytes, token: value.token }); } catch (cause) { setError(cause); } },
    confirmModelDeletion: async () => { if (deletion && await write.run(() => api.deleteModel(deletion.model_id, deletion.token))) { setDeletion(null); refresh(); } },
    modelBrowser: browser, modelBrowserOpen: directoryOpen, setModelBrowserOpen: open => { onDirectoryChange(open); if (!open) setFilesMode(false); },
    modelBrowserError: browserError, modelBrowserLoading: browsing, modelFilesMode: filesMode, modelBrowserTriggerRef: trigger,
    modelDirectoryPath: path, setModelDirectoryPath: setPath, modelFolderPath: folder,
    openModelDirectory: async id => browse(id), jumpToModelDirectory: async event => { event.preventDefault(); await browse(path); },
    registerCurrentModelDirectory: async () => register(), openCurrentDirectory: async () => {},
  };
  const renderContext = () => <>
    <ModelLoadContextView key={selection} value={context} onChange={setContext} disabled={blocked} models={artifact ? [artifact] : []}
      runtime={runtime} onReadyChange={setReady} renderEstimate={(value, valid, onSparseChange) =>
        <ModelLoadMemoryEstimateView models={artifact ? [artifact] : []} runtime={runtime} deviceIds={devices} value={value} valid={valid}
          disabled={blocked} readProfile={readProfile} onSparseChange={onSparseChange} />} />
    <ModelLoadProgress model={selection || ''} artifactId={selected?.id} />
    {loaded && <div className="model-settings-actions"><button disabled={blocked || !ready || selected.activeRequests > 0}
      onClick={() => setConfirmReload(true)}>{tr('应用并重载', 'Apply and reload')}</button></div>}
  </>;
  return <>
    {state.writeError && <CoreError error={state.writeError} floating />}{error && <CoreError error={error} floating />}
    {values.catalog?.error && <CoreError error={values.catalog.error} />}
    {state.uncertainty && <div role="alert"><p>{tr('请刷新并核实模型状态。', 'Refresh and verify the model state.')}</p><button disabled={!state.uncertainty.reviewed || state.loading} onClick={actions.acknowledge}>{tr('已核实状态', 'I verified the state')}</button></div>}
    <ModelLibrarySummary artifacts={artifacts} instances={instances} folderPath={folder || values.catalog?.value?.directory} onChooseFolder={() => void catalog.chooseModelDirectory()} busy={blocked} tr={tr} />
    <LocalCheckpoints catalog={catalog} capabilities={{ files: true, settings: true, modelDeletion: true, companions: true }} companionMode="both" />
    {instances.some(instance => !artifacts.some(item => item.name === instance.model)) && <LoadedModels catalog={catalog} unlistedOnly />}
    <ModelDirectoryDialog catalog={catalog} showNativeOpen={false} registerModelFile={filesMode ? undefined : file => register(file)} registering={blocked} />
    <ModelSettingsDialogView key={selection ?? ''} catalog={catalog} disabled={blocked} loadReady={ready} onLoad={() => submit(true)} onSave={() => submit(false)} refreshRuntime={async () => refresh()}
      connectionScope={() => { const revision = lifetime.current; return () => lifetime.current === revision; }}
      configureInstance={(id, settings) => actions.configure(id, { ...state.models.find(model => model.id === id)?.settings, ...loadOptions(settings) })}
      renderContext={renderContext} renderLoadContext={renderContext}
      dflash2={artifact && <MtpAccelerationControls key={artifact.id} model={artifact} artifacts={artifacts}
        instance={instances.find(item => item.id === selected?.id)} backend={runtime?.backend === 'unknown' ? undefined : runtime?.backend}
        serviceEnabled={runtime?.mtp_service_enabled} disabled={blocked} selection={draftSelection}
        downloadPending={downloadingDraft} tr={tr}
        onDownload={async () => { setDownloadingDraft(true); try { const job = await api.downloadDraft(flashNextDraft); if (job) { setSelection(null); refresh(); go('downloads', 'downloads'); } return job; } finally { setDownloadingDraft(false); } }}
        onChange={value => { setDraftSelection(value); setDraftChanged(true); }}
        onToggle={loaded ? async enabled => { const result = await actions.configure(selected.id, { ...selected.settings, draftEnabled: enabled }); if (result) refresh(); return result; } : undefined} />
      } />
    {unload && <ModelUnloadDialogView model={unload.name} force={force} onForceChange={setForce} disabled={blocked} pending={!!state.pending}
      onClose={() => setUnload(null)} triggerRef={trigger} tr={tr} onSubmit={async event => { event.preventDefault(); if (await actions.unload(unload.id, force)) { setUnload(null); refresh(); } }} />}
    <ConfirmationDialog open={confirmReload} tr={tr} title={tr('应用模型设置', 'Apply model settings')}
      description={tr('重载此模型以应用上下文和 KV 设置，当前会话 KV 将被释放。', 'Reload this model to apply context and KV settings. Active session KV will be released.')}
      confirmLabel={tr('应用并重载', 'Apply and reload')} disabled={blocked || selected?.activeRequests > 0}
      onCancel={() => setConfirmReload(false)} onConfirm={async () => { setConfirmReload(false); await submit(false); }} />
  </>;
}
