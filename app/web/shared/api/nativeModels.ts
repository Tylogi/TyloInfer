import type { CheckpointAnalysis, ModelArtifact, ModelCacheProfile, ModelDeletionPlan } from '@shared/types/api';
import type { ModelLoadPlan, ModelLoadPlanQuery, ModelLoadContextSettings } from '@shared/types/models';
import { cacheProfile, nativeKvPrecisions } from '../../../shared/inference/models/cache-profile';
import { modelObjects, type LoadOptions } from './resources/modelObjects';
import { analysisView, artifactView, loadOptions, nativeCacheOptions, record } from './nativeViews';
import { cached, hardware, selectModel, invalidateNativeState } from './nativeState';
import { startOperation } from './operations';
import { apiConnectionRevision, assertApiConnection } from './client';

export const inspect = (id: string, signal?: AbortSignal) =>
  cached(`analysis:${id}`, token => modelObjects.analysis(id, token), 60000, signal);
export async function modelArtifacts(refresh = false, includeComponents = false): Promise<ModelArtifact[]> {
  if (refresh) invalidateNativeState();
  return (await modelObjects.list(refresh, includeComponents)).filter(m => m.source === 'local').map(artifactView);
}
export async function checkpointAnalysis(id: string, signal?: AbortSignal): Promise<CheckpointAnalysis> {
  const [model, analysis, profile] = await Promise.all([
    modelObjects.get(id, signal), inspect(id, signal), modelCacheProfile(id, signal),
  ]);
  return { ...analysisView(model, analysis as unknown as Record<string, unknown>),
    cache_profile: profile } as CheckpointAnalysis;
}
export async function modelCacheProfile(id: string, signal?: AbortSignal, _includeRecurrent = false): Promise<ModelCacheProfile | null> {
  const [inspection, h] = await Promise.all([inspect(id, signal), hardware()]);
  return cacheProfile(inspection.config, Object.keys(inspection.tensors), h.memoryArchitecture !== 'unified');
}
export async function modelDeletionPlan(id: string): Promise<ModelDeletionPlan> {
  const [model, plan] = await Promise.all([modelObjects.get(id), modelObjects.deletion(id)]);
  return { model_id: id, name: model.name, files: plan.files.map(f => f.path), total_bytes: plan.bytes, token: plan.token };
}
export async function deleteModel(id: string, token: string) {
  const plan = await modelObjects.deletion(id);
  await modelObjects.remove(id, token); invalidateNativeState();
  return { files: plan.files.length, total_bytes: plan.bytes };
}
export async function registerModelDirectory(directoryId: string) {
  const registered = await modelObjects.discover(directoryId);
  return registered.map(artifactView);
}
export async function nativeLoadOptions(id: string, options: LoadOptions, metadata?: unknown): Promise<LoadOptions> {
  const inspection = record(metadata ?? await inspect(id)), config = record(inspection.config);
  const result = nativeCacheOptions(options, record(inspection.qsa_cache_layout).tokens_per_block === 4,
    record(config.text_config ?? config).model_type ?? inspection.architecture, inspection.structured_decisions === true);
  if (result.companionPaths?.length) {
    const models = await modelObjects.list(false, true);
    result.companionPaths = (await Promise.all(result.companionPaths.map(async path =>
      models.some(model => model.id === path) ? (await modelObjects.files(path)).map(file => file.path) : [path]))).flat();
  }
  return result;
}
export async function modelLoadPlan(id: string, p: ModelLoadPlanQuery, signal?: AbortSignal): Promise<ModelLoadPlan> {
  const options: LoadOptions = { automaticContext: p.context_size === undefined, reservePercent: p.reserve,
    kvVramPreallocated: p.preallocate, kvPlacement: p.ssd_kv ? 'auto_ssd' : 'auto', kvRamPreallocated: p.ram_preallocated,
    ...(p.context_size !== undefined ? { contextSize: p.context_size } : {}), kvQuantizationBits: p.precision ?? 8,
    ...(p.streamed_jev !== undefined ? { streamLayerWeights: p.streamed_jev } : {}),
    ...(p.device ? { deviceIds: [p.device] } : {}) };
  const inspection = record(await inspect(id, signal)), config = record(inspection.config);
  const plan = await modelObjects.loadPlan(id, await nativeLoadOptions(id, options, inspection), signal);
  const precisions = nativeKvPrecisions(record(config.text_config ?? config).model_type ?? inspection.architecture,
    inspection.structured_decisions === true);
  return { context_size: plan.contextSize, max_context: plan.maxContext ?? 32768, precision: plan.precision,
    precisions: plan.cacheMode === 'legacy' ? precisions : [8, 4], usable: plan.usable, reason: plan.reason as ModelLoadPlan['reason'] };
}
export type NativeModelLoadPolicy = {
  jev_weights?: 'stream' | 'vram'; pin?: boolean; idle_ttl_seconds?: number | null; device_ids?: string[];
  jev_priority?: 'primary' | 'jev'; continuous_batching?: number; kv_allocation?: 'safe' | 'streaming'; yarn_enabled?: boolean;
  context_management?: ModelLoadContextSettings; gguf_companions?: string[]; dflash2_artifact_id?: string | null; mtp_artifact_id?: string | null; replace_instance_id?: string;
  mtp_enabled?: boolean; load_native_mtp?: boolean; deterministic?: boolean;
};
async function settingsForLoad(model: Awaited<ReturnType<typeof selectModel>>, contextSize: number | null, prefillChunkSize: number | 'auto', policy: NativeModelLoadPolicy) {
  const inspection = await inspect(model.id), details = record(inspection), config = record(inspection.config);
  const maximum = record(config.text_config ?? config).max_position_embeddings;
  const defaults = details.default_context_size ?? (details.sparse_attention ? 262144 : 32768);
  const defaultContext = typeof defaults === 'number' ? defaults : 32768;
  const options = { ...model.settings, qsaMode: undefined, kvQuantizationBits: 8,
    ...loadOptions({ ...policy, context_size: contextSize, prefill_chunk_size: prefillChunkSize }),
    draftEnabled: policy.mtp_enabled ?? (policy.dflash2_artifact_id || Object.hasOwn(policy, 'mtp_artifact_id') ? true : model.settings.draftEnabled) };
  if (contextSize === null) options.contextSize = model.settings.contextSize
    ?? Math.min(defaultContext, typeof maximum === 'number' ? maximum : defaultContext);
  if (details.sparse_attention && !policy.context_management) options.kvPlacement = 'auto_ssd';
  return nativeLoadOptions(model.id, options, inspection);
}
export async function saveModelSettings(name: string, contextSize: number | null, policy: NativeModelLoadPolicy) {
  const revision = apiConnectionRevision();
  const model = await selectModel(name);
  const settings = await settingsForLoad(model, contextSize, 'auto', policy);
  assertApiConnection(revision);
  const result = await modelObjects.configure(model.id, settings);
  invalidateNativeState();
  return result;
}
export async function loadModel(name: string, contextSize: number | null = null, prefillChunkSize: number | 'auto' = 'auto', policy: NativeModelLoadPolicy = {}): Promise<{ operation_id: string; status: 'accepted' }> {
  const revision = apiConnectionRevision();
  const model = await selectModel(name), payload = { ...policy, model: model.name, context_size: contextSize, prefill_chunk_size: prefillChunkSize };
  assertApiConnection(revision);
  const job = startOperation('model.load', payload, async () => {
    const settings = await settingsForLoad(model, contextSize, prefillChunkSize, policy);
    assertApiConnection(revision);
    if (policy.replace_instance_id) await modelObjects.unload(policy.replace_instance_id);
    assertApiConnection(revision);
    return modelObjects.load(model.id, settings);
  }, async () => (await modelObjects.get(model.id)).loadProgress);
  return { operation_id: job.id, status: 'accepted' };
}
export async function unloadModel(id: string, force = false): Promise<{ operation_id: string; status: 'accepted' }> {
  const revision = apiConnectionRevision();
  const model = await selectModel(id);
  assertApiConnection(revision);
  const job = startOperation('model.unload', { instance_id: id }, () => modelObjects.unload(model.id, force));
  return { operation_id: job.id, status: 'accepted' };
}
