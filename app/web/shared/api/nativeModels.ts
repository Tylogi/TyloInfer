import type { CheckpointAnalysis, ModelArtifact, ModelCacheProfile, ModelDeletionPlan } from '@shared/types/api';
import type { ModelLoadPlan, ModelLoadPlanQuery, ModelLoadContextSettings } from '@shared/types/models';
import { cacheProfile, decisionWeightMemory } from '../../../shared/inference/models/cache-profile';
import { modelObjects, type LoadOptions } from './resources/modelObjects';
import { analysisView, artifactView, loadOptions, record } from './nativeViews';
import { cached, hardware, selectModel, invalidateNativeState } from './nativeState';
import { startOperation } from './operations';

export const inspect = (id: string) => cached(`analysis:${id}`, () => modelObjects.analysis(id), 60000);
export async function modelArtifacts(refresh = false, _includeComponents = false): Promise<ModelArtifact[]> {
  if (refresh) invalidateNativeState();
  const artifacts: ModelArtifact[] = [];
  // Leave one of the host's two inspection slots free for interactive requests.
  for (const m of await modelObjects.list(refresh)) {
    if (m.source !== 'local') continue;
    try {
      const value = await inspect(m.id), cfg = record(value.config), details = record(value);
      const weight = details.structured_decisions ? decisionWeightMemory(cfg, details) : undefined;
      artifacts.push({ ...artifactView(m, details), structured_decisions: !!details.structured_decisions, jev_weight_memory: weight } as ModelArtifact);
    } catch (error) {
      const asset = artifactView(m);
      artifacts.push({ ...asset, complete: asset.asset_kind !== 'model', loadable: false,
        error: asset.asset_kind === 'model' ? error instanceof Error ? error.message : String(error) : null } as ModelArtifact);
    }
  }
  return artifacts;
}
export async function checkpointAnalysis(id: string, _signal?: AbortSignal): Promise<CheckpointAnalysis> {
  return analysisView(await modelObjects.get(id), await inspect(id) as unknown as Record<string, unknown>) as CheckpointAnalysis;
}
export async function modelCacheProfile(id: string, _signal?: AbortSignal, _includeRecurrent = false): Promise<ModelCacheProfile | null> {
  const [inspection, h] = await Promise.all([inspect(id), hardware()]);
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
  await modelObjects.discover(directoryId); return modelArtifacts(true);
}
export async function nativeLoadOptions(id: string, options: LoadOptions): Promise<LoadOptions> {
  const inspection = await inspect(id), result = { ...options };
  if (record(record(inspection).qsa_cache_layout).tokens_per_block === 4 && result.kvPlacement !== 'vram' && result.kvAllocation !== 'dynamic') {
    if (result.qsaMode && result.qsaMode !== 'legacy') delete result.kvQuantizationBits;
    if (result.kvQuantizationBits === 8 || result.kvQuantizationBits === 4) {
      result.qsaMode = result.kvQuantizationBits === 8 ? 'affine8' : 'tq4';
      delete result.kvQuantizationBits;
    }
  }
  if (result.companionPaths?.length) {
    const models = await modelObjects.list();
    result.companionPaths = (await Promise.all(result.companionPaths.map(async path =>
      models.some(model => model.id === path) ? (await modelObjects.files(path)).map(file => file.path) : [path]))).flat();
  }
  return result;
}
export async function modelLoadPlan(id: string, p: ModelLoadPlanQuery, _signal?: AbortSignal): Promise<ModelLoadPlan> {
  const options: LoadOptions = { automaticContext: p.context_size === undefined, reservePercent: p.reserve,
    kvVramPreallocated: p.preallocate, kvPlacement: p.ssd_kv ? 'auto_ssd' : 'auto', kvRamPreallocated: p.ram_preallocated,
    ...(p.context_size !== undefined ? { contextSize: p.context_size } : {}), kvQuantizationBits: p.precision ?? 8,
    ...(p.streamed_jev !== undefined ? { streamLayerWeights: p.streamed_jev } : {}),
    ...(p.device ? { deviceIds: [p.device] } : {}) };
  const plan = await modelObjects.loadPlan(id, await nativeLoadOptions(id, options));
  return { context_size: plan.contextSize, max_context: plan.maxContext ?? 32768, precision: plan.precision,
    precisions: plan.cacheMode === 'legacy' ? [8, 6, 4, 3.5, 3, 2.5, 2] : [8, 4], usable: plan.usable, reason: plan.reason as ModelLoadPlan['reason'] };
}
export type NativeModelLoadPolicy = {
  jev_weights?: 'stream' | 'vram'; pin?: boolean; idle_ttl_seconds?: number | null; device_ids?: string[];
  jev_priority?: 'primary' | 'jev'; continuous_batching?: number; kv_allocation?: 'safe' | 'streaming'; yarn_enabled?: boolean;
  context_management?: ModelLoadContextSettings; gguf_companions?: string[]; dflash2_artifact_id?: string | null; mtp_artifact_id?: string | null; replace_instance_id?: string;
  mtp_enabled?: boolean; load_native_mtp?: boolean;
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
  return nativeLoadOptions(model.id, options);
}
export async function saveModelSettings(name: string, contextSize: number | null, policy: NativeModelLoadPolicy) {
  const model = await selectModel(name);
  const result = await modelObjects.configure(model.id, await settingsForLoad(model, contextSize, 'auto', policy));
  invalidateNativeState();
  return result;
}
export async function loadModel(name: string, contextSize: number | null = null, prefillChunkSize: number | 'auto' = 'auto', policy: NativeModelLoadPolicy = {}): Promise<{ operation_id: string; status: 'accepted' }> {
  const model = await selectModel(name), payload = { ...policy, model: model.name, context_size: contextSize, prefill_chunk_size: prefillChunkSize };
  const job = startOperation('model.load', payload, async () => {
    if (policy.replace_instance_id) await modelObjects.unload(policy.replace_instance_id);
    return modelObjects.load(model.id, await settingsForLoad(model, contextSize, prefillChunkSize, policy));
  }, async () => (await modelObjects.get(model.id)).loadProgress);
  return { operation_id: job.id, status: 'accepted' };
}
export async function unloadModel(id: string, force = false): Promise<{ operation_id: string; status: 'accepted' }> {
  const model = await selectModel(id);
  const job = startOperation('model.unload', { instance_id: id }, () => modelObjects.unload(model.id, force));
  return { operation_id: job.id, status: 'accepted' };
}
