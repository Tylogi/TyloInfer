import { defaultContextSize } from '@contracts/rules/load-context';
import { normalizeNativeLoad } from '@ui/services/normalizeNativeLoad';
import type {
  CheckpointAnalysis,
  ModelArtifact,
  ModelCacheProfile,
  ModelDeletionPlan,
} from '@contracts/api';
import type {
  ModelLoadPlan,
  ModelLoadPlanQuery,
  ModelLoadContextSettings,
} from '@contracts/api/load';
import { nativeKvPrecisions, kvBackend, QSA_PRECISIONS } from '@contracts/rules/kv';
import { modelObjects, type LoadOptions } from './resources/modelObjects';
import {
  analysisView,
  artifactView,
  nativeLoadSettings,
  nativeCacheProfile,
  numeric,
  record,
} from '@contracts/format/native';
import { cached, hardware, selectModel, invalidateNativeState } from './nativeState';
import { operationList, startOperation } from './operations';
import { ApiError, apiConnectionRevision, assertApiConnection } from './client';

export const inspect = (id: string, signal?: AbortSignal) =>
  cached(`analysis:${id}`, (token) => modelObjects.analysis(id, token), 60000, signal);
export async function modelArtifacts(
  refresh = false,
  includeComponents = false,
): Promise<ModelArtifact[]> {
  if (refresh) invalidateNativeState();
  return (await modelObjects.list(refresh, includeComponents))
    .filter((m) => m.source === 'local')
    .map(artifactView);
}
export async function checkpointAnalysis(
  id: string,
  signal?: AbortSignal,
): Promise<CheckpointAnalysis> {
  const [model, analysis, h] = await Promise.all([
    modelObjects.get(id, signal),
    inspect(id, signal),
    hardware(),
  ]);
  return analysisView(model, record(analysis), h.backend === 'cuda');
}
export async function modelCacheProfile(
  id: string,
  signal?: AbortSignal,
  _includeRecurrent = false,
): Promise<ModelCacheProfile | null> {
  const [inspection, h] = await Promise.all([inspect(id, signal), hardware()]);
  return nativeCacheProfile(record(inspection), h.backend === 'cuda');
}
export async function modelDeletionPlan(id: string): Promise<ModelDeletionPlan> {
  const [model, plan] = await Promise.all([modelObjects.get(id), modelObjects.deletion(id)]);
  return {
    model_id: id,
    name: model.name,
    files: plan.files.map((f) => f.path),
    total_bytes: plan.bytes,
    token: plan.token,
  };
}
export async function deleteModel(id: string, token: string) {
  const plan = await modelObjects.deletion(id);
  await modelObjects.remove(id, token);
  invalidateNativeState();
  return { files: plan.files.length, total_bytes: plan.bytes };
}
export async function registerModelDirectory(directoryId: string) {
  const registered = await modelObjects.discover(directoryId);
  return registered.map(artifactView);
}
async function loadMetadata(id: string, signal?: AbortSignal) {
  const inspection = record(await inspect(id, signal)),
    config = record(inspection.config);
  const text = record(config.text_config ?? config);
  const architecture = text.model_type ?? inspection.architecture;
  return {
    architecture,
    structured_decisions: inspection.structured_decisions === true,
    qsa_cache_supported: record(inspection.qsa_cache_layout).tokens_per_block === 4,
    sparse_attention: inspection.sparse_attention === true,
    context_capacity: numeric(text.max_position_embeddings),
    default_context_size:
      typeof inspection.default_context_size === 'number'
        ? inspection.default_context_size
        : undefined,
    backend: kvBackend((await hardware()).backend),
  };
}

export async function nativeLoadOptions(
  id: string,
  options: LoadOptions,
  metadata?: Awaited<ReturnType<typeof loadMetadata>>,
): Promise<LoadOptions> {
  const details = metadata ?? (await loadMetadata(id));
  return normalizeNativeLoad(
    options,
    details,
    details.backend,
    () => cached('components', () => modelObjects.list(false, true)),
    (id) => cached(`files:${id}`, () => modelObjects.files(id)),
  );
}
export async function modelLoadPlan(
  id: string,
  p: ModelLoadPlanQuery,
  signal?: AbortSignal,
): Promise<ModelLoadPlan> {
  const options: LoadOptions = {
    automaticContext: p.context_size === undefined,
    reservePercent: p.reserve,
    kvVramPreallocated: p.preallocate,
    kvPlacement: p.ssd_kv ? 'auto_ssd' : 'auto',
    kvRamPreallocated: p.ram_preallocated,
    ...(p.context_size !== undefined ? { contextSize: p.context_size } : {}),
    kvQuantizationBits: p.precision ?? 8,
    ...(p.streamed_jev !== undefined ? { streamLayerWeights: p.streamed_jev } : {}),
    ...(p.device ? { deviceIds: [p.device] } : {}),
  };
  const details = await loadMetadata(id, signal);
  const plan = await modelObjects.loadPlan(
    id,
    await nativeLoadOptions(id, options, details),
    signal,
  );
  const precisions = nativeKvPrecisions(
    details.architecture,
    details.structured_decisions,
    details.backend,
  );
  return {
    context_size: plan.contextSize,
    max_context: plan.maxContext ?? defaultContextSize(),
    precision: plan.precision,
    precisions: plan.cacheMode === 'legacy' ? precisions : [...QSA_PRECISIONS],
    usable: plan.usable,
    reason: plan.reason as ModelLoadPlan['reason'],
  };
}
export interface NativeModelLoadPolicy {
  jev_weights?: 'stream' | 'vram';
  pin?: boolean;
  idle_ttl_seconds?: number | null;
  device_ids?: string[];
  jev_priority?: 'primary' | 'jev';
  continuous_batching?: number;
  kv_allocation?: 'safe' | 'streaming';
  yarn_enabled?: boolean;
  context_management?: ModelLoadContextSettings;
  gguf_companions?: string[];
  dflash2_artifact_id?: string | null;
  mtp_artifact_id?: string | null;
  replace_instance_id?: string;
  mtp_enabled?: boolean;
  load_native_mtp?: boolean;
  deterministic?: boolean;
}
async function settingsForLoad(
  model: Awaited<ReturnType<typeof selectModel>>,
  contextSize: number | null | undefined,
  prefillChunkSize: number | 'auto',
  policy: NativeModelLoadPolicy,
) {
  const details = await loadMetadata(model.id);
  const options = nativeLoadSettings(
    model.settings,
    { ...policy, context_size: contextSize, prefill_chunk_size: prefillChunkSize },
    details,
  );
  options.pinned ??= false;
  return nativeLoadOptions(model.id, options, details);
}
export async function saveModelSettings(
  name: string,
  contextSize: number | null,
  policy: NativeModelLoadPolicy,
) {
  const revision = apiConnectionRevision();
  const model = await selectModel(name);
  const settings = await settingsForLoad(model, contextSize, 'auto', policy);
  assertApiConnection(revision);
  const result = await modelObjects.configure(model.id, settings);
  invalidateNativeState();
  return result;
}
function isUnknownArray(value: unknown): value is unknown[] {
  return Array.isArray(value);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}

export function canonicalJson(value: unknown) {
  return JSON.stringify(value, (key, item: unknown) => {
    if (isUnknownArray(item)) return key === 'companionPaths' ? [...item].sort() : item;
    if (!isRecord(item)) return item;
    return Object.fromEntries(
      Object.keys(item)
        .sort()
        .map((k) => [k, item[k]]),
    );
  });
}

type Accepted = { operation_id: string; status: 'accepted' };
const preparing = new Map<string, { input: string; result: Promise<Accepted> }>();

export async function loadModel(
  name: string,
  contextSize?: number | null,
  prefillChunkSize: number | 'auto' = 'auto',
  policy: NativeModelLoadPolicy = {},
): Promise<Accepted> {
  const revision = apiConnectionRevision();
  const model = await selectModel(name);
  assertApiConnection(revision);
  const key = `${revision}:${model.id}`;
  const { gguf_companions, ...rest } = policy;
  const input = canonicalJson({
    contextSize,
    prefillChunkSize,
    policy: rest,
    companionPaths: gguf_companions,
  });
  const previous = preparing.get(key);
  if (previous?.input === input) return previous.result;
  // Serialize preparation only. The running job owns conflict checks once submitted.
  const result = (async () => {
    if (previous) await previous.result.catch(() => undefined);
    assertApiConnection(revision);
    const settings = await settingsForLoad(model, contextSize, prefillChunkSize, policy);
    assertApiConnection(revision);
    return submitLoad(model, settings, policy, contextSize, prefillChunkSize, revision);
  })();
  preparing.set(key, { input, result });
  try {
    return await result;
  } finally {
    if (preparing.get(key)?.result === result) preparing.delete(key);
  }
}

function submitLoad(
  model: Awaited<ReturnType<typeof selectModel>>,
  settings: LoadOptions,
  policy: NativeModelLoadPolicy,
  contextSize: number | null | undefined,
  prefillChunkSize: number | 'auto',
  revision: number,
): Accepted {
  const effective = { ...settings, replace_instance_id: policy.replace_instance_id };
  const options = canonicalJson(effective);
  const active = operationList().find(
    (job) =>
      job.kind === 'model.load' && job.status === 'running' && job.payload.model_id === model.id,
  );
  if (active) {
    if (active.payload.load_options !== options)
      throw new ApiError(409, {
        error: {
          code: 'load_conflict',
          message: 'This model is already loading with different settings.',
          retryable: false,
          details: {},
        },
      });
    return { operation_id: active.id, status: 'accepted' };
  }
  const payload = {
    ...policy,
    model: model.name,
    model_id: model.id,
    load_options: options,
    context_size: contextSize,
    prefill_chunk_size: prefillChunkSize,
  };
  const job = startOperation(
    'model.load',
    payload,
    async () => {
      assertApiConnection(revision);
      if (policy.replace_instance_id) await modelObjects.unload(policy.replace_instance_id);
      assertApiConnection(revision);
      return modelObjects.load(model.id, settings);
    },
    async () => (await modelObjects.get(model.id)).loadProgress,
  );
  return { operation_id: job.id, status: 'accepted' };
}
export async function unloadModel(
  id: string,
  force = false,
): Promise<{ operation_id: string; status: 'accepted' }> {
  const revision = apiConnectionRevision();
  const model = await selectModel(id);
  assertApiConnection(revision);
  const job = startOperation('model.unload', { instance_id: id }, () =>
    modelObjects.unload(model.id, force),
  );
  return { operation_id: job.id, status: 'accepted' };
}
