import { isRecord } from '@contracts/api/protocol';
import type {
  HubModel,
  HubProvider,
  HubReference,
  HubSummary,
  OfficialModels,
} from '@contracts/api/hub';
import { request, ApiError, apiConnectionRevision, assertApiConnection } from './client';
import type {
  BrowseHubOptions,
  RepositorySource,
  ModelLoadPolicy,
  SharedModelsApi,
} from '@contracts/services';
import type {
  DownloadDirectoryStatus,
  ModelLoadPlan,
  ModelLoadPlanQuery,
} from '@contracts/api/load';
import type {
  HubModelInfo,
  OfficialModelList,
  HubDownloadReuseRequest,
  HubDownloadReuseResponse,
  CheckpointAnalysis,
  ModelArtifact,
  ModelCacheProfile,
  ModelDeletionPlan,
} from '@contracts/api';
import { recommendedCatalog, groupRecommendations } from '@contracts/catalog/recommended';
import { RepositoryMetadata } from '@contracts/services/repositoryMetadata';
import { hardware, modelObjects, cached, selectModel, invalidateNativeState } from './state';
import {
  hubInfo,
  officialCatalog,
  browseParams,
  browseResults,
  reuseInput,
  reuseView,
  type ReuseFile,
} from '@contracts/catalog/repository';
import { directoryView, type Listing } from '@contracts/format/directories';
import { defaultContextSize } from '@contracts/rules/load-context';
import { normalizeNativeLoad } from '@contracts/services/normalizeNativeLoad';
import { isKvBits, nativeKvPrecisions, kvBackend, QSA_PRECISIONS } from '@contracts/rules/kv';
import type { LoadOptions } from '@contracts/api/native';
import {
  analysisView,
  artifactView,
  nativeLoadSettings,
  nativeCacheProfile,
  numeric,
  record,
} from '@contracts/format/native';
import { operationList, startOperation } from './operations';

export function getHubModel(
  provider: HubProvider,
  repository: string,
  revision?: string,
  signal?: AbortSignal,
): Promise<HubModel> {
  return request(
    `/api/hub/${provider}/${encodeURIComponent(repository)}${revision ? `?revision=${encodeURIComponent(revision)}` : ''}`,
    { signal },
  );
}
interface DownloadDirectory {
  path: string;
  availableBytes: number;
  totalBytes?: number;
  freeBytes?: number;
  reservedBytes?: number;
  evictPrefixCache?: boolean;
}
let metadata: RepositoryMetadata<AbortSignal, HubModel> | undefined;
let metadataRevision = -1;
function repositories() {
  const revision = apiConnectionRevision();
  if (!metadata || revision !== metadataRevision) {
    metadata?.cancelPending();
    metadataRevision = revision;
    metadata = new RepositoryMetadata(AbortController, (...args) => {
      assertApiConnection(revision);
      return getHubModel(...args);
    });
  }
  return metadata;
}
async function hubModelInfo(
  provider: HubProvider,
  repoId: string,
  revision?: string,
  signal?: AbortSignal,
) {
  const revisionId = apiConnectionRevision();
  signal?.throwIfAborted();
  const result = await repositories().read({ provider, repo_id: repoId, revision });
  assertApiConnection(revisionId, signal);
  return hubInfo(result);
}
async function resolveHubModel(
  reference: string,
  fallbackProvider: HubProvider,
  signal?: AbortSignal,
) {
  const r = await request<HubReference>('/api/hub/resolve', {
    method: 'POST',
    body: JSON.stringify({ reference, provider: fallbackProvider }),
    signal,
  });
  return hubModelInfo(r.provider, r.repository, r.revision, signal);
}
async function browseHubModels(
  provider: HubProvider,
  query: string,
  options: BrowseHubOptions<AbortSignal>,
) {
  const params = new URLSearchParams({ q: query, limit: '40', ...browseParams(options) });
  const result = await request<{ models: HubSummary[]; next: string | null }>(
    `/api/hub/${provider}?${params}`,
    { signal: options.signal },
  );
  return browseResults(result, options);
}
async function hubModelReadme(
  model: Pick<HubModelInfo, 'provider' | 'repo_id' | 'revision'>,
  signal?: AbortSignal,
) {
  const revision = model.revision ? `?revision=${encodeURIComponent(model.revision)}` : '';
  const { text } = await request<{ text: string | null }>(
    `/api/hub/${model.provider}/${encodeURIComponent(model.repo_id)}/readme${revision}`,
    { signal },
  );
  return { content: text };
}
async function downloadDirectory(): Promise<DownloadDirectoryStatus> {
  const { directory: d } = await request<{ directory: DownloadDirectory }>(
    '/api/downloads/directory',
  );
  return {
    directory: d.path,
    actual_directory: d.path,
    default_directory: d.path,
    disk_available_bytes: d.availableBytes,
    disk_total_bytes: d.totalBytes,
    disk_free_bytes: d.freeBytes,
    download_reserved_bytes: d.reservedBytes,
    evict_prefix_cache: d.evictPrefixCache,
  };
}
async function configureDownloadReclaim(evictPrefixCache: boolean) {
  await request('/api/downloads/storage', {
    method: 'PUT',
    body: JSON.stringify({ evictPrefixCache }),
  });
  return downloadDirectory();
}
async function configureDownloadDirectory(path: string | null) {
  if (path)
    await request('/api/downloads/directory', { method: 'PUT', body: JSON.stringify({ path }) });
  return downloadDirectory();
}
async function downloadReuse(
  p: HubDownloadReuseRequest,
  signal?: AbortSignal,
): Promise<HubDownloadReuseResponse> {
  const { files } = await request<{ files: ReuseFile[] }>('/api/downloads/reuse', {
    method: 'POST',
    body: JSON.stringify(reuseInput(p)),
    signal,
  });
  return reuseView(files);
}
async function officialHubModels(
  refresh = false,
  signal?: AbortSignal,
): Promise<OfficialModelList> {
  const [catalog, h] = await Promise.all([
    request<OfficialModels>(
      refresh ? '/api/hub/official?refresh=true' : '/api/hub/official/local',
      { signal },
    ),
    hardware(),
  ]);
  const groups = groupRecommendations(recommendedCatalog(catalog.models)).sort(
    (a, b) => a.parameters - b.parameters,
  );
  const sources = groups.flatMap((g) => [...g.gguf, ...g.tq]);
  repositories().preload(
    sources.map(({ provider, repository, revision }) => ({
      provider,
      repo_id: repository,
      revision,
    })),
  );
  return officialCatalog(catalog, h);
}
async function modelDirectories(id?: string | null, path?: string | null, signal?: AbortSignal) {
  const value = id || path;
  return directoryView(
    await request<Listing>(
      `/api/directories${value ? `?${new URLSearchParams({ path: value })}` : ''}`,
      { signal },
    ),
  );
}
async function modelArtifactDirectory(id: string) {
  return directoryView(await request<Listing>(`/api/models/${encodeURIComponent(id)}/directory`));
}
function openModelDirectory(path: string): Promise<{ opened: boolean }> {
  return request('/api/directories/open', { method: 'POST', body: JSON.stringify({ path }) });
}
export const inspect = (id: string, signal?: AbortSignal) =>
  cached(`analysis:${id}`, (token) => modelObjects.analysis(id, token), 60000, signal);
async function modelArtifacts(
  refresh = false,
  includeComponents = false,
): Promise<ModelArtifact[]> {
  if (refresh) invalidateNativeState();
  return (await modelObjects.list(refresh, includeComponents))
    .filter((m) => m.source === 'local')
    .map(artifactView);
}
async function checkpointAnalysis(id: string, signal?: AbortSignal): Promise<CheckpointAnalysis> {
  const [model, analysis, h] = await Promise.all([
    modelObjects.get(id, signal),
    inspect(id, signal),
    hardware(),
  ]);
  return analysisView(model, record(analysis), h.backend === 'cuda');
}
async function modelCacheProfile(
  id: string,
  signal?: AbortSignal,
): Promise<ModelCacheProfile | null> {
  const [inspection, h] = await Promise.all([inspect(id, signal), hardware()]);
  return nativeCacheProfile(record(inspection), h.backend === 'cuda');
}
async function modelDeletionPlan(id: string): Promise<ModelDeletionPlan> {
  const [model, plan] = await Promise.all([modelObjects.get(id), modelObjects.deletion(id)]);
  return {
    model_id: id,
    name: model.name,
    files: plan.files.map((f) => f.path),
    total_bytes: plan.bytes,
    token: plan.token,
  };
}
async function deleteModel(id: string, token: string) {
  const plan = await modelObjects.deletion(id);
  await modelObjects.remove(id, token);
  invalidateNativeState();
  return { files: plan.files.length, total_bytes: plan.bytes };
}
async function registerModelDirectory(directoryId: string) {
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
    () => cached('components', (signal) => modelObjects.list(false, true, signal)),
    (id) => cached(`files:${id}`, (signal) => modelObjects.files(id, signal)),
  );
}
function planReason(reason?: string): ModelLoadPlan['reason'] {
  switch (reason) {
    case 'model_context_limit':
    case 'model_limit':
      return 'model_limit';
    case 'memory_limit':
    case 'kv_budget_below_indexer':
    case 'kv_vram_insufficient':
    case 'kv_memory_insufficient':
    case 'kv_ssd_insufficient':
      return 'memory_limit';
    case 'device_memory_unavailable':
    case 'host_memory_unavailable':
    case 'kv_ssd_unavailable':
    case 'kv_dynamic_unavailable':
    case 'memory_unavailable':
      return 'memory_unavailable';
    case 'precision_unsupported':
      return reason;
    default:
      return null;
  }
}
async function modelLoadPlan(
  id: string,
  p: ModelLoadPlanQuery,
  signal?: AbortSignal,
): Promise<ModelLoadPlan> {
  const precision = p.precision ?? 8;
  if (precision !== 0 && !isKvBits(precision)) throw new Error('Invalid KV precision');
  const options: LoadOptions = {
    automaticContext: p.context_size === undefined,
    reservePercent: p.reserve,
    kvVramPreallocated: p.preallocate,
    kvPlacement: p.ssd_kv ? 'auto_ssd' : 'auto',
    kvRamPreallocated: p.ram_preallocated,
    ...(p.context_size !== undefined ? { contextSize: p.context_size } : {}),
    kvQuantizationBits: precision,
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
    reason: planReason(plan.reason),
  };
}
async function settingsForLoad(
  model: Awaited<ReturnType<typeof selectModel>>,
  contextSize: number | null | undefined,
  prefillChunkSize: number | 'auto',
  policy: ModelLoadPolicy,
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
async function saveModelSettings(
  name: string,
  contextSize: number | null,
  policy: ModelLoadPolicy,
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

async function loadModel(
  name: string,
  contextSize?: number | null,
  prefillChunkSize: number | 'auto' = 'auto',
  policy: ModelLoadPolicy = {},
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
  policy: ModelLoadPolicy,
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
    async (signal) => (await modelObjects.get(model.id, signal)).loadProgress,
  );
  return { operation_id: job.id, status: 'accepted' };
}
async function unloadModel(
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
export const modelsApi = {
  browseHubModels,
  downloadReuse,
  downloadDirectory,
  configureDownloadDirectory,
  configureDownloadReclaim,
  probeDownloadSources: async (sources: RepositorySource[], signal?: AbortSignal) => {
    return {
      data: await Promise.all(
        sources.map(async (source) => ({
          provider: source.provider,
          repo_id: source.repo_id,
          bytes_per_second: (
            await request<{ bytesPerSecond: number }>('/api/hub/speed', {
              method: 'POST',
              body: JSON.stringify({
                provider: source.provider,
                repository: source.repo_id,
                revision: source.revision ?? undefined,
              }),
              signal,
            })
          ).bytesPerSecond,
        })),
      ),
    };
  },

  modelArtifacts,
  modelDirectories,
  modelArtifactDirectory,
  modelDeletionPlan,
  deleteModel,
  checkpointAnalysis,
  modelCacheProfile,
  openModelDirectory,
  registerModelDirectory,
  loadModel,
  modelLoadPlan,
  unloadModel,
  saveModelSettings,

  hubModelReadme,
  officialHubModels,
  resolveHubModel,
  hubModelInfo,
} satisfies SharedModelsApi<AbortSignal>;
