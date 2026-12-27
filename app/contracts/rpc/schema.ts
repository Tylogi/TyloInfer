import { modelAliasPattern } from '../format/model-aliases.ts';
import { isRecord as object } from '../api/protocol.ts';
import { isHardware } from '../api/native.ts';
import type { DownloadSnapshot } from '../api/downloads.ts';
import type { HubModel, HubReference, HubSummary, OfficialModels } from '../api/hub.ts';
import type {
  CheckpointAnalysis,
  ModelArtifact,
  ModelDirectoryList,
  RuntimeInstance,
  RuntimeResources,
  RuntimeStatus,
  ServingStatistics,
} from '../api/index.ts';
import type {
  CacheInventory,
  CacheProfile,
  EngineLogEntry,
  FileEntry,
  LoadOptions,
  LoadPlan,
  ModelAnalysis,
  ModelDescription,
  ModelProfile,
  ModelResources,
  ModelsConfiguration,
  ModelStatus,
  RemoteNode,
  RuntimePolicy,
} from '../api/native.ts';
import type { OptimizationCatalog, OptimizationJob } from '../api/optimizations.ts';
import type { GenerationEvent, JsonValue } from '../api/protocol.ts';
import type { RuntimeMemoryPolicy } from '../api/runtime-settings.ts';
import {
  isAbsolutePath as absolute,
  isLoadOptions,
  MAX_CONCURRENT_REQUESTS,
} from '../rules/load-context.ts';
import {
  isApiKey,
  isHubRevision as revision,
  isNodeName,
  isNodeId,
  isNodeUrl,
  LISTENER_HOSTS,
} from '../rules/network.ts';
import type { Operation, RpcErrorDetails } from './outcomes.ts';

type Guard<T> = (value: unknown) => value is T;
type Checked<G> = G extends Guard<infer T> ? T : never;
type Fields = Record<string, Guard<unknown>>;
type Shape<F> = { [K in keyof F]: Checked<F[K]> };

function fields<R extends Fields>(required: R): Guard<Shape<R>>;
function fields<R extends Fields, O extends Fields>(
  required: R,
  optional: O,
): Guard<Shape<R> & Partial<Shape<O>>>;
function fields<R extends Fields, O extends Fields>(required: R, optional?: O) {
  const allowed = { ...required, ...optional };
  return (value: unknown): value is Shape<R> & Partial<Shape<O>> =>
    object(value) &&
    Object.keys(required).every((key) => Object.hasOwn(value, key)) &&
    Object.entries(value).every(
      ([key, item]) =>
        Object.hasOwn(allowed, key) &&
        ((item === undefined && !Object.hasOwn(required, key)) || allowed[key]!(item)),
    );
}

// Replies can add metadata without changing the request protocol.
function reply<T>(check: (value: Record<string, unknown>) => boolean): Guard<T> {
  return (value): value is T => object(value) && check(value);
}
const string = (v: unknown): v is string => typeof v === 'string';
const bool = (v: unknown): v is boolean => typeof v === 'boolean';
const confirmed = (v: unknown): v is true => v === true;
const integer =
  (min = 0, max = Number.MAX_SAFE_INTEGER) =>
  (v: unknown): v is number =>
    typeof v === 'number' && Number.isSafeInteger(v) && v >= min && v <= max;
const text =
  (max = 4096) =>
  (v: unknown): v is string =>
    string(v) && v.length > 0 && v.length <= max && !/[\p{ASCII}&&\p{Cc}]/v.test(v);
const id = (v: unknown): v is string => text(255)(v) && !/[\\/]/.test(v) && v !== '.' && v !== '..';
const oneOf =
  <const T extends string[]>(...values: T) =>
  (v: unknown): v is T[number] =>
    string(v) && values.includes(v);
const nullable =
  <T>(guard: Guard<T>) =>
  (v: unknown): v is T | null =>
    v === null || guard(v);
const list =
  <T>(guard: Guard<T>, min = 0, max = Infinity) =>
  (v: unknown): v is T[] =>
    Array.isArray(v) && v.length >= min && v.length <= max && v.every(guard);
const bytes = nullable(integer());
const empty: Guard<Record<string, never>> = fields({});
const byId = fields({ id });
const removal = fields({ id, confirmed });
const deleted = fields({ deleted: id });
const options = (v: unknown, modelId?: string): v is LoadOptions =>
  isLoadOptions(v, modelId) &&
  (!v.deviceIds || (v.deviceIds.length <= 64 && v.deviceIds.every(text(128)))) &&
  [v.draftModelId, v.mtpModelId, v.jevModelId].every((key) => key == null || id(key));
const settingsFields = fields({ id, options: object });
const settings = (v: unknown): v is { id: string; options: LoadOptions } =>
  settingsFields(v) && options(v.options, v.id);
const profileFields = fields({ name: text(128), modelId: id, options: object }, { id });
const profile = (v: unknown): v is ModelProfile =>
  profileFields(v) && options(v.options, v.modelId);
const model = reply<ModelDescription>(
  (v) =>
    id(v.id) &&
    text()(v.name) &&
    oneOf('local', 'remote')(v.source) &&
    oneOf('unloaded', 'loading', 'loaded', 'unloading', 'failed', 'deleted')(v.state) &&
    integer()(v.bytes) &&
    integer()(v.activeRequests) &&
    isLoadOptions(v.settings, v.id),
);
const models = reply<{ models: ModelDescription[] }>((v) => list(model)(v.models));
const configuration = reply<ModelsConfiguration>(
  (v) =>
    isLoadOptions(v.defaults) &&
    integer(1)(v.maxModels) &&
    integer(1)(v.maxRequests) &&
    bytes(v.memoryBudgetBytes) &&
    bool(v.preferRemote) &&
    bool(v.localFallback),
);
const policy = reply<
  RuntimePolicy & { effectiveCacheDirectory: string | null; outOfSyncModels?: string[] }
>(
  (v) =>
    bool(v.mtpEnabled) &&
    bytes(v.residentBytes) &&
    bytes(v.weightBytes) &&
    bytes(v.prefixHotBytes) &&
    bytes(v.prefixRamBytes) &&
    bytes(v.prefixDiskBytes) &&
    nullable(string)(v.cacheDirectory),
);
const directory = fields({
  directory: reply<{
    path: string;
    availableBytes: number;
    freeBytes: number;
    totalBytes: number;
    reservedBytes: number;
    evictPrefixCache: boolean;
  }>((v) => string(v.path) && integer()(v.availableBytes)),
});
const node = reply<RemoteNode>(
  (v) => id(v.id) && string(v.name) && string(v.url) && bool(v.enabled),
);
const service = fields({
  host: string,
  port: integer(),
  configuredHost: string,
  configuredPort: integer(),
  configurable: bool,
  openai_base_url: string,
  anthropic_base_url: string,
  authentication: fields({ enabled: bool, has_key: bool, environment: bool }),
});
const downloadId = (v: unknown): v is string =>
  string(v) && /^[a-f\d]{8}(?:-[a-f\d]{4}){3}-[a-f\d]{12}$/i.test(v);
const provider = oneOf('huggingface', 'modelscope');
const repository = (v: unknown): v is string =>
  text(255)(v) && /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(v) && v.split('/').every(id);
const path = (v: unknown): v is string =>
  text(2048)(v) &&
  !/[\\:]/.test(v) &&
  v.split('/').every((part) => part && part !== '.' && part !== '..');
const reference = fields({ provider, repository }, { revision });
const downloadInput = fields(
  { provider, repository, directory: path },
  { revision, files: list(path, 1, 20000) },
);
const download: Guard<DownloadSnapshot> = fields(
  {
    id: downloadId,
    directory: string,
    status: oneOf('queued', 'downloading', 'completed', 'canceled', 'failed'),
    createdAt: string,
    updatedAt: string,
    bytesDownloaded: integer(),
    bytesPerSecond: integer(),
    totalBytes: bytes,
    files: list(
      fields(
        { path: string, downloaded: integer(), complete: bool },
        { size: integer(), sha256: string },
      ),
    ),
    error: nullable(string),
  },
  { source: reference },
);
const summary = reply<HubSummary>(
  (v) =>
    provider(v.provider) &&
    repository(v.repository) &&
    string(v.description) &&
    integer()(v.downloads) &&
    integer()(v.likes) &&
    list(string)(v.tags),
);
const hubModel = reply<HubModel>(
  (v) =>
    revision(v.revision) &&
    list(fields({ path, url: string }, { size: integer(), sha256: string }))(v.files) &&
    summary(v),
);
const official: Guard<OfficialModels> = fields({
  models: list(summary),
  errors: list(string),
  fetchedAt: nullable(string),
});
const authentication = fields({ enabled: bool }, { apiKey: isApiKey });
const authRequest = (v: unknown): v is Checked<typeof authentication> =>
  authentication(v) && (v.enabled || v.apiKey === undefined);
const file: Guard<FileEntry> = fields({
  path: string,
  bytes: integer(),
  modified: (v: unknown): v is number => Number.isFinite(v),
  inode: integer(),
});
const alias = (v: unknown): v is string => string(v) && modelAliasPattern.test(v);
const job = reply<OptimizationJob>((v) => id(v.id) && text()(v.status));
const filters = fields(
  {},
  {
    namespace: text(255),
    offset: integer(),
    limit: integer(1, 1000),
    query: (v: unknown): v is string => string(v) && v.length <= 1024,
    searchIn: oneOf('all', 'id', 'text'),
    text: oneOf('all', 'saved', 'missing'),
    chain: oneOf('all', 'complete', 'incomplete'),
    sort: oneOf('recent', 'oldest', 'size', 'length'),
  },
);
const listener = fields({}, { port: integer(1, 65535), host: oneOf(...LISTENER_HOSTS) });
const isListener = (v: unknown): v is Checked<typeof listener> =>
  listener(v) && (v.port !== undefined || v.host !== undefined);
const isJson = (v: unknown): v is JsonValue =>
  v === null ||
  string(v) ||
  bool(v) ||
  Number.isFinite(v) ||
  (Array.isArray(v) ? v.every(isJson) : object(v) && Object.values(v).every(isJson));
export const nativeReply = reply<Record<string, JsonValue>>(isJson);
export const CACHE_TEXT_LIMIT = 8192;
export const errorDetails: Guard<RpcErrorDetails> = fields(
  {},
  {
    core_error: fields({ code: string, message: string }, { details: object, retryable: bool }),
    http_status: integer(),
    retryable: bool,
    mayHaveBeenApplied: bool,
  },
);

export const coreResources = {
  engine: fields({ id: string, version: string }),
  models,
  resources: reply<ModelResources>((v) => integer()(v.loadedModels) && integer()(v.maxModels)),
  aliases: fields({ aliases: list(fields({ alias, modelId: id })) }),
  configuration,
  profiles: fields({
    profiles: list(
      reply<Required<ModelProfile>>(
        (v) => id(v.id) && string(v.name) && id(v.modelId) && isLoadOptions(v.options, v.modelId),
      ),
    ),
  }),
  nodes: fields({ nodes: list(node) }),
  metrics: fields({
    metrics: list(
      reply<{
        id: number;
        modelId: string;
        createdAt: string;
        usage: GenerationEvent['usage'] | null;
        metrics: GenerationEvent['metrics'] | null;
      }>((v) => integer()(v.id) && id(v.modelId) && string(v.createdAt)),
    ),
  }),
  downloads: fields({ downloads: list(download) }),
  download_directory: directory,
};

export const studioResources = {
  hardware: isHardware,
  policy,
  memory_policy: reply<RuntimeMemoryPolicy>(
    (v) => bytes(v.model_limit_bytes) && bytes(v.prefix_limit_bytes),
  ),
  status: reply<
    RuntimeStatus & {
      source: 'native-instances';
      active_requests: number;
      mtp_service_enabled: boolean;
    }
  >(
    (v) =>
      v.source === 'native-instances' &&
      integer()(v.active_requests) &&
      bool(v.mtp_service_enabled),
  ),
  instances: fields({ data: list(reply<RuntimeInstance>((v) => string(v.id) && string(v.state))) }),
  resources: reply<RuntimeResources>(
    (v) => typeof v.sampled_at === 'number' && list(object)(v.gpus),
  ),
  serving: reply<ServingStatistics>((v) => object(v.totals) && list(object)(v.activity)),
  catalog: fields({
    directory: string,
    data: list(reply<ModelArtifact>((v) => string(v.id) && string(v.name))),
  }),
  analysis: reply<CheckpointAnalysis>((v) => string(v.model_id) && list(object)(v.tensors)),
  cache_profile: fields({
    profile: nullable(reply<CacheProfile>((v) => integer()(v.max_context))),
  }),
  directory: reply<ModelDirectoryList>(
    (v) => integer()(v.model_file_count) && nullable(string)(v.current_path),
  ),
};
export type CoreValues = Shape<typeof coreResources>;
export type StudioValues = Shape<typeof studioResources>;
export type Resources = Omit<CoreValues, keyof StudioValues> &
  StudioValues & { service: Checked<typeof service> };
const coreParams = fields(
  {},
  { model: id, limit: integer(1, 1000), offset: integer(), refresh: bool },
);
const studioParams = { model: id, scope: oneOf('session', 'alltime'), path: text() };
export type CoreParams = Checked<typeof coreParams>;
export type StudioParams = Partial<Shape<typeof studioParams>>;
const keyOf =
  <T extends object>(table: T) =>
  (key: unknown): key is keyof T & string =>
    string(key) && Object.hasOwn(table, key);
const core = fields({ resource: keyOf(coreResources) }, { params: coreParams });
const studio = fields({ resource: keyOf(studioResources) }, studioParams);
const needsModel = (p: StudioParams & { resource: keyof StudioValues }) =>
  p.resource === 'analysis' || p.resource === 'cache_profile';
function coreRequest(v: unknown): v is Checked<typeof core> {
  if (!core(v)) return false;
  const allowed =
    v.resource === 'metrics'
      ? ['model', 'limit']
      : v.resource === 'downloads'
        ? ['limit', 'offset']
        : v.resource === 'models' || v.resource === 'nodes'
          ? ['refresh']
          : [];
  return Object.keys(v.params ?? {}).every((key) => allowed.includes(key));
}
function studioRequest(v: unknown): v is Checked<typeof studio> {
  if (!studio(v) || (needsModel(v) && !v.model)) return false;
  return (
    (v.model === undefined ||
      needsModel(v) ||
      ['status', 'instances', 'serving', 'directory'].includes(v.resource)) &&
    (v.path === undefined || v.resource === 'directory') &&
    (v.scope === undefined || v.resource === 'serving')
  );
}

type Kind = 'read' | 'query' | 'write';
interface Definition<I, O> {
  kind: Kind;
  input: Guard<I>;
  result: (value: unknown, input: I) => value is O;
  maintenance: boolean | ((input: I) => boolean);
}
function method<I, O>(
  kind: Kind,
  input: Guard<I>,
  result: (value: unknown, input: I) => value is O,
  maintenance: Definition<I, O>['maintenance'] = false,
  matches?: (value: O, input: I) => boolean,
): Definition<I, O> {
  return {
    kind,
    input,
    maintenance,
    result: (v, p): v is O => result(v, p) && (!matches || matches(v, p)),
  };
}
const sameId = (v: { id: string }, p: { id: string }) => v.id === p.id;
const removed = (v: { deleted: string }, p: { id: string }) => v.deleted === p.id;
const confirmedRemoval = method('write', removal, deleted, false, removed);
const modelWrite = method('write', settings, model, true, sameId);
const uuid = fields({ id: downloadId });
const confirmDownload = fields({ id: downloadId, confirmed });
const schema = {
  'core/read': method('read', coreRequest, (v, p): v is CoreValues[keyof CoreValues] =>
    coreResources[p.resource](v),
  ),
  'studio/read': method(
    'read',
    studioRequest,
    (v, p): v is StudioValues[keyof StudioValues] =>
      studioResources[p.resource](v) &&
      (p.resource !== 'analysis' || ('model_id' in v && v.model_id === p.model)),
    needsModel,
  ),
  'operations/list': method(
    'read',
    empty,
    fields({
      jobs: list(
        reply<Operation>(
          (v) =>
            id(v.id) &&
            string(v.kind) &&
            string(v.status) &&
            object(v.payload) &&
            typeof v.progress === 'number',
        ),
      ),
    }),
  ),
  'operations/remove': method('write', fields({ confirmed }, { id }), fields({ removed: bool })),
  'service/get': method('read', empty, service),
  'service/listen': method('write', isListener, service),
  'service/authentication': method(
    'write',
    authRequest,
    fields({ enabled: bool }, { token: string }),
    false,
    (v, p) => v.enabled === p.enabled,
  ),
  'policy/configure': method(
    'write',
    fields(
      {},
      {
        mtpEnabled: bool,
        residentBytes: nullable(integer(1)),
        weightBytes: nullable(integer(1)),
        prefixHotBytes: bytes,
        prefixRamBytes: bytes,
        prefixDiskBytes: bytes,
        cacheDirectory: nullable(absolute),
      },
    ),
    policy,
    true,
  ),
  'optimizations/list': method(
    'query',
    fields({ refresh: bool }),
    reply<OptimizationCatalog>((v) => list(object)(v.data)),
    true,
  ),
  'optimizations/job': method('read', byId, job, false, sameId),
  'optimizations/install': method('write', fields({ id, version: text(128) }), job),
  'optimizations/configure': method(
    'write',
    fields({ id, enabled: bool }),
    fields({ id, enabled: bool }),
    false,
    (v, p) => sameId(v, p) && v.enabled === p.enabled,
  ),
  'models/configuration-get': method('read', empty, configuration),
  'models/configuration-set': method(
    'write',
    fields(
      {},
      {
        defaults: options,
        maxModels: integer(1, 1024),
        maxRequests: integer(1, MAX_CONCURRENT_REQUESTS),
        memoryBudgetBytes: nullable(integer(1)),
        preferRemote: bool,
        localFallback: bool,
      },
    ),
    configuration,
  ),
  'models/discover': method('write', fields({ directory: absolute }), models, true),
  'models/register': method('write', fields({ path: absolute }), model),
  'models/get': method('read', byId, model, false, sameId),
  'models/status': method(
    'read',
    byId,
    reply<ModelStatus>((v) => model(v) && (v.runtime === undefined || object(v.runtime))),
    false,
    sameId,
  ),
  'models/load': modelWrite,
  'models/unload': method('write', fields({ id }, { force: bool }), model, true, sameId),
  'models/configure': modelWrite,
  'models/load-plan': method(
    'query',
    settings,
    reply<LoadPlan>((v) => bool(v.usable)),
    true,
  ),
  'models/analysis': method(
    'read',
    byId,
    reply<ModelAnalysis>((v) => object(v.tensors)),
    true,
  ),
  'models/capabilities': method('read', byId, nativeReply),
  'models/files': method('read', byId, fields({ files: list(file) })),
  'models/logs': method(
    'read',
    byId,
    fields({
      logs: list(fields({ time: string, message: string }) satisfies Guard<EngineLogEntry>),
    }),
  ),
  'models/deletion': method(
    'read',
    byId,
    fields({ token: text(512), files: list(file), bytes: integer() }),
  ),
  'models/delete': method(
    'write',
    fields({ id, token: text(512), confirmed }),
    deleted,
    false,
    removed,
  ),
  'models/cache': method(
    'write',
    fields(
      { id, action: oneOf('clear', 'trim', 'budget', 'refresh'), confirmed },
      { parameters: nativeReply },
    ),
    nativeReply,
    true,
  ),
  'models/cache-entries': method(
    'read',
    fields({ id }, { filters }),
    reply<CacheInventory>((v) => list(object)(v.entries) && integer()(v.count)),
  ),
  'models/cache-text': method(
    'read',
    fields(
      { id, namespace: text(255), entry: text(255) },
      { offset: integer(), limit: integer(1, CACHE_TEXT_LIMIT) },
    ),
    fields({
      text: string,
      tokens: integer(),
      characters: integer(),
      offset: integer(),
      limit: integer(),
    }),
  ),
  'models/cache-purge': method(
    'write',
    fields({ id, confirmed }, { namespace: text(255) }),
    fields({ releasedBytes: integer(), removed: integer(), failed: integer() }),
    true,
  ),
  'aliases/set': method(
    'write',
    fields({ alias, model: id }),
    fields({ alias, model: id }),
    false,
    (v, p) => v.alias === p.alias && v.model === p.model,
  ),
  'aliases/delete': method(
    'write',
    fields({ alias, confirmed }),
    fields({ deleted: alias }),
    false,
    (v, p) => v.deleted === p.alias,
  ),
  'nodes/save': method(
    'write',
    fields(
      {
        id: isNodeId,
        name: isNodeName,
        url: (v: unknown): v is string => text()(v) && isNodeUrl(v),
        enabled: bool,
      },
      {
        keyEnvironment: (v: unknown): v is string => string(v) && /^[A-Za-z_]\w*$/.test(v),
        models: (v: unknown): v is Record<string, string> =>
          object(v) && Object.entries(v).every(([k, value]) => id(k) && text(255)(value)),
      },
    ),
    node,
    false,
    sameId,
  ),
  'nodes/delete': confirmedRemoval,
  'profiles/save': method('write', profile, byId),
  'profiles/delete': confirmedRemoval,
  'downloads/create': method('write', downloadInput, download),
  'downloads/reuse': method(
    'query',
    downloadInput,
    fields({ files: list(fields({ path, reusable: bool, bytes: integer() })) }),
  ),
  'downloads/get': method('read', uuid, download, false, sameId),
  'downloads/cancel': method('write', uuid, download, false, sameId),
  'downloads/retry': method('write', confirmDownload, download, false, sameId),
  'downloads/delete': method('write', confirmDownload, deleted, false, removed),
  'downloads/configure-directory': method(
    'write',
    fields({ path: absolute, confirmed }),
    directory,
  ),
  'hub/search': method(
    'read',
    fields(
      { provider, query: (v: unknown): v is string => string(v) && v.length <= 512 },
      {
        format: oneOf('tq', 'gguf', 'hf', 'mlx'),
        sort: oneOf('downloads', 'likes', 'updated'),
        cursor: text(),
        limit: integer(1, 100),
      },
    ),
    fields({ models: list(summary), next: nullable(string) }),
  ),
  'hub/info': method(
    'read',
    reference,
    hubModel,
    false,
    (v, p) => v.provider === p.provider && v.repository === p.repository,
  ),
  'hub/readme': method('read', reference, fields({ text: nullable(string) })),
  'hub/official': method('read', fields({}, { refresh: bool }), official),
  'hub/official-local': method('read', empty, official),
  'hub/resolve': method(
    'query',
    fields({ provider, reference: text(2048) }),
    reference satisfies Guard<HubReference>,
  ),
  'hub/probe-sources': method(
    'query',
    fields({ provider, repository }, { revision, paths: list(path, 0, 20) }),
    fields({
      files: list(
        fields({ path, reachable: bool, status: nullable(integer()), size: bytes, ranges: bool }),
      ),
    }),
  ),
};

export type RpcMethod = keyof typeof schema;
export type RpcInputs = { [K in RpcMethod]: Checked<(typeof schema)[K]['input']> };
export type RpcValues = {
  [K in RpcMethod]: (typeof schema)[K] extends Definition<infer _I, infer O> ? O : never;
};
export const rpcSchema: { [K in RpcMethod]: Definition<RpcInputs[K], RpcValues[K]> } = schema;
export const isRpcMethod = keyOf(schema);

export function resolveRpc<K extends RpcMethod>(endpoint: K, payload: unknown) {
  const spec = rpcSchema[endpoint];
  if (!spec.input(payload)) return null;
  return {
    endpoint,
    kind: spec.kind,
    payload,
    maintenance:
      typeof spec.maintenance === 'function' ? spec.maintenance(payload) : spec.maintenance,
    validResult: (value: unknown): value is RpcValues[K] => spec.result(value, payload),
  };
}
export const isStudioResource = keyOf(studioResources);
export const isCoreResource = keyOf(coreResources);
export const pageResults: { [K in keyof Resources]: Guard<Resources[K]> } = {
  ...coreResources,
  ...studioResources,
  service,
};
