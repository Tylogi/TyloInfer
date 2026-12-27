import type { ListenerHost } from './rules/network.ts';
import type { ToastOptions } from './api/toast.ts';
import type {
  CheckpointAnalysis,
  HubDownloadReuseRequest,
  HubDownloadReuseResponse,
  HubModelInfo,
  HubModelSearchPage,
  HubModelSummary,
  JobResource,
  ModelArtifact,
  ModelCacheProfile,
  ModelDeletionPlan,
  ModelDirectoryList,
  OfficialModelList,
  OfficialModelSource,
  RealtimeCapabilities,
  RuntimeCapabilities,
  RuntimeInstance,
  RuntimeListener,
  RuntimeLogEntry,
  RuntimeMetricSnapshot,
  RuntimeModel,
  RuntimeResources,
  RuntimeStatus,
  ServingStatistics,
  VoiceOutputComponentStatus,
} from './api/index.ts';
import type {
  KvMemorySettings,
  KvQuantizationSettings,
  PrefixCacheFilters,
  PrefixCacheInventory,
  PrefixCacheText,
  QsaKvOffloadInfo,
  QsaKvStorageSettings,
  RuntimeAuthenticationPolicy,
  RuntimeContextPolicy,
  RuntimeMemoryPolicy,
  YarnContextInfo,
} from './api/runtime-settings.ts';
import type {
  DownloadDirectoryStatus,
  ModelLoadContextSettings,
  ModelLoadPlan,
  ModelLoadPlanQuery,
} from './api/load.ts';
import type { OptimizationCatalog, OptimizationJob } from './api/optimizations.ts';
import type { RemoteNode, RemoteNodeInput } from './api/connections.ts';

// Service shapes the shared display layer is handed by each application.
// Studio implements them with HTTP and its own stores; the plugin Client
// implements them with host RPC. The shared layer only sees these shapes.

export interface SharedToast {
  success: (message: string, options?: ToastOptions) => string;
  warning: (message: string, options?: ToastOptions) => string;
  error: (message: string, options?: ToastOptions) => string;
}

export type UseModelCacheProfiles = (
  models: string[],
  enabled?: boolean,
) => {
  cacheProfiles: Record<string, ModelCacheProfile | null>;
  cacheErrors: Record<string, string>;
};

export interface SharedRuntimeContext {
  instances: RuntimeInstance[];
  runtime: RuntimeStatus | null;
  ready: boolean;
  connectionRevision: number;
  reloadingInstances: Record<string, number>;
  reloadModelContext: (
    instanceId: string,
    contextSize: number | null,
    yarnEnabled?: boolean,
    qsaKvOffload?: QsaKvStorageSettings,
    kvQuantization?: KvQuantizationSettings,
    kvMemory?: KvMemorySettings,
  ) => Promise<JobResource>;
  addJob: (job: JobResource) => void;
}

export type RepositorySource = Pick<OfficialModelSource, 'provider' | 'repo_id' | 'revision'>;
export interface BrowseHubOptions<Signal> {
  formats: ('tq' | 'gguf' | 'mlx')[];
  sort: 'relevance' | 'downloads' | 'likes' | 'updated';
  direction: 'asc' | 'desc';
  cursor?: string | null;
  signal?: Signal;
}

interface ModelLoadPolicy {
  jev_weights?: 'stream' | 'vram';
  pin?: boolean;
  idle_ttl_seconds?: number | null;
  device_ids?: string[];
  context_management?: ModelLoadContextSettings;
  gguf_companions?: string[];
  dflash2_artifact_id?: string | null;
  mtp_artifact_id?: string | null;
  mtp_enabled?: boolean;
  load_native_mtp?: boolean;
  deterministic?: boolean;
  replace_instance_id?: string;
}

export interface SearchHubOptions<Signal> {
  format?: 'all' | 'tq' | 'gguf' | 'mlx';
  sort?: 'downloads' | 'likes' | 'updated';
  limit?: number;
  signal?: Signal;
}

export interface AnalysisServices<Signal> {
  checkpointAnalysis(modelId: string, signal?: Signal): Promise<CheckpointAnalysis>;
}
export interface DownloadServices<Signal> {
  browseHubModels(
    provider: HubModelSummary['provider'],
    query: string,
    options: BrowseHubOptions<Signal>,
  ): Promise<HubModelSearchPage>;
  downloadReuse(
    payload: HubDownloadReuseRequest,
    signal?: Signal,
  ): Promise<HubDownloadReuseResponse>;
  downloadDirectory(): Promise<DownloadDirectoryStatus>;
  configureDownloadDirectory(directoryId: string | null): Promise<DownloadDirectoryStatus>;
  configureDownloadReclaim(evictPrefixCache: boolean): Promise<DownloadDirectoryStatus>;
  probeDownloadSources(
    sources: RepositorySource[],
    signal?: Signal,
  ): Promise<{
    data: {
      provider: HubModelSummary['provider'];
      repo_id: string;
      bytes_per_second: number;
      route?: 'direct' | 'proxy';
    }[];
  }>;
}

export interface SharedModelsApi<Signal>
  extends DownloadServices<Signal>, AnalysisServices<Signal> {
  modelArtifacts(refresh?: boolean, includeComponents?: boolean): Promise<ModelArtifact[]>;
  modelDirectories(
    directoryId?: string | null,
    path?: string | null,
    signal?: Signal,
  ): Promise<ModelDirectoryList>;
  modelArtifactDirectory(modelId: string): Promise<ModelDirectoryList>;
  modelDeletionPlan(modelId: string): Promise<ModelDeletionPlan>;
  deleteModel(
    modelId: string,
    token: string,
  ): Promise<{
    files: number;
    total_bytes: number;
  }>;
  modelCacheProfile(
    modelId: string,
    signal?: Signal,
    includeRecurrent?: boolean,
  ): Promise<ModelCacheProfile | null>;
  openModelDirectory(directoryId: string): Promise<{
    opened: boolean;
  }>;
  registerModelDirectory(directoryId: string): Promise<ModelArtifact[]>;
  loadModel(
    model: string,
    contextSize?: number | null,
    prefillChunkSize?: number | 'auto',
    policy?: ModelLoadPolicy,
  ): Promise<{
    operation_id: string;
    status: 'accepted';
  }>;
  modelLoadPlan(id: string, params: ModelLoadPlanQuery, signal?: Signal): Promise<ModelLoadPlan>;
  unloadModel(
    instanceId: string,
    force?: boolean,
  ): Promise<{
    operation_id: string;
    status: 'accepted';
  }>;
  searchHubModels(
    provider: HubModelSummary['provider'],
    query: string,
    options?: SearchHubOptions<Signal>,
  ): Promise<HubModelSummary[]>;
  hubModelReadme(
    model: Pick<HubModelInfo, 'provider' | 'repo_id' | 'revision'>,
    signal?: Signal,
  ): Promise<{
    content: string | null;
  }>;
  officialHubModels(refresh?: boolean, signal?: Signal): Promise<OfficialModelList>;
  resolveHubModel(
    reference: string,
    fallbackProvider: HubModelSummary['provider'],
    signal?: Signal,
  ): Promise<HubModelInfo>;
  hubModelInfo(
    provider: HubModelSummary['provider'],
    repoId: string,
    revision?: string,
    signal?: Signal,
  ): Promise<HubModelInfo>;
}

export type InstancePolicy = {
  pinned?: boolean;
  idle_ttl_seconds?: number | null;
  dflash2_enabled?: boolean;
  mtp_enabled?: boolean;
};

export type ListenerChange = number | { host: ListenerHost };

export interface AliasServices {
  modelAliases(): Promise<{
    aliases: Record<string, string>;
  }>;
  configureModelAliases(aliases: Record<string, string>): Promise<{
    aliases: Record<string, string>;
  } | null>;
}
export interface SharedRuntimeApi<Signal> extends AliasServices {
  servingStatistics(scope: 'session' | 'alltime', signal?: Signal): Promise<ServingStatistics>;
  authenticationPolicy(): Promise<RuntimeAuthenticationPolicy>;
  configureAuthenticationPolicy(
    enabled: boolean,
    apiKey?: string,
  ): Promise<RuntimeAuthenticationPolicy>;
  qsaKvOffloadInfo(
    instanceId: string,
    targetContext: number,
    signal?: Signal,
  ): Promise<QsaKvOffloadInfo>;
  configureQsaKvOffload(
    instanceId: string,
    policy: Pick<QsaKvOffloadInfo['policy'], 'enabled' | 'budget_bytes'>,
  ): Promise<{
    operation_id: string;
  }>;
  inferencePolicy(): Promise<{
    mtp_enabled: boolean;
  }>;
  configureInferencePolicy(mtpEnabled: boolean): Promise<{
    mtp_enabled: boolean;
  }>;
  prefixCacheEntries(
    namespace?: string,
    offset?: number,
    signal?: Signal,
    filters?: PrefixCacheFilters,
  ): Promise<PrefixCacheInventory>;
  prefixCacheText(
    namespace: string,
    block: string,
    offset?: number,
    signal?: Signal,
  ): Promise<PrefixCacheText>;
  purgePrefixCache(namespace?: string): Promise<{
    released_bytes: number;
    removed_blocks: number;
    failed_blocks: number;
  }>;
  runtimeResources(signal?: Signal): Promise<RuntimeResources>;
  memoryPolicy(): Promise<RuntimeMemoryPolicy>;
  configureMemoryPolicy(
    policy: Partial<
      Pick<
        RuntimeMemoryPolicy,
        | 'total_limit_bytes'
        | 'model_limit_bytes'
        | 'prefix_limit_bytes'
        | 'prefix_disk_limit_bytes'
        | 'prefix_ram_limit_bytes'
        | 'prefix_directory'
      >
    >,
  ): Promise<{
    operation_id: string;
  }>;
  runtimeListener(): Promise<RuntimeListener>;
  configureRuntimeListener(
    change: ListenerChange,
    protocol?: 'openai' | 'anthropic',
  ): Promise<{ host: string; port: number }>;
  runtimeCapabilities(instanceId?: string | null): Promise<RuntimeCapabilities>;
  runtimeStatus(instanceId?: string | null): Promise<RuntimeStatus>;
  runtimeModels(): Promise<RuntimeModel[]>;
  runtimeInstances(): Promise<RuntimeInstance[]>;
  configureInstance(instanceId: string, policy: InstancePolicy): Promise<RuntimeInstance>;
  runtimeMetrics(limit?: number, signal?: Signal, since?: string): Promise<RuntimeMetricSnapshot[]>;
  runtimeLogs(limit?: number, signal?: Signal, after?: number): Promise<RuntimeLogEntry[]>;
  realtimeCapabilities(): Promise<RealtimeCapabilities>;
  voiceOutputComponent(): Promise<VoiceOutputComponentStatus>;
  installVoiceOutputComponent(): Promise<{
    operation_id: string;
    status: 'accepted';
  }>;
  activateVoiceOutputComponent(): Promise<{
    active: boolean;
    reason?: string;
    error?: string;
  }>;
  reloadRuntime(contextSize: number, instanceId?: string): Promise<RuntimeStatus>;
  contextPolicy(): Promise<RuntimeContextPolicy>;
  configureContextPolicy(
    policy: Pick<RuntimeContextPolicy, 'max_context_size'>,
  ): Promise<RuntimeContextPolicy>;
  reloadGlobalContextCap(): Promise<JobResource>;
  yarnContextInfo(instanceId: string): Promise<YarnContextInfo>;
  configureContext(
    contextSize: number | null,
    instanceId: string,
    yarnEnabled?: boolean,
    qsaKvOffload?: QsaKvStorageSettings,
    kvQuantization?: KvQuantizationSettings,
    kvMemory?: KvMemorySettings,
  ): Promise<JobResource>;
  clearRuntimeCache(instanceId?: string): Promise<
    RuntimeStatus & {
      released_snapshots: number;
    }
  >;
  trimRuntimeCache(
    targetBytes?: number,
    instanceId?: string,
  ): Promise<
    RuntimeStatus & {
      released_bytes: number;
      target_bytes: number;
    }
  >;
}

export interface OptimizationServices<Signal> {
  optimizations(refresh: boolean, signal?: Signal): Promise<OptimizationCatalog>;
  installOptimization(id: string, version: string, signal?: Signal): Promise<OptimizationJob>;
  configureOptimization(id: string, enabled: boolean, signal?: Signal): Promise<unknown>;
  optimizationJob(id: string, signal?: Signal): Promise<OptimizationJob>;
}

export interface MemoryPolicyServices {
  memoryPolicy(): Promise<RuntimeMemoryPolicy>;
  configureMemoryPolicy(request: Partial<RuntimeMemoryPolicy>): Promise<{
    operation_id: string;
    status?: string;
  } | null>;
  getJob(id: string): Promise<JobResource>;
}

export interface RemoteNodeServices {
  remoteNodes(refresh?: boolean): Promise<RemoteNode[]>;
  createRemoteNode(request: RemoteNodeInput): Promise<unknown>;
  deleteRemoteNode(id: string): Promise<unknown>;
}

export interface DownloadReuse {
  checking: boolean;
  reusableFiles: Record<string, number>;
}

export interface RepositoryCache {
  peek(source: RepositorySource): HubModelInfo | undefined;
  read(source: RepositorySource): Promise<HubModelInfo>;
  preload(sources: RepositorySource[]): void;
  cancelPending(): void;
}
export interface ModelBrowserServices<Signal> {
  repositoryCache?: RepositoryCache;
  modelsApi: Pick<
    SharedModelsApi<Signal>,
    | 'officialHubModels'
    | 'hubModelInfo'
    | 'probeDownloadSources'
    | 'browseHubModels'
    | 'resolveHubModel'
    | 'hubModelReadme'
  > & { localOfficialHubModels?: (signal?: Signal) => Promise<OfficialModelList> };
  createJob: (kind: string, payload: Record<string, unknown>) => Promise<JobResource | null>;
  openExternal: (url: string) => Promise<unknown>;
  useDownloadReuse: (payload: HubDownloadReuseRequest | null, refreshKey: string) => DownloadReuse;
}
