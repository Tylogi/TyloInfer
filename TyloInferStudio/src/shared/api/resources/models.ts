
import type {
  ModelArtifact,
  ModelDeletionPlan,
  ModelCacheProfile,
  CheckpointAnalysis,
  ModelDirectoryList,
  HubModelSummary,
  HubModelSearchPage,
  HubModelInfo,
  HubDownloadReuseRequest,
  HubDownloadReuseResponse,
  OfficialModelList,
} from '../types';
import { request } from '../client';
import type { KvQuantizationSettings } from './runtime';

export type QsaCacheMode = 'automatic' | 'affine8' | 'tq4' | 'adaptive';
export interface ModelLoadContextSettings {
  automatic: boolean;
  ssd_kv: boolean;
  ram_preallocated: boolean;
  vram_preallocated: boolean;
  kv_quantization: KvQuantizationSettings;
  qsa_mode?: QsaCacheMode;
}

export interface DownloadDirectoryStatus {
  directory: string | null;
  actual_directory: string;
  default_directory: string;
  disk_total_bytes?: number | null;
  disk_free_bytes?: number | null;
  disk_available_bytes?: number | null;
  download_reserved_bytes?: number;
  reclaimable_prefix_bytes?: number;
  evict_prefix_cache?: boolean;
}

export const modelsApi = {
  browseHubModels(provider: HubModelSummary['provider'], query: string, options: {
    formats: ('tq' | 'gguf' | 'mlx')[]; sort: 'relevance' | 'downloads' | 'likes' | 'updated';
    direction: 'asc' | 'desc'; cursor?: string | null; signal?: AbortSignal;
  }): Promise<HubModelSearchPage> {
    const params = new URLSearchParams({ provider, query, formats: options.formats.join(','),
      sort: options.sort, direction: options.direction, limit: '40', browse: 'true' });
    if (options.cursor) params.set('cursor', options.cursor);
    return request(`/api/hub/models?${params}`, { signal: options.signal });
  },
  downloadReuse(payload: HubDownloadReuseRequest, signal?: AbortSignal): Promise<HubDownloadReuseResponse> {
    return request('/api/hub/download-reuse', { method: 'POST', body: JSON.stringify(payload), signal });
  },
  downloadDirectory(): Promise<DownloadDirectoryStatus> {
    return request('/api/hub/download-directory');
  },
  configureDownloadDirectory(directoryId: string | null): Promise<DownloadDirectoryStatus> {
    return request('/api/hub/download-directory', { method: 'PUT', body: JSON.stringify({ directory_id: directoryId }) });
  },
  configureDownloadReclaim(evictPrefixCache: boolean): Promise<DownloadDirectoryStatus> {
    return request('/api/hub/download-directory', { method: 'PUT', body: JSON.stringify({ evict_prefix_cache: evictPrefixCache }) });
  },
  probeDownloadSources(sources: { provider: HubModelSummary['provider']; repo_id: string; revision?: string | null }[], signal?: AbortSignal): Promise<{
    data: { provider: HubModelSummary['provider']; repo_id: string; bytes_per_second: number; route?: 'direct' | 'proxy' }[];
  }> {
    return request('/api/hub/download-sources/probe', { method: 'POST', body: JSON.stringify({ sources }), signal });
  },

  async modelArtifacts(refresh = false, includeComponents = false): Promise<ModelArtifact[]> {
    return (
      await request<{ data: ModelArtifact[] }>(`/api/models${refresh || includeComponents ? `?${new URLSearchParams({ ...(refresh ? { refresh: 'true' } : {}), ...(includeComponents ? { include_components: 'true' } : {}) })}` : ''}`)
    ).data;
  },


  modelDirectories(directoryId?: string | null, path?: string | null, signal?: AbortSignal): Promise<ModelDirectoryList> {
    const query = new URLSearchParams();
    if (directoryId) query.set('directory_id', directoryId);
    else if (path?.trim()) query.set('path', path.trim());
    const suffix = query.size ? `?${query.toString()}` : '';
    return request(`/api/models/directories${suffix}`, { signal });
  },

  modelArtifactDirectory(modelId: string): Promise<ModelDirectoryList> {
    return request(`/api/models/${encodeURIComponent(modelId)}/directory`);
  },

  modelDeletionPlan(modelId: string): Promise<ModelDeletionPlan> {
    return request(`/api/models/${encodeURIComponent(modelId)}/deletion`);
  },

  deleteModel(modelId: string, token: string): Promise<{ files: number; total_bytes: number }> {
    return request(`/api/models/${encodeURIComponent(modelId)}/delete`, {
      method: 'POST', body: JSON.stringify({ token }),
    });
  },

  checkpointAnalysis(modelId: string, signal?: AbortSignal): Promise<CheckpointAnalysis> {
    return request(`/api/models/${encodeURIComponent(modelId)}/analysis`, { signal });
  },

  modelCacheProfile(modelId: string, signal?: AbortSignal, includeRecurrent = false): Promise<ModelCacheProfile | null> {
    return request(`/api/models/${encodeURIComponent(modelId)}/cache-profile${includeRecurrent ? '?include_recurrent=true' : ''}`, { signal });
  },

  openModelDirectory(directoryId: string): Promise<{ opened: boolean }> {
    return request('/api/models/directories/open', {
      method: 'POST', body: JSON.stringify({ directory_id: directoryId }),
    });
  },


  async registerModelDirectory(directoryId: string): Promise<ModelArtifact[]> {
    return (
      await request<{ data: ModelArtifact[] }>('/api/models/directories/register', {
        method: 'POST',
        body: JSON.stringify({ directory_id: directoryId }),
      })
    ).data;
  },

  /** Submit a native artifact load, rejecting explicit options the server cannot honor. */
  loadModel(
    artifactId: string,
    contextSize: number | null = null,
    prefillChunkSize: number | 'auto' = 'auto',
    options: { jev_weights?: 'stream' | 'vram'; jev_priority?: 'primary' | 'jev'; pin?: boolean; idle_ttl_seconds?: number | null; device_ids?: string[]; context_management?: ModelLoadContextSettings; gguf_companions?: string[]; continuous_batching?: number; kv_allocation?: 'safe' | 'streaming'; yarn_enabled?: boolean; dflash2_artifact_id?: string } = {},
  ): Promise<{ operation_id: string; status: 'accepted' }> {
    const context = options.context_management;
    return request('/api/models/load', {
      method: 'POST',
      body: JSON.stringify({
        artifact_id: artifactId,
        ...(options.dflash2_artifact_id ? { dflash2_artifact_id: options.dflash2_artifact_id } : {}),
        requirements: {
          ...(contextSize == null ? {} : { context_size: contextSize }),
          ...(prefillChunkSize === 'auto' ? {} : { prefill_chunk_size: prefillChunkSize }),
          jev_weights: options.jev_weights,
          jev_priority: options.jev_priority,
          continuous_batching: options.continuous_batching,
          kv_allocation: options.kv_allocation,
          yarn_enabled: options.yarn_enabled,
          ...(context && !context.automatic ? { context_management: {
            automatic: context.automatic, ssd_kv: context.ssd_kv,
            ram_preallocated: context.ram_preallocated, vram_preallocated: context.vram_preallocated,
            kv_quantization: context.kv_quantization, qsa_mode: context.qsa_mode,
          } } : {}),
          ...(options.device_ids?.length ? { device_ids: options.device_ids } : {}),
          ...(options.gguf_companions?.length ? { gguf_companions: options.gguf_companions } : {}),
        },
        policy: { pin: options.pin ?? false, ...(!options.pin && options.idle_ttl_seconds != null ? { idle_ttl_seconds: options.idle_ttl_seconds } : {}) },
      }),
    });
  },


  unloadModel(
    instanceId: string,
    force = false,
  ): Promise<{ operation_id: string; status: 'accepted' }> {
    return request('/api/models/unload', {
      method: 'POST',
      body: JSON.stringify({ instance_id: instanceId, force }),
    });
  },


  async searchHubModels(
    provider: HubModelSummary['provider'],
    query: string,
    options: { format?: 'all' | 'tq' | 'gguf' | 'mlx'; sort?: 'downloads' | 'likes' | 'updated'; limit?: number; signal?: AbortSignal } = {},
  ): Promise<HubModelSummary[]> {
    const params = new URLSearchParams({ provider, query, limit: String(options.limit ?? 40), format: options.format ?? 'all', sort: options.sort ?? 'downloads' });
    return (await request<{ data: HubModelSummary[] }>(`/api/hub/models?${params}`, { signal: options.signal })).data;
  },

  hubModelReadme(model: Pick<HubModelInfo, 'provider' | 'repo_id' | 'revision'>, signal?: AbortSignal): Promise<{ content: string | null }> {
    const [owner, name] = model.repo_id.split('/');
    return request(`/api/hub/models/${model.provider}/${encodeURIComponent(owner)}/${encodeURIComponent(name)}/readme?${new URLSearchParams({ revision: model.revision })}`, { signal });
  },


  officialHubModels(refresh = false, signal?: AbortSignal): Promise<OfficialModelList> {
    return request(`/api/hub/official${refresh ? '?refresh=true' : ''}`, { signal });
  },


  resolveHubModel(
    reference: string,
    fallbackProvider: HubModelSummary['provider'],
    signal?: AbortSignal,
  ): Promise<HubModelInfo> {
    return request('/api/hub/resolve', {
      method: 'POST',
      signal,
      body: JSON.stringify({
        reference,
        fallback_provider: fallbackProvider,
      }),
    });
  },


  hubModelInfo(
    provider: HubModelSummary['provider'],
    repoId: string,
    revision?: string,
    signal?: AbortSignal,
  ): Promise<HubModelInfo> {
    const [owner, name] = repoId.split('/', 2);
    const suffix = revision ? `?revision=${encodeURIComponent(revision)}` : '';
    return request(
      `/api/hub/models/${provider}/${encodeURIComponent(owner)}/${encodeURIComponent(name)}${suffix}`, { signal },
    );
  },

};
