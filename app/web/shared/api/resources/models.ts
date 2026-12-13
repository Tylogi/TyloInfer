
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
} from '@shared/types/api';
import { request } from '../client';
import * as native from '../nativeModels';
import * as catalog from '../nativeCatalog';
import * as directories from '../nativeDirectories';
import type { KvQuantizationSettings } from './runtime';

import type {
  ModelLoadContextSettings,
  ModelLoadPlan,
  ModelLoadPlanQuery,
  DownloadDirectoryStatus,
} from '@shared/types/models';

export type {
  ModelLoadContextSettings,
  ModelLoadPlan,
  ModelLoadPlanQuery,
  DownloadDirectoryStatus,
};

export const modelsApi = {
  browseHubModels: catalog.browseHubModels,
  downloadReuse: catalog.downloadReuse,
  downloadDirectory: catalog.downloadDirectory,
  configureDownloadDirectory: catalog.configureDownloadDirectory,
  configureDownloadReclaim: catalog.configureDownloadReclaim,
  async probeDownloadSources(sources: { provider: HubModelSummary['provider']; repo_id: string; revision?: string | null }[], signal?: AbortSignal) {
    return { data: await Promise.all(sources.map(async source => ({ provider: source.provider, repo_id: source.repo_id,
      bytes_per_second: (await request<{ bytesPerSecond: number }>('/api/hub/speed', { method: 'POST',
        body: JSON.stringify({ provider: source.provider, repository: source.repo_id, revision: source.revision ?? undefined }), signal })).bytesPerSecond }))) };
  },

  modelArtifacts: native.modelArtifacts,


  modelDirectories: directories.modelDirectories,
  modelArtifactDirectory: directories.modelArtifactDirectory,

  modelDeletionPlan: native.modelDeletionPlan,

  deleteModel: native.deleteModel,

  checkpointAnalysis: native.checkpointAnalysis,

  modelCacheProfile: native.modelCacheProfile,

  openModelDirectory: directories.openModelDirectory,


  registerModelDirectory: native.registerModelDirectory,


  loadModel: native.loadModel,

  modelLoadPlan: native.modelLoadPlan,


  unloadModel: native.unloadModel,
  saveModelSettings: native.saveModelSettings,


  searchHubModels: catalog.searchHubModels,

  hubModelReadme: catalog.hubModelReadme,


  officialHubModels: catalog.officialHubModels,


  resolveHubModel: catalog.resolveHubModel,


  hubModelInfo: catalog.hubModelInfo,


};

export type { QsaCacheMode } from '@shared/types/models';
