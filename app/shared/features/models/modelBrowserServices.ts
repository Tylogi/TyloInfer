import type { SharedModelsApi } from '../../types/models-api';
import type { HubDownloadReuseRequest, JobResource, OfficialModelList } from '../../types/api';
import type { DownloadReuse } from './useDownloadReuseView';
import type { RepositoryMetadata } from './repositoryMetadata';

export interface ModelBrowserServices {
  repositoryCache?: RepositoryMetadata;
  modelsApi: Pick<
    SharedModelsApi,
    | 'officialHubModels'
    | 'hubModelInfo'
    | 'probeDownloadSources'
    | 'browseHubModels'
    | 'resolveHubModel'
    | 'hubModelReadme'
  > & { localOfficialHubModels?: (signal?: AbortSignal) => Promise<OfficialModelList> };
  createJob: (kind: string, payload: Record<string, unknown>) => Promise<JobResource | null>;
  openExternal: (url: string) => Promise<unknown>;
  useDownloadReuse: (payload: HubDownloadReuseRequest | null, refreshKey: string) => DownloadReuse;
}
