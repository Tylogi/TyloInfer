import { isHttpUrl } from '@contracts/rules/network';
import type { ModelBrowserServices } from '@contracts/services';
import {
  browseParams,
  browseResults,
  reuseInput,
  reuseView,
  hubInfo,
  officialCatalog,
} from '@contracts/catalog/repository';
import { downloadJob, downloadTarget, matchingDownloadFiles } from '@contracts/catalog/downloads';
import { useDownloadReuseView } from '@ui/features/models/useDownloadReuseView';
import { RepositoryMetadata } from '@contracts/services/repositoryMetadata';
import type { PageApi } from './page-api';
import type { DownloadRequest, DownloadSnapshot } from '@contracts/api/downloads';
import type { HubProvider, OfficialModels } from '@contracts/api/hub';
import type { HubDownloadReuseRequest } from '@contracts/api';

const repositories = new WeakMap<PageApi, RepositoryMetadata<AbortSignal>>();

export function downloadServices(
  api: PageApi,
  create: (request: DownloadRequest) => Promise<DownloadSnapshot | null>,
): ModelBrowserServices<AbortSignal> {
  async function catalogWithHardware(request: Promise<OfficialModels>, signal?: AbortSignal) {
    const [catalog, hardware] = await Promise.all([
      request,
      api.read('hardware', {}, signal).catch(() => undefined),
    ]);
    signal?.throwIfAborted();
    return officialCatalog(catalog, hardware);
  }

  const info = (
    provider: HubProvider,
    repository: string,
    revision?: string,
    signal?: AbortSignal,
  ) => api.info({ provider, repository, ...(revision ? { revision } : {}) }, signal);
  const hubModelInfo: ModelBrowserServices<AbortSignal>['modelsApi']['hubModelInfo'] = async (
    provider,
    repository,
    revision,
    signal,
  ) => hubInfo(await info(provider, repository, revision, signal));
  let repositoryCache = repositories.get(api);
  if (!repositoryCache) {
    repositoryCache = new RepositoryMetadata(AbortController, hubModelInfo);
    repositories.set(api, repositoryCache);
  }
  const reuse = async (request: HubDownloadReuseRequest, signal?: AbortSignal) => {
    return reuseView((await api.reuse(reuseInput(request), signal)).files);
  };
  return {
    repositoryCache,
    modelsApi: {
      hubModelInfo,
      officialHubModels: (refresh, signal) =>
        catalogWithHardware(api.official({ refresh: Boolean(refresh) }, signal), signal),
      localOfficialHubModels: (signal) => catalogWithHardware(api.officialLocal(signal), signal),
      resolveHubModel: async (reference, provider, signal) => {
        const resolved = await api.resolve({ reference, provider }, signal);
        return hubInfo(
          await info(resolved.provider, resolved.repository, resolved.revision, signal),
        );
      },
      hubModelReadme: async (model, signal) => ({
        content: (
          await api.readme(
            { provider: model.provider, repository: model.repo_id, revision: model.revision },
            signal,
          )
        ).text,
      }),
      browseHubModels: async (provider, query, options) => {
        const result = await api.search(
          { provider, query, ...browseParams(options) },
          options.signal,
        );
        return browseResults(result, options);
      },
      probeDownloadSources: () =>
        Promise.reject(new Error('Automatic source speed checks are unavailable.')),
    },
    createJob: async (kind, payload) => {
      const { input, include } = downloadTarget(kind, payload);
      const model = await info(input.provider, input.repository, input.revision);
      if (include.length) input.files = matchingDownloadFiles(model.files, include);
      const result = await create(input);
      return result ? downloadJob(result) : null;
    },
    useDownloadReuse: (payload, refreshKey) => useDownloadReuseView(payload, refreshKey, reuse),
    openExternal: (value) => {
      try {
        const url = new URL(value);
        if (!isHttpUrl(value)) throw new Error('Invalid repository URL');
        return Promise.resolve(window.open(url.href, '_blank', 'noopener,noreferrer'));
      } catch (cause) {
        return Promise.reject(cause instanceof Error ? cause : new Error(String(cause)));
      }
    },
  };
}
