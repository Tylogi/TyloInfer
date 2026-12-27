import { isHttpUrl } from '@contracts/rules/network';
import type { ModelBrowserServices } from '@contracts/services';
import { hubSummary, hubInfo, officialCatalog } from '@contracts/catalog/repository';
import { downloadJob, downloadTarget, selectDownloadFiles } from '@contracts/catalog/downloads';
import { useDownloadReuseView } from '@ui/features/models/useDownloadReuseView';
import { RepositoryMetadata } from '@ui/services/repositoryMetadata';
import type { PageApi } from './page-api';
import type { DownloadRequest, Download } from '@contracts/api/downloads';
import type { HubProvider, OfficialModels } from '@contracts/api/hub';
import type { HubDownloadReuseRequest } from '@contracts/api';

const repositories = new WeakMap<PageApi, RepositoryMetadata>();

export function downloadServices(
  api: PageApi,
  create: (request: DownloadRequest) => Promise<Download | null>,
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
    repositoryCache = new RepositoryMetadata(hubModelInfo);
    repositories.set(api, repositoryCache);
  }
  const reuse = async (request: HubDownloadReuseRequest, signal?: AbortSignal) => {
    const result = await api.reuse(
      {
        provider: request.provider,
        repository: request.repo_id,
        ...(request.revision ? { revision: request.revision } : {}),
        directory: request.destination,
      },
      signal,
    );
    return {
      reusable_files: Object.fromEntries(
        result.files.filter((file) => file.reusable).map((file) => [file.path, file.bytes]),
      ),
    };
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
          {
            provider,
            query,
            ...(options.formats.length === 1 ? { format: options.formats[0] } : {}),
            ...(options.sort !== 'relevance' ? { sort: options.sort } : {}),
            ...(options.cursor ? { cursor: options.cursor } : {}),
          },
          options.signal,
        );
        const models = result.models.filter(
          (model) =>
            options.formats.length !== 2 ||
            options.formats.some(
              (format) =>
                model.tags.includes(format) ||
                model.repository.toLowerCase().endsWith(`-${format}`),
            ),
        );
        return {
          data: (options.direction === 'asc' ? [...models].reverse() : models).map(hubSummary),
          next_cursor: result.next,
        };
      },
      probeDownloadSources: () =>
        Promise.reject(new Error('Automatic source speed checks are unavailable.')),
    },
    createJob: async (kind, payload) => {
      if (!/^download\.(huggingface|modelscope)$/.test(kind))
        throw new Error('Unknown download source.');
      const provider = kind.slice(9) as DownloadRequest['provider'];
      const { repository, directory, revision } = downloadTarget(payload);
      const model = await info(provider, repository, revision);
      const files =
        Array.isArray(payload.include) && payload.include.length
          ? selectDownloadFiles(
              model.files.map((file) => file.path),
              payload.include as string[],
            )
          : undefined;
      if (files && !files.length) throw new Error('No matching files in this repository.');
      const result = await create({
        provider,
        repository,
        ...(revision ? { revision } : {}),
        directory,
        ...(files ? { files } : {}),
      });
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
