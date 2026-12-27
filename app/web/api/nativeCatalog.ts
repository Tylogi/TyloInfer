import type { BrowseHubOptions, SearchHubOptions } from '@contracts/services';
import type { DownloadDirectoryStatus } from '@contracts/api/load';
import type {
  HubModelInfo,
  OfficialModelList,
  HubDownloadReuseRequest,
  HubDownloadReuseResponse,
} from '@contracts/api';
import type { HubProvider } from '@contracts/api/hub';
import { recommendedCatalog, groupRecommendations } from '@contracts/catalog/recommended';
import { RepositoryMetadata } from '@ui/services/repositoryMetadata';
import { hubApi } from './resources/hub';
import { downloadsApi } from './resources/downloads';
import { hardware } from './nativeState';
import { request } from './client';
const metadata = new RepositoryMetadata(hubApi.get);
export { hubSummary, hubInfo } from '@contracts/catalog/repository';
import { hubSummary, hubInfo, officialCatalog } from '@contracts/catalog/repository';
export async function hubModelInfo(
  provider: HubProvider,
  repoId: string,
  revision?: string,
  signal?: AbortSignal,
) {
  signal?.throwIfAborted();
  const result = await metadata.read({ provider, repo_id: repoId, revision });
  signal?.throwIfAborted();
  return hubInfo(result);
}
export async function resolveHubModel(
  reference: string,
  fallbackProvider: HubProvider,
  signal?: AbortSignal,
) {
  const r = await hubApi.resolve(reference, fallbackProvider, signal);
  return hubModelInfo(r.provider, r.repository, r.revision, signal);
}
export async function browseHubModels(
  provider: HubProvider,
  query: string,
  options: BrowseHubOptions<AbortSignal>,
) {
  const result = await hubApi.search(provider, query, {
    format: options.formats.length === 1 ? options.formats[0] : undefined,
    sort: options.sort === 'relevance' ? undefined : options.sort,
    cursor: options.cursor ?? undefined,
    signal: options.signal,
  });
  const list = result.models.filter(
    (m) =>
      options.formats.length !== 2 ||
      options.formats.some(
        (format) => m.tags.includes(format) || m.repository.toLowerCase().endsWith(`-${format}`),
      ),
  );
  return {
    data: (options.direction === 'asc' ? [...list].reverse() : list).map(hubSummary),
    next_cursor: result.next,
  };
}
export async function searchHubModels(
  provider: HubProvider,
  query: string,
  options: SearchHubOptions<AbortSignal> = {},
) {
  const r = await hubApi.search(provider, query, {
    format: options.format === 'all' ? undefined : options.format,
    sort: options.sort,
    signal: options.signal,
  });
  return r.models.slice(0, options.limit ?? 40).map(hubSummary);
}
export async function hubModelReadme(
  model: Pick<HubModelInfo, 'provider' | 'repo_id' | 'revision'>,
  signal?: AbortSignal,
) {
  return {
    content: await hubApi.readme(
      { provider: model.provider, repository: model.repo_id, revision: model.revision },
      signal,
    ),
  };
}
export async function downloadDirectory(): Promise<DownloadDirectoryStatus> {
  const d = await downloadsApi.directory();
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
export async function configureDownloadReclaim(evictPrefixCache: boolean) {
  await request('/api/downloads/storage', {
    method: 'PUT',
    body: JSON.stringify({ evictPrefixCache }),
  });
  return downloadDirectory();
}
export async function configureDownloadDirectory(path: string | null) {
  if (path) await downloadsApi.setDirectory(path);
  return downloadDirectory();
}
export async function downloadReuse(
  p: HubDownloadReuseRequest,
  signal?: AbortSignal,
): Promise<HubDownloadReuseResponse> {
  const files = await downloadsApi.reuse(
    {
      provider: p.provider,
      repository: p.repo_id,
      revision: p.revision ?? undefined,
      directory: p.destination,
    },
    signal,
  );
  return {
    reusable_files: Object.fromEntries(
      files.filter((f) => f.reusable).map((f) => [f.path, f.bytes]),
    ),
  };
}
export async function officialHubModels(
  refresh = false,
  signal?: AbortSignal,
): Promise<OfficialModelList> {
  const [catalog, h] = await Promise.all([
    refresh ? hubApi.official(true, signal) : hubApi.officialLocal(signal),
    hardware(),
  ]);
  const groups = groupRecommendations(recommendedCatalog(catalog.models)).sort(
    (a, b) => a.parameters - b.parameters,
  );
  const sources = groups.flatMap((g) => [...g.gguf, ...g.tq]);
  metadata.preload(
    sources.map(({ provider, repository, revision }) => ({
      provider,
      repo_id: repository,
      revision,
    })),
  );
  return officialCatalog(catalog, h);
}
