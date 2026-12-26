import { ServerError } from '../errors.ts';
import type { Database } from '../db/database.ts';

import type {
  HubProvider,
  HubFile,
  HubReference,
  HubModel,
  HubSummary,
  OfficialModels,
} from './hub-types.ts';
export type {
  HubProvider,
  HubFile,
  HubReference,
  HubModel,
  HubSummary,
  OfficialModels,
} from './hub-types.ts';

export interface HubOptions {
  huggingfaceEndpoint?: string;
  modelscopeEndpoint?: string;
  fetch?: typeof fetch;
  database?: Database;
}

const repositoryPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
const hashPattern = /^[a-f\d]{64}$/i;

type HubDownloadInput = HubReference & { directory: string; files?: string[] };
type HubSearchOptions = {
  limit?: number;
  cursor?: string;
  page?: number;
  owner?: string;
  sort?: 'downloads' | 'likes' | 'updated';
  format?: 'tq' | 'gguf' | 'hf' | 'mlx';
};
export class Hub {
  private readonly endpoints: Record<HubProvider, string>;
  private readonly request: typeof fetch;
  private readonly database?: Database;
  private repositories = new Map<string, { expires: number; model: Promise<HubModel> }>();
  private officialCache: OfficialModels;
  private officialRequest?: Promise<OfficialModels>;

  constructor(options: HubOptions = {}) {
    this.endpoints = {
      huggingface:
        options.huggingfaceEndpoint ?? process.env.HF_ENDPOINT ?? 'https://huggingface.co',
      modelscope:
        options.modelscopeEndpoint ?? process.env.MODELSCOPE_ENDPOINT ?? 'https://modelscope.cn',
    };
    for (const provider of ['huggingface', 'modelscope'] as const) {
      const endpoint = new URL(this.endpoints[provider]);
      if (
        !['http:', 'https:'].includes(endpoint.protocol) ||
        endpoint.username ||
        endpoint.password ||
        endpoint.search ||
        endpoint.hash
      ) {
        throw new ServerError(
          400,
          'invalid_hub_endpoint',
          'Hub endpoints must be HTTP or HTTPS URLs without credentials, query or fragment.',
        );
      }
      this.endpoints[provider] = endpoint.href.replace(/\/$/, '');
    }
    this.request = options.fetch ?? fetch;
    this.database = options.database;
    this.officialCache = this.database?.getSetting<OfficialModels>('hub.official', {
      models: [],
      fetchedAt: null,
      errors: [],
    }) ?? { models: [], fetchedAt: null, errors: [] };
  }

  async downloadInput(input: HubDownloadInput) {
    let files = await this.files(input.provider, input.repository, input.revision);
    if (input.files !== undefined) {
      if (!Array.isArray(input.files) || input.files.some((value) => typeof value !== 'string'))
        throw new ServerError(400, 'invalid_files', 'files must be an array of repository paths');
      const selected = new Set(input.files);
      files = files.filter((file) => selected.has(file.path));
      if (files.length !== selected.size)
        throw new ServerError(404, 'file_not_found', 'A selected repository file does not exist');
    }
    return {
      directory: input.directory,
      files,
      source: { provider: input.provider, repository: input.repository, revision: input.revision },
    };
  }

  resolve(reference: string, fallbackProvider: HubProvider = 'huggingface'): HubReference {
    this.provider(fallbackProvider);
    if (typeof reference !== 'string' || !reference.trim())
      throw new ServerError(400, 'invalid_repository', 'A repository reference is required.');
    const value = reference.trim();
    if (repositoryPattern.test(value))
      return { provider: fallbackProvider, repository: this.repository(value) };
    let url: URL;
    try {
      url = new URL(value);
    } catch {
      throw new ServerError(
        400,
        'invalid_repository',
        'Use owner/name or a Hugging Face or ModelScope repository URL.',
      );
    }
    if (!['https:', 'http:'].includes(url.protocol) || url.username || url.password)
      throw new ServerError(
        400,
        'invalid_repository',
        'Repository URLs must use HTTP or HTTPS and cannot contain credentials.',
      );
    const host = url.hostname.toLowerCase().replace(/^www\./, '');
    const provider: HubProvider =
      host === 'huggingface.co'
        ? 'huggingface'
        : host === 'modelscope.cn'
          ? 'modelscope'
          : (() => {
              throw new ServerError(
                400,
                'invalid_repository',
                'The repository host is not supported.',
              );
            })();
    let parts: string[];
    try {
      parts = url.pathname.split('/').filter(Boolean).map(decodeURIComponent);
    } catch {
      throw new ServerError(400, 'invalid_repository', 'Repository URL encoding is invalid.');
    }
    if (provider === 'modelscope' && parts[0] === 'models') parts.shift();
    const repository = this.repository(parts.slice(0, 2).join('/'));
    const revision =
      parts[2] === 'tree' || parts[2] === 'blob' || parts[2] === 'resolve' ? parts[3] : undefined;
    return { provider, repository, ...(revision ? { revision: this.revision(revision) } : {}) };
  }

  async search(
    provider: HubProvider,
    query: string,
    options: HubSearchOptions = {},
  ): Promise<{ models: HubSummary[]; next: string | null }> {
    this.provider(provider);
    const limit = options.limit ?? 20;
    if (
      !Number.isInteger(limit) ||
      limit < 1 ||
      limit > 100 ||
      typeof query !== 'string' ||
      query.length > 512
    )
      throw new ServerError(
        400,
        'invalid_search',
        'Search requires a query up to 512 characters and a limit between 1 and 100.',
      );
    const url = new URL(
      `${this.endpoints[provider]}${provider === 'huggingface' ? '/api/models' : '/openapi/v1/models'}`,
    );
    url.searchParams.set('search', query);
    if (options.owner)
      url.searchParams.set(provider === 'huggingface' ? 'author' : 'owner', options.owner);
    if (options.format === 'tq') url.searchParams.set('search', `${query} TQ`.trim());
    else if (options.format)
      url.searchParams.set(
        provider === 'huggingface' ? 'filter' : 'filter.library',
        options.format === 'hf' ? 'safetensors' : options.format,
      );
    url.searchParams.set(provider === 'huggingface' ? 'limit' : 'page_size', String(limit));
    const page = options.page ?? Number(options.cursor ?? 1);
    if (provider === 'huggingface') {
      url.searchParams.set(
        'sort',
        options.sort === 'updated' ? 'lastModified' : (options.sort ?? 'downloads'),
      );
      url.searchParams.set('direction', '-1');
      if (options.cursor) url.searchParams.set('cursor', options.cursor);
    } else {
      if (!Number.isSafeInteger(page) || page < 1)
        throw new ServerError(400, 'invalid_cursor', 'ModelScope page must be a positive integer.');
      url.searchParams.set('page_number', String(page));
      url.searchParams.set(
        'sort',
        options.sort === 'updated' ? 'last_modified' : (options.sort ?? 'downloads'),
      );
    }
    const response = await this.response(provider, url);
    const payload = await this.json(response);
    const data =
      provider === 'huggingface' ? payload : this.object(this.object(payload).data).models;
    if (!Array.isArray(data))
      throw new ServerError(
        502,
        'hub_response',
        'The model source returned an invalid model list.',
      );
    const models = data
      .map((value) => this.object(value))
      .filter((value) => typeof value.id === 'string' && repositoryPattern.test(value.id))
      .map((value) => ({
        provider,
        repository: String(value.id),
        description: typeof value.description === 'string' ? value.description : '',
        downloads: this.number(value.downloads),
        likes: this.number(value.likes),
        tags: Array.isArray(value.tags)
          ? value.tags.filter((tag): tag is string => typeof tag === 'string')
          : [],
      }));
    let next: string | null = null;
    if (provider === 'huggingface') {
      const link = response.headers
        .get('link')
        ?.split(',')
        .find((value) => value.includes('rel="next"'));
      const match = link?.match(/<([^>]+)>/);
      if (match?.[1]) {
        const nextUrl = new URL(match[1], url);
        if (nextUrl.origin === url.origin && nextUrl.pathname === url.pathname)
          next = nextUrl.searchParams.get('cursor');
      }
    } else {
      const total = this.number(this.object(this.object(payload).data).total_count);
      if (models.length === limit && (!total || page * limit < total)) next = String(page + 1);
    }
    return { models, next };
  }

  officialLocal(): OfficialModels {
    return structuredClone(this.officialCache);
  }

  async official(refresh = false): Promise<OfficialModels> {
    if (
      !refresh &&
      this.officialCache.fetchedAt &&
      Date.now() - Date.parse(this.officialCache.fetchedAt) < 900_000
    )
      return this.officialLocal();
    if (this.officialRequest) return this.officialRequest;
    this.officialRequest = this.refreshOfficial().finally(() => {
      this.officialRequest = undefined;
    });
    return this.officialRequest;
  }

  private async refreshOfficial(): Promise<OfficialModels> {
    const results = await Promise.allSettled(
      (['huggingface', 'modelscope'] as const).map(async (provider) => {
        const models: HubSummary[] = [];
        let cursor: string | undefined;
        for (let page = 0; page < 150; page++) {
          const result = await this.search(provider, '', { owner: 'Tylogi', limit: 100, cursor });
          models.push(
            ...result.models.filter(
              (model) =>
                model.repository.split('/')[0]!.toLowerCase() === 'tylogi' &&
                /(?:^|[-_])tq(?:$|[-_])/i.test(model.repository.split('/')[1]!),
            ),
          );
          if (!result.next) return models;
          if (result.next === cursor)
            throw new ServerError(
              502,
              'hub_pagination',
              'The model source repeated its page cursor.',
            );
          cursor = result.next;
        }
        throw new ServerError(
          502,
          'hub_pagination',
          'The official model listing exceeded its page limit.',
        );
      }),
    );
    const errors: string[] = [];
    const models = results.flatMap((result, index) => {
      const provider: HubProvider = index === 0 ? 'huggingface' : 'modelscope';
      if (result.status === 'fulfilled') return result.value;
      errors.push(provider);
      return this.officialCache.models.filter((model) => model.provider === provider);
    });
    this.officialCache = { models, fetchedAt: new Date().toISOString(), errors };
    this.database?.setSetting('hub.official', this.officialCache);
    return this.officialLocal();
  }

  async get(provider: HubProvider, repository: string, revision?: string): Promise<HubModel> {
    this.provider(provider);
    this.repository(repository);
    const selectedRevision = this.revision(
      revision ?? (provider === 'huggingface' ? 'main' : 'master'),
    );
    const key = JSON.stringify([provider, repository, selectedRevision]);
    const hit = this.repositories.get(key);
    if (hit && hit.expires > Date.now()) return structuredClone(await hit.model);
    const model = this.repositoryInfo(provider, repository, selectedRevision);
    if (this.repositories.size >= 64)
      this.repositories.delete(this.repositories.keys().next().value!);
    this.repositories.set(key, { model, expires: Date.now() + 300_000 });
    try {
      return structuredClone(await model);
    } catch (error) {
      if (this.repositories.get(key)?.model === model) this.repositories.delete(key);
      throw error;
    }
  }

  private async repositoryInfo(
    provider: HubProvider,
    repository: string,
    selectedRevision: string,
  ): Promise<HubModel> {
    const endpoint = this.endpoints[provider];
    if (provider === 'huggingface') {
      const url = new URL(
        `${endpoint}/api/models/${repository}/revision/${encodeURIComponent(selectedRevision)}`,
      );
      url.searchParams.set('blobs', 'true');
      const metadata = this.object(await this.json(await this.response(provider, url)));
      if (!Array.isArray(metadata.siblings))
        throw new ServerError(502, 'hub_response', 'The model source omitted its file list.');
      const pinnedRevision =
        typeof metadata.sha === 'string' && /^[a-f\d]{40,64}$/i.test(metadata.sha)
          ? metadata.sha
          : selectedRevision;
      const files = metadata.siblings.map((item) => {
        const file = this.object(item);
        const lfs = this.object(file.lfs);
        const path = this.filePath(file.rfilename);
        const size = file.size ?? lfs.size;
        const sha256 =
          typeof lfs.sha256 === 'string' && hashPattern.test(lfs.sha256)
            ? lfs.sha256.toLowerCase()
            : undefined;
        return {
          path,
          url: this.fileUrl(provider, repository, pinnedRevision, path),
          ...(typeof size === 'number' && Number.isSafeInteger(size) && size >= 0 ? { size } : {}),
          ...(sha256 ? { sha256 } : {}),
        };
      });
      const gguf = this.object(metadata.gguf);
      const parameterCount = gguf.total ?? this.object(metadata.safetensors).total;
      const config = this.object(metadata.config);
      const architecture =
        gguf.architecture ??
        config.model_type ??
        (Array.isArray(config.architectures) ? config.architectures[0] : undefined);
      const license = this.object(metadata.cardData).license;
      return {
        provider,
        repository,
        revision: pinnedRevision,
        description: typeof metadata.description === 'string' ? metadata.description : '',
        downloads: this.number(metadata.downloads),
        likes: this.number(metadata.likes),
        tags: Array.isArray(metadata.tags)
          ? metadata.tags.filter((tag): tag is string => typeof tag === 'string')
          : [],
        files,
        ...(typeof parameterCount === 'number' && parameterCount > 0
          ? { parameters: parameterCount }
          : {}),
        ...(typeof architecture === 'string' ? { architecture } : {}),
        ...(typeof license === 'string' ? { license } : {}),
      };
    }
    const listingUrl = new URL(`${endpoint}/api/v1/models/${repository}/repo/files`);
    listingUrl.searchParams.set('Revision', selectedRevision);
    listingUrl.searchParams.set('Recursive', 'True');
    const [metadataValue, listingValue] = await Promise.all([
      this.response(provider, new URL(`${endpoint}/openapi/v1/models/${repository}`)).then(
        (response) => this.json(response),
      ),
      this.response(provider, listingUrl).then((response) => this.json(response)),
    ]);
    const metadata = this.object(this.object(metadataValue).data);
    const listing = this.object(listingValue);
    if (listing.Code !== undefined && listing.Code !== 200)
      throw new ServerError(502, 'hub_response', 'ModelScope rejected the file listing.');
    const entries = this.object(listing.Data).Files;
    if (!Array.isArray(entries))
      throw new ServerError(502, 'hub_response', 'ModelScope omitted its file list.');
    const files = entries
      .map((item) => this.object(item))
      .filter((item) => item.Type !== 'tree')
      .map((item) => {
        const path = this.filePath(item.Path);
        return {
          path,
          url: this.fileUrl(provider, repository, selectedRevision, path),
          ...(typeof item.Size === 'number' && Number.isSafeInteger(item.Size) && item.Size >= 0
            ? { size: item.Size }
            : {}),
          ...(typeof item.Sha256 === 'string' && hashPattern.test(item.Sha256)
            ? { sha256: item.Sha256.toLowerCase() }
            : {}),
        };
      });
    return {
      provider,
      repository,
      revision: selectedRevision,
      description: typeof metadata.description === 'string' ? metadata.description : '',
      downloads: this.number(metadata.downloads),
      likes: this.number(metadata.likes),
      tags: Array.isArray(metadata.tags)
        ? metadata.tags.filter((tag): tag is string => typeof tag === 'string')
        : [],
      files,
    };
  }

  async files(provider: HubProvider, repository: string, revision?: string): Promise<HubFile[]> {
    return (await this.get(provider, repository, revision)).files;
  }

  async probe(
    provider: HubProvider,
    repository: string,
    revision?: string,
    paths?: string[],
  ): Promise<
    {
      path: string;
      reachable: boolean;
      status: number | null;
      size: number | null;
      ranges: boolean;
    }[]
  > {
    const files = await this.files(provider, repository, revision);
    const selected = paths ? files.filter((file) => paths.includes(file.path)) : files.slice(0, 4);
    if (selected.length > 20 || (paths && new Set(paths).size !== selected.length))
      throw new ServerError(
        400,
        'probe_files',
        'Select up to 20 existing repository files for probing.',
      );
    return Promise.all(
      selected.map(async (file) => {
        try {
          const response = await this.response(provider, new URL(file.url), false, 'HEAD');
          const size = response.headers.get('content-length');
          const parsedSize = size === null ? null : Number(size);
          return {
            path: file.path,
            reachable: true,
            status: response.status,
            size:
              parsedSize !== null && Number.isSafeInteger(parsedSize) && parsedSize >= 0
                ? parsedSize
                : null,
            ranges: response.headers.get('accept-ranges') === 'bytes',
          };
        } catch (error) {
          return {
            path: file.path,
            reachable: false,
            status: error instanceof ServerError && error.status === 404 ? 404 : null,
            size: null,
            ranges: false,
          };
        }
      }),
    );
  }

  async measure(
    provider: HubProvider,
    repository: string,
    revision?: string,
  ): Promise<{ bytesPerSecond: number }> {
    const files = await this.files(provider, repository, revision);
    const file = files
      .filter((file) => /\.(gguf|tq|safetensors)$/i.test(file.path))
      .sort((a, b) => (b.size ?? 0) - (a.size ?? 0))[0];
    if (!file) return { bytesPerSecond: 0 };
    const controller = new AbortController(),
      timer = setTimeout(() => {
        controller.abort();
      }, 5000);
    const started = performance.now();
    let bytes = 0;
    try {
      const token =
        provider === 'huggingface' ? process.env.HF_TOKEN : process.env.MODELSCOPE_API_TOKEN;
      const response = await this.request(file.url, {
        headers: {
          Range: 'bytes=0-1048575',
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        signal: controller.signal,
      });
      if (!response.ok || !response.body) {
        await response.body?.cancel();
        return { bytesPerSecond: 0 };
      }
      const reader = response.body.getReader();
      try {
        while (bytes < 1048576) {
          const chunk = await reader.read();
          if (chunk.done) break;
          bytes += chunk.value.byteLength;
        }
      } finally {
        await reader.cancel().catch(() => {});
      }
      return { bytesPerSecond: (bytes * 1000) / Math.max(1, performance.now() - started) };
    } catch {
      return { bytesPerSecond: 0 };
    } finally {
      clearTimeout(timer);
      controller.abort();
    }
  }

  async readme(
    provider: HubProvider,
    repository: string,
    revision?: string,
  ): Promise<string | null> {
    this.provider(provider);
    this.repository(repository);
    const response = await this.response(
      provider,
      new URL(
        this.fileUrl(
          provider,
          repository,
          this.revision(revision ?? (provider === 'huggingface' ? 'main' : 'master')),
          'README.md',
        ),
      ),
      true,
    );
    if (response.status === 404) {
      await response.body?.cancel();
      return null;
    }
    return this.text(response, 512 * 1024);
  }

  private fileUrl(
    provider: HubProvider,
    repository: string,
    revision: string,
    path: string,
  ): string {
    if (provider === 'huggingface')
      return `${this.endpoints[provider]}/${repository}/resolve/${encodeURIComponent(revision)}/${path.split('/').map(encodeURIComponent).join('/')}`;
    const url = new URL(`${this.endpoints[provider]}/api/v1/models/${repository}/repo`);
    url.searchParams.set('Revision', revision);
    url.searchParams.set('FilePath', path);
    return url.href;
  }

  private async response(
    provider: HubProvider,
    url: URL,
    allowNotFound = false,
    method: 'GET' | 'HEAD' = 'GET',
  ): Promise<Response> {
    const token =
      provider === 'huggingface' ? process.env.HF_TOKEN : process.env.MODELSCOPE_API_TOKEN;
    let response: Response;
    try {
      response = await this.request(url, {
        method,
        headers: token ? { Authorization: `Bearer ${token}` } : {},
        signal: AbortSignal.timeout(30_000),
      });
    } catch {
      throw new ServerError(502, 'hub_unavailable', 'The model source could not be reached.');
    }
    if (!response.ok && !(allowNotFound && response.status === 404)) {
      await response.body?.cancel();
      throw new ServerError(
        response.status === 404 ? 404 : 502,
        'hub_request',
        `The model source returned HTTP ${response.status}.`,
      );
    }
    return response;
  }

  private async json(response: Response): Promise<unknown> {
    try {
      return JSON.parse(await this.text(response, 16 * 1024 * 1024));
    } catch (error) {
      if (error instanceof ServerError) throw error;
      throw new ServerError(502, 'hub_response', 'The model source returned invalid JSON.');
    }
  }

  private async text(response: Response, limit: number): Promise<string> {
    if (!response.body) return '';
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let size = 0;
    try {
      while (true) {
        const result = await reader.read();
        if (result.done) break;
        size += result.value.byteLength;
        if (size > limit)
          throw new ServerError(
            502,
            'hub_response_size',
            'The model source response exceeds the size limit.',
          );
        chunks.push(result.value);
      }
    } finally {
      await reader.cancel().catch(() => {});
    }
    return Buffer.concat(chunks).toString('utf8');
  }

  private provider(provider: string): asserts provider is HubProvider {
    if (provider !== 'huggingface' && provider !== 'modelscope')
      throw new ServerError(400, 'invalid_provider', 'Choose huggingface or modelscope.');
  }

  private repository(value: string): string {
    if (
      !repositoryPattern.test(value) ||
      value.split('/').some((part) => part === '.' || part === '..')
    )
      throw new ServerError(400, 'invalid_repository', 'Use an owner/name repository identifier.');
    return value;
  }

  private revision(value: string): string {
    if (!value || value.length > 256 || /[\p{ASCII}&&\p{Cc}]/v.test(value))
      throw new ServerError(400, 'invalid_revision', 'The repository revision is invalid.');
    return value;
  }

  private filePath(value: unknown): string {
    if (
      typeof value !== 'string' ||
      !value ||
      value.startsWith('/') ||
      /[\\:[\p{ASCII}&&\p{Cc}]]/v.test(value) ||
      value.split('/').some((part) => !part || part === '.' || part === '..')
    )
      throw new ServerError(502, 'hub_file_path', 'The model source returned an unsafe file path.');
    return value;
  }

  private object(value: unknown): Record<string, unknown> {
    return value !== null && typeof value === 'object' && !Array.isArray(value)
      ? (value as Record<string, unknown>)
      : {};
  }
  private number(value: unknown): number {
    return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : 0;
  }
}
