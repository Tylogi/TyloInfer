import type { BrowseHubOptions } from '../services.ts';
import type { OfficialModelSource } from '../api/models.ts';
import type {
  HubDownloadReuseRequest,
  HubModelSummary,
  HubModelInfo,
  HubModelVariant,
  OfficialModelList,
} from '../api/index.ts';
import type { HubModel, HubSummary, OfficialModels } from '../api/hub.ts';
import type { Hardware } from '../api/native.ts';
import { recommendedCatalog, groupRecommendations } from './recommended.ts';
const configuration = { status: 'unknown', recommendation: 'unknown', reasons: [] } as const;
export function hubSummary(m: HubSummary): HubModelSummary {
  return {
    provider: m.provider,
    repo_id: m.repository,
    description: m.description,
    downloads: m.downloads,
    likes: m.likes,
    total_bytes: 0,
    source_url: `${m.provider === 'huggingface' ? 'https://huggingface.co' : 'https://modelscope.cn/models'}/${m.repository}`,
  };
}
export function hubInfo(m: HubModel): HubModelInfo {
  const variants = new Map<string, HubModelVariant>();
  for (const f of m.files) {
    const match = /\.(gguf|tq|safetensors)$/i.exec(f.path);
    if (!match?.[1] || /(?:mmproj|ngram|engram|vision)/i.test(f.path)) continue;
    const format =
      match[1].toLowerCase() === 'safetensors' ? 'hf' : (match[1].toLowerCase() as 'gguf' | 'tq');
    const label =
      format === 'gguf'
        ? f.path.replace(/-\d{5}-of-\d{5}(?=\.gguf$)/i, '').replace(/\.gguf$/i, '')
        : f.path.includes('/')
          ? f.path.split('/').slice(0, -1).join('/')
          : format.toUpperCase();
    const group = variants.get(label) ?? {
      id: label,
      label,
      format,
      files: [],
      byte_size: 0,
      configuration: { ...configuration, reasons: [] },
    };
    group.files.push(f.path);
    group.byte_size += f.size ?? 0;
    variants.set(label, group);
  }
  const common = m.files.filter((f) => /(?:^|\/)Engram\/.*\.tq$/i.test(f.path));
  for (const v of variants.values())
    if (v.format === 'tq')
      for (const f of common) {
        v.files.push(f.path);
        v.byte_size += f.size ?? 0;
      }
  return {
    ...hubSummary(m),
    revision: m.revision,
    total_bytes: m.files.reduce((n, f) => n + (f.size ?? 0), 0),
    files: m.files.map((f) => ({ name: f.path, byte_size: f.size ?? 0, sha256: f.sha256 })),
    tags: m.tags,
    license: m.license,
    architectures: m.architecture ? [m.architecture] : [],
    modalities: ['text'],
    parameter_count: m.parameters,
    gated: false,
    variants: [...variants.values()],
  };
}

export function officialCatalog(catalog: OfficialModels, h?: Hardware): OfficialModelList {
  const groups = groupRecommendations(recommendedCatalog(catalog.models)).sort(
    (a, b) => a.parameters - b.parameters,
  );
  return {
    system: h
      ? {
          platform: '',
          machine: '',
          backend: 'unknown',
          cpu_name: h.cpuName,
          cpu_cores: h.cpuCores,
          physical_memory_bytes: h.host.totalBytes,
          available_memory_bytes: h.host.availableBytes,
          gpu_names: h.devices.map((d) => d.name),
          memory_pools:
            h.memoryArchitecture === 'unified'
              ? [{ kind: 'uma', capacity_bytes: h.host.totalBytes }]
              : [
                  { kind: 'ram', capacity_bytes: h.host.totalBytes },
                  ...h.devices.map((d) => ({
                    kind: 'vram' as const,
                    device: d.id,
                    capacity_bytes: d.totalBytes,
                  })),
                ],
        }
      : { platform: '', machine: '', backend: 'unknown' },
    data: groups.flatMap((g) =>
      [...g.gguf, ...g.tq].map((repository) => {
        const sources = [
          repository,
          ...(repository.mirrored ? [{ ...repository, provider: 'modelscope' as const }] : []),
        ].map((s) => ({
          provider: s.provider,
          repo_id: s.repository,
          revision: s.revision ?? (s.provider === 'modelscope' ? 'master' : 'main'),
          available: true,
          url: `${s.provider === 'huggingface' ? 'https://huggingface.co' : 'https://modelscope.cn/models'}/${s.repository}`,
        }));
        return {
          id: `${g.key}:${repository.repository}`,
          name: g.name,
          family: g.manufacturer,
          architecture: '',
          description: g.description[1],
          description_zh: g.description[0],
          parameter_label: `${g.parameters}B`,
          modalities: ['text'],
          capabilities: [],
          precision_options: [],
          supports_ssd_streaming: true,
          sources,
          selected_source: sources[0]!,
          revision: sources[0]!.revision,
          downloads: 0,
          likes: 0,
          variants: [],
          configuration: { ...configuration, reasons: [] },
        };
      }),
    ),
  };
}

type Source = Pick<OfficialModelSource, 'provider' | 'repo_id' | 'revision'> & {
  available?: boolean;
};
export function repositoryKey(source: Source) {
  return `${source.provider}:${source.repo_id}:${source.revision || (source.provider === 'modelscope' ? 'master' : 'main')}`;
}

export function browseParams(options: BrowseHubOptions<unknown>) {
  return {
    ...(options.formats.length === 1 ? { format: options.formats[0] } : {}),
    ...(options.sort !== 'relevance' ? { sort: options.sort } : {}),
    ...(options.cursor ? { cursor: options.cursor } : {}),
  };
}
export function browseResults(
  result: { models: HubSummary[]; next: string | null },
  options: BrowseHubOptions<unknown>,
) {
  const list = result.models.filter(
    (model) =>
      options.formats.length !== 2 ||
      options.formats.some(
        (format) =>
          model.tags.includes(format) || model.repository.toLowerCase().endsWith(`-${format}`),
      ),
  );
  return {
    data: (options.direction === 'asc' ? list.reverse() : list).map(hubSummary),
    next_cursor: result.next,
  };
}
export interface ReuseFile {
  path: string;
  reusable: boolean;
  bytes: number;
}
export function reuseInput(request: HubDownloadReuseRequest) {
  return {
    provider: request.provider,
    repository: request.repo_id,
    ...(request.revision ? { revision: request.revision } : {}),
    directory: request.destination,
  };
}
export function reuseView(files: ReuseFile[]) {
  return {
    reusable_files: Object.fromEntries(
      files.filter((f) => f.reusable).map((f) => [f.path, f.bytes]),
    ),
  };
}
