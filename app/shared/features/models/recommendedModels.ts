import type { OfficialModelInfo } from '@contracts/api';
import {
  groupRecommendations as groupCatalog,
  recommendationDetails,
  recommendedCatalog as curatedCatalog,
  repositoryLabel,
} from '@contracts/catalog/recommended';
import { checkpointModelName } from './checkpointGroups';

const moeModels = new Set(['Qwen4-35B-A3B', 'Qwen3.8-Flash-Next', 'Inkling-2-Mini']);

function repositoryModel(name: string, repo: string, mirrored: boolean): OfficialModelInfo {
  const source = {
    provider: 'huggingface' as const,
    repo_id: repo,
    url: `https://huggingface.co/${repo}`,
    available: true,
  };
  const details = recommendationDetails(name);
  return {
    id: `recommended:${repo}`,
    name,
    family: name,
    architecture: 'unknown',
    description: details?.description[1] ?? '',
    description_zh: details?.description[0] ?? '',
    parameter_label: details ? `${details.parameters}B` : undefined,
    modalities: [],
    capabilities: moeModels.has(name) ? ['MoE'] : [],
    precision_options: [],
    supports_ssd_streaming: false,
    sources: [
      source,
      ...(mirrored
        ? [
            {
              provider: 'modelscope' as const,
              repo_id: repo,
              revision: 'master',
              url: `https://modelscope.cn/models/${repo}`,
              available: true,
            },
          ]
        : []),
    ],
    selected_source: source,
    revision: 'main',
    downloads: 0,
    likes: 0,
    variants: [],
    configuration: { status: 'unknown', recommendation: 'unknown', reasons: [] },
  };
}

export function recommendedCatalog(official: OfficialModelInfo[]): OfficialModelInfo[] {
  const models = official.flatMap((model) => {
    const details = recommendationDetails(checkpointModelName(model.name));
    if (!details) return [];
    return [
      {
        ...model,
        description_zh: details.description[0],
        description: details.description[1],
        capabilities: [
          ...new Set([...model.capabilities, ...(moeModels.has(details.name) ? ['MoE'] : [])]),
        ],
        parameter_label: model.parameter_label ?? `${details.parameters}B`,
      },
    ];
  });
  const known = new Set(
    models.flatMap((model) => model.sources.map((source) => source.repo_id.toLowerCase())),
  );
  const officialNames = new Set(
    models
      .filter((model) => repositoryLabel(model) === 'TQ')
      .map((model) => checkpointModelName(model.name).toLowerCase()),
  );
  const repositories = curatedCatalog([])
    .filter(
      (entry) =>
        !known.has(entry.repository.toLowerCase()) &&
        (repositoryLabel(entry) !== 'TQ' || !officialNames.has(entry.name.toLowerCase())),
    )
    .map(({ name, repository, mirrored }) => repositoryModel(name, repository, mirrored));
  return [...repositories, ...models];
}

export function groupRecommendations(models: OfficialModelInfo[]) {
  const groups = groupCatalog(models, checkpointModelName);
  for (const group of groups) {
    const seen = new Set<string>();
    group.gguf = group.gguf.filter((item) => {
      const id = item.selected_source.repo_id.toLowerCase();
      if (seen.has(id)) return false;
      seen.add(id);
      return true;
    });
    if (group.tq.length > 1) {
      group.tq = [
        group.tq.reduce((latest, item) =>
          (item.updated_at ?? '') > (latest.updated_at ?? '') ? item : latest,
        ),
      ];
    }
  }
  return groups;
}
