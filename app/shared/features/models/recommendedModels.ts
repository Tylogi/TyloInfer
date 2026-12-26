import type { OfficialModelInfo } from '@shared/types/api';
import { checkpointModelName } from './checkpointGroups';

const manufacturers = [
  { id: 'qwen', label: ['Qwen', 'Qwen'] },
  { id: 'sensenova', label: ['Loop', 'Loop'] },
  { id: 'thinkingmachines', label: ['Inkling', 'Inkling'] },
] as const;
const modelDetails = [
  {
    name: 'Qwen3.5-9B',
    manufacturer: 'qwen',
    parameters: 9,
    description: [
      '9B 稠密模型，支持文本与图像输入。',
      'A 9B dense model with text and image input.',
    ],
  },
  {
    name: 'Qwen3.8-27B',
    manufacturer: 'qwen',
    parameters: 27,
    description: [
      '27B 稠密模型，支持通用对话、代码与视觉任务。',
      'A 27B dense model for chat, coding and vision.',
    ],
  },
  {
    name: 'Qwen4-35B-A3B',
    manufacturer: 'qwen',
    parameters: 35,
    description: [
      '35B MoE 模型，每 token 激活约 3B 参数。',
      'A 35B MoE model with about 3B active parameters per token.',
    ],
  },
  {
    name: 'Qwen3.8-Flash-Next',
    manufacturer: 'qwen',
    parameters: 125,
    description: [
      '125B MoE，激活约 6B；PLE 表可从 SSD 流式读取。',
      '125B MoE with about 6B active parameters; PLE tables can stream from SSD.',
    ],
  },
  {
    name: 'SenseNova-Loop-9B',
    manufacturer: 'sensenova',
    parameters: 9,
    description: [
      '9B 稠密模型，通过循环层复用加深计算。',
      'A 9B dense model that reuses looped layers for deeper computation.',
    ],
  },
  {
    name: 'Inkling-2-Mini',
    manufacturer: 'thinkingmachines',
    parameters: 26.4,
    description: [
      '26.4B MoE，采用循环层设计，支持文本与图像。',
      'A 26.4B MoE model with looped layers and text/image input.',
    ],
  },
] as const;
const detailsFor = (name: string) =>
  modelDetails.find((item) => item.name.toLowerCase() === checkpointModelName(name).toLowerCase());
const moeModels = new Set(['Qwen4-35B-A3B', 'Qwen3.8-Flash-Next', 'Inkling-2-Mini']);

// Repository identities are curated; file lists and sizes are resolved by the hub.
const ggufRepositories: [string, string[]][] = [
  ['Qwen3.5-9B', ['unsloth/Qwen3.5-9B-GGUF']],
  ['Qwen3.8-27B', ['ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF', 'unsloth/Qwen3.8-27B-GGUF']],
  [
    'Qwen4-35B-A3B',
    [
      'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF',
      'agentionai/Qwen4-35B-A3B-Gyro-GGUF',
      'unsloth/Qwen4-35B-A3B-GGUF',
    ],
  ],
  [
    'Qwen3.8-Flash-Next',
    [
      'ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF',
      'agentionai/Qwen3.8-Flash-Next-Gyro-GGUF',
      'unsloth/Qwen3.8-Flash-Next-GGUF',
    ],
  ],
  ['SenseNova-Loop-9B', ['sensenova/SenseNova-Loop-9B-GGUF']],
  [
    'Inkling-2-Mini',
    [
      'ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF',
      'agentionai/Inkling-2-Mini-Gyro-GGUF',
      'unsloth/Inkling-2-Mini-GGUF',
    ],
  ],
];

const tqRepositories: [string, string, boolean][] = [
  ['Qwen4-35B-A3B', 'Tylogi/Qwen4-35B-A3B-TQ', false],
  ['Qwen3.8-Flash-Next', 'Tylogi/Qwen3.8-Flash-Next-TQ', true],
  ['Qwen3.5-9B', 'Tylogi/Qwen3.5-9B-TQ', true],
];

function repositoryModel(name: string, repo: string, mirrored: boolean): OfficialModelInfo {
  const source = {
    provider: 'huggingface' as const,
    repo_id: repo,
    url: `https://huggingface.co/${repo}`,
    available: true,
  };
  const details = detailsFor(name);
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

export function repositoryLabel(model: OfficialModelInfo): string {
  const repo = model.selected_source.repo_id;
  if (/^tylogi\//i.test(repo)) return 'TQ';
  if (/-GSQ-RCO-GGUF$/i.test(repo)) return 'GSQ-RCO';
  if (/-Gyro-GGUF$/i.test(repo)) return 'Gyro';
  if (/^sensenova\//i.test(repo)) return 'SenseNova';
  const [owner = ''] = repo.split('/');
  return owner.toLowerCase() === 'unsloth' ? 'Unsloth' : owner;
}

export function recommendedCatalog(official: OfficialModelInfo[]): OfficialModelInfo[] {
  official = official
    .filter((model) => detailsFor(model.name))
    .map((model) => {
      const details = detailsFor(model.name)!;
      return {
        ...model,
        description_zh: details.description[0],
        description: details.description[1],
        capabilities: [
          ...new Set([...model.capabilities, ...(moeModels.has(details.name) ? ['MoE'] : [])]),
        ],
        parameter_label: model.parameter_label ?? `${details.parameters}B`,
      };
    });
  const known = new Set(
    official.flatMap((model) => model.sources.map((source) => source.repo_id.toLowerCase())),
  );
  const repositories = ggufRepositories.flatMap(([name, repos]) =>
    repos
      .filter((repo) => !known.has(repo.toLowerCase()))
      .map((repo) => repositoryModel(name, repo, true)),
  );
  const officialNames = new Set(
    official
      .filter((model) => repositoryLabel(model) === 'TQ')
      .map((model) => checkpointModelName(model.name).toLowerCase()),
  );
  repositories.push(
    ...tqRepositories
      .filter(
        ([name, repo]) => !known.has(repo.toLowerCase()) && !officialNames.has(name.toLowerCase()),
      )
      .map(([name, repo, mirrored]) => repositoryModel(name, repo, mirrored)),
  );
  return [...repositories, ...official];
}

export interface RecommendedModelGroup {
  key: string;
  name: string;
  gguf: OfficialModelInfo[];
  tq: OfficialModelInfo[];
  manufacturer: string;
  parameters: number;
  description: readonly [string, string];
}

export function groupRecommendations(models: OfficialModelInfo[]): RecommendedModelGroup[] {
  const groups = new Map<string, RecommendedModelGroup>();
  for (const model of models) {
    const name = checkpointModelName(model.name);
    const key = name.toLowerCase().replace(/[_\s]+/g, '-');
    const details = detailsFor(name);
    const group: RecommendedModelGroup = groups.get(key) ?? {
      key,
      name,
      gguf: [],
      tq: [],
      manufacturer: details?.manufacturer ?? 'other',
      parameters: details?.parameters ?? Infinity,
      description: details?.description ?? [model.description_zh, model.description],
    };
    if (repositoryLabel(model) === 'TQ') {
      if (!group.tq.length || (model.updated_at ?? '') > (group.tq[0]!.updated_at ?? ''))
        group.tq = [model];
    } else if (
      !group.gguf.some(
        (item) =>
          item.selected_source.repo_id.toLowerCase() ===
          model.selected_source.repo_id.toLowerCase(),
      )
    )
      group.gguf.push(model);
    groups.set(key, group);
  }
  return [...groups.values()].sort(
    (a, b) => b.parameters - a.parameters || a.name.localeCompare(b.name),
  );
}

export function recommendationManufacturers(groups: RecommendedModelGroup[]) {
  return [...manufacturers, { id: 'other', label: ['其他', 'Other'] as const }]
    .map((manufacturer) => ({
      ...manufacturer,
      models: groups.filter((group) => group.manufacturer === manufacturer.id),
    }))
    .filter((manufacturer) => manufacturer.models.length > 0);
}
