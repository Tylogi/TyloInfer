import type { HubReference, HubSummary } from '../api/hub.ts';
import type { OfficialModelInfo } from '../api/models.ts';

export interface Recommendation extends HubReference {
  name: string;
  mirrored: boolean;
}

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

export function recommendationDetails(name: string) {
  const key = name.toLowerCase();
  return modelDetails.find((item) => item.name.toLowerCase() === key);
}

type CatalogEntry = Recommendation | OfficialModelInfo;

export function repositoryLabel(model: CatalogEntry): string {
  const repo = 'repository' in model ? model.repository : model.selected_source.repo_id;
  if (/^tylogi\//i.test(repo)) return 'TQ';
  if (/-GSQ-RCO-GGUF$/i.test(repo)) return 'GSQ-RCO';
  if (/-Gyro-GGUF$/i.test(repo)) return 'Gyro';
  if (/^sensenova\//i.test(repo)) return 'SenseNova';
  const [owner = ''] = repo.split('/');
  return owner.toLowerCase() === 'unsloth' ? 'Unsloth' : owner;
}

export function recommendedCatalog(official: HubSummary[]): Recommendation[] {
  const models: Recommendation[] = ggufRepositories.flatMap(([name, repos]) =>
    repos.map((repository) => ({
      name,
      repository,
      provider: 'huggingface' as const,
      mirrored: true,
    })),
  );
  for (const [name, fallback, mirrored] of tqRepositories) {
    const sources = official.filter(
      (item) => item.repository.toLowerCase() === fallback.toLowerCase(),
    );
    models.push({
      name,
      repository: sources[0]?.repository ?? fallback,
      provider: 'huggingface',
      mirrored: mirrored || sources.some((item) => item.provider === 'modelscope'),
    });
  }
  return models;
}

export interface RecommendedModelGroup<T = Recommendation> {
  key: string;
  name: string;
  gguf: T[];
  tq: T[];
  manufacturer: string;
  parameters: number;
  description: readonly [string, string];
}

export function groupRecommendations<T extends CatalogEntry>(
  models: T[],
  normalizeName: (name: string) => string = (name) => name,
): RecommendedModelGroup<T>[] {
  const groups = new Map<string, RecommendedModelGroup<T>>();
  for (const model of models) {
    const name = normalizeName(model.name);
    const key = name.toLowerCase().replace(/[_\s]+/g, '-');
    const details = recommendationDetails(name);
    const group: RecommendedModelGroup<T> = groups.get(key) ?? {
      key,
      name,
      gguf: [],
      tq: [],
      manufacturer: details?.manufacturer ?? 'other',
      parameters: details?.parameters ?? 0,
      description:
        details?.description ??
        ('description' in model ? [model.description_zh, model.description] : [name, name]),
    };
    if (repositoryLabel(model) === 'TQ') group.tq.push(model);
    else group.gguf.push(model);
    groups.set(key, group);
  }
  return [...groups.values()].sort(
    (a, b) => b.parameters - a.parameters || a.name.localeCompare(b.name),
  );
}

export function recommendationManufacturers<T>(groups: RecommendedModelGroup<T>[]) {
  return [...manufacturers, { id: 'other', label: ['其他', 'Other'] as const }]
    .map((manufacturer) => ({
      ...manufacturer,
      models: groups.filter((group) => group.manufacturer === manufacturer.id),
    }))
    .filter((manufacturer) => manufacturer.models.length > 0);
}
