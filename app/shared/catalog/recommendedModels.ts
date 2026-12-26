import type { HubReference, HubSummary } from '../types/contracts/hub';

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

export function repositoryLabel(model: Recommendation): string {
  const repo = model.repository;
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

export interface RecommendedModelGroup {
  key: string;
  name: string;
  gguf: Recommendation[];
  tq: Recommendation[];
  manufacturer: string;
  parameters: number;
  description: readonly [string, string];
}

export function groupRecommendations(models: Recommendation[]): RecommendedModelGroup[] {
  const groups = new Map<string, RecommendedModelGroup>();
  for (const model of models) {
    const name = model.name;
    const key = name.toLowerCase().replace(/[_\s]+/g, '-');
    const details = modelDetails.find((item) => item.name === name)!;
    const group: RecommendedModelGroup = groups.get(key) ?? {
      key,
      name,
      gguf: [],
      tq: [],
      manufacturer: details.manufacturer,
      parameters: details.parameters,
      description: details.description,
    };
    if (repositoryLabel(model) === 'TQ') group.tq.push(model);
    else group.gguf.push(model);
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
