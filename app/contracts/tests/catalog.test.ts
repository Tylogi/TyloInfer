import { expect, it } from 'vitest';
import type { Recommendation } from '../catalog/recommended.ts';
import { groupRecommendations, recommendedCatalog } from '../catalog/recommended.ts';

it('keeps known recommendations unchanged', () => {
  const groups = groupRecommendations(recommendedCatalog([]));
  const qwen = groups.find((group) => group.name === 'Qwen4-35B-A3B');
  expect(qwen).toMatchObject({
    manufacturer: 'qwen',
    parameters: 35,
    description: [
      '35B MoE 模型，每 token 激活约 3B 参数。',
      'A 35B MoE model with about 3B active parameters per token.',
    ],
  });
});

it('groups an unknown recommendation under the other manufacturer', () => {
  const unknown: Recommendation = {
    name: 'Unknown Model',
    repository: 'example/unknown',
    provider: 'huggingface',
    mirrored: false,
  };
  expect(groupRecommendations([unknown])).toEqual([
    {
      key: 'unknown-model',
      name: 'Unknown Model',
      gguf: [unknown],
      tq: [],
      manufacturer: 'other',
      parameters: 0,
      description: ['Unknown Model', 'Unknown Model'],
    },
  ]);
});
