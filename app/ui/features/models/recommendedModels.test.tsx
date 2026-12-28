import { itemAt } from '../../../contracts/tests/itemAt.ts';
import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { recommendationManufacturers, repositoryLabel } from '@contracts/catalog/recommended';
import { recommendedCatalog, groupRecommendations } from './recommendedModels';
import { RecommendedModelsView } from './RecommendedModelsView';
import type { OfficialModelInfo } from '@contracts/api';

const tr = (_zh: string, en: string) => en;
const tq: OfficialModelInfo = {
  ...itemAt(recommendedCatalog([]), 0),
  id: 'official-qwen4',
  name: 'Qwen4-35B-A3B-TQ',
  sources: [
    {
      provider: 'huggingface',
      repo_id: 'Tylogi/Qwen4-35B-A3B-TQ',
      available: true,
      url: 'https://huggingface.co/Tylogi/Qwen4-35B-A3B-TQ',
    },
    {
      provider: 'modelscope',
      repo_id: 'Tylogi/Qwen4-35B-A3B-TQ',
      available: true,
      url: 'https://modelscope.cn/models/Tylogi/Qwen4-35B-A3B-TQ',
    },
  ],
  selected_source: {
    provider: 'huggingface',
    repo_id: 'Tylogi/Qwen4-35B-A3B-TQ',
    available: true,
    url: 'https://huggingface.co/Tylogi/Qwen4-35B-A3B-TQ',
  },
};

it('groups publishers by model and keeps two TQ download sites as one repository', () => {
  const group = groupRecommendations(recommendedCatalog([tq])).find(
    (item) => item.name === 'Qwen4-35B-A3B',
  )!;
  expect(group.gguf.map(repositoryLabel)).toEqual(['GSQ-RCO', 'Gyro', 'Unsloth']);
  expect(group.tq).toHaveLength(1);
  expect(itemAt(group.tq, 0).sources).toHaveLength(2);
  expect(new Set(group.gguf.map((item) => item.id)).size).toBe(3);
});

it('offers only Unsloth for a model without curated GSQ-RCO or Gyro repositories', () => {
  const group = groupRecommendations(recommendedCatalog([])).find(
    (item) => item.name === 'Qwen3.5-9B',
  )!;
  expect(group.gguf.map(repositoryLabel)).toEqual(['Unsloth']);
  expect(group.tq).toHaveLength(1);
});

it('keeps six models and orders each manufacturer by parameter count', () => {
  const unrelated = { ...tq, id: 'deepseek', name: 'DeepSeek-V4.1-Flash-1017-TQ' };
  const groups = groupRecommendations(recommendedCatalog([unrelated]));
  expect(groups).toHaveLength(6);
  const families = recommendationManufacturers(groups);
  expect(families.map((group) => group.id)).toEqual(['qwen', 'sensenova', 'thinkingmachines']);
  expect(itemAt(families, 0).models.map((model) => model.name)).toEqual([
    'Qwen3.8-Flash-Next',
    'Qwen4-35B-A3B',
    'Qwen3.8-27B',
    'Qwen3.5-9B',
  ]);
  expect(groups.every((model) => model.description.every((text) => text.length > 0))).toBe(true);
});

it('selects a repository without mixing files or provider mirrors from another publisher', () => {
  const models = recommendedCatalog([tq]);
  const onSelect = vi.fn<(model: OfficialModelInfo) => void>();
  render(<RecommendedModelsView models={models} selected={tq.id} onSelect={onSelect} tr={tr} />);
  expect(screen.getByText('Official TQ')).toBeVisible();
  fireEvent.click(
    screen.getByRole('button', { name: /Gyro · agentionai\/Qwen4-35B-A3B-Gyro-GGUF/ }),
  );
  const selected = onSelect.mock.calls[0]?.[0];
  expect(selected?.selected_source.repo_id).toBe('agentionai/Qwen4-35B-A3B-Gyro-GGUF');
  expect(selected?.variants).toEqual([]);
  fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'Inkling' } });
  expect(screen.queryByText('Qwen4-35B-A3B')).not.toBeInTheDocument();
  expect(screen.getByText('Inkling-2-Mini')).toBeVisible();
});
