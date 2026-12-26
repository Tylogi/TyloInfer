import { render, within } from '@testing-library/react';
import { expect, it } from 'vitest';
import { ModelLibrarySummary } from '@shared/features/models/ModelLibrarySummary';
import type { ModelArtifact, RuntimeInstance } from '@shared/types/api';
it('counts model identities rather than companion assets or duplicate ready instances', () => {
  const artifacts = [
    {
      id: 'main',
      name: 'Main',
      asset_kind: 'model',
      total_bytes: 10 * 2 ** 20,
      owned_file_bytes: 2 ** 20,
    },
    { id: 'table', name: 'Table', asset_kind: 'engram', total_bytes: 2 * 2 ** 20 },
  ] as ModelArtifact[];
  const instances = [
    { id: 'one', artifact_id: 'main', model: 'Main', state: 'ready' },
    { id: 'two', artifact_id: 'main', model: 'Main', state: 'busy' },
    { id: 'another', model: 'Main', state: 'ready' },
    { id: 'failed', model: 'Other', state: 'failed' },
  ] as RuntimeInstance[];
  const { container } = render(
    <ModelLibrarySummary
      artifacts={artifacts}
      instances={instances}
      folderPath="Selected folder"
      tr={(_zh, en) => en}
    />,
  );
  const summary = container.querySelector<HTMLElement>('.model-library-summary')!;
  expect(within(summary).getByText('Local models').querySelector('strong')).toHaveTextContent(
    /^1$/,
  );
  expect(within(summary).getByText('Loaded').querySelector('strong')).toHaveTextContent(/^2$/);
  expect(within(summary).getByText('Total file size').querySelector('strong')).toHaveTextContent(
    '3 MiB',
  );
  expect(container.querySelector('.model-folder-location code')).toHaveTextContent(
    'Selected folder',
  );
});
