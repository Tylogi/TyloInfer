import * as fixture from './page-fixtures';
import { render, screen, fireEvent, within, waitFor } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { ModelsContent } from '../models-page';
import { SharedPresenters } from '../shared-presenters';
import { artifactView } from '@contracts/format/native';

it('uses the complete checkpoint title in the DSH list and dialog without changing the model ID', async () => {
  const model = {
    id: 'checkpoint',
    name: 'Sample-Q4_K_M-00001-of-00002',
    format: 'gguf',
    source: 'local',
    state: 'unloaded',
    bytes: 100,
    activeRequests: 0,
    settings: {},
  } as const;
  const load = vi.fn().mockResolvedValue(true);
  const { tr } = fixture.page;
  const artifact = artifactView({
    ...model,
    summary: { ...fixture.summary, shards: 2 },
  });
  render(
    <SharedPresenters tr={tr}>
      <ModelsContent
        {...fixture.page}
        state={{ ...fixture.state, models: [model] }}
        actions={{ ...fixture.actions, load }}
        api={{ ...fixture.api, cacheProfile: () => Promise.resolve(null) }}
        values={{
          catalog: { value: { directory: '', data: [artifact] } },
          instances: { value: { data: [] } },
          status: {
            value: { source: 'native-instances', active_requests: 0, mtp_service_enabled: true },
          },
        }}
      />
    </SharedPresenters>,
  );
  expect(screen.getByText('Sample-Q4_K_M')).toBeVisible();
  expect(screen.queryByText(model.name)).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Load' }));
  expect(screen.getByRole('dialog')).toHaveAccessibleName('Sample-Q4_K_M');
  fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Load model' }));
  await waitFor(() => {
    expect(load).toHaveBeenCalledWith(
      'checkpoint',
      expect.objectContaining({ automaticContext: true, kvQuantizationBits: 8 }),
    );
  });
});
