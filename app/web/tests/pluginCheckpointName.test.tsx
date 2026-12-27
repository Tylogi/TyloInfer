import * as fixture from '../../plugins/client/tests/page-fixtures';
import { render, screen, fireEvent, within, waitFor } from '@testing-library/react';
import { afterAll, beforeAll, expect, it, vi } from 'vitest';
import { ModelsContent } from '../../plugins/client/models-page';
import { SharedPresenters } from '../../plugins/client/shared-presenters';
import { summarizeInspection } from '../../shared/inference/models/analysis';
import { artifactView } from '@contracts/format/native';

const dialogMethods = Object.fromEntries(
  ['showModal', 'close'].map((name) => [
    name,
    Object.getOwnPropertyDescriptor(HTMLDialogElement.prototype, name),
  ]),
);
beforeAll(() => {
  Object.defineProperty(HTMLDialogElement.prototype, 'showModal', {
    configurable: true,
    value(this: HTMLDialogElement) {
      this.setAttribute('open', '');
    },
  });
  Object.defineProperty(HTMLDialogElement.prototype, 'close', {
    configurable: true,
    value(this: HTMLDialogElement) {
      this.removeAttribute('open');
    },
  });
});
afterAll(() => {
  for (const [name, descriptor] of Object.entries(dialogMethods)) {
    if (descriptor) Object.defineProperty(HTMLDialogElement.prototype, name, descriptor);
    else Reflect.deleteProperty(HTMLDialogElement.prototype, name);
  }
});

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
    summary: summarizeInspection({
      config: { model_type: 'qwen4', max_position_embeddings: 262144 },
      paths: ['a', 'b'],
    }),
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
      expect.objectContaining({ contextSize: 32768, kvQuantizationBits: 8 }),
    );
  });
});
