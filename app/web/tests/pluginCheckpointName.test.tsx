import { render, screen, fireEvent, within, waitFor } from '@testing-library/react';
import { afterAll, beforeAll, expect, it, vi } from 'vitest';
import { ModelsContent } from '../../plugins/client/models-page';
import { SharedPresenters } from '../../plugins/client/shared-presenters';
import { summarizeInspection } from '@shared/inference/models/analysis';
import { artifactView } from '../../shared/views/nativeViews';

const dialogMethods = Object.fromEntries(['showModal', 'close'].map(name =>
  [name, Object.getOwnPropertyDescriptor(HTMLDialogElement.prototype, name)]));
beforeAll(() => {
  Object.defineProperty(HTMLDialogElement.prototype, 'showModal', { configurable: true, value() { this.setAttribute('open', ''); } });
  Object.defineProperty(HTMLDialogElement.prototype, 'close', { configurable: true, value() { this.removeAttribute('open'); } });
});
afterAll(() => {
  for (const [name, descriptor] of Object.entries(dialogMethods)) {
    if (descriptor) Object.defineProperty(HTMLDialogElement.prototype, name, descriptor);
    else delete HTMLDialogElement.prototype[name];
  }
});

it('uses the complete checkpoint title in the DSH list and dialog without changing the model ID', async () => {
  const model = { id: 'checkpoint', name: 'Sample-Q4_K_M-00001-of-00002', format: 'gguf', source: 'local',
    state: 'unloaded', bytes: 100, activeRequests: 0, settings: {} };
  const load = vi.fn().mockResolvedValue(true);
  const tr = (_zh, en) => en;
  const artifact = artifactView({ ...model, summary: summarizeInspection({ config: { model_type: 'qwen4', max_position_embeddings: 262144 }, paths: ['a', 'b'] }) });
  render(<SharedPresenters tr={tr}><ModelsContent state={{ models: [model] }} actions={{ load }} api={{ cacheProfile: async () => null }} write={{}} refresh={vi.fn()}
    tr={tr} directoryOpen={false} onDirectoryChange={vi.fn()} values={{ catalog: { value: { data: [artifact] } }, instances: { value: { data: [] } }, status: { value: { source: 'native-instances' } } }} /></SharedPresenters>);
  expect(screen.getByText('Sample-Q4_K_M')).toBeVisible();
  expect(screen.queryByText(model.name)).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Load' }));
  expect(screen.getByRole('dialog')).toHaveAccessibleName('Sample-Q4_K_M');
  fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Load model' }));
  await waitFor(() => expect(load).toHaveBeenCalledWith('checkpoint', expect.objectContaining({ contextSize: 32768, kvQuantizationBits: 8 })));
});
