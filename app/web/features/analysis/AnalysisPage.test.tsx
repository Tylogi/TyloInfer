import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { beforeEach, expect, it, vi } from 'vitest';
import { analysisView, artifactView } from '@contracts/format/native';
import { AnalysisPage } from './AnalysisPage';
const model = {
  id: 'first',
  name: 'Sample',
  source: 'local',
  state: 'unloaded',
  format: 'tq',
  bytes: 1024,
  activeRequests: 0,
  settings: {},
} as const;
const analysisArtifacts = [
  artifactView(model),
  artifactView({ ...model, id: 'dense', name: 'Dense' }),
  { ...artifactView(model), id: 'incomplete', name: 'Incomplete', complete: false },
] as const;
const analysisFixture = (dense = false) =>
  analysisView(
    { ...model, id: dense ? 'dense' : 'first' },
    { config: { model_type: dense ? 'qwen3_5' : 'qwen4_exp' }, tensors: {} },
  );
vi.mock('../../app/RuntimeProvider', () => ({
  useRuntime: () => ({ selectedModel: analysisArtifacts[0].name, connectionRevision: 0 }),
}));
vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (_zh: string, en: string) => en }),
}));
const { modelArtifacts, checkpointAnalysis } = vi.hoisted(() => ({
  modelArtifacts: vi.fn<() => Promise<typeof analysisArtifacts>>(),
  checkpointAnalysis:
    vi.fn<(id: string, signal: AbortSignal) => Promise<ReturnType<typeof analysisFixture>>>(),
}));
vi.mock('../../api/resources/models', () => ({
  modelsApi: { modelArtifacts, checkpointAnalysis },
}));
beforeEach(() => {
  modelArtifacts.mockResolvedValue(analysisArtifacts);
  checkpointAnalysis.mockImplementation((id) => Promise.resolve(analysisFixture(id === 'dense')));
});
it('keeps the loading state concise', () => {
  modelArtifacts.mockReturnValue(new Promise(() => {}));
  render(
    <MemoryRouter>
      <AnalysisPage />
    </MemoryRouter>,
  );
  expect(screen.getByRole('status')).toHaveTextContent(/^Reading model metadata$/);
});

it('marks incomplete shards without requesting invented precision', async () => {
  render(
    <MemoryRouter>
      <AnalysisPage />
    </MemoryRouter>,
  );
  await screen.findByText('Model structure');
  fireEvent.change(screen.getByRole('combobox', { name: 'Select model' }), {
    target: { value: analysisArtifacts[2].id },
  });
  expect(await screen.findByRole('alert')).toHaveTextContent('Model shards are incomplete');
  expect(checkpointAnalysis).toHaveBeenCalledTimes(1);
});

it('ignores a late response from the previously selected checkpoint', async () => {
  let complete!: (result: ReturnType<typeof analysisFixture>) => void;
  checkpointAnalysis.mockImplementation((id) =>
    id === analysisArtifacts[0].id
      ? new Promise((resolve) => {
          complete = resolve;
        })
      : Promise.resolve(analysisFixture(true)),
  );
  render(
    <MemoryRouter>
      <AnalysisPage />
    </MemoryRouter>,
  );
  await waitFor(() => {
    expect(checkpointAnalysis).toHaveBeenCalledTimes(1);
  });
  const signal = checkpointAnalysis.mock.calls[0]?.[1];
  fireEvent.change(screen.getByRole('combobox', { name: 'Select model' }), {
    target: { value: analysisArtifacts[1].id },
  });
  await screen.findByText('Model structure');
  expect(signal?.aborted).toBe(true);
  complete(analysisFixture());
  await waitFor(() => {
    expect(screen.getByText('qwen3_5')).toBeInTheDocument();
  });
  expect(screen.queryByText('qwen4_exp')).not.toBeInTheDocument();
});
