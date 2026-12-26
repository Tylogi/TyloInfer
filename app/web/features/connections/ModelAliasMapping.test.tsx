import { ModelAliasMappingView } from '@shared/features/connections/ModelAliasMappingView';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import { runtimeApi } from '../../shared/api/resources/runtime';
import { ApiError } from '../../shared/api/client';
import { ModelAliasMapping } from './ModelAliasMapping';

vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (_zh: string, en: string) => en }),
}));
vi.mock('../../app/RuntimeProvider', () => ({ useRuntime: () => ({ connectionRevision: 0 }) }));
beforeEach(() => {
  vi.restoreAllMocks();
  vi.spyOn(runtimeApi, 'modelAliases').mockResolvedValue({ aliases: { 'model-a': 'original' } });
  vi.spyOn(runtimeApi, 'configureModelAliases').mockResolvedValue({
    aliases: { 'model-a': 'new-name' },
  });
});
async function open() {
  const view = render(
    <ModelAliasMapping models={['model-a', 'model-b']} selectedModel="model-a" />,
  );
  const button = screen.getByRole('button', { name: 'Alias mapping' });
  await waitFor(() => {
    expect(button).toBeEnabled();
  });
  fireEvent.click(button);
  return view;
}
it('keeps the active alias outside the editor and immediately rejects duplicates', async () => {
  const view = await open();
  fireEvent.change(screen.getByLabelText('model-a alias'), { target: { value: 'model-b' } });
  expect(view.container.querySelector('strong')).toHaveTextContent('original');
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  expect(screen.getByRole('alert')).toHaveTextContent('Model aliases must be unique');
  expect(screen.getByLabelText('model-a alias')).toHaveValue('original');
  expect(runtimeApi.configureModelAliases).not.toHaveBeenCalled();
});
it('restores saved aliases after a rejected change', async () => {
  vi.mocked(runtimeApi.configureModelAliases).mockRejectedValue(
    new ApiError(409, {
      error: {
        code: 'model_alias_conflict',
        message: 'internal mapping conflict',
        retryable: false,
        details: {},
      },
    }),
  );
  await open();
  fireEvent.change(screen.getByLabelText('model-a alias'), { target: { value: 'new-name' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('Model aliases must be unique');
  expect(screen.getByLabelText('model-a alias')).toHaveValue('original');
});

it('surfaces read errors and reloads when models arrive', async () => {
  vi.mocked(runtimeApi.modelAliases).mockRejectedValueOnce(new Error('offline'));
  const view = render(<ModelAliasMapping models={[]} selectedModel="model-a" />);
  expect(await screen.findByRole('alert')).toBeVisible();
  view.rerender(<ModelAliasMapping models={['model-a']} selectedModel="model-a" />);
  await waitFor(() => expect(view.container.querySelector('strong')).toHaveTextContent('original'));
  expect(screen.queryByRole('alert')).toBeNull();
});

it('rejects invalid punctuation and reads back partial server changes on failure', async () => {
  await open();
  const field = screen.getByLabelText('model-a alias');
  expect(field).toHaveAttribute('maxlength', '128');
  fireEvent.change(field, { target: { value: '-bad name' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  expect(runtimeApi.configureModelAliases).not.toHaveBeenCalled();
  vi.mocked(runtimeApi.configureModelAliases).mockRejectedValueOnce(new Error('partial'));
  vi.mocked(runtimeApi.modelAliases).mockResolvedValueOnce({ aliases: { 'model-b': 'saved' } });
  fireEvent.change(field, { target: { value: 'org/chat' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  await waitFor(() => expect(screen.getByLabelText('model-b alias')).toHaveValue('saved'));
  expect(field).toHaveValue('');
  expect(screen.getByRole('alert')).toBeVisible();
});

it('refreshes once when the plugin reports a failed write without throwing', async () => {
  const services = {
    modelAliases: vi
      .fn()
      .mockResolvedValueOnce({ aliases: { A: 'old' } })
      .mockResolvedValueOnce({ aliases: {} }),
    configureModelAliases: vi.fn().mockResolvedValue(null),
  };
  const notify = vi.fn();
  render(
    <ModelAliasMappingView
      models={['A']}
      selectedModel="A"
      services={services}
      connectionScope={() => () => true}
      notify={notify}
    />,
  );
  const button = screen.getByRole('button', { name: 'Alias mapping' });
  await waitFor(() => expect(button).toBeEnabled());
  fireEvent.click(button);
  expect(screen.getByLabelText('A alias')).toHaveValue('old');
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  await waitFor(() => expect(screen.getByLabelText('A alias')).toHaveValue(''));
  expect(services.modelAliases).toHaveBeenCalledTimes(2);
  expect(notify).not.toHaveBeenCalled();
});
