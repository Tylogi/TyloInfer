import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { beforeEach, expect, it, vi } from 'vitest';
import { ModelsPage } from './ModelsPage';

vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (_zh: string, en: string) => en }),
}));
const catalog = vi.hoisted(() => ({
  artifacts: [],
  filteredArtifacts: [],
  instances: [{ id: 'a', model: 'Running model', state: 'ready' }],
  catalogReady: true,
  catalogError: '',
  busy: false,
  modelFolderPath: '/models',
  modelFilter: '',
}));
vi.mock('./useModelCatalog', () => ({ useModelCatalog: () => catalog }));
vi.mock('./ModelSettingsDialog', () => ({ ModelSettingsDialog: () => null }));
vi.mock('@shared/features/models/ModelDirectoryDialog', () => ({
  ModelDirectoryDialog: () => null,
}));

const scroll = vi.fn();
beforeEach(() => {
  scroll.mockClear();
  Element.prototype.scrollIntoView = scroll;
  catalog.catalogReady = true;
  catalog.catalogError = '';
});

it('positions the local checkpoint section when opened through the Load shortcut', () => {
  catalog.catalogReady = false;
  const page = () => (
    <MemoryRouter initialEntries={['/models#local-checkpoints']}>
      <ModelsPage />
    </MemoryRouter>
  );
  const { rerender, container } = render(page());
  expect(screen.getByRole('status')).toHaveTextContent('Loading models');
  expect(screen.queryByText('Running model')).toBeNull();
  expect(screen.queryByText('No local models yet')).toBeNull();
  expect(container.querySelector('.model-library-summary')).toBeNull();
  expect(scroll).not.toHaveBeenCalled();
  catalog.catalogReady = true;
  rerender(page());
  expect(screen.getByText('No local models yet')).toBeVisible();
  const section = screen.getByText('Local checkpoints').closest('section')!;
  expect(section.id).toBe('local-checkpoints');
  expect(scroll).toHaveBeenCalledExactlyOnceWith({ block: 'start' });
  expect(scroll.mock.instances[0]).toBe(section);
});

it('shows a catalog error without showing an empty library or a runtime card', () => {
  catalog.catalogReady = false;
  catalog.catalogError = 'Access denied';
  render(
    <MemoryRouter>
      <ModelsPage />
    </MemoryRouter>,
  );
  expect(screen.getByRole('alert')).toHaveTextContent('Access denied');
  expect(screen.queryByRole('status')).toBeNull();
  expect(screen.queryByText('No local models yet')).toBeNull();
  expect(screen.queryByText('Running model')).toBeNull();
});

it('keeps normal model-page navigation at its original position', () => {
  render(
    <MemoryRouter initialEntries={['/models']}>
      <ModelsPage />
    </MemoryRouter>,
  );
  expect(scroll).not.toHaveBeenCalled();
});

it('puts the model library directly after a compact summary instead of load-policy panels', () => {
  const { container } = render(
    <MemoryRouter>
      <ModelsPage />
    </MemoryRouter>,
  );
  expect(container.querySelector('.model-workbench-summary')).toBeNull();
  expect(container.querySelector('.model-load-policy')).toBeNull();
  const summary = container.querySelector('.model-library-summary')!;
  expect(summary.nextElementSibling).toContainElement(screen.getByText('Local checkpoints'));
});
