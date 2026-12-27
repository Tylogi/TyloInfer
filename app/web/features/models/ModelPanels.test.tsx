import { installStudioSharedPresentation } from '../../tests/shared-presentation';
import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import type { useModelCatalog } from './useModelCatalog';
import { LocalCheckpoints } from '@shared/features/models/LocalCheckpoints';
import { ModelLoadPolicy } from '@shared/features/models/ModelLoadPolicy';
import { ModelSettingsDialogView } from '@shared/features/models/ModelSettingsDialogView';
import { DEFAULT_LOAD_CONTEXT } from '@contracts/rules/load-context';

vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (zh: string) => zh }),
}));
installStudioSharedPresentation((zh: string) => zh);

function catalog() {
  return {
    runtime: null,
    model: '',
    busy: false,
    artifacts: [],
    instances: [],
    modelFilter: '',
    filteredArtifacts: [],
    loadPinned: false,
    loadIdleTtl: null,
    loadContext: DEFAULT_LOAD_CONTEXT,
    setLoadContext: vi.fn(),
    chooseModelDirectory: vi.fn(),
    selectModel: vi.fn(),
    unloadInstance: vi.fn(),
    loadArtifact: vi.fn(),
    setLoadPinned: vi.fn(),
    setLoadIdleTtl: vi.fn(),
  } as unknown as ReturnType<typeof useModelCatalog>;
}

it('空列表操作仍打开模型目录', () => {
  const state = catalog();
  render(<LocalCheckpoints catalog={state} />);
  fireEvent.click(screen.getByRole('button', { name: '选择模型文件夹' }));
  expect(state.chooseModelDirectory).toHaveBeenCalledOnce();
});

it('固定与空闲卸载仍调用对应策略操作', () => {
  const state = catalog();
  render(<ModelLoadPolicy catalog={state} />);
  fireEvent.click(screen.getByRole('switch', { name: '固定到内存' }));
  fireEvent.change(screen.getByRole('combobox', { name: '空闲卸载' }), {
    target: { value: '900' },
  });
  expect(state.setLoadPinned).toHaveBeenCalledWith(true);
  expect(state.setLoadIdleTtl).toHaveBeenCalledWith(900);
});

it('closes the load dialog before the standalone load request returns', () => {
  const state = catalog();
  state.settingsModel = 'sample';
  state.artifacts = [{ id: 'sample', name: 'Sample', loadable: true }] as typeof state.artifacts;
  state.setSettingsModel = vi.fn();
  state.loadArtifact = vi.fn(() => new Promise<void>(() => {}));
  render(
    <ModelSettingsDialogView
      catalog={state}
      refreshRuntime={vi.fn()}
      connectionScope={() => () => true}
      configureInstance={vi.fn()}
      renderContext={() => null}
      renderLoadContext={() => null}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: '加载模型' }));
  expect(state.loadArtifact).toHaveBeenCalledExactlyOnceWith('sample');
  expect(state.setSettingsModel).toHaveBeenCalledExactlyOnceWith(null);
});

it('keeps a removed artifact out of the settings dialog', () => {
  const state = catalog();
  state.settingsModel = 'removed';
  state.artifacts = [];
  const { container } = render(
    <ModelSettingsDialogView
      catalog={state}
      refreshRuntime={vi.fn()}
      connectionScope={() => () => true}
      configureInstance={vi.fn()}
      renderContext={() => null}
      renderLoadContext={() => null}
    />,
  );
  expect(container).toBeEmptyDOMElement();
});
