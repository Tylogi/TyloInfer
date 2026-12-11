
import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import type { useModelCatalog } from './useModelCatalog';
import { LoadedModels } from './LoadedModels';
import { LocalCheckpoints } from './LocalCheckpoints';
import { ModelLoadPolicy } from './ModelLoadPolicy';
import { DEFAULT_LOAD_CONTEXT } from './loadContextDefaults';

vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (zh: string) => zh }),
}));


function catalog() {
  return {
    runtime: null,
    model: '',
    busy: false,
    artifacts: [],
    instances: [],
    availableModelNames: [],
    modelFilter: '',
    filteredInstances: [],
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
  render(<><LoadedModels catalog={state} /><LocalCheckpoints catalog={state} /></>);
  fireEvent.click(screen.getByRole('button', { name: '添加模型' }));
  fireEvent.click(screen.getByRole('button', { name: '选择模型文件夹' }));
  expect(state.chooseModelDirectory).toHaveBeenCalledTimes(2);
});

it('固定与空闲卸载仍调用对应策略操作', () => {
  const state = catalog();
  render(<ModelLoadPolicy catalog={state} />);
  fireEvent.click(screen.getByRole('switch', { name: '固定到内存' }));
  fireEvent.change(screen.getByRole('combobox', { name: '空闲卸载' }), { target: { value: '900' } });
  expect(state.setLoadPinned).toHaveBeenCalledWith(true);
  expect(state.setLoadIdleTtl).toHaveBeenCalledWith(900);
});

it.each(['ready', 'busy', 'loading', 'unloading', 'failed'] as const)('allows an unload confirmation for usable instances (%s)', status => {
  const state = catalog();
  state.availableModelNames = ['Model'];
  state.filteredInstances = [{ id: 'instance', model: 'Model', state: status } as typeof state.filteredInstances[number]];
  render(<LoadedModels catalog={state} />);
  const button = screen.getByRole('button', { name: '卸载' });
  if (status === 'ready' || status === 'busy') {
    expect(button).toBeEnabled();
    fireEvent.click(button);
    expect(state.unloadInstance).toHaveBeenCalledWith('instance');
  } else expect(button).toBeDisabled();
});
