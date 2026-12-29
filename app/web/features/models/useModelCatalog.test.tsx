import { itemAt } from '../../tests/itemAt.ts';
import type { ChildrenProps } from '@ui/primitives/presentation';

import { act, renderHook, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { modelsApi } from '../../api/models';
import type { JobResource, ModelArtifact } from '@contracts/api';
import { ToastContainer } from '../../app/ToastContainer';
import { useJobStore } from '../../stores/jobStore';
import { useToastStore } from '../../stores/toastStore';
import { saveLoadContext } from './loadContextDefaults';
import { useModelCatalog } from './useModelCatalog';
import { readModelDirectory, saveModelDirectory } from './modelDirectoryPreference';
import { setApiBaseUrl } from '../../api/client';
import { isStudio, selectLocalModelDirectory } from '../../platform/studio';
import { DEFAULT_LOAD_CONTEXT } from '@contracts/rules/load-context';

const state = vi.hoisted(() => ({
  instances: [] as { id: string; model: string; state?: string }[],
  ready: false,
  connectionRevision: 0,
  refreshRuntime: vi.fn(),
  setSelectedModel: vi.fn(),
}));
vi.mock('../../app/RuntimeProvider', () => ({
  useRuntime: () => ({
    ...state,
    runtime: null,
    models: [],
    jobs: [],
    studio: null,
    selectedModel: '',
  }),
}));
vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (_zh: string, en: string) => en, contextSize: 8192 }),
}));
vi.mock('../../platform/studio', () => ({
  isStudio: vi.fn(() => false),
  selectLocalModelDirectory: vi.fn(),
}));

const artifact: ModelArtifact = {
  id: 'model-id',
  name: 'Local Model',
  architecture: 'test',
  format: 'tq',
  shard_count: 1,
  total_bytes: 128,
  tensor_count: 1,
  record_count: 1,
  dtypes: [],
  complete: true,
  loadable: true,
  modified_at: '2026-09-23T00:00:00Z',
};

function Wrapper({ children }: ChildrenProps) {
  return (
    <MemoryRouter>
      <ToastContainer />
      {children}
    </MemoryRouter>
  );
}

beforeEach(() => {
  vi.restoreAllMocks();
  useJobStore.getState().setJobs([]);
  useToastStore.getState().clearToasts();
  state.instances = [];
  state.ready = false;
  state.connectionRevision = 0;
  setApiBaseUrl('');
  localStorage.clear();
  vi.mocked(isStudio).mockReturnValue(false);
  state.refreshRuntime.mockReset().mockResolvedValue(undefined);
  state.setSelectedModel.mockReset();
  vi.spyOn(modelsApi, 'modelArtifacts').mockResolvedValue([artifact]);
});

describe('useModelCatalog', () => {
  it('registers standalone table assets without attempting to load them as models', async () => {
    const component = { ...artifact, asset_kind: 'engram' as const, loadable: false };
    vi.mocked(modelsApi.modelArtifacts).mockResolvedValue([component]);
    vi.spyOn(modelsApi, 'modelDirectories').mockResolvedValue({
      current_id: 'folder',
      current_name: 'models',
      current_path: '/models',
      parent_id: null,
      model_file_count: 1,
      data: [],
    });
    vi.spyOn(modelsApi, 'registerModelDirectory').mockResolvedValue([component]);
    const load = vi.spyOn(modelsApi, 'loadModel');
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await act(async () => result.current.chooseModelDirectory());
    await act(async () => result.current.registerCurrentModelDirectory());
    expect(result.current.artifacts).toEqual([component]);
    expect(result.current.modelBrowserOpen).toBe(false);
    expect(load).not.toHaveBeenCalled();
    expect(state.setSelectedModel).not.toHaveBeenCalled();
    await act(async () => result.current.loadArtifact(component.id));
    expect(load).not.toHaveBeenCalled();
    expect(
      screen.getByText('Companion assets cannot be loaded as standalone models.'),
    ).toBeInTheDocument();
  });

  it('quick loads without submitting the default settings form', async () => {
    state.ready = true;
    const load = vi
      .spyOn(modelsApi, 'loadModel')
      .mockResolvedValue({ operation_id: 'load', status: 'accepted' });
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await waitFor(() => expect(result.current.artifacts).toHaveLength(1));
    await act(async () => result.current.loadArtifact(artifact.id));
    expect(load).toHaveBeenCalledExactlyOnceWith(artifact.id, undefined, 'auto', {});
  });

  it.each([artifact.id, artifact.name])(
    'restores quick load context saved under %s',
    async (key) => {
      state.ready = true;
      const context = { ...DEFAULT_LOAD_CONTEXT, automatic: false, context_size: 65536 };
      saveLoadContext(context, key);
      const load = vi
        .spyOn(modelsApi, 'loadModel')
        .mockResolvedValue({ operation_id: 'load', status: 'accepted' });
      const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
      await waitFor(() => expect(result.current.artifacts).toHaveLength(1));
      await act(async () => result.current.loadArtifact(artifact.id));
      expect(load).toHaveBeenCalledExactlyOnceWith(artifact.id, 65536, 'auto', {
        context_management: context,
      });
    },
  );

  it('forwards explicitly selected GGUF companions with the model load request', async () => {
    state.ready = true;
    const load = vi
      .spyOn(modelsApi, 'loadModel')
      .mockResolvedValue({ operation_id: 'load', status: 'accepted' });
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await waitFor(() => {
      expect(result.current.artifacts).toHaveLength(1);
    });
    await act(async () => result.current.loadArtifact(artifact.id, ['/models/engram']));
    expect(load).toHaveBeenCalledExactlyOnceWith(
      artifact.id,
      undefined,
      'auto',
      expect.objectContaining({
        gguf_companions: ['/models/engram'],
      }),
    );
  });

  it.each([
    { mtpId: 'native-head', draftId: null },
    { mtpId: null, draftId: 'external-head' },
    { mtpId: null, draftId: null },
  ])(
    'keeps draft selection local until the main load action ($mtpId, $draftId)',
    async (selection) => {
      state.ready = true;
      const load = vi
        .spyOn(modelsApi, 'loadModel')
        .mockResolvedValue({ operation_id: 'load', status: 'accepted' });
      const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
      await waitFor(() => {
        expect(result.current.artifacts).toHaveLength(1);
      });
      act(() => {
        result.current.openModelSettings(artifact.id);
      });
      act(() => {
        result.current.setLoadDraftSelection(selection);
      });
      expect(load).not.toHaveBeenCalled();
      await act(async () => result.current.loadArtifact(artifact.id));
      expect(load).toHaveBeenCalledExactlyOnceWith(
        artifact.id,
        null,
        'auto',
        expect.objectContaining({
          mtp_artifact_id: selection.mtpId,
          dflash2_artifact_id: selection.draftId,
        }),
      );
    },
  );

  it('registers a model requiring external Engram without starting an incomplete load', async () => {
    const external = { ...artifact, format: 'gguf' as const, gguf_companion_required: true };
    vi.mocked(modelsApi.modelArtifacts).mockResolvedValue([external]);
    vi.spyOn(modelsApi, 'modelDirectories').mockResolvedValue({
      current_id: 'folder',
      current_name: 'models',
      current_path: '/models',
      parent_id: null,
      model_file_count: 1,
      data: [],
    });
    vi.spyOn(modelsApi, 'registerModelDirectory').mockResolvedValue([external]);
    const load = vi.spyOn(modelsApi, 'loadModel');
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await act(async () => result.current.chooseModelDirectory());
    await act(async () => result.current.registerCurrentModelDirectory());
    expect(result.current.artifacts).toEqual([external]);
    expect(result.current.modelBrowserOpen).toBe(false);
    expect(load).not.toHaveBeenCalled();
    expect(state.setSelectedModel).not.toHaveBeenCalled();
  });

  it('prepares deletion without removing files and requires explicit confirmation', async () => {
    state.ready = true;
    const plan = {
      model_id: artifact.id,
      name: artifact.name,
      files: ['/models/model.tq'],
      total_bytes: 128,
      token: 'a'.repeat(64),
    };
    vi.spyOn(modelsApi, 'modelDeletionPlan').mockResolvedValue(plan);
    const remove = vi
      .spyOn(modelsApi, 'deleteModel')
      .mockResolvedValue({ files: 1, total_bytes: 128 });
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await waitFor(() => {
      expect(result.current.artifacts).toEqual([artifact]);
    });
    await act(async () => result.current.prepareModelDeletion(artifact.id));
    expect(result.current.modelDeletion).toEqual(plan);
    expect(remove).not.toHaveBeenCalled();
    act(() => {
      result.current.cancelModelDeletion();
    });
    expect(result.current.modelDeletion).toBeNull();
    expect(remove).not.toHaveBeenCalled();
    await act(async () => result.current.prepareModelDeletion(artifact.id));
    vi.mocked(modelsApi.modelArtifacts).mockResolvedValue([]);
    await act(async () => result.current.confirmModelDeletion());
    expect(remove).toHaveBeenCalledExactlyOnceWith(artifact.id, plan.token);
    expect(result.current.modelDeletion).toBeNull();
    expect(result.current.artifacts).toEqual([]);
  });

  it('connection changes dismiss deletion confirmation and discard old previews', async () => {
    state.ready = true;
    let resolve!: (plan: Awaited<ReturnType<typeof modelsApi.modelDeletionPlan>>) => void;
    vi.spyOn(modelsApi, 'modelDeletionPlan').mockReturnValue(
      new Promise((done) => {
        resolve = done;
      }),
    );
    const remove = vi.spyOn(modelsApi, 'deleteModel');
    const { result, rerender } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await waitFor(() => {
      expect(result.current.artifacts).toEqual([artifact]);
    });
    let pending!: Promise<void>;
    act(() => {
      pending = result.current.prepareModelDeletion(artifact.id);
    });
    setApiBaseUrl('http://other-server:8090');
    state.connectionRevision++;
    rerender();
    await act(async () => {
      resolve({
        model_id: artifact.id,
        name: artifact.name,
        files: ['/models/model.tq'],
        total_bytes: 128,
        token: 'a'.repeat(64),
      });
      await pending;
    });
    expect(result.current.modelDeletion).toBeNull();
    await act(async () => result.current.confirmModelDeletion());
    expect(remove).not.toHaveBeenCalled();
  });

  it('deletion failure preserves the model and confirmation for retry', async () => {
    state.ready = true;
    const plan = {
      model_id: artifact.id,
      name: artifact.name,
      files: ['/models/model.tq'],
      total_bytes: 128,
      token: 'a'.repeat(64),
    };
    vi.spyOn(modelsApi, 'modelDeletionPlan').mockResolvedValue(plan);
    vi.spyOn(modelsApi, 'deleteModel').mockRejectedValue(new Error('permission denied'));
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await waitFor(() => {
      expect(result.current.artifacts).toEqual([artifact]);
    });
    await act(async () => result.current.prepareModelDeletion(artifact.id));
    await act(async () => result.current.confirmModelDeletion());
    expect(result.current.modelDeletion).toEqual(plan);
    expect(result.current.artifacts).toEqual([artifact]);
    expect(result.current.busy).toBe(false);
  });

  it('reads runtime and catalog once per visit, ignoring timers, focus and job updates', async () => {
    vi.useFakeTimers();
    try {
      state.ready = true;
      const { result, unmount } = renderHook(useModelCatalog, { wrapper: Wrapper });
      await act(async () => {
        await vi.advanceTimersByTimeAsync(15000);
      });
      expect(result.current.artifacts).toEqual([artifact]);
      act(() => {
        document.dispatchEvent(new Event('visibilitychange'));
        window.dispatchEvent(new Event('focus'));
        useJobStore.getState().setJobs([
          {
            id: 'load',
            kind: 'model.load',
            status: 'running',
            payload: { model: artifact.name },
            progress: 0,
            cancel_requested: false,
            created_at: '',
            updated_at: '',
          },
        ]);
      });
      await act(async () => {
        await vi.advanceTimersByTimeAsync(15000);
      });
      expect(state.refreshRuntime).toHaveBeenCalledExactlyOnceWith(true);
      expect(modelsApi.modelArtifacts).toHaveBeenCalledExactlyOnceWith(false, true);
      unmount();
      vi.mocked(modelsApi.modelArtifacts).mockResolvedValue([]);
      const next = renderHook(useModelCatalog, { wrapper: Wrapper });
      await act(async () => {
        await Promise.resolve();
      });
      expect(next.result.current.artifacts).toEqual([]);
      expect(state.refreshRuntime).toHaveBeenCalledTimes(2);
      expect(modelsApi.modelArtifacts).toHaveBeenCalledTimes(2);
    } finally {
      vi.useRealTimers();
    }
  });

  it('distinguishes a failed catalog read from a successful empty list', async () => {
    state.ready = true;
    vi.mocked(modelsApi.modelArtifacts)
      .mockRejectedValueOnce(new Error('Access denied'))
      .mockResolvedValue([]);
    const { result, rerender } = renderHook(useModelCatalog, { wrapper: Wrapper });
    expect(result.current.catalogReady).toBe(false);
    await waitFor(() => {
      expect(result.current.catalogError).toContain('Access denied');
    });
    expect(result.current.catalogReady).toBe(false);
    state.connectionRevision++;
    rerender();
    await waitFor(() => {
      expect(result.current.catalogReady).toBe(true);
    });
    expect(result.current.catalogError).toBeUndefined();
    expect(result.current.artifacts).toEqual([]);
  });

  it('does not resurrect an old catalog response after changing servers', async () => {
    state.ready = true;
    let resolve!: (items: ModelArtifact[]) => void;
    vi.mocked(modelsApi.modelArtifacts)
      .mockReturnValueOnce(
        new Promise((done) => {
          resolve = done;
        }),
      )
      .mockResolvedValue([]);
    const { result, rerender } = renderHook(useModelCatalog, { wrapper: Wrapper });
    setApiBaseUrl('http://other-server:8090');
    state.connectionRevision++;
    rerender();
    await act(async () => {
      await Promise.resolve();
    });
    await act(async () => {
      resolve([artifact]);
      await Promise.resolve();
    });
    expect(result.current.artifacts).toEqual([]);
  });

  it('does not overwrite a newly registered catalog with an older initial response', async () => {
    state.ready = true;
    let resolve!: (items: ModelArtifact[]) => void;
    vi.mocked(modelsApi.modelArtifacts)
      .mockReturnValueOnce(
        new Promise((done) => {
          resolve = done;
        }),
      )
      .mockResolvedValue([artifact]);
    vi.spyOn(modelsApi, 'modelDirectories').mockResolvedValue({
      current_id: 'folder',
      current_name: 'models',
      current_path: '/models',
      parent_id: null,
      model_file_count: 1,
      data: [],
    });
    vi.spyOn(modelsApi, 'registerModelDirectory').mockResolvedValue([artifact]);
    vi.spyOn(modelsApi, 'loadModel').mockResolvedValue({
      operation_id: 'load',
      status: 'accepted',
    });
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await act(async () => result.current.chooseModelDirectory());
    await act(async () => result.current.registerCurrentModelDirectory());
    expect(result.current.artifacts).toEqual([artifact]);
    await act(async () => {
      resolve([{ ...artifact, id: 'deleted', name: 'Deleted model' }]);
      await Promise.resolve();
    });
    expect(result.current.artifacts).toEqual([artifact]);
  });

  it('does not continue registration or save the old folder after changing server', async () => {
    vi.spyOn(modelsApi, 'modelDirectories').mockResolvedValue({
      current_id: 'old-folder',
      current_name: 'models',
      current_path: '/old/models',
      parent_id: null,
      model_file_count: 1,
      data: [],
    });
    let resolve!: (items: ModelArtifact[]) => void;
    vi.spyOn(modelsApi, 'registerModelDirectory').mockReturnValue(
      new Promise((done) => {
        resolve = done;
      }),
    );
    const load = vi.spyOn(modelsApi, 'loadModel');
    const { result, rerender } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await act(async () => result.current.chooseModelDirectory());
    let pending!: Promise<void>;
    act(() => {
      pending = result.current.registerCurrentModelDirectory();
    });
    setApiBaseUrl('http://other-server:8090');
    state.connectionRevision++;
    rerender();
    await act(async () => {
      resolve([artifact]);
      await pending;
    });
    expect(modelsApi.modelArtifacts).not.toHaveBeenCalled();
    expect(load).not.toHaveBeenCalled();
    expect(state.setSelectedModel).not.toHaveBeenCalled();
    expect(state.refreshRuntime).not.toHaveBeenCalled();
    expect(readModelDirectory()).toBe('/');
  });

  it('does not load a model when the registered catalog arrives after changing server', async () => {
    vi.spyOn(modelsApi, 'modelDirectories').mockResolvedValue({
      current_id: 'folder',
      current_name: 'models',
      current_path: '/old/models',
      parent_id: null,
      model_file_count: 1,
      data: [],
    });
    vi.spyOn(modelsApi, 'registerModelDirectory').mockResolvedValue([artifact]);
    let resolve!: (items: ModelArtifact[]) => void;
    vi.mocked(modelsApi.modelArtifacts).mockReturnValue(
      new Promise((done) => {
        resolve = done;
      }),
    );
    const load = vi.spyOn(modelsApi, 'loadModel');
    const { result, rerender } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await act(async () => result.current.chooseModelDirectory());
    let pending!: Promise<void>;
    await act(async () => {
      pending = result.current.registerCurrentModelDirectory();
      await Promise.resolve();
    });
    expect(modelsApi.modelArtifacts).toHaveBeenCalledWith(false, true);
    setApiBaseUrl('http://other-server:8090');
    state.connectionRevision++;
    rerender();
    await act(async () => {
      resolve([artifact]);
      await pending;
    });
    expect(load).not.toHaveBeenCalled();
    expect(result.current.artifacts).toEqual([]);
    expect(state.setSelectedModel).not.toHaveBeenCalled();
  });

  it('ignores a completed model load after leaving the model page', async () => {
    state.ready = true;
    let resolve!: (value: Awaited<ReturnType<typeof modelsApi.loadModel>>) => void;
    vi.spyOn(modelsApi, 'loadModel').mockReturnValue(
      new Promise((done) => {
        resolve = done;
      }),
    );
    const { result, unmount } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await waitFor(() => {
      expect(result.current.artifacts).toHaveLength(1);
    });
    state.refreshRuntime.mockClear();
    let pending!: Promise<void>;
    act(() => {
      pending = result.current.loadArtifact(artifact.id);
    });
    unmount();
    await act(async () => {
      resolve({ operation_id: 'load', status: 'accepted' });
      await pending;
    });
    expect(state.setSelectedModel).not.toHaveBeenCalled();
    expect(state.refreshRuntime).not.toHaveBeenCalled();
    expect(useToastStore.getState().toasts).toEqual([]);
  });

  it('does not select an old model if the server changes during the post-load refresh', async () => {
    state.ready = true;
    vi.spyOn(modelsApi, 'loadModel').mockResolvedValue({
      operation_id: 'load',
      status: 'accepted',
    });
    let resolve!: () => void;
    state.refreshRuntime.mockReturnValue(
      new Promise<void>((done) => {
        resolve = done;
      }),
    );
    const { result, rerender } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await waitFor(() => {
      expect(result.current.artifacts).toHaveLength(1);
    });
    let pending!: Promise<void>;
    await act(async () => {
      pending = result.current.loadArtifact(artifact.id);
      await Promise.resolve();
    });
    expect(state.refreshRuntime).toHaveBeenCalledWith(false);
    setApiBaseUrl('http://other-server:8090');
    state.connectionRevision++;
    rerender();
    await act(async () => {
      resolve();
      await pending;
    });
    expect(state.setSelectedModel).not.toHaveBeenCalled();
  });

  it.each(['matching instance', 'failed refresh', 'completed refresh'])(
    'clears a finishing load on %s',
    async (outcome) => {
      const refresh = Promise.withResolvers<void>();
      state.instances = [{ id: artifact.id, model: artifact.name, state: 'failed' }];
      state.refreshRuntime.mockReturnValue(refresh.promise);
      const job: JobResource = {
        id: 'load',
        kind: 'model.load',
        status: 'running',
        payload: { model: artifact.name, model_id: artifact.id },
        progress: 0,
        cancel_requested: false,
        created_at: '',
        updated_at: '',
      };
      const { result, rerender } = renderHook(useModelCatalog, { wrapper: Wrapper });
      act(() => {
        useJobStore.getState().setJobs([job]);
      });
      act(() => {
        useJobStore.getState().updateJob(job.id, { status: 'succeeded' });
      });
      expect(result.current.finishingLoads.has(artifact.id)).toBe(true);
      state.instances = [...state.instances, { id: 'other', model: artifact.name }];
      rerender();
      expect(result.current.finishingLoads.has(artifact.id)).toBe(true);
      expect(state.refreshRuntime).toHaveBeenCalledOnce();
      if (outcome === 'matching instance') {
        state.instances = [{ id: artifact.id, model: artifact.name }];
        rerender();
        expect(result.current.finishingLoads.size).toBe(0);
      }
      await act(() => {
        if (outcome === 'failed refresh') refresh.reject(new Error('offline'));
        else refresh.resolve();
        return Promise.resolve();
      });
      expect(result.current.finishingLoads.size).toBe(0);
    },
  );

  it('tracks the requested model before an instance exists and clears it on failure', async () => {
    state.ready = true;
    let reject!: (error: Error) => void;
    vi.spyOn(modelsApi, 'loadModel').mockReturnValue(
      new Promise((_, fail) => {
        reject = fail;
      }),
    );
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await waitFor(() => {
      expect(result.current.artifacts).toHaveLength(1);
    });
    let pending!: Promise<void>;
    act(() => {
      pending = result.current.loadArtifact(artifact.id);
    });
    expect(result.current.pendingLoadId).toBe(artifact.id);
    await act(async () => {
      reject(new Error('load failed'));
      await pending;
    });
    expect(result.current.pendingLoadId).toBeNull();
  });

  it.each(['load', 'unload'] as const)(
    'does not show a late %s error after leaving the model page',
    async (operation) => {
      state.ready = true;
      let reject!: (cause: Error) => void;
      const response = new Promise<never>((_resolve, fail) => {
        reject = fail;
      });
      vi.spyOn(modelsApi, operation === 'load' ? 'loadModel' : 'unloadModel').mockReturnValue(
        response,
      );
      const { result, unmount } = renderHook(useModelCatalog, { wrapper: Wrapper });
      await waitFor(() => {
        expect(result.current.artifacts).toHaveLength(1);
      });
      state.refreshRuntime.mockClear();
      let pending!: Promise<void | boolean>;
      act(() => {
        pending =
          operation === 'load'
            ? result.current.loadArtifact(artifact.id)
            : result.current.unloadInstance('instance');
      });
      unmount();
      await act(async () => {
        reject(new Error('old server error'));
        await pending;
      });
      expect(useToastStore.getState().toasts).toEqual([]);
      expect(state.refreshRuntime).not.toHaveBeenCalled();
    },
  );

  it.each([
    { can_open_directory: true, can_open_in_finder: true },
    { can_open_directory: true, can_open_in_finder: false },
    { can_open_in_finder: true },
  ])(
    'opens the browsed directory without loading, registering, or changing the saved folder (%j)',
    async (capability) => {
      saveModelDirectory('/chosen/models');
      const open = vi.spyOn(modelsApi, 'openModelDirectory').mockResolvedValue({ opened: true });
      const register = vi.spyOn(modelsApi, 'registerModelDirectory');
      const load = vi.spyOn(modelsApi, 'loadModel');
      vi.spyOn(modelsApi, 'modelDirectories').mockResolvedValue({
        current_id: 'folder',
        current_name: 'models',
        current_path: '/chosen/models',
        parent_id: null,
        model_file_count: 0,
        data: [],
        ...capability,
        files: [],
      });
      const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
      await act(async () => result.current.chooseModelDirectory());
      await act(async () => result.current.openCurrentDirectory());
      expect(open).toHaveBeenCalledWith('folder');
      expect(register).not.toHaveBeenCalled();
      expect(load).not.toHaveBeenCalled();
      expect(readModelDirectory()).toBe('/chosen/models');
      expect(result.current.busy).toBe(false);
    },
  );

  it.each([
    { can_open_directory: false, can_open_in_finder: false },
    { can_open_directory: false, can_open_in_finder: true },
  ])('does not launch a file manager when unavailable (%j)', async (capability) => {
    const open = vi.spyOn(modelsApi, 'openModelDirectory').mockResolvedValue({ opened: true });
    vi.spyOn(modelsApi, 'modelDirectories').mockResolvedValue({
      current_id: 'folder',
      current_name: 'models',
      current_path: '/chosen/models',
      parent_id: null,
      model_file_count: 0,
      data: [],
      ...capability,
    });
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await act(async () => result.current.chooseModelDirectory());
    await act(async () => result.current.openCurrentDirectory());
    expect(open).not.toHaveBeenCalled();
    expect(result.current.busy).toBe(false);
  });

  it('restores the folder path and opens that folder rather than a virtual directory root', async () => {
    saveModelDirectory('/chosen/models');
    const browse = vi.spyOn(modelsApi, 'modelDirectories').mockResolvedValue({
      current_id: 'folder',
      current_name: 'models',
      current_path: '/chosen/models',
      parent_id: 'parent',
      model_file_count: 1,
      data: [],
    });
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    expect(result.current.modelFolderPath).toBe('/chosen/models');
    await act(async () => result.current.chooseModelDirectory());
    expect(browse).toHaveBeenCalledWith(null, '/chosen/models');
    act(() => {
      result.current.setModelBrowserOpen(false);
    });
    expect(readModelDirectory()).toBe('/chosen/models');
  });

  it('shows the real root during a pending read and cancellation cannot reopen or block the picker', async () => {
    let resolve!: (value: Awaited<ReturnType<typeof modelsApi.modelDirectories>>) => void;
    const browse = vi.spyOn(modelsApi, 'modelDirectories').mockReturnValue(
      new Promise((done) => {
        resolve = done;
      }),
    );
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    let pending!: Promise<void>;
    act(() => {
      pending = result.current.chooseModelDirectory();
    });
    expect(browse).toHaveBeenCalledWith(null, '/');
    expect(result.current.modelBrowserOpen).toBe(true);
    expect(result.current.modelDirectoryPath).toBe('/');
    act(() => {
      result.current.setModelBrowserOpen(false);
    });
    await act(async () => {
      resolve({
        current_id: 'root',
        current_name: '/',
        current_path: '/',
        parent_id: null,
        model_file_count: 0,
        data: [],
      });
      await pending;
    });
    expect(result.current.modelBrowserOpen).toBe(false);
    expect(result.current.busy).toBe(false);
    expect(readModelDirectory()).toBe('/');
  });

  it('remembers a registered folder even if loading the model fails', async () => {
    vi.spyOn(modelsApi, 'modelDirectories').mockResolvedValue({
      current_id: 'folder',
      current_name: 'models',
      current_path: '/actual/models',
      parent_id: null,
      model_file_count: 1,
      data: [],
    });
    vi.spyOn(modelsApi, 'registerModelDirectory').mockResolvedValue([artifact]);
    vi.spyOn(modelsApi, 'loadModel').mockRejectedValue(new Error('load failed'));
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await act(async () => result.current.chooseModelDirectory());
    await act(async () => result.current.registerCurrentModelDirectory());
    expect(result.current.modelFolderPath).toBe('/actual/models');
    expect(readModelDirectory()).toBe('/actual/models');
  });

  it('keeps artifact file browsing separate from the saved model folder', async () => {
    saveModelDirectory('/chosen/models');
    vi.spyOn(modelsApi, 'modelArtifactDirectory').mockResolvedValue({
      current_id: 'files',
      current_name: 'checkpoint',
      current_path: '/other/checkpoint',
      parent_id: null,
      model_file_count: 1,
      data: [],
    });
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await act(async () => result.current.openModelFiles('model'));
    expect(result.current.modelFolderPath).toBe('/chosen/models');
    expect(readModelDirectory()).toBe('/chosen/models');
  });

  it('passes and remembers the chosen native folder', async () => {
    vi.mocked(isStudio).mockReturnValue(true);
    saveModelDirectory('/native/start');
    vi.mocked(selectLocalModelDirectory).mockResolvedValue({
      path: '/native/selected',
      names: [artifact.name],
    });
    vi.spyOn(modelsApi, 'loadModel').mockResolvedValue({
      operation_id: 'load',
      status: 'accepted',
    });
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await act(async () => result.current.chooseModelDirectory());
    expect(selectLocalModelDirectory).toHaveBeenCalledWith('/native/start');
    expect(result.current.modelFolderPath).toBe('/native/selected');
  });

  it('waits for the platform before fetching catalog and filters by model name', async () => {
    const { result, rerender } = renderHook(useModelCatalog, { wrapper: Wrapper });
    expect(modelsApi.modelArtifacts).not.toHaveBeenCalled();
    state.ready = true;
    rerender();
    await waitFor(() => {
      expect(result.current.artifacts).toHaveLength(1);
    });
    act(() => {
      result.current.setModelFilter('missing');
    });
    expect(result.current.filteredArtifacts).toHaveLength(0);
    act(() => {
      result.current.setModelFilter(' LOCAL ');
    });
    expect(result.current.filteredArtifacts).toEqual([artifact]);
  });

  it('passes the selected model’s load policy without replacing server context defaults', async () => {
    state.ready = true;
    const load = vi
      .spyOn(modelsApi, 'loadModel')
      .mockResolvedValue({ operation_id: 'load-1', status: 'accepted' });
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await waitFor(() => {
      expect(result.current.artifacts).toHaveLength(1);
    });
    act(() => {
      result.current.openModelSettings(artifact.id);
    });
    act(() => {
      result.current.setLoadPinned(true);
      result.current.setLoadIdleTtl(300);
      result.current.setLoadDeviceIds(['2']);
    });
    await act(async () => result.current.loadArtifact(artifact.id));
    expect(load).toHaveBeenCalledWith(artifact.id, null, 'auto', {
      pin: true,
      idle_ttl_seconds: 300,
      device_ids: ['2'],
    });
    expect(state.refreshRuntime).toHaveBeenCalledWith(false);
    expect(state.setSelectedModel).toHaveBeenCalledWith('Local Model');
    expect(result.current.busy).toBe(false);
  });

  it('passes Jev weight placement independently of automatic context settings', async () => {
    state.ready = true;
    vi.spyOn(modelsApi, 'modelArtifacts').mockResolvedValue([
      { ...artifact, structured_decisions: true },
    ]);
    const load = vi
      .spyOn(modelsApi, 'loadModel')
      .mockResolvedValue({ operation_id: 'load-jev', status: 'accepted' });
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await waitFor(() => {
      expect(result.current.artifacts).toHaveLength(1);
    });
    act(() => {
      result.current.openModelSettings(artifact.id);
    });
    act(() => {
      result.current.setLoadContext({ ...DEFAULT_LOAD_CONTEXT, jev_weights: 'vram' });
    });
    await act(async () => result.current.loadArtifact(artifact.id));
    expect(load).toHaveBeenCalledWith(
      artifact.id,
      null,
      'auto',
      expect.objectContaining({ jev_weights: 'vram' }),
    );
    expect(itemAt(load.mock.calls, 0)[3]).not.toHaveProperty('context_management');
  });

  it('isolates context, devices and residency choices by model ID and connection even for duplicate names', async () => {
    state.ready = true;
    vi.mocked(modelsApi.modelArtifacts).mockResolvedValue([
      { ...artifact, name: 'Model A', id: 'artifact-a' },
      { ...artifact, name: 'Model A', id: 'artifact-b' },
    ]);
    const load = vi
      .spyOn(modelsApi, 'loadModel')
      .mockResolvedValue({ operation_id: 'load', status: 'accepted' });
    const { result, rerender } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await waitFor(() => {
      expect(result.current.artifacts).toHaveLength(2);
    });
    act(() => {
      result.current.openModelSettings('artifact-a');
    });
    act(() => {
      result.current.setLoadPinned(true);
      result.current.setLoadDeviceIds(['2']);
      result.current.setLoadContext({
        ...DEFAULT_LOAD_CONTEXT,
        automatic: false,
        context_size: 8192,
      });
    });
    act(() => {
      result.current.openModelSettings('artifact-b');
    });
    expect(result.current.loadPinned).toBe(false);
    expect(result.current.loadDeviceIds).toEqual([]);
    expect(result.current.loadContext.context_size).toBeNull();
    await act(async () => result.current.loadArtifact('artifact-b'));
    expect(load).toHaveBeenLastCalledWith('artifact-b', null, 'auto', {
      pin: false,
      device_ids: [],
      idle_ttl_seconds: null,
    });
    await act(async () => result.current.loadArtifact('artifact-a'));
    expect(load).toHaveBeenLastCalledWith(
      'artifact-a',
      8192,
      'auto',
      expect.objectContaining({
        pin: true,
        device_ids: ['2'],
      }),
    );
    const options = itemAt(load.mock.calls, load.mock.calls.length - 1)[3];
    expect(options?.context_management).toBeDefined();
    if (!options?.context_management) throw new Error('context management options missing');
    expect(options.context_management).toMatchObject({ automatic: false, context_size: 8192 });
    act(() => {
      result.current.openModelSettings('artifact-a');
    });
    setApiBaseUrl('https://another.invalid');
    state.connectionRevision++;
    rerender();
    expect(result.current.settingsModel).toBeNull();
    act(() => {
      result.current.openModelSettings('artifact-a');
    });
    expect(result.current.loadContext.context_size).toBeNull();
  });

  it('keeps the server directory dialog open after failed registration', async () => {
    state.ready = true;
    vi.spyOn(modelsApi, 'modelDirectories').mockResolvedValue({
      current_id: 'folder-1',
      current_name: 'models',
      current_path: '/models',
      parent_id: null,
      model_file_count: 1,
      data: [],
    });
    vi.spyOn(modelsApi, 'registerModelDirectory').mockRejectedValue(
      new Error('registration failed'),
    );
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await act(async () => result.current.chooseModelDirectory());
    expect(result.current.modelBrowserOpen).toBe(true);
    await act(async () => result.current.registerCurrentModelDirectory());
    expect(screen.getByRole('alert')).toHaveTextContent('registration failed');
    expect(result.current).not.toHaveProperty('error');
    expect(result.current.modelBrowserOpen).toBe(true);
    expect(result.current.busy).toBe(false);
    expect(state.setSelectedModel).not.toHaveBeenCalled();
  });

  it('opens the actual artifact directory without loading or registering the model', async () => {
    const listing = {
      current_id: 'actual-dir',
      current_name: 'S4-L',
      current_path: '/external/models/S4-L',
      parent_id: 'parent',
      model_file_count: 1,
      data: [],
    };
    const locate = vi.spyOn(modelsApi, 'modelArtifactDirectory').mockResolvedValue(listing);
    const register = vi.spyOn(modelsApi, 'registerModelDirectory');
    const load = vi.spyOn(modelsApi, 'loadModel');
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await act(async () => result.current.openModelFiles('model-id'));
    expect(locate).toHaveBeenCalledWith('model-id');
    expect(result.current.modelBrowser).toEqual(listing);
    expect(result.current.modelDirectoryPath).toBe('/external/models/S4-L');
    expect(result.current.modelFilesMode).toBe(true);
    expect(result.current.modelBrowserOpen).toBe(true);
    expect(register).not.toHaveBeenCalled();
    expect(load).not.toHaveBeenCalled();
    vi.spyOn(modelsApi, 'modelDirectories').mockResolvedValue(listing);
    await act(async () => result.current.chooseModelDirectory());
    expect(result.current.modelFilesMode).toBe(false);
  });

  it('reports directory lookup failures without opening a stale model folder', async () => {
    vi.spyOn(modelsApi, 'modelArtifactDirectory').mockRejectedValue(
      new Error('model directory unavailable'),
    );
    const { result } = renderHook(useModelCatalog, { wrapper: Wrapper });
    await act(async () => result.current.openModelFiles('removed-model'));
    expect(result.current.modelBrowserOpen).toBe(false);
    expect(result.current.busy).toBe(false);
    expect(screen.getByRole('alert')).toHaveTextContent('model directory unavailable');
  });

  it('进入模型页时不重播历史失败任务，包括稍后载入的任务记录', () => {
    const failedJob: JobResource = {
      id: 'old-load',
      kind: 'model.load',
      status: 'failed',
      progress: 0,
      cancel_requested: false,
      payload: { model: 'Local Model' },
      error: { code: 'LOAD_FAILED', message: 'load failed', retryable: false, details: {} },
      created_at: '2026-09-23T10:00:00Z',
      updated_at: '2026-09-23T10:00:01Z',
    };

    useJobStore.getState().setJobs([failedJob]);
    const { unmount } = renderHook(useModelCatalog, { wrapper: Wrapper });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    unmount();

    useJobStore.getState().setJobs([]);
    renderHook(useModelCatalog, { wrapper: Wrapper });
    act(() => {
      useJobStore.getState().setJobs([failedJob]);
    });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('只提示本页观察到的加载任务失败，重新进入也不重播', () => {
    const runningJob: JobResource = {
      id: 'new-load',
      kind: 'model.load',
      status: 'running',
      progress: 0,
      cancel_requested: false,
      payload: { model: 'Local Model' },
      created_at: '2026-09-23T10:00:00Z',
      updated_at: '2026-09-23T10:00:01Z',
    };
    const { unmount } = renderHook(useModelCatalog, { wrapper: Wrapper });

    act(() => {
      useJobStore.getState().setJobs([runningJob]);
    });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();

    act(() => {
      useJobStore.getState().updateJob(runningJob.id, {
        status: 'failed',
        error: { code: 'LOAD_FAILED', message: 'load failed', retryable: false, details: {} },
      });
    });
    expect(screen.getByRole('alert')).toHaveTextContent('LOAD_FAILED: load failed');

    act(() => {
      useJobStore.getState().setJobs([{ ...itemAt(useJobStore.getState().jobs, 0) }]);
    });
    expect(screen.getAllByRole('alert')).toHaveLength(1);

    unmount();
    useToastStore.getState().clearToasts();
    renderHook(useModelCatalog, { wrapper: Wrapper });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('reports an interrupted load without requiring an error in the first terminal SSE event', () => {
    const job = {
      id: 'interrupted-load',
      kind: 'model.load',
      status: 'running',
      progress: 0.2,
      cancel_requested: false,
      payload: { model: 'Local Model' },
      created_at: '2026-09-23T10:00:00Z',
      updated_at: '2026-09-23T10:00:01Z',
    } as JobResource;
    renderHook(useModelCatalog, { wrapper: Wrapper });
    act(() => {
      useJobStore.getState().setJobs([job]);
    });
    act(() => {
      useJobStore.getState().updateJob(job.id, { status: 'interrupted' });
    });
    expect(screen.getByRole('alert')).toHaveTextContent(
      'Model loading was interrupted. Please load the model again.',
    );
    act(() => {
      useJobStore.getState().setJobs([{ ...job, status: 'interrupted' }]);
    });
    expect(screen.getAllByRole('alert')).toHaveLength(1);
  });

  it('waits for the failure detail instead of losing the error after a terminal state-only event', () => {
    const job = {
      id: 'failed-load',
      kind: 'model.load',
      status: 'running',
      progress: 0.2,
      cancel_requested: false,
      payload: { model: 'Local Model' },
      created_at: '2026-09-23T10:00:00Z',
      updated_at: '2026-09-23T10:00:01Z',
    } as JobResource;
    renderHook(useModelCatalog, { wrapper: Wrapper });
    act(() => {
      useJobStore.getState().setJobs([job]);
    });
    act(() => {
      useJobStore.getState().updateJob(job.id, { status: 'failed' });
    });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    act(() => {
      useJobStore.getState().updateJob(job.id, {
        error: { code: 'LOAD_FAILED', message: 'load failed', retryable: false, details: {} },
      });
    });
    expect(screen.getByRole('alert')).toHaveTextContent('LOAD_FAILED: load failed');
  });
});
