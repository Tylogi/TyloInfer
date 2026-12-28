import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import type { ModelArtifact } from '@contracts/api';
import type { LoadOptions, ModelDescription } from '@contracts/api/native';
import { artifactView } from '@contracts/format/native';
import { instanceView } from '@contracts/format/runtime';
import type { PageProps } from '../client';
import { ModelsContent } from '../models-page';
import { SharedPresenters } from '../shared-presenters';
import { page, model, native, catalogModel, values } from './page-fixtures';

function renderModels(
  models: ModelDescription[],
  actions: Partial<PageProps['actions']>,
  {
    artifacts = [catalogModel],
    refresh = page.refresh,
    go = page.go,
    downloadDraft = page.api.downloadDraft,
    data = {
      ...values,
      catalog: { value: { directory: '', data: artifacts } },
      instances: models[0]?.state === 'loaded' ? values.instances : { value: { data: [] } },
    },
  }: {
    artifacts?: ModelArtifact[];
    refresh?: PageProps['refresh'];
    go?: PageProps['go'];
    downloadDraft?: PageProps['api']['downloadDraft'];
    data?: PageProps['values'];
  } = {},
) {
  render(
    <SharedPresenters tr={page.tr}>
      <ModelsContent
        {...page}
        state={{ ...page.state, models }}
        actions={{ ...page.actions, ...actions }}
        api={{ ...page.api, downloadDraft, cacheProfile: () => Promise.resolve(null) }}
        values={data}
        refresh={refresh}
        go={go}
      />
    </SharedPresenters>,
  );
}

it('clears manual context and KV overrides when the plugin returns to automatic', async () => {
  const unloaded: ModelDescription = {
    ...model,
    state: 'unloaded',
    settings: {
      contextSize: 4096,
      kvPlacement: 'vram',
      kvRamPreallocated: true,
      kvVramPreallocated: true,
      kvAllocation: 'safe',
      reservePercent: 20,
      kvQuantizationBits: 4,
    },
  };
  const artifact = {
    ...catalogModel,
    architecture: 'llama',
    manual_kv_settings: true,
    qsa_cache_supported: false,
    sparse_attention: false,
  };
  const configure = vi
    .fn<(id: string, settings: LoadOptions) => Promise<ModelDescription | null>>()
    .mockResolvedValue(unloaded);
  renderModels([unloaded], { configure }, { artifacts: [artifact] });
  fireEvent.click(screen.getByRole('button', { name: 'Configure model: Sample-QSA' }));
  fireEvent.change(screen.getByRole('spinbutton', { name: 'Context length' }), {
    target: { value: '' },
  });
  fireEvent.change(screen.getByRole('combobox', { name: 'KV precision' }), {
    target: { value: 'automatic' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Save settings' }));
  await waitFor(() => expect(configure).toHaveBeenCalledTimes(1));
  const settings = configure.mock.calls[0]![1];
  expect(settings).toMatchObject({ automaticContext: true, kvQuantizationBits: 8 });
  for (const key of [
    'contextSize',
    'kvPlacement',
    'kvRamPreallocated',
    'kvVramPreallocated',
    'kvAllocation',
    'reservePercent',
  ])
    expect(settings).not.toHaveProperty(key);
});

it('applies residency to a loaded plugin instance without losing its context', async () => {
  const loaded = { ...model, settings: { contextSize: 4096 } };
  const configure = vi.fn().mockResolvedValue(loaded),
    refresh = vi.fn();
  renderModels([loaded], { configure }, { refresh });
  fireEvent.click(screen.getByRole('button', { name: 'Configure model: Sample-QSA' }));
  fireEvent.click(screen.getByRole('tab', { name: 'Residency and device' }));
  fireEvent.click(screen.getByRole('switch', { name: 'Pin in memory' }));
  fireEvent.click(screen.getByRole('button', { name: 'Apply' }));
  await waitFor(() =>
    expect(configure).toHaveBeenCalledExactlyOnceWith('sample', {
      contextSize: 4096,
      pinned: true,
      idleTimeoutSeconds: 0,
    }),
  );
  expect(refresh).toHaveBeenCalled();
});

it('retains loading options when toggling the draft on a loaded model', async () => {
  const loaded = {
    ...model,
    settings: {
      contextSize: 262144,
      maxConcurrentRequests: 4,
      draftModelId: 'draft',
      draftEnabled: true,
    },
  };
  const data = {
    ...values,
    catalog: { value: { directory: '', data: [{ ...catalogModel, architecture: 'qwen4_exp' }] } },
    instances: {
      value: {
        data: [
          instanceView({
            ...native,
            ...loaded,
            runtime: { ...native.runtime, mtp_available: true },
          }),
        ],
      },
    },
  };
  const configure = vi.fn().mockResolvedValue(loaded);
  renderModels([loaded], { configure }, { data });
  fireEvent.click(screen.getByRole('button', { name: 'Configure model: Sample-QSA' }));
  fireEvent.click(screen.getByRole('switch', { name: 'Enable MTP acceleration' }));
  await waitFor(() => {
    expect(configure).toHaveBeenCalledWith('sample', { ...loaded.settings, draftEnabled: false });
  });
  expect(screen.getByRole('spinbutton', { name: 'Context length' })).toHaveValue(262144);
  expect(screen.getByRole('button', { name: 'Apply and reload' })).toBeVisible();
  expect(screen.queryByText(/cannot change context/)).toBeNull();
});

it.each([false, true])(
  'only sends decision-model streaming settings when supported (%s)',
  async (structured) => {
    const unloaded: ModelDescription = { ...model, state: 'unloaded' };
    const artifact = {
      ...catalogModel,
      structured_decisions: structured,
      jev_weight_policy: structured,
      qsa_cache_supported: true,
    };
    const load = vi
      .fn<(id: string, settings?: LoadOptions) => Promise<ModelDescription | null>>()
      .mockResolvedValue(unloaded);
    renderModels([unloaded], { load }, { artifacts: [artifact] });
    fireEvent.click(screen.getByRole('button', { name: 'Configure model: Sample-QSA' }));
    if (!structured) fireEvent.click(screen.getByRole('switch', { name: 'Allow SSD spill' }));
    else fireEvent.click(screen.getByRole('tab', { name: 'Context and KV' }));
    fireEvent.click(screen.getByRole('button', { name: 'Load model' }));
    await waitFor(() => {
      expect(load).toHaveBeenCalledTimes(1);
    });
    const [id, settings] = load.mock.calls[0]!;
    expect(id).toBe('sample');
    if (!settings) throw new Error('Expected load settings');
    if (structured) expect(settings.streamLayerWeights).toBe(true);
    else {
      expect(settings.draftEnabled).not.toBe(false);
      expect(settings).not.toHaveProperty('streamLayerWeights');
      expect(settings).not.toHaveProperty('jevPriority');
      expect(settings).toMatchObject({
        contextSize: 262144,
        kvPlacement: 'auto',
        qsaMode: 'affine8',
      });
    }
  },
);

it('classifies separate native MTP heads and loads them without retaining a previous external draft', async () => {
  const headModel: ModelDescription = {
    ...model,
    id: 'mtp-head',
    name: 'Separate head',
    state: 'unloaded',
  };
  const head = artifactView({ ...headModel, gguf: { component: 'mtp', shards: 1 } });
  expect(head.asset_kind).toBe('mtp');
  expect(head.loadable).toBe(false);
  const unloaded: ModelDescription = {
    ...model,
    state: 'unloaded',
    settings: { draftModelId: 'old-draft', draftEnabled: false },
  };
  const load = vi.fn().mockResolvedValue(true);
  renderModels([unloaded, headModel], { load }, { artifacts: [catalogModel, head] });
  fireEvent.click(screen.getByRole('button', { name: 'Configure model: Sample-QSA' }));
  fireEvent.change(screen.getByRole('combobox', { name: 'Draft head' }), {
    target: { value: 'mtp:mtp-head' },
  });
  expect(load).not.toHaveBeenCalled();
  expect(screen.queryByRole('button', { name: 'Load model with MTP' })).toBeNull();
  expect(
    within(screen.getByRole('dialog')).getAllByRole('button', { name: 'Load model' }),
  ).toHaveLength(1);
  fireEvent.click(screen.getByRole('button', { name: 'Load model' }));
  await waitFor(() => {
    expect(load).toHaveBeenCalledWith(
      'sample',
      expect.objectContaining({ mtpModelId: 'mtp-head', draftModelId: null, draftEnabled: true }),
    );
  });
});

it.each([false, true])(
  'closes immediately while loading and preserves the next dialog (failure: %s)',
  async (failure) => {
    const pending = Promise.withResolvers<typeof model>();
    const load = vi.fn(() => pending.promise);
    renderModels([{ ...model, state: 'unloaded' }], { load });
    fireEvent.click(screen.getByRole('button', { name: 'Configure model: Sample-QSA' }));
    fireEvent.click(screen.getByRole('button', { name: 'Load model' }));
    expect(screen.queryByRole('dialog')).toBeNull();
    await waitFor(() => {
      expect(load).toHaveBeenCalledOnce();
    });
    fireEvent.click(screen.getByRole('button', { name: 'Configure model: Sample-QSA' }));
    const submit = within(screen.getByRole('dialog')).getByRole('button', { name: 'Preparing' });
    expect(submit).toBeDisabled();
    fireEvent.click(submit);
    expect(load).toHaveBeenCalledOnce();
    if (failure) pending.reject(new Error('Load failed'));
    else pending.resolve(model);
    if (failure)
      await waitFor(() => {
        expect(screen.getByRole('alert')).toHaveTextContent('Load failed');
      });
    await waitFor(() => {
      expect(screen.getByRole('dialog')).toBeVisible();
    });
  },
);

it('switches from native MTP to an external draft and submits once from the dialog footer', async () => {
  const unloaded: ModelDescription = {
    ...model,
    state: 'unloaded',
    settings: { mtpModelId: 'mtp-head' },
  };
  const main = { ...catalogModel, architecture: 'qwen4_exp_text' };
  const draft: ModelArtifact = {
    ...main,
    id: 'external-head',
    name: 'Draft',
    asset_kind: 'dflash2',
    dflash2_target: 'Qwen3.8-Flash-Next',
    loadable: false,
  };
  const head: ModelArtifact = {
    ...main,
    id: 'mtp-head',
    name: 'Native head',
    asset_kind: 'mtp',
    loadable: false,
  };
  const load = vi.fn().mockResolvedValue(true);
  renderModels([unloaded], { load }, { artifacts: [main, head, draft] });
  fireEvent.click(screen.getByRole('button', { name: 'Configure model: Sample-QSA' }));
  fireEvent.change(screen.getByRole('combobox', { name: 'Draft head' }), {
    target: { value: 'draft:external-head' },
  });
  expect(load).not.toHaveBeenCalled();
  expect(screen.getByRole('combobox', { name: 'Draft head' })).toHaveValue('draft:external-head');
  fireEvent.click(screen.getByRole('tab', { name: 'Residency and device' }));
  fireEvent.click(screen.getByRole('button', { name: 'Load model' }));
  await waitFor(() => {
    expect(load).toHaveBeenCalledExactlyOnceWith(
      'sample',
      expect.objectContaining({
        mtpModelId: null,
        draftModelId: 'external-head',
        draftEnabled: true,
      }),
    );
  });
});

it.each([false, true])('changes the saved CUDA deterministic mode from %s', async (initial) => {
  const unloaded: ModelDescription = {
    ...model,
    state: 'unloaded',
    settings: { deterministic: initial },
  };
  const configure = vi.fn().mockResolvedValue(true);
  renderModels([unloaded], { configure });
  fireEvent.click(screen.getByRole('button', { name: 'Configure model: Sample-QSA' }));
  fireEvent.click(screen.getByRole('tab', { name: 'Residency and device' }));
  const toggle = screen.getByRole('switch', { name: 'Deterministic mode' });
  expect(toggle).toHaveAttribute('aria-checked', String(initial));
  fireEvent.click(toggle);
  fireEvent.click(screen.getByRole('button', { name: 'Save settings' }));
  await waitFor(() =>
    expect(configure).toHaveBeenCalledExactlyOnceWith(
      'sample',
      expect.objectContaining({ deterministic: !initial }),
    ),
  );
});

it.each(['save', 'load'])(
  'submits no draft head through the %s button beside the main load action',
  async (action) => {
    const unloaded: ModelDescription = {
      ...model,
      state: 'unloaded',
      settings: { mtpModelId: 'old-head', draftEnabled: true, loadNativeMtp: true },
    };
    const load = vi.fn().mockResolvedValue(true),
      configure = vi.fn().mockResolvedValue(true);
    renderModels([unloaded], { load, configure });
    fireEvent.click(screen.getByRole('button', { name: 'Configure model: Sample-QSA' }));
    fireEvent.change(screen.getByRole('combobox', { name: 'Draft head' }), {
      target: { value: 'none' },
    });
    expect(load).not.toHaveBeenCalled();
    expect(configure).not.toHaveBeenCalled();
    const save = screen.getByRole('button', { name: 'Save settings' });
    const start = screen.getByRole('button', { name: 'Load model' });
    expect(save.nextElementSibling).toBe(start);
    fireEvent.click(action === 'save' ? save : start);
    await waitFor(() => {
      expect(action === 'save' ? configure : load).toHaveBeenCalledExactlyOnceWith(
        'sample',
        expect.objectContaining({
          mtpModelId: null,
          draftModelId: null,
          draftEnabled: false,
          loadNativeMtp: false,
        }),
      );
    });
    expect(action === 'save' ? load : configure).not.toHaveBeenCalled();
  },
);

it('queues DFlash2 and opens the downloads progress tab', async () => {
  const downloadDraft = vi.fn().mockResolvedValue({ id: 'queued' }),
    go = vi.fn();
  const main = { ...catalogModel, architecture: 'qwen4_exp_text' };
  renderModels([{ ...model, state: 'unloaded' }], {}, { artifacts: [main], downloadDraft, go });
  fireEvent.click(screen.getByRole('button', { name: 'Configure model: Sample-QSA' }));
  fireEvent.click(screen.getByRole('button', { name: 'Download DFlash2' }));
  await waitFor(() => {
    expect(go).toHaveBeenCalledWith('downloads', 'downloads');
  });
  expect(downloadDraft).toHaveBeenCalledOnce();
});
