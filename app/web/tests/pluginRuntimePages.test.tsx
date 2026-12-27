import { itemAt } from '../../contracts/tests/itemAt.ts';
import { ApiListenerControls } from '@ui/features/connections/ApiListenerControls';
import * as fixture from '../../plugins/client/tests/page-fixtures';
import type { JobProgress, ModelArtifact } from '@contracts/api';
import type { Operation } from '@contracts/rpc/outcomes';
import type { PageProps } from '../../plugins/client/client';
import type {
  CacheInventory,
  Hardware,
  LoadOptions,
  ModelDescription,
} from '@contracts/api/native';
import { render, renderHook, screen, fireEvent, waitFor, within } from '@testing-library/react';
import { beforeAll, expect, it, vi } from 'vitest';
import { ConfirmationDialog } from '../../plugins/client/ConfirmationDialog';
import { SharedPresenters } from '../../plugins/client/shared-presenters';
import { OverviewContent, ResourcesContent, LogsContent } from '../../plugins/client/runtime-pages';
import { useLogHistory } from '../../plugins/client/use-log-history';
import { createPageApi } from '../../plugins/client/page-api';
import { AnalysisContent } from '../../plugins/client/analysis-page';
import { ModelsContent } from '../../plugins/client/models-page';
import { ServiceContent } from '../../plugins/client/service-page';
import { ModelLoadProgress } from '@ui/features/models/ModelLoadProgress';
import { summarizeInspection } from '../../shared/inference/models/analysis';
import { artifactView, analysisView } from '@contracts/format/native';
import { statusView, instanceView } from '@contracts/format/runtime';
import { resourceView, servingView } from '@contracts/format/telemetry';
import { loadingJob } from '../../plugins/client/model-presentation';
import { CacheBrowser } from '../../plugins/client/cache-inventory';

const { tr } = fixture.page;
const GiB = 2 ** 30;
const model: ModelDescription = {
  id: 'sample',
  name: 'Sample-QSA',
  source: 'local',
  format: 'gguf',
  state: 'loaded',
  bytes: 6 * GiB,
  activeRequests: 0,
  settings: {},
};
const native = {
  ...model,
  runtime: {
    backend: 'cuda',
    max_context: 262144,
    resident_weight_bytes: 4 * GiB,
    resident_buffer_bytes: GiB,
    ram_expert_payload_bytes: 2 * GiB,
    ram_expert_enabled: true,
    kv_cache_bytes: GiB,
    qsa_kv_ram_bytes: 3 * GiB,
    qsa_kv_ram_enabled: true,
  },
};
const hardware: Hardware = {
  cpuName: 'CPU',
  cpuCores: 8,
  memoryArchitecture: 'discrete',
  host: { totalBytes: 32 * GiB, availableBytes: 20 * GiB },
  devices: [
    { id: '0', name: 'GPU', unified: false, totalBytes: 12 * GiB, availableBytes: 6 * GiB },
  ],
};
const status = {
  ...statusView(native, hardware),
  source: 'native-instances' as const,
  active_requests: 0,
  mtp_service_enabled: true,
};
const inspection = {
  config: {
    model_type: 'qwen4',
    num_hidden_layers: 2,
    hidden_size: 256,
    num_attention_heads: 4,
    num_key_value_heads: 2,
    max_position_embeddings: 262144,
  },
  sparse_attention: true,
  tensors: {
    'layers.0.self_attn.q_proj.weight': {
      shape: [256, 256],
      nbytes: 32768,
      dtype: 'Q4_K',
      category: 'attention',
      projection: 'q',
      layer: 0,
    },
  },
  paths: ['sample.gguf'],
};
const catalogModel = artifactView({ ...model, summary: summarizeInspection(inspection) });
const catalog = { directory: '', data: [catalogModel] };
const values = {
  status: { value: status },
  instances: { value: { data: [instanceView(native)] } },
  catalog: { value: catalog },
  resources: {
    value: resourceView(hardware, {
      sampledAt: Date.now(),
      intervalMs: 1000,
      cpuPercent: 18,
      gpuPercent: { '0': 42 },
    }),
  },
};
const wrap = (child: React.ReactNode, jobs: JobProgress[] = []) => (
  <SharedPresenters tr={tr} jobs={jobs}>
    {child}
  </SharedPresenters>
);
function LogPanel(props: PageProps) {
  const history = useLogHistory(props.api, props.models, props.logsPaused, props.refreshKey);
  return <LogsContent {...props} history={history} />;
}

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

it('keeps the embedded confirmation open across refreshes and dismisses with the latest callback', () => {
  const open = vi.spyOn(HTMLDialogElement.prototype, 'showModal');
  const dialog = (onCancel: () => void) =>
    wrap(
      <ConfirmationDialog
        open
        title="Delete"
        confirmLabel="Confirm"
        tr={tr}
        onCancel={onCancel}
        onConfirm={vi.fn()}
      />,
    );
  const first = vi.fn();
  const last = vi.fn();
  const view = render(dialog(first));
  expect(screen.getByRole('button', { name: 'Cancel' })).toHaveFocus();
  view.rerender(dialog(last));
  const modal = screen.getByRole('dialog', { name: 'Delete' });
  expect(open).toHaveBeenCalledOnce();
  fireEvent.click(modal, { clientX: -1 });
  expect(first).not.toHaveBeenCalled();
  expect(last).toHaveBeenCalledOnce();
});

it('renders serving charts and memory tiers from native model data', async () => {
  const read = vi.fn().mockResolvedValue(
    servingView(
      {
        requests: 2,
        promptTokens: 1024,
        cachedTokens: 512,
        prefillTokens: 512,
        prefillMs: 500,
        completionTokens: 80,
        decodeTokens: 78,
        decodeMs: 1000,
      },
      [native],
      'session',
      new Date().toISOString(),
    ),
  );
  render(
    wrap(
      <OverviewContent
        {...fixture.page}
        values={values}
        models={[model]}
        api={{ ...fixture.api, read }}
        selectedModel="sample"
      />,
    ),
  );
  await waitFor(() => {
    expect(read).toHaveBeenCalledWith(
      'serving',
      { scope: 'session', model: 'sample' },
      expect.any(AbortSignal),
    );
  });
  await waitFor(() => {
    expect(screen.getByText('50%')).toBeInTheDocument();
  });
  expect(screen.getByText('Serving statistics')).toBeVisible();
  expect(document.querySelector('.overview-memory-tiers')).not.toBeNull();
  expect(document.querySelector('.tylo-page-facts')).toBeNull();
});

it('renders resource budgets and monitored GPU utilization', () => {
  render(
    wrap(
      <ResourcesContent
        {...fixture.page}
        values={values}
        models={[model]}
        api={{
          ...fixture.api,
          cacheEntries: () =>
            Promise.resolve({
              entries: [],
              namespaces: [],
              count: 0,
              bytes: 0,
              matched: 0,
              offset: 0,
              limit: 500,
              textSearchUnavailable: false,
            }),
        }}
        selectedModel="sample"
      />,
    ),
  );
  expect(screen.getByText('Resource breakdown')).toBeVisible();
  expect(screen.getByText('Resource monitoring')).toBeVisible();
  expect(screen.getByText('42%')).toBeVisible();
  expect(screen.getAllByText(/GPU 0/).length).toBeGreaterThan(0);
});

it('reads analysis using the selected model ID and renders the full workspace', async () => {
  const call = vi.fn((_channel: string, _method: string, payload: Record<string, unknown>) =>
    Promise.resolve({
      ok: true as const,
      value: payload.resource === 'analysis' ? analysisView(model, inspection) : catalog,
    }),
  );
  const api = createPageApi({ rpc: { call } });
  const data = await api.page('analysis', { analysis: { model: 'sample' } });
  expect(call).toHaveBeenCalledWith(
    '/tyloinfer',
    'studio/read',
    { resource: 'analysis', model: 'sample' },
    undefined,
  );
  render(
    wrap(
      <AnalysisContent
        {...fixture.page}
        values={data}
        models={[model]}
        analysisSelection="sample"
      />,
    ),
  );
  await waitFor(() => {
    expect(document.querySelector('.analysis-loading')).toBeNull();
  });
  expect(document.querySelector('.analysis-page')).not.toBeNull();
  expect(screen.queryByRole('alert')).toBeNull();
  expect(document.querySelector('.architecture-flow')).not.toBeNull();
});

it('unloads the actual selected model and refreshes capacity immediately', async () => {
  const unload = vi.fn().mockResolvedValue({ ...model, state: 'unloaded' }),
    refresh = vi.fn();
  render(
    wrap(
      <ModelsContent
        {...fixture.page}
        state={{ ...fixture.state, models: [model] }}
        actions={{ ...fixture.actions, unload }}
        refresh={refresh}
        values={values}
      />,
    ),
  );
  fireEvent.click(screen.getByRole('button', { name: 'Unload' }));
  fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Unload' }));
  await waitFor(() => {
    expect(unload).toHaveBeenCalledWith('sample', false);
  });
  expect(refresh).toHaveBeenCalled();
});

it('updates loading progress from measured layer counts', () => {
  const view = render(
    wrap(<ModelLoadProgress model={model.name} />, [
      loadingJob({ ...model, loadProgress: { completed: 2, total: 8 } }),
    ]),
  );
  expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '25');
  view.rerender(
    wrap(<ModelLoadProgress model={model.name} />, [
      loadingJob({ ...model, loadProgress: { completed: 6, total: 8 } }),
    ]),
  );
  expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '75');
});

it('renders native request metrics in the accepted log panel', async () => {
  const row = {
    id: 1,
    modelId: model.id,
    createdAt: new Date().toISOString(),
    usage: { prompt_tokens: 512, completion_tokens: 65 },
    metrics: { decode_ms: 1000, prefill_ms: 500, prefill_tokens: 512, first_step_tokens: 1 },
  };
  render(
    wrap(
      <LogPanel
        {...fixture.page}
        models={[model]}
        api={{
          ...fixture.api,
          read: vi.fn().mockResolvedValue({ metrics: [row] }),
          jobs: () => Promise.resolve([]),
          logs: () => Promise.resolve({ logs: [] }),
        }}
      />,
    ),
  );
  await waitFor(() => {
    expect(screen.getByRole('tab', { name: /Requests/ })).toHaveTextContent('1');
  });
  fireEvent.click(screen.getByRole('tab', { name: /Requests/ }));
  expect(screen.getByText('64 tok/s')).toBeVisible();
  fireEvent.click(screen.getByRole('button', { name: /64 tok\/s/ }));
  expect(screen.getByText('64 tok/s · 1,000 ms')).toBeVisible();
});

it('converts native metric timestamps to seconds before applying the selected range', async () => {
  const updatedAt = Date.parse('2026-12-28T00:00:00.500Z');
  const metrics = ['2026-12-27T22:00:00.500Z', '2026-12-26T00:00:00Z', 'invalid'].map(
    (createdAt, id) => ({ id, modelId: model.id, createdAt }),
  );
  const api = {
    ...fixture.api,
    read: vi.fn().mockResolvedValue({ metrics }),
    logs: vi.fn().mockResolvedValue({ logs: [] }),
    jobs: vi.fn().mockResolvedValue([]),
  };
  const { result } = renderHook(() => useLogHistory(api, [model], false, 0));
  await waitFor(() => expect(result.current.requests).toHaveLength(3));
  expect(result.current.requests[0]?.request?.completed_at).toBe(updatedAt / 1000 - 7200);
  expect(result.current.requests[2]?.request?.completed_at).toBeUndefined();
  const history = { ...result.current, updatedAt };
  const view = render(wrap(<LogsContent {...fixture.page} history={history} models={[model]} />));
  fireEvent.click(screen.getByRole('tab', { name: /Requests/ }));
  const range = screen.getByRole('combobox', { name: 'Time' });
  expect(view.container.querySelectorAll('.log-request-record')).toHaveLength(1);
  fireEvent.change(range, { target: { value: '1' } });
  expect(screen.getByText('No matching records')).toBeVisible();
  fireEvent.change(range, { target: { value: '168' } });
  expect(view.container.querySelectorAll('.log-request-record')).toHaveLength(2);
});

it('only restarts an in-flight log read when the model IDs change', async () => {
  const pending = Promise.withResolvers<{ logs: [] }>();
  const logs = vi.fn<typeof fixture.api.logs>().mockReturnValue(pending.promise);
  const api = {
    ...fixture.api,
    logs,
    read: vi.fn().mockResolvedValue({ metrics: [] }),
    jobs: vi.fn().mockResolvedValue([]),
  };
  const view = renderHook((models: ModelDescription[]) => useLogHistory(api, models, false, 0), {
    initialProps: [model],
  });
  const original = logs.mock.calls[0]?.[1];
  view.rerender([{ ...model }]);
  expect(logs).toHaveBeenCalledTimes(1);
  expect(original?.aborted).toBe(false);
  view.rerender([{ ...model, id: 'other' }]);
  expect(logs).toHaveBeenCalledTimes(2);
  expect(original?.aborted).toBe(true);
  pending.resolve({ logs: [] });
  await waitFor(() => expect(view.result.current.refreshKey).toBe(0));
});

it('keeps cache reads alive for equivalent model arrays and refresh explicitly rereads them', async () => {
  const page: CacheInventory = {
    bytes: 0,
    count: 0,
    namespaces: [],
    entries: [],
    matched: 0,
    offset: 0,
    limit: 500,
    textSearchUnavailable: false,
  };
  const pending = Promise.withResolvers<CacheInventory>();
  const cacheEntries = vi
    .fn<typeof fixture.api.cacheEntries>()
    .mockReturnValueOnce(pending.promise)
    .mockResolvedValue(page);
  const read = vi.fn().mockResolvedValue({ effectiveCacheDirectory: '/cache' });
  const api = { ...fixture.api, cacheEntries, read };
  const view = render(wrap(<CacheBrowser {...fixture.page} models={[model]} api={api} />));
  const original = cacheEntries.mock.calls[0]?.[2];
  view.rerender(wrap(<CacheBrowser {...fixture.page} models={[{ ...model }]} api={api} />));
  expect(cacheEntries).toHaveBeenCalledTimes(1);
  expect(original?.aborted).toBe(false);
  pending.resolve(page);
  await waitFor(() => expect(read).toHaveBeenCalledTimes(1));
  fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
  await waitFor(() => expect(cacheEntries).toHaveBeenCalledTimes(2));
});

it('uses the shared service controls and sends MTP policy changes to the runtime', async () => {
  const configurePolicy = vi.fn().mockResolvedValue({ mtpEnabled: false });
  const api = { ...fixture.api, read: vi.fn().mockResolvedValue({ aliases: [] }), configurePolicy };
  render(
    wrap(
      <ServiceContent
        {...fixture.page}
        values={{
          ...values,
          policy: {
            value: {
              mtpEnabled: true,
              weightBytes: null,
              residentBytes: null,
              prefixHotBytes: null,
              prefixRamBytes: null,
              prefixDiskBytes: null,
              cacheDirectory: null,
              effectiveCacheDirectory: null,
            },
          },
        }}
        models={[model]}
        api={api}
        selectedModel={model.id}
      />,
    ),
  );
  const mtp = screen.getByRole('switch', { name: 'Service MTP' });
  expect(mtp).toBeEnabled();
  fireEvent.click(mtp);
  await waitFor(() => {
    expect(configurePolicy).toHaveBeenCalledWith({ mtpEnabled: false });
  });
  expect(screen.getByRole('tab', { name: 'Cache' })).toBeVisible();
  expect(screen.getByRole('tab', { name: 'Optimizations' })).toBeVisible();
  const general = screen.getByRole('tab', { name: 'General' });
  fireEvent.keyDown(general, { key: 'ArrowLeft' });
  const advanced = screen.getByRole('tab', { name: 'Advanced' });
  expect(advanced).toHaveFocus();
  expect(advanced).toHaveAttribute('aria-selected', 'true');
  fireEvent.keyDown(advanced, { key: 'Home' });
  expect(general).toHaveFocus();
});

it('exposes API listener and authentication controls and reports accepted changes', async () => {
  const configureListener = vi.fn().mockResolvedValue({ port: 18091 });
  const configureAuthentication = vi
    .fn()
    .mockResolvedValue({ enabled: true, token: 'test-only-generated-token' });
  render(
    wrap(
      <ServiceContent
        {...fixture.page}
        values={{
          ...values,
          service: {
            value: {
              host: '127.0.0.1',
              configuredHost: '127.0.0.1',
              port: 18090,
              configuredPort: 18090,
              configurable: true,
              anthropic_base_url: 'http://127.0.0.1:18090/v1',
              openai_base_url: 'http://127.0.0.1:18090/v1',
              authentication: { enabled: false, has_key: false, environment: false },
            },
          },
        }}
        models={[model]}
        api={{
          ...fixture.api,
          read: vi.fn().mockResolvedValue({ aliases: [] }),
          configureListener,
          configureAuthentication,
        }}
        selectedModel={model.id}
      />,
    ),
  );
  fireEvent.change(screen.getByRole('spinbutton', { name: 'OpenAI port' }), {
    target: { value: '18091' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  await waitFor(() => {
    expect(configureListener).toHaveBeenCalledWith(18091);
  });
  fireEvent.change(screen.getByRole('combobox', { name: 'Authentication' }), {
    target: { value: 'api-key' },
  });
  await waitFor(() => {
    expect(screen.getByRole('button', { name: 'Apply authentication' })).toBeEnabled();
  });
  fireEvent.click(screen.getByRole('button', { name: 'Apply authentication' }));
  await waitFor(() => {
    expect(configureAuthentication).toHaveBeenCalledWith(true, undefined);
  });
  await waitFor(() => {
    expect(screen.getByLabelText('API Key')).toHaveValue('test-only-generated-token');
  });
  expect(screen.getByLabelText('API Key')).toHaveAttribute('type', 'password');
  fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'test-replacement' } });
  fireEvent.click(screen.getByRole('button', { name: 'Apply authentication' }));
  await waitFor(() => {
    expect(configureAuthentication).toHaveBeenCalledWith(true, 'test-replacement');
  });
  fireEvent.click(screen.getByRole('switch', { name: 'Allow access from other devices' }));
  await waitFor(() => {
    expect(configureListener).toHaveBeenLastCalledWith({ host: '0.0.0.0' });
  });
  expect(configureAuthentication).toHaveBeenCalledTimes(2);
});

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
  render(
    wrap(
      <ModelsContent
        {...fixture.page}
        state={{ ...fixture.state, models: [unloaded] }}
        actions={{ ...fixture.actions, configure }}
        api={{ ...fixture.api, cacheProfile: () => Promise.resolve(null) }}
        refresh={vi.fn()}
        tr={tr}
        directoryOpen={false}
        onDirectoryChange={vi.fn()}
        values={{
          ...values,
          catalog: { value: { ...catalog, data: [artifact] } },
          instances: { value: { data: [] } },
        }}
      />,
    ),
  );
  fireEvent.click(screen.getByRole('button', { name: 'Configure model: Sample-QSA' }));
  fireEvent.change(screen.getByRole('spinbutton', { name: 'Context length' }), {
    target: { value: '' },
  });
  fireEvent.change(screen.getByRole('combobox', { name: 'KV precision' }), {
    target: { value: 'automatic' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Save settings' }));
  await waitFor(() => expect(configure).toHaveBeenCalledTimes(1));
  const settings = itemAt(configure.mock.calls, 0)[1];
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
  render(
    wrap(
      <ModelsContent
        {...fixture.page}
        state={{ ...fixture.state, models: [loaded] }}
        actions={{ ...fixture.actions, configure }}
        api={{ ...fixture.api, cacheProfile: () => Promise.resolve(null) }}
        refresh={refresh}
        tr={tr}
        directoryOpen={false}
        onDirectoryChange={vi.fn()}
        values={values}
      />,
    ),
  );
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
  render(
    wrap(
      <ModelsContent
        {...fixture.page}
        state={{ ...fixture.state, models: [loaded] }}
        actions={{ ...fixture.actions, configure }}
        api={{ ...fixture.api, cacheProfile: () => Promise.resolve(null) }}
        values={data}
      />,
    ),
  );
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
    render(
      wrap(
        <ModelsContent
          {...fixture.page}
          state={{ ...fixture.state, models: [unloaded] }}
          actions={{ ...fixture.actions, load }}
          api={{ ...fixture.api, cacheProfile: () => Promise.resolve(null) }}
          values={{
            ...values,
            catalog: { value: { directory: '', data: [artifact] } },
            instances: { value: { data: [] } },
          }}
        />,
      ),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Configure model: Sample-QSA' }));
    if (!structured) fireEvent.click(screen.getByRole('switch', { name: 'Allow SSD spill' }));
    else fireEvent.click(screen.getByRole('tab', { name: 'Context and KV' }));
    fireEvent.click(screen.getByRole('button', { name: 'Load model' }));
    await waitFor(() => {
      expect(load).toHaveBeenCalledTimes(1);
    });
    const [id, settings] = itemAt(load.mock.calls, 0);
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
  render(
    wrap(
      <ModelsContent
        {...fixture.page}
        state={{ ...fixture.state, models: [unloaded, headModel] }}
        actions={{ ...fixture.actions, load }}
        api={{ ...fixture.api, cacheProfile: () => Promise.resolve(null) }}
        values={{
          ...values,
          catalog: { value: { directory: '', data: [catalogModel, head] } },
          instances: { value: { data: [] } },
        }}
      />,
    ),
  );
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
    render(
      wrap(
        <ModelsContent
          {...fixture.page}
          state={{ ...fixture.state, models: [{ ...model, state: 'unloaded' }] }}
          actions={{ ...fixture.actions, load }}
          api={{ ...fixture.api, cacheProfile: () => Promise.resolve(null) }}
          values={{ ...values, instances: { value: { data: [] } } }}
        />,
      ),
    );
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
  render(
    wrap(
      <ModelsContent
        {...fixture.page}
        state={{ ...fixture.state, models: [unloaded] }}
        actions={{ ...fixture.actions, load }}
        api={{ ...fixture.api, cacheProfile: () => Promise.resolve(null) }}
        values={{
          ...values,
          catalog: { value: { directory: '', data: [main, head, draft] } },
          instances: { value: { data: [] } },
        }}
      />,
    ),
  );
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
  render(
    wrap(
      <ModelsContent
        {...fixture.page}
        state={{ ...fixture.state, models: [unloaded] }}
        actions={{ ...fixture.actions, configure }}
        api={{ ...fixture.api, cacheProfile: () => Promise.resolve(null) }}
        refresh={vi.fn()}
        tr={tr}
        directoryOpen={false}
        onDirectoryChange={vi.fn()}
        values={{ ...values, instances: { value: { data: [] } } }}
      />,
    ),
  );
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
    render(
      wrap(
        <ModelsContent
          {...fixture.page}
          state={{ ...fixture.state, models: [unloaded] }}
          actions={{ ...fixture.actions, load, configure }}
          api={{ ...fixture.api, cacheProfile: () => Promise.resolve(null) }}
          values={{ ...values, instances: { value: { data: [] } } }}
        />,
      ),
    );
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
  render(
    wrap(
      <ModelsContent
        {...fixture.page}
        state={{ ...fixture.state, models: [{ ...model, state: 'unloaded' }] }}
        api={{ ...fixture.api, downloadDraft, cacheProfile: () => Promise.resolve(null) }}
        go={go}
        values={{
          ...values,
          catalog: { value: { directory: '', data: [main] } },
          instances: { value: { data: [] } },
        }}
      />,
    ),
  );
  fireEvent.click(screen.getByRole('button', { name: 'Configure model: Sample-QSA' }));
  fireEvent.click(screen.getByRole('button', { name: 'Download DFlash2' }));
  await waitFor(() => {
    expect(go).toHaveBeenCalledWith('downloads', 'downloads');
  });
  expect(downloadDraft).toHaveBeenCalledOnce();
});

it('retains job history, time filters, export confirmation and archive actions', async () => {
  const job: Operation = {
    id: 'load-job',
    kind: 'model.load',
    payload: { instance_id: 'sample' },
    status: 'succeeded',
    progress: 1,
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
  };
  const archiveJob = vi.fn().mockResolvedValue(null);
  render(
    wrap(
      <LogPanel
        {...fixture.page}
        models={[model]}
        api={{
          ...fixture.api,
          read: vi.fn().mockResolvedValue({ metrics: [] }),
          logs: () => Promise.resolve({ logs: [] }),
          jobs: () => Promise.resolve([job]),
          archiveJob,
        }}
      />,
    ),
  );
  await waitFor(() => {
    expect(screen.getByRole('tab', { name: /Jobs/ })).toHaveTextContent('1');
  });
  fireEvent.click(screen.getByRole('tab', { name: /Jobs/ }));
  expect(screen.getByRole('combobox', { name: 'Time' })).toBeVisible();
  fireEvent.click(screen.getByRole('button', { name: 'Export' }));
  expect(screen.getByRole('dialog', { name: 'Export logs' })).toBeVisible();
  fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Cancel' }));
  fireEvent.click(screen.getByRole('button', { name: /Load model/ }));
  fireEvent.click(screen.getByRole('button', { name: 'Archive record' }));
  fireEvent.click(screen.getByRole('button', { name: 'Confirm archive' }));
  await waitFor(() => {
    expect(archiveJob).toHaveBeenCalledWith(job, undefined);
  });
});

it('restores authoritative authentication on a handled failure and reports a retained port', async () => {
  const configure = vi.fn().mockResolvedValue(null);
  const listener = vi.fn().mockResolvedValue(true);
  render(
    wrap(
      <ApiListenerControls
        tr={tr}
        disabled={false}
        configureAuthentication={configure}
        configureListener={listener}
        value={{
          host: '::1',
          configuredHost: '::1',
          port: 8090,
          configuredPort: 8100,
          openai_base_url: 'http://[::1]:8090/v1',
          authentication: { enabled: true },
        }}
      />,
    ),
  );
  const authentication = screen.getByLabelText('Authentication');
  fireEvent.change(authentication, { target: { value: 'none' } });
  fireEvent.click(screen.getByRole('button', { name: 'Apply authentication' }));
  await waitFor(() => expect(authentication).toHaveValue('api-key'));
  expect(configure).toHaveBeenCalledWith(false, undefined);
  fireEvent.change(screen.getByLabelText('OpenAI port'), { target: { value: '8090' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  expect(await screen.findByText(/current port is retained/)).toBeVisible();
  expect(listener).toHaveBeenCalledWith(8090);
});
