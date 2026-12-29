import { ModelsContent } from '../models-page';
import * as fixture from './page-fixtures';
import type { JobProgress } from '@contracts/api';
import type { Operation } from '@contracts/rpc/outcomes';
import type { PageProps } from '../client';
import type { CacheInventory, ModelDescription } from '@contracts/api/native';
import { render, renderHook, screen, fireEvent, waitFor, within } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { ConfirmationDialog } from '@ui/primitives/ConfirmationDialog';
import { SharedPresenters } from '../shared-presenters';
import { LogsContent } from '../logs-page';
import { OverviewContent, ResourcesContent } from '../runtime-pages';
import { useLogHistory } from '../use-log-history';
import { createPageApi } from '../page-api';
import { AnalysisContent } from '../analysis-page';
import { ServiceContent } from '../service-page';
import { ModelLoadProgress } from '@ui/features/models/ModelLoadProgress';
import { analysisView } from '@contracts/format/native';
import { model, native, catalog, values } from './page-fixtures';
import { servingView } from '@contracts/format/telemetry';
import { loadingJob } from '../model-presentation';
import { CacheBrowser } from '../cache-inventory';

const { tr } = fixture.page;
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
const wrap = (child: React.ReactNode, jobs: JobProgress[] = []) => (
  <SharedPresenters tr={tr} jobs={jobs}>
    {child}
  </SharedPresenters>
);
function LogPanel(props: PageProps) {
  const history = useLogHistory(props.api, props.models, props.logsPaused, props.refreshKey);
  return <LogsContent {...props} history={history} />;
}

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
  await waitFor(() => expect(view.result.current.updatedAt).not.toBeNull());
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

it('confirms private cache reads and routes clear only to the owning model through the write lock', async () => {
  const entry = {
    id: 'block',
    namespace: 'prefix',
    parent: '',
    tokens: 8,
    prefixTokens: 8,
    completeChain: true,
    payloadBytes: 32,
    bytes: 40,
    textAvailable: true,
    lastUsedAt: new Date().toISOString(),
  };
  const cacheEntries = vi.fn<typeof fixture.api.cacheEntries>().mockImplementation((id) => {
    const entries = id === model.id ? [entry] : [];
    return Promise.resolve({
      bytes: entries.length * 40,
      count: entries.length,
      namespaces: entries.map((row) => row.namespace),
      entries,
      matched: entries.length,
      offset: 0,
      limit: 500,
      textSearchUnavailable: false,
    });
  });
  const cacheText = vi.fn<typeof fixture.api.cacheText>().mockResolvedValue({
    text: 'private prompt',
    tokens: 8,
    characters: 14,
    offset: 0,
    limit: 500,
  });
  const purgeCache = vi
    .fn<typeof fixture.api.purgeCache>()
    .mockResolvedValue({ releasedBytes: 40, removed: 1, failed: 0 });
  const api = {
    ...fixture.api,
    cacheEntries,
    cacheText,
    purgeCache,
    read: vi.fn().mockResolvedValue({ effectiveCacheDirectory: '/cache' }),
  };
  const local: ModelDescription = { ...model, state: 'unloaded' };
  const models = [local, { ...local, id: 'second' }];
  const started = vi.fn();
  const run: PageProps['write']['run'] = (request) => {
    started();
    return request();
  };
  const panel = (unknown: boolean) =>
    wrap(
      <CacheBrowser
        {...fixture.page}
        api={api}
        models={models}
        write={{ ...fixture.page.write, run, unknown }}
      />,
    );
  const view = render(panel(false));
  fireEvent.click(await screen.findByRole('button', { name: 'Inspect' }));
  fireEvent.click(await screen.findByRole('button', { name: 'View text' }));
  expect(cacheText).not.toHaveBeenCalled();
  fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Confirm' }));
  await screen.findByText('private prompt');
  expect(cacheText).toHaveBeenCalledWith(model.id, 'prefix', 'block', 0, expect.any(AbortSignal));
  fireEvent.click(screen.getByRole('button', { name: 'Clear' }));
  expect(purgeCache).not.toHaveBeenCalled();
  view.rerender(panel(true));
  const confirm = within(screen.getByRole('dialog')).getByRole('button', { name: 'Confirm' });
  expect(confirm).toBeDisabled();
  view.rerender(panel(false));
  fireEvent.click(confirm);
  await waitFor(() => expect(purgeCache).toHaveBeenCalledExactlyOnceWith(model.id, 'prefix'));
  expect(started).toHaveBeenCalledOnce();
});

it.each(['paused', 'offline'])('forgets log snapshots across a %s source change', async (mode) => {
  const api = {
    ...fixture.api,
    logs: vi.fn().mockResolvedValue({ logs: [{ time: '2026-01-01', message: 'original' }] }),
    read: vi.fn().mockResolvedValue({ metrics: [] }),
    jobs: vi.fn().mockResolvedValue([]),
  };
  const view = renderHook(
    ({ id, freeze }) =>
      useLogHistory(
        api,
        [{ ...model, id }],
        freeze && mode === 'paused',
        0,
        !freeze || mode !== 'offline',
      ),
    { initialProps: { id: 'a', freeze: false } },
  );
  await waitFor(() => expect(view.result.current.logs).toHaveLength(1));
  view.rerender({ id: 'b', freeze: true });
  view.rerender({ id: 'a', freeze: true });
  expect(view.result.current.logs).toEqual([]);
  expect(view.result.current.updatedAt).toBeNull();
});
