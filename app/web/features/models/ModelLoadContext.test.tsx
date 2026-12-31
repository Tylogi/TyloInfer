import { installStudioSharedPresentation } from '../../tests/shared-presentation';
installStudioSharedPresentation((zh: string) => zh);
import { useState } from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import { ModelLoadContext } from './ModelLoadContext';
import { DEFAULT_LOAD_CONTEXT } from '@contracts/rules/load-context';
import { readLoadContext, saveLoadContext } from './loadContextDefaults';
import { setApiBaseUrl } from '../../api/client';
import { modelsApi } from '../../api/models';
import { runtimeApi } from '../../api/runtime';
import type { ModelArtifact, RuntimeStatus } from '@contracts/api';
import type { CacheProfile, LoadPlan } from '@contracts/api/native';

vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({ tr: (zh: string) => zh }),
}));

beforeEach(() => {
  vi.restoreAllMocks();
  localStorage.clear();
  setApiBaseUrl('');
  vi.spyOn(runtimeApi, 'contextPolicy').mockResolvedValue({
    max_context_size: null,
    model_overrides: {},
    fallback_context_size: 32768,
  });
  vi.spyOn(modelsApi, 'loadPlan').mockImplementation((_id, options = {}) =>
    Promise.resolve({
      ...nativePlan,
      contextSize: options.contextSize ?? nativePlan.contextSize,
      settings: options,
    }),
  );
});
interface FormProps {
  models?: ModelArtifact[];
  runtime?: RuntimeStatus;
}

function Form({ models = [], runtime }: FormProps = {}) {
  const [value, setValue] = useState(readLoadContext);
  return (
    <ModelLoadContext
      models={models}
      runtime={runtime}
      value={value}
      onChange={(next) => {
        setValue(next);
        saveLoadContext(next);
      }}
    />
  );
}

it('defers empty context to the server with collapsed automatic settings and remembers explicit context', () => {
  const view = render(<Form />);
  const context = screen.getByRole('spinbutton', { name: '上下文长度' });
  expect(context).toHaveAttribute('placeholder', '默认 · 自动');
  expect(screen.getByText('不手动填写则使用默认值；输入数值可覆盖默认值。')).toBeInTheDocument();
  expect(context).toHaveValue(null);
  expect(screen.getByRole('combobox', { name: 'KV 精度' })).toHaveValue('automatic');
  expect(screen.queryByRole('checkbox', { name: '自动' })).not.toBeInTheDocument();
  fireEvent.change(context, { target: { value: '65536' } });
  view.unmount();
  render(<Form />);
  expect(screen.getByRole('spinbutton')).toHaveValue(65536);
  fireEvent.change(screen.getByRole('spinbutton'), { target: { value: '' } });
  expect(readLoadContext().context_size).toBeNull();
});

it('changes sparse precision and SSD spill without exposing allocation budgets', () => {
  render(
    <Form
      models={[{ ...model, sparse_attention: true, manual_kv_settings: true }]}
      runtime={{ source: 'native-instances', backend: 'cuda' }}
    />,
  );
  const spill = screen.getByRole('switch', { name: '允许使用 SSD' });
  expect(spill).toHaveAttribute('aria-checked', 'true');
  fireEvent.change(screen.getByRole('combobox', { name: 'KV 精度' }), { target: { value: 'tq4' } });
  expect(readLoadContext().qsa_mode).toBe('tq4');
  fireEvent.click(spill);
  expect(readLoadContext()).toMatchObject({
    automatic: false,
    ssd_kv: false,
    ram_preallocated: true,
    qsa_mode: 'tq4',
  });
  expect(screen.queryByText('RAM 预分配')).not.toBeInTheDocument();
});

it('offers SSD spill without QSA precision for other sparse caches', () => {
  render(
    <Form
      models={[
        { ...model, sparse_attention: true, qsa_cache_supported: false, manual_kv_settings: true },
      ]}
      runtime={{ source: 'native-instances', backend: 'cuda' }}
    />,
  );
  expect(screen.queryByRole('option', { name: 'TQ4' })).toBeNull();
  fireEvent.click(screen.getByRole('switch'));
  expect(readLoadContext().qsa_mode).toBeUndefined();
  expect(readLoadContext().ssd_kv).toBe(false);
});

it('only offers single precisions for packed latent KV', () => {
  render(
    <Form
      models={[
        {
          ...model,
          architecture: 'hy_v4_flash',
          sparse_attention: true,
          qsa_cache_supported: false,
          manual_kv_settings: true,
        },
      ]}
      runtime={{ source: 'native-instances', backend: 'cuda' }}
    />,
  );
  expect(screen.getAllByRole('option').map((item) => item.getAttribute('value'))).toEqual([
    'automatic',
    '8',
    '6',
    '4',
    '3',
    '2',
  ]);
  const spill = screen.getByRole('switch', { name: '允许使用 SSD' });
  fireEvent.click(spill);
  const precision = screen.getByRole('combobox', { name: 'KV 精度' });
  fireEvent.change(precision, { target: { value: '4' } });
  fireEvent.change(precision, { target: { value: 'automatic' } });
  expect(spill).not.toBeChecked();
  expect(readLoadContext()).toMatchObject({
    automatic: false,
    ssd_kv: false,
    kv_quantization: { bits: 8 },
  });
});

it('does not offer unsupported lower precisions for relative attention', () => {
  render(
    <Form
      models={[
        {
          ...model,
          architecture: 'inkling2_loop',
          sparse_attention: false,
          manual_kv_settings: true,
        },
      ]}
      runtime={{ source: 'native-instances', backend: 'cuda' }}
    />,
  );
  expect(screen.queryByRole('combobox')).toBeNull();
  expect(screen.getByRole('spinbutton')).toBeEnabled();
});

it('only offers supported controls for non-sparse models', () => {
  render(
    <Form
      models={[{ ...model, sparse_attention: false, manual_kv_settings: true }]}
      runtime={{ source: 'native-instances', backend: 'cuda' }}
    />,
  );
  expect(screen.queryByRole('switch', { name: '允许使用 SSD' })).not.toBeInTheDocument();
  fireEvent.change(screen.getByRole('combobox', { name: 'KV 精度' }), { target: { value: '4' } });
  expect(readLoadContext().kv_quantization).toEqual({
    enabled: true,
    bits: 4,
    algorithm: 'turboquant',
  });
  fireEvent.change(screen.getByRole('combobox', { name: 'KV 精度' }), {
    target: { value: 'automatic' },
  });
  expect(readLoadContext().automatic).toBe(true);
});

const GiB = 2 ** 30;
const model: ModelArtifact = {
  id: 'small',
  name: 'Qwen-S2-L',
  architecture: 'qwen4_exp',
  format: 'tq',
  shard_count: 5,
  total_bytes: 40 * GiB,
  estimated_resident_weight_bytes: 8 * GiB,
  ssd_ple_bytes: 32 * GiB,
  context_capacity: 131072,
  tensor_count: 1,
  record_count: 1,
  dtypes: [],
  complete: true,
  loadable: true,
  modified_at: '2026-10-15T00:00:00Z',
};
const profile: CacheProfile = {
  max_context: 131072,
  fixed_bytes: GiB,
  fixed_components: [{ group: 'GDN', name: 'recurrent_state', bytes: GiB }],
  components: [
    {
      group: 'QSA',
      name: 'raw_kv',
      layers: 2,
      kv_heads: 16,
      head_dimension: 256,
      bytes_per_row: 32768,
      tokens_per_row: 1,
      allocation: 'exact',
      minimum_rows: 16,
      row_rounding: 'ceil',
      active_after: 0,
    },
  ],
};
const nativePlan: LoadPlan = {
  contextSize: 32768,
  maxContext: 131072,
  precision: 8,
  weightsBytes: 8 * GiB,
  expertRamBytes: null,
  expertSsdBytes: null,
  kvBytes: 3 * GiB,
  gpuBudgetBytes: 3 * GiB,
  ramRequiredBytes: 8 * GiB,
  ramWorkingSetBytes: 11 * GiB,
  ramBudgetBytes: 15 * GiB,
  ssdCapacityBytes: null,
  ssdRequiredBytes: null,
  ssdAvailableBytes: null,
  cacheMode: 'legacy',
  residentBytes: 11 * GiB,
  availableBytes: 15 * GiB,
  usable: true,
  components: [],
  settings: {},
};

it('does not synthesize backend headroom without a native plan', () => {
  render(
    <Form
      runtime={{
        memory_architecture: 'unified',
        host_memory_available_bytes: 3 * GiB,
        runtime_memory_headroom_bytes: 0,
      }}
    />,
  );
  expect(screen.getByText(/当前剩余/)).toHaveTextContent('—');
});

it('uses the selected model and displays native plan values without loading it', async () => {
  const cache = vi.spyOn(modelsApi, 'modelCacheProfile').mockResolvedValue(profile);
  const load = vi.spyOn(modelsApi, 'loadModel');
  const plan = vi.mocked(modelsApi.loadPlan);
  render(
    <Form
      models={[model]}
      runtime={{
        memory_architecture: 'discrete',
        host_memory_available_bytes: 12 * GiB,
        gpu_devices: [{ id: '0', name: 'GPU', memory_available_bytes: 3 * GiB }],
      }}
    />,
  );
  expect(screen.queryByRole('combobox', { name: '估算模型' })).not.toBeInTheDocument();
  await waitFor(() => expect(screen.getByText(/当前剩余/)).toHaveTextContent('15 GiB'));
  await waitFor(() => {
    expect(screen.getByLabelText('预计总占用')).toHaveTextContent('11 GiB');
  });
  expect(cache).toHaveBeenCalledWith(model.id, expect.any(AbortSignal));
  expect(plan).toHaveBeenCalledWith(
    model.id,
    expect.objectContaining({ automaticContext: true }),
    expect.any(AbortSignal),
  );
  expect(plan.mock.calls[0]?.[1]).not.toHaveProperty('contextSize');
  fireEvent.change(screen.getByRole('spinbutton'), { target: { value: '65536' } });
  await waitFor(() => expect(screen.getByLabelText('预计总占用')).toHaveTextContent('11 GiB'));
  expect(plan).toHaveBeenLastCalledWith(
    model.id,
    expect.objectContaining({ automaticContext: false, contextSize: 65536 }),
    expect.any(AbortSignal),
  );
  expect(screen.queryByRole('button', { name: '稀疏注意力模型' })).not.toBeInTheDocument();
  fireEvent.change(screen.getByRole('combobox', { name: 'KV 精度' }), { target: { value: '4' } });
  await waitFor(() => expect(screen.getByLabelText('预计总占用')).toHaveTextContent('11 GiB'));
  expect(plan).toHaveBeenLastCalledWith(
    model.id,
    expect.objectContaining({ kvQuantizationBits: 4 }),
    expect.any(AbortSignal),
  );
  expect(cache).toHaveBeenCalledTimes(1);
  expect(load).not.toHaveBeenCalled();
});

it('marks insufficient space and clears a stale estimate when the model disappears', async () => {
  vi.spyOn(modelsApi, 'modelCacheProfile').mockResolvedValue(profile);
  vi.mocked(modelsApi.loadPlan).mockResolvedValue({
    ...nativePlan,
    availableBytes: 9 * GiB,
    usable: false,
    reason: 'memory_limit',
  });
  const runtime: RuntimeStatus = {
    memory_architecture: 'unified',
    host_memory_available_bytes: 9 * GiB,
  };
  const view = render(<Form models={[model]} runtime={runtime} />);
  await waitFor(() => {
    expect(screen.getByLabelText('预计总占用')).toHaveClass('model-load-memory-exceeded');
  });
  view.rerender(<Form models={[]} runtime={runtime} />);
  expect(screen.getByRole('combobox', { name: '估算模型' })).toHaveValue('');
  expect(screen.getByLabelText('预计总占用')).toHaveTextContent('—');
});

it('does not report a partial total when cache metadata is unavailable', async () => {
  vi.spyOn(modelsApi, 'modelCacheProfile').mockResolvedValue(null);
  render(<Form models={[model]} />);
  await waitFor(() => {
    expect(screen.getByLabelText('预计总占用')).toHaveTextContent('11 GiB');
  });
});

it('displays the context selected by the native default plan', async () => {
  vi.spyOn(modelsApi, 'modelCacheProfile').mockResolvedValue(profile);
  render(
    <Form
      models={[{ ...model, sparse_attention: false }]}
      runtime={{ source: 'native-instances' }}
    />,
  );
  await waitFor(() => {
    expect(screen.getByLabelText('预计总占用')).toHaveAttribute(
      'title',
      expect.stringContaining('32,768 tokens'),
    );
  });
  expect(screen.getByLabelText('预计总占用')).toHaveTextContent('11 GiB');
});

it('shows the native sparse default while preserving a manual override', async () => {
  vi.spyOn(modelsApi, 'modelCacheProfile').mockResolvedValue({ ...profile, max_context: 1048576 });
  vi.mocked(modelsApi.loadPlan).mockImplementation((_id, options = {}) =>
    Promise.resolve({
      ...nativePlan,
      contextSize: options.contextSize ?? 262144,
      settings: options,
    }),
  );
  render(
    <Form
      models={[
        {
          ...model,
          sparse_attention: true,
          context_capacity: 1048576,
          default_context_size: 262144,
        },
      ]}
      runtime={{ source: 'native-instances' }}
    />,
  );
  expect(screen.getByRole('spinbutton', { name: '上下文长度' })).toHaveAttribute(
    'placeholder',
    '默认 262144',
  );
  await waitFor(() => {
    expect(screen.getByLabelText('预计总占用')).toHaveAttribute(
      'title',
      expect.stringContaining('262,144 tokens'),
    );
  });
  fireEvent.change(screen.getByRole('spinbutton'), { target: { value: '65536' } });
  await waitFor(() =>
    expect(screen.getByLabelText('预计总占用')).toHaveAttribute(
      'title',
      expect.stringContaining('65,536 tokens'),
    ),
  );
});

it('uses a configured native context limit in the native plan', async () => {
  vi.spyOn(modelsApi, 'modelCacheProfile').mockResolvedValue(profile);
  vi.mocked(modelsApi.loadPlan).mockResolvedValue({
    ...nativePlan,
    contextSize: 65536,
  });
  vi.mocked(runtimeApi.contextPolicy).mockResolvedValue({
    max_context_size: 65536,
    model_overrides: {},
    fallback_context_size: 32768,
  });
  render(<Form models={[model]} runtime={{ source: 'native-instances' }} />);
  await waitFor(() => {
    expect(screen.getByLabelText('预计总占用')).toHaveAttribute(
      'title',
      expect.stringContaining('65,536 tokens'),
    );
  });
  expect(screen.getByLabelText('预计总占用')).toHaveTextContent('11 GiB');
});

it('isolates stored defaults by server and tolerates blocked storage', () => {
  setApiBaseUrl('http://127.0.0.1:8090');
  saveLoadContext({ ...DEFAULT_LOAD_CONTEXT, context_size: 8192 });
  setApiBaseUrl('http://127.0.0.1:8092');
  expect(readLoadContext()).toEqual(DEFAULT_LOAD_CONTEXT);
  const write = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
    throw new Error('blocked');
  });
  expect(() => {
    saveLoadContext(DEFAULT_LOAD_CONTEXT);
  }).not.toThrow();
  write.mockRestore();
  setApiBaseUrl('http://127.0.0.1:8090');
  expect(readLoadContext().context_size).toBe(8192);
});

it('isolates next-load options by model and does not inherit the removed browser-wide override', () => {
  saveLoadContext({ ...DEFAULT_LOAD_CONTEXT, context_size: 8192 });
  saveLoadContext({ ...DEFAULT_LOAD_CONTEXT, context_size: 65536 }, 'Model A');
  expect(readLoadContext('Model A').context_size).toBe(65536);
  expect(readLoadContext('Model B').context_size).toBeNull();
});

it('skips an empty legacy name and does not parse it as settings', () => {
  const parse = vi.spyOn(JSON, 'parse');
  try {
    expect(readLoadContext('absent-id', '')).toEqual(DEFAULT_LOAD_CONTEXT);
    expect(parse).not.toHaveBeenCalledWith('');
  } finally {
    parse.mockRestore();
  }
});
