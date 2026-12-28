import { statusView, instanceView } from '@contracts/format/runtime';
import { resourceView } from '@contracts/format/telemetry';
import { artifactView } from '@contracts/format/native';
import type { Hardware, ModelDescription, ModelSummary } from '@contracts/api/native';
import type { PageProps } from '../client';
import { emptyHistory } from '../use-log-history';
import { vi } from 'vitest';
import { createModelManager } from '../model-manager';
import { createPageApi } from '../page-api';

const connection = { rpc: { call: vi.fn() } };
const manager = createModelManager(connection);
export const state = manager.getSnapshot();
export const actions = manager.actions;
export const api = createPageApi(connection);
export const page = {
  history: emptyHistory,
  initialTab: 'official',
  openSettings: vi.fn(),
  ready: true,
  api,
  state,
  actions,
  models: [],
  values: {},
  jobs: [],
  loading: false,
  logsPaused: false,
  write: {
    busy: false,
    unknown: false,
    reviewAfter: -1,
    error: null,
    acknowledge: vi.fn(),
    run: (request) => request(),
  },
  tr: (_zh, en) => en,
  refreshKey: 0,
  refresh: vi.fn(),
  go: vi.fn(),
  directoryOpen: false,
  onDirectoryChange: vi.fn(),
  selectedModel: '',
  selectModel: vi.fn(),
  analysisSelection: '',
  setAnalysisSelection: vi.fn(),
} satisfies PageProps;

export const summary: ModelSummary = {
  architecture: 'qwen4',
  contextCapacity: 262144,
  defaultContextSize: 32768,
  yarn: { supported: false, native: null, maximum: null, factor: 1 },
  sparseAttention: false,
  qsaCacheSupported: false,
  structuredDecisions: false,
  companionRequired: false,
  shards: 1,
  tensorCount: 0,
  dtypes: [],
  pleBytes: null,
};

const GiB = 2 ** 30;
export const model: ModelDescription = {
  id: 'sample',
  name: 'Sample-QSA',
  source: 'local',
  format: 'gguf',
  state: 'loaded',
  bytes: 6 * GiB,
  activeRequests: 0,
  settings: {},
};
export const native = {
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
export const catalogModel = artifactView({
  ...model,
  summary: {
    ...summary,
    sparseAttention: true,
    defaultContextSize: 262144,
    tensorCount: 1,
    dtypes: ['Q4_K'],
  },
});
export const catalog = { directory: '', data: [catalogModel] };
export const values = {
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
