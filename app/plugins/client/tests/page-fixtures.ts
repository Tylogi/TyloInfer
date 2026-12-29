import { statusView, instanceView } from '@contracts/format/runtime';
import { resourceView } from '@contracts/format/telemetry';
import { artifactView } from '@contracts/format/native';
import type { Hardware, ModelDescription, ModelSummary } from '@contracts/api/native';
import type { PageProps } from '../client';
import { emptyHistory } from '@ui/features/runtime/useLogFeed';
import { vi } from 'vitest';
import { createModelManager } from '../model-manager';

const connection = { rpc: { call: vi.fn() } };
const manager = createModelManager(connection);
export const state = manager.getSnapshot();
export const actions = manager.actions;
export const api = manager.pageApi;
export const page = {
  history: emptyHistory,
  initialTab: 'official',
  openSettings: vi.fn(),
  api,
  optimizations: manager.optimizations,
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

export function pageValue(resource: unknown, revision = 0, model?: unknown) {
  switch (resource) {
    case 'policy':
      return {
        mtpEnabled: false,
        residentBytes: null,
        weightBytes: null,
        prefixHotBytes: null,
        prefixRamBytes: null,
        prefixDiskBytes: null,
        cacheDirectory: null,
      };
    case 'directory':
      return { model_file_count: 0, current_path: null };
    case 'cache_profile':
      return { profile: null };
    case 'memory_policy':
      return { model_limit_bytes: null, prefix_limit_bytes: null };
    case 'hardware':
      return { host: {}, devices: [] };
    case 'serving':
      return { totals: {}, activity: [] };
    case 'download_directory':
      return { directory: { path: '/', availableBytes: 1 } };
    case 'downloads':
    case 'aliases':
    case 'nodes':
    case 'metrics':
      return { [resource]: [] };
    case 'models/cache-entries':
      return { entries: [], count: 0, matched: 0, namespaces: [] };
    case 'models/logs':
      return { logs: [] };
    case 'operations/list':
      return { jobs: [] };
    case 'optimizations/list':
      return { data: [] };
    case 'status':
      return {
        source: 'native-instances',
        active_requests: revision,
        mtp_service_enabled: false,
        model,
      };
    case 'catalog':
      return { directory: String(revision), data: [] };
    case 'instances':
      return { data: [] };
    case 'resources':
      return { sampled_at: revision, gpus: [] };
    case 'analysis':
      return { model_id: model, tensors: [] };
    case 'service/get':
      return {
        host: 'localhost',
        port: 80,
        configuredHost: 'localhost',
        configuredPort: 80,
        configurable: true,
        openai_base_url: '',
        anthropic_base_url: '',
        authentication: { enabled: false, has_key: false, environment: false },
      };
    default:
      throw new Error('Unexpected resource');
  }
}
