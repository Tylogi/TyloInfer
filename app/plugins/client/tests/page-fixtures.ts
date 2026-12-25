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
  openSettings: undefined,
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
