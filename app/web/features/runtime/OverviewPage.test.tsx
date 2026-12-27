import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import type { RuntimeStatus, ServingStatistics } from '@contracts/api/runtime';
import { OverviewPage } from './OverviewPage';
import { setApiBaseUrl } from '../../shared/api/client';

const state = vi.hoisted(() => ({
  runtime: null as RuntimeStatus | null,
  models: [],
  instances: [],
  connectionRevision: 0,
  refreshRuntime: vi.fn(),
  listener: vi.fn().mockResolvedValue({ anthropic_port: null }),
  data: null as ServingStatistics | null,
  scope: 'session',
}));
vi.mock('../../app/RuntimeProvider', () => ({ useRuntime: () => state }));
vi.mock('../settings/SettingsProvider', () => ({
  useSettings: () => ({
    tr: (_zh: string, en: string) => en,
    settings: { theme: 'system', language: 'system' },
    updateSettings: vi.fn(),
  }),
}));
vi.mock('../../shared/api/resources/runtime', () => ({
  runtimeApi: { runtimeListener: state.listener },
}));
vi.mock('./RuntimeHero', () => ({ RuntimeHero: () => null }));
vi.mock('@shared/features/runtime/MemoryHierarchy', () => ({ MemoryHierarchy: () => null }));
vi.mock('./useServingStatistics', () => ({
  useServingStatistics: (scope: string) => {
    state.scope = scope;
    return { data: state.data, error: null };
  },
}));

beforeEach(() => {
  state.runtime = null;
  state.models = [];
  state.data = null;
});
afterEach(() => {
  vi.restoreAllMocks();
  setApiBaseUrl('');
});

it('shows the complete Jev URL on the current service port with explicit request instructions', async () => {
  setApiBaseUrl('https://example.com:9443/inference/v1/');
  await act(() => {
    render(<OverviewPage />);
    return Promise.resolve();
  });
  const copy = screen.getByRole('button', { name: 'Copy Jev endpoint' });
  expect(copy).toBeEnabled();
  expect(copy.closest('.overview-api-entry')).toHaveTextContent(
    'https://example.com:9443/inference/v1/systemone',
  );
  expect(screen.getByText('Jev shares the OpenAI port.', { exact: false })).toHaveTextContent(
    'Send POST requests to the Jev URL explicitly',
  );
});

it('places the combined appearance control beside Refresh in the overview header', async () => {
  await act(() => {
    render(<OverviewPage />);
    return Promise.resolve();
  });
  const controls = screen.getByRole('group', { name: 'Appearance and language' });
  expect(controls.closest('.screen-header-trailing')).toContainElement(
    screen.getByRole('button', { name: 'Refresh' }),
  );
  expect(controls.querySelectorAll('.appearance-controls-divider')).toHaveLength(1);
});

it('uses placeholders without statistics, not unsupported or old request speed', async () => {
  state.runtime = {
    model: 'model',
    last_request: { decode_tps: 987.6 },
    prefix_cache_supported: 0,
  };
  await act(() => {
    render(<OverviewPage />);
    return Promise.resolve();
  });
  expect(screen.getByText('Prefix reuse').closest('.metric-tile')).toHaveTextContent('--');
  expect(screen.queryByText('987.6')).not.toBeInTheDocument();
  expect(screen.queryByText('Live performance')).not.toBeInTheDocument();
  expect(screen.queryByText('Processed tokens / total prefill time')).not.toBeInTheDocument();
  expect(screen.queryByText('Generated tokens / total decode time')).not.toBeInTheDocument();
  expect(screen.getByText('Concurrency').closest('.metric-tile')).toHaveTextContent('--');
});

it('switches session and all-time and displays weighted completed statistics', async () => {
  vi.spyOn(Date, 'now').mockReturnValue(225000);
  state.runtime = { failed_requests: 3, active_requests: 99, uptime_seconds: 10 };
  state.data = {
    scope: 'session',
    started_at: 100,
    activity: [],
    totals: {
      completed_requests: 4,
      prompt_tokens: 400,
      prefill_tokens: 300,
      completion_tokens: 80,
      cached_tokens: 100,
      prefill_tps: 1234,
      decode_tps: 60,
      ttft_ms: 100,
      cache_hit_rate: 25,
    },
  };
  let view!: ReturnType<typeof render>;
  await act(() => {
    view = render(<OverviewPage />);
    return Promise.resolve();
  });
  expect(screen.getByText('Prefill').closest('.throughput-prefill')).toHaveTextContent('1,234');
  expect(screen.getByText('Prefix reuse').closest('.metric-tile')).toHaveTextContent('25%');
  expect(
    screen.getByText('Concurrency').closest('.metric-tile')?.querySelector('strong'),
  ).toHaveTextContent(/^0$/);
  const footer = view.container.querySelector('.overview-footer-grid')!;
  expect(footer.querySelector('.overview-endpoint-panel')).not.toBeNull();
  const summary = footer.querySelector('.overview-session-panel') as HTMLElement;
  expect(within(summary).getByRole('heading', { name: 'Session' })).toBeInTheDocument();
  expect(within(summary).getByText('Completed').nextElementSibling).toHaveTextContent('4');
  expect(within(summary).getByText('Input tokens').nextElementSibling).toHaveTextContent('400');
  expect(within(summary).getByText('Output tokens').nextElementSibling).toHaveTextContent('80');
  expect(within(summary).getByTitle('Session uptime')).toHaveTextContent('2m 5s');
  expect(within(summary).getByText('3 failed')).toBeInTheDocument();
  expect(within(summary).getByText('0 active')).toBeInTheDocument();
  state.data = {
    ...state.data,
    scope: 'alltime',
    totals: {
      ...state.data.totals,
      completed_requests: 10,
      prompt_tokens: 800,
      completion_tokens: 200,
    },
  };
  fireEvent.click(screen.getByRole('button', { name: 'All time' }));
  expect(state.scope).toBe('alltime');
  expect(screen.getByRole('button', { name: 'All time' })).toHaveAttribute('aria-pressed', 'true');
  expect(within(summary).getByRole('heading', { name: 'All time' })).toBeInTheDocument();
  expect(within(summary).getByText('Completed').nextElementSibling).toHaveTextContent('10');
  expect(within(summary).getByText('Input tokens').nextElementSibling).toHaveTextContent('800');
  expect(within(summary).getByText('Output tokens').nextElementSibling).toHaveTextContent('200');
  expect(within(summary).getByTitle('Session uptime')).toHaveTextContent('2m 5s');
  expect(within(summary).getByText('3 failed')).toBeInTheDocument();
  expect(within(summary).getByText('0 active')).toBeInTheDocument();
  expect(
    screen.getByText('Concurrency').closest('.metric-tile')?.querySelector('strong'),
  ).toHaveTextContent(/^0$/);
});

it('shows each current request separately from aggregate speed', async () => {
  state.runtime = { failed_requests: 0 };
  state.data = {
    scope: 'session',
    started_at: 100,
    totals: {
      completed_requests: 0,
      prompt_tokens: 0,
      prefill_tokens: 0,
      completion_tokens: 0,
      cached_tokens: 0,
      prefill_tps: null,
      decode_tps: null,
      ttft_ms: null,
      cache_hit_rate: null,
    },
    activity: [
      {
        instance_id: 'instance',
        model: 'model',
        state: 'busy',
        active_requests: 2,
        queued_requests: 1,
        sample_age_seconds: 0,
        requests: [
          {
            id: 'request-one',
            phase: 'generating',
            processed_tokens: 4096,
            generated_tokens: 128,
            prefill_tps: 2500,
            decode_tps: 68.2,
            elapsed_seconds: 3,
            updated_at: 100,
          },
          {
            id: 'request-two',
            phase: 'prefilling',
            processed_tokens: 2048,
            generated_tokens: 0,
            prefill_tps: 2400,
            decode_tps: 0,
            elapsed_seconds: 1,
            updated_at: 100,
          },
        ],
      },
    ],
  };
  await act(() => {
    render(<OverviewPage />);
    return Promise.resolve();
  });
  expect(screen.getByText('Generating').closest('.serving-request')).toHaveTextContent(
    '68.2 tok/s',
  );
  expect(screen.getByText('Prefilling').closest('.serving-request')).toHaveTextContent(
    '2,048 tokens',
  );
  expect(
    screen.getByText('Concurrency').closest('.metric-tile')?.querySelector('strong'),
  ).toHaveTextContent(/^2$/);
  expect(screen.getByText('Concurrency').closest('.metric-tile')).toHaveTextContent('1 queued');
  expect(screen.getByText('Prefilling').closest('.serving-request')).toHaveTextContent(
    '2,400 tok/s',
  );
  expect(screen.getByLabelText('Decode speed')).toHaveTextContent('68.2');
  expect(screen.getByText('0 failed')).toBeInTheDocument();
  expect(
    screen.getAllByText('2 active').some((item) => item.closest('.overview-session-status')),
  ).toBe(true);
});
