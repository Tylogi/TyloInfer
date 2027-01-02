import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { expect, it, vi } from 'vitest';
import { OverviewPage } from '../features/runtime/OverviewPage';
import { SavedMessageList } from '../features/chat/SavedMessageList';
import { TooltipProvider } from '@ui/primitives/Tooltip';
import type { GenerationRecord, ResponsePerformance, StoredMessage } from '@contracts/api';

const performance: ResponsePerformance = {
  ttft_ms: 200,
  prefill_tokens: 40,
  prefill_ms: 50,
  model_prefill_ms: 100,
  complete_prefill_ms: 2000,
  prefill_tps: 999,
  decode_tps: 10,
  processor_ms: 1800,
  multimodal_ms: 50,
  complete_prefill_tps: 20,
  decode_ms: 1000,
  generation_ms: 1200,
  complete_generation_ms: 3000,
  generation_tps: 10,
  sampling: {
    max_tokens: 4096,
    temperature: 0.7,
    top_p: 0.8,
    top_k: 20,
    repetition_penalty: 1,
    presence_penalty: 0,
    frequency_penalty: 0,
    enable_vision: true,
    enable_mtp: false,
  },
};

vi.mock('../app/RuntimeProvider', () => ({
  useRuntime: () => ({
    runtime: { last_request: performance },
    models: [],
    instances: [],
    studio: null,
    selectedModel: '',
    setSelectedModel: vi.fn(),
    refreshRuntime: vi.fn(),
    loading: false,
  }),
}));
vi.mock('../features/settings/SettingsProvider', () => ({
  useSettings: () => ({
    tr: (_chinese: string, english: string) => english,
    settings: { theme: 'system', language: 'system' },
    updateSettings: vi.fn(),
  }),
}));
vi.mock('@ui/features/runtime/useServingFeed', () => ({
  useServingFeed: () => ({
    error: null,
    data: {
      scope: 'session',
      started_at: 1,
      activity: [],
      totals: {
        completed_requests: 2,
        prompt_tokens: 40,
        prefill_tokens: 40,
        completion_tokens: 10,
        cached_tokens: 0,
        prefill_tps: 999,
        decode_tps: 10,
        ttft_ms: 200,
        cache_hit_rate: 0,
      },
    },
  }),
}));

it('概览预填充卡片展示累计统计，而非最后请求的 TTFT 或媒体准备总时间', () => {
  render(
    <TooltipProvider>
      <MemoryRouter>
        <OverviewPage />
      </MemoryRouter>
    </TooltipProvider>,
  );
  const prefill = screen.getByText('Prefill').closest('.throughput-prefill');
  expect(prefill?.querySelector('strong')).toHaveTextContent(/^999$/);
  expect(screen.getByText('Last prompt processing')).toBeInTheDocument();
  expect(prefill).not.toHaveTextContent('200 tok/s');
});

it('历史响应使用同一预填充速度，并单独显示媒体准备耗时', () => {
  const message: StoredMessage = {
    id: 'answer',
    role: 'assistant',
    content: null,
    tool_calls: [
      {
        id: 'lookup',
        type: 'function',
        function: { name: 'get', arguments: '{"id":9007199254740993}' },
      },
    ],
    createdAt: '2026-09-24T00:00:00Z',
  };
  const request: GenerationRecord = {
    requestId: 'request-a',
    model: 'model-a',
    state: 'completed',
    inputMessageIds: [],
    outputMessageIds: [message.id],
    createdAt: message.createdAt,
    metrics: {
      ...performance,
      usage: { prompt_tokens: 40, completion_tokens: 10, total_tokens: 50 },
    },
  };
  render(
    <TooltipProvider>
      <SavedMessageList
        messages={[
          message,
          {
            id: 'result',
            role: 'tool',
            tool_call_id: 'lookup',
            content: 'found',
            createdAt: message.createdAt,
          },
        ]}
        requests={{ answer: request }}
        tr={(_chinese, english) => english}
        editDraft={null}
        setEditDraft={vi.fn()}
        actions={{ saveEdit: vi.fn(), copyMessage: vi.fn(), regenerate: vi.fn() }}
      />
    </TooltipProvider>,
  );
  expect(screen.getByText('get({"id":9007199254740993})')).toBeInTheDocument();
  expect(screen.getByText('Tool result (lookup) found')).toBeInTheDocument();
  expect(screen.queryByText('found')).not.toBeInTheDocument();
  expect(screen.getByText('10 output tokens')).toBeInTheDocument();
  expect(screen.getByText('999 pp')).toBeInTheDocument();
  expect(screen.getByText('200 ms TTFT')).toBeInTheDocument();
  expect(screen.getByText('Media preparation 1,800 ms')).toBeInTheDocument();
});
