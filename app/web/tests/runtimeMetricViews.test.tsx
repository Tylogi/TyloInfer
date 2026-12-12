
import { render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { SavedMessageList } from '../features/chat/SavedMessageList';
import { TooltipProvider } from '../shared/ui/Tooltip';
import type { Message, GenerationRecord, GenerationPerformance } from '@shared/types/api';

const performance: GenerationPerformance = {
  ttft_ms: 200, prefill_tokens: 40,
  prefill_ms: 50, model_prefill_ms: 100, complete_prefill_ms: 2000,
  prefill_tps: 999, decode_tps: 10, processor_ms: 1800, multimodal_ms: 50,
  complete_prefill_tps: 20, decode_ms: 1000, generation_ms: 1200,
  complete_generation_ms: 3000, generation_tps: 10,
  sampling: {
    max_tokens: 4096, temperature: 0.7, top_p: 0.8, top_k: 20,
    repetition_penalty: 1, presence_penalty: 0, frequency_penalty: 0,
    enable_thinking: true, enable_vision: true, enable_mtp: false,
  },
};

it('历史响应使用同一预填充速度，并单独显示媒体准备耗时', () => {
  const message: Message = { id: 'answer', role: 'assistant', content: [],  createdAt: '2026-09-24T00:00:00Z' };
  const response: GenerationRecord = {
    requestId: 'request-a', model: 'model', state: 'completed', inputMessageIds: [], outputMessageIds: ['answer'],
    createdAt: message.createdAt, metrics: { ...performance, usage: { prompt_tokens: 40, completion_tokens: 10, total_tokens: 50 } },
  };

  render(<TooltipProvider><SavedMessageList
    messages={[message]} generations={{ answer: response }} busy={false}
    tr={(_chinese, english) => english} editDraft={null} setEditDraft={vi.fn()}
    actions={{ saveEdit: vi.fn(), copyMessage: vi.fn(), regenerate: vi.fn() }}
  /></TooltipProvider>);
  expect(screen.getByText('999 pp')).toBeInTheDocument();
  expect(screen.getByText('200 ms TTFT')).toBeInTheDocument();
  expect(screen.getByText('Media preparation 1,800 ms')).toBeInTheDocument();
});
