import type { SamplingParams } from '@shared/types/api';
import type { GenerationOptions } from '../../../shared/inference/types';

export function generationOptions(s: Partial<SamplingParams>): GenerationOptions {
  return {
    maxTokens: s.max_tokens,
    temperature: s.temperature,
    topP: s.top_p,
    topK: s.top_k,
    presencePenalty: s.presence_penalty,
    frequencyPenalty: s.frequency_penalty,
    repetitionPenalty: s.repetition_penalty,
    seed: s.seed ?? undefined,
    enableMtp: s.enable_mtp,
    enableVision: s.enable_vision,
    mtpMaxDraftTokens: s.mtp_max_draft_tokens,
    template: {
      enable_thinking: s.enable_thinking,
      reasoning_effort: s.reasoning_effort ?? undefined,
    },
  };
}

export function samplingView(s: GenerationOptions): Partial<SamplingParams> {
  return {
    max_tokens: s.maxTokens,
    temperature: s.temperature,
    top_p: s.topP,
    top_k: s.topK,
    presence_penalty: s.presencePenalty,
    frequency_penalty: s.frequencyPenalty,
    repetition_penalty: s.repetitionPenalty,
    seed: s.seed,
    enable_mtp: s.enableMtp,
    enable_vision: s.enableVision,
    mtp_max_draft_tokens: s.mtpMaxDraftTokens,
    ...(typeof s.template?.enable_thinking === 'boolean'
      ? { enable_thinking: s.template.enable_thinking }
      : {}),
    ...(typeof s.template?.reasoning_effort === 'string'
      ? { reasoning_effort: s.template.reasoning_effort }
      : {}),
  };
}
