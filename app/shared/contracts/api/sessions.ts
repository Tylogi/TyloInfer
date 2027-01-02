import type { Message as ProtocolMessage } from './protocol.ts';

export type SessionMode = 'text' | 'voice' | 'full_duplex';

export type MessageRole = ProtocolMessage['role'];

export interface SessionSummary {
  id: string;
  title: string;
  metadata: Record<string, unknown>;
  revision: number;
  archived: boolean;
  createdAt: string;
  updatedAt: string;
}

export interface StoredMessage extends ProtocolMessage {
  id: string;
  createdAt: string;
}

export type GenerationState = 'running' | 'completed' | 'failed' | 'cancelled' | 'interrupted';

export interface GenerationRecord {
  requestId: string;
  model: string;
  state: GenerationState;
  inputMessageIds: string[];
  outputMessageIds: string[];
  error?: string;
  metrics?: Record<string, unknown>;
  createdAt: string;
  finishedAt?: string;
}

export interface SessionStorageArchive {
  format: 'tyloinfer.session';
  version: 1;
  session: Pick<SessionSummary, 'title' | 'metadata'>;
  messages: ProtocolMessage[];
  media: { id: string; name: string; mimeType: string; data: string }[];
}

export interface Preset {
  id: string;
  name: string;
  model?: string;
  systemPrompt?: string;
  options: Record<string, unknown>;
  metadata: Record<string, unknown>;
  createdAt: string;
  updatedAt: string;
}

export interface SamplingParams {
  max_tokens: number;
  temperature: number;
  top_k: number;
  top_p: number;
  presence_penalty: number;
  frequency_penalty: number;
  repetition_penalty: number;
  seed?: number | null;
  enable_vision: boolean;
  enable_mtp: boolean;
  mtp_max_draft_tokens?: number;
  reasoning_effort?: string | null;
}

export interface ResponsePerformance {
  prefill_tokens: number;
  ttft_ms: number;
  prefill_ms: number;
  prefill_tps: number;
  multimodal_ms: number;
  model_prefill_ms: number;
  processor_ms?: number;
  complete_prefill_ms?: number;
  complete_prefill_tps?: number;
  decode_ms: number;
  decode_tps: number;
  generation_ms: number;
  complete_generation_ms?: number;
  generation_tps: number;
  mtp_available?: boolean;
  mtp_used?: boolean;
  mtp_cycles?: number;
  mtp_drafted_tokens?: number;
  mtp_accepted_tokens?: number;
  mtp_acceptance_rate?: number;
  mtp_selected_depth?: number;
  mtp_depth_0_cycles?: number;
  mtp_depth_1_cycles?: number;
  mtp_depth_2_cycles?: number;
  mtp_depth_3_cycles?: number;
  mtp_depth_4_cycles?: number;
  mtp_depth_5_cycles?: number;
  mtp_position_1_acceptance_rate?: number;
  mtp_position_2_acceptance_rate?: number;
  mtp_position_3_acceptance_rate?: number;
  mtp_position_4_acceptance_rate?: number;
  mtp_position_5_acceptance_rate?: number;
  mtp_depth_0_cycle_ms?: number;
  mtp_depth_1_cycle_ms?: number;
  mtp_depth_2_cycle_ms?: number;
  mtp_depth_3_cycle_ms?: number;
  mtp_depth_4_cycle_ms?: number;
  mtp_depth_5_cycle_ms?: number;
  mtp_target_ms?: number;
  mtp_head_ms?: number;
  mtp_rollback_ms?: number;
  sampling: Omit<SamplingParams, 'enable_vision'> & { enable_vision?: boolean };
}
