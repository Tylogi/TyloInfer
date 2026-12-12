export type SessionMode = 'text' | 'voice' | 'full_duplex';
export type SessionState = 'idle' | 'listening' | 'processing' | 'speaking' | 'interrupted' | 'reconnecting' | 'error' | 'closed';
export type MessageRole = 'system' | 'user' | 'assistant' | 'tool';

export type ContentPart =
  | { type: 'text'; text: string }
  | { type: 'document'; mediaId: string }
  | { type: 'image'; mediaId: string }
  | { type: 'video'; mediaId: string }
  | { type: 'audio'; mediaId: string };

export interface ToolCall {
  id: string;
  type: 'function';
  function: { name: string; arguments: string };
}

export interface MessageInput {
  role: MessageRole;
  content: string | ContentPart[] | null;
  name?: string;
  tool_call_id?: string;
  tool_calls?: ToolCall[];
  reasoning_content?: string;
}

export interface Message extends MessageInput {
  id: string;
  createdAt: string;
}

export interface Session {
  id: string;
  title: string;
  revision: number;
  archived: boolean;
  createdAt: string;
  updatedAt: string;
  metadata: Record<string, unknown> & { mode?: SessionMode };
}

export interface SessionArchive {
  format: 'tyloinfer.session';
  version: 1;
  session: Pick<Session, 'title' | 'metadata'>;
  messages: MessageInput[];
  media: Array<{ id: string; name: string; mimeType: string; data: string }>;
}

export interface SamplingParams {
  max_tokens?: number;
  temperature: number;
  top_k: number;
  top_p: number;
  presence_penalty: number;
  frequency_penalty: number;
  repetition_penalty: number;
  seed?: number | null;
  enable_thinking: boolean;
  enable_vision: boolean;
  enable_mtp: boolean;
  mtp_max_draft_tokens?: number;
  reasoning_effort?: string | null;
}

export interface GenerationPerformance {
  prefill_tokens: number;
  ttft_ms: number;
  prefill_ms: number;
  prefill_tps: number;
  multimodal_ms: number;
  model_prefill_ms: number;
  processor_ms: number;
  complete_prefill_ms: number;
  complete_prefill_tps: number;
  decode_ms: number;
  decode_tps: number;
  generation_ms: number;
  complete_generation_ms: number;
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
  sampling: SamplingParams;
}

export interface GenerationOptions {
  systemPrompt?: string;
  includeReasoningHistory?: boolean;
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  presencePenalty?: number;
  frequencyPenalty?: number;
  repetitionPenalty?: number;
  seed?: number;
  tools?: Array<Record<string, unknown>>;
  toolChoice?: string | Record<string, unknown>;
  responseFormat?: Record<string, unknown>;
  reasoningFormat?: string;
  template?: Record<string, unknown>;
  enableVision?: boolean;
  enableMtp?: boolean;
  mtpMaxDraftTokens?: number;
  prefixCache?: boolean;
}

export interface GenerationRecord {
  requestId: string;
  model: string;
  state: 'running' | 'completed' | 'failed' | 'cancelled' | 'interrupted';
  inputMessageIds: string[];
  outputMessageIds: string[];
  error?: string;
  metrics?: Partial<GenerationPerformance> & { usage?: { prompt_tokens: number; completion_tokens: number; total_tokens: number } };
  createdAt: string;
  finishedAt?: string;
}

export interface Preset {
  id: string;
  name: string;
  model?: string;
  systemPrompt?: string;
  options: GenerationOptions;
  metadata: Record<string, unknown>;
  createdAt: string;
  updatedAt: string;
}

export interface GenerationRequest {
  requestId: string;
  model: string;
  expectedRevision: number;
  messages: MessageInput[];
  options: GenerationOptions;
  stream: true;
}
