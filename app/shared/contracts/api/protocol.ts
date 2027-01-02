import type { GenerationDefaults } from './native.ts';
export interface ApiErrorBody {
  error: {
    code: string;
    message: string;
    retryable: boolean;
    details: Record<string, unknown>;
  };
}

export type JsonValue =
  null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue };

export interface ToolCall {
  id: string;
  type: 'function';
  function: { name: string; arguments: string };
}

export type MessagePart =
  | { type: 'text'; text: string }
  | { type: 'image'; mediaId: string }
  | { type: 'video'; mediaId: string }
  | { type: 'audio'; mediaId: string }
  | { type: 'document'; mediaId: string }
  | { type: 'image_url'; image_url: { url: string; detail?: 'auto' | 'low' | 'high' } }
  | { type: 'video_url'; video_url: { url: string } }
  | { type: 'input_audio'; input_audio: { data: string; format: string } };

export interface Message {
  role: 'system' | 'developer' | 'user' | 'assistant' | 'tool';
  content: string | MessagePart[] | null;
  name?: string;
  tool_call_id?: string;
  tool_calls?: ToolCall[];
  reasoning_content?: string;
}

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  [key: string]: unknown;
}

export interface GenerationEvent {
  event: 'delta' | 'complete' | 'usage';
  delta?: {
    content?: string;
    reasoning_content?: string;
    tool_calls?: {
      index: number;
      id?: string;
      type?: 'function';
      function?: { name?: string; arguments?: string };
    }[];
  };
  finish_reason?: string;
  usage?: Usage;
  metrics?: Record<string, unknown>;
  request_id?: string;
  model?: string;
  created?: number;
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

export interface GenerationOptions extends GenerationDefaults {
  systemPrompt?: string;
  includeReasoningHistory?: boolean;
  tools?: Record<string, unknown>[];
  toolChoice?: string | Record<string, unknown>;
  parallelToolCalls?: boolean;
  responseFormat?: Record<string, unknown>;
  stop?: string[];
  sessionId?: string;
  enableVision?: boolean;
  enableMtp?: boolean;
  mtpMaxDraftTokens?: number;
  prefixCache?: boolean;
}

export function record(value: unknown): Record<string, unknown> {
  return isRecord(value) ? value : {};
}
