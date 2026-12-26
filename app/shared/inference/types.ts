export type JsonValue =
  null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue };

export interface ToolCall {
  id: string;
  type: 'function';
  function: { name: string; arguments: string };
}

export interface MessagePart {
  type: string;
  text?: string;
  mediaId?: string;
  image_url?: { url: string; detail?: string };
  input_audio?: { data: string; format: string };
  video_url?: { url: string };
}

export interface Message {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string | MessagePart[] | null;
  name?: string;
  tool_call_id?: string;
  tool_calls?: ToolCall[];
  reasoning_content?: string;
}

export interface GenerationOptions {
  signal?: AbortSignal;
  /** Internal node-to-node request identity. Never sent to the model. */
  forwardingId?: string;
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
  tools?: Record<string, unknown>[];
  toolChoice?: string | Record<string, unknown>;
  parallelToolCalls?: boolean;
  responseFormat?: Record<string, unknown>;
  reasoningFormat?: string;
  template?: Record<string, unknown>;
  sessionId?: string;
  enableVision?: boolean;
  enableMtp?: boolean;
  mtpMaxDraftTokens?: number;
  prefixCache?: boolean;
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
