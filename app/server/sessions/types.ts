import type { GenerationOptions, Message } from '../../shared/inference/types.ts';

export interface SessionSummary {
  id: string;
  title: string;
  metadata: Record<string, unknown>;
  revision: number;
  archived: boolean;
  createdAt: string;
  updatedAt: string;
}

export interface StoredMessage extends Message {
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

export interface BeginGeneration {
  requestId: string;
  expectedRevision: number;
  messages: Message[];
  model: string;
  options?: Omit<GenerationOptions, 'signal'>;
}

export interface PreparedGeneration {
  started: boolean;
  record: GenerationRecord;
  messages: Message[];
  signal?: AbortSignal;
  pendingInput?: { commit(): void; discard(): void };
}

export interface SessionArchive {
  format: 'tyloinfer.session';
  version: 1;
  session: Pick<SessionSummary, 'title' | 'metadata'>;
  messages: Message[];
  media: Array<{ id: string; name: string; mimeType: string; data: string }>;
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
