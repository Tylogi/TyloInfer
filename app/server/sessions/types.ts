import type { GenerationOptions, Message } from '../../shared/inference/types.ts';
import type { GenerationRecord } from '../../shared/contracts/api/sessions.ts';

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
