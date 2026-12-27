import type { GenerationOptions as RequestOptions } from '../../contracts/api/protocol.ts';
export type {
  JsonValue,
  Message,
  MessagePart,
  ToolCall,
  Usage,
  GenerationEvent,
} from '../../contracts/api/protocol.ts';
export interface GenerationOptions extends RequestOptions {
  signal?: AbortSignal;
  /** Internal node-to-node request identity. Never sent to the model. */
  forwardingId?: string;
}
