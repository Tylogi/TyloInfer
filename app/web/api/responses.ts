import type { ApiErrorBody, GenerationRecord, SessionSummary, StoredMessage } from '@contracts/api';
import {
  isRecord,
  type GenerationEvent,
  type GenerationOptions,
  type Message,
} from '@contracts/api/protocol';
import { ApiError, apiConnectionRevision, assertApiConnection, requestResponse } from './client';
import { readEventStream } from './eventStream';
import { selectModel } from './state';

export interface GenerationRequest {
  requestId: string;
  expectedRevision: number;
  model: string;
  messages: Message[];
  options: GenerationOptions;
  stream: true;
}

export type SessionEvent =
  | { event: 'accepted'; data: { requestId: string; session: SessionSummary } }
  | { event: 'delta' | 'usage'; data: GenerationEvent }
  | {
      event: 'complete';
      data: { request: GenerationRecord; session: SessionSummary; messages: StoredMessage[] };
    }
  | { event: 'error'; data: { error: Pick<ApiErrorBody['error'], 'code' | 'message'> } };

export async function streamResponse(
  sessionId: string,
  body: GenerationRequest,
  onEvent: (event: SessionEvent) => void,
  signal: AbortSignal,
  onAccepted?: () => void,
): Promise<void> {
  const revision = apiConnectionRevision();
  const model = await selectModel(body.model);
  assertApiConnection(revision, signal);
  const response = await requestResponse(
    `/api/sessions/${encodeURIComponent(sessionId)}/generate`,
    {
      method: 'POST',
      headers: { Accept: 'text/event-stream' },
      body: JSON.stringify({ ...body, model: model.id }),
      signal,
    },
  );
  assertApiConnection(revision, signal);
  let accepted = false;
  let terminal = false;
  let failure: ApiError | undefined;
  await readEventStream<SessionEvent>(
    response,
    (frame) => {
      assertApiConnection(revision, signal);
      if (terminal) throw new Error('TyloInfer Server returned response data after completion');
      const { event, data } = frame;
      if (!isRecord(data)) throw new Error('Invalid generation event');
      if (
        ('requestId' in data && data.requestId !== body.requestId) ||
        ('request' in data && data.request?.requestId !== body.requestId)
      )
        throw new Error('TyloInfer Server returned a different request');
      if ('session' in data && data.session?.id !== sessionId)
        throw new Error('TyloInfer Server returned a different session');
      if (
        (event === 'accepted' || event === 'complete') &&
        (!Number.isSafeInteger(data.session?.revision) ||
          data.session.revision < 0 ||
          !isRecord(data.session.metadata))
      )
        throw new Error(`Invalid ${event} session`);
      switch (event) {
        case 'accepted':
          if (!data.requestId) throw new Error('Invalid accepted event');
          break;
        case 'delta': {
          const { delta } = data;
          if (
            !isRecord(delta) ||
            (delta.content !== undefined && typeof delta.content !== 'string') ||
            (delta.reasoning_content !== undefined &&
              typeof delta.reasoning_content !== 'string') ||
            (delta.tool_calls !== undefined && !Array.isArray(delta.tool_calls))
          )
            throw new Error('TyloInfer Server returned an invalid delta');
          for (const call of delta.tool_calls ?? []) {
            if (
              !Number.isSafeInteger(call?.index) ||
              call.index < 0 ||
              call.index > 1024 ||
              (call.function?.arguments !== undefined &&
                typeof call.function.arguments !== 'string')
            )
              throw new Error('TyloInfer Server returned an invalid delta');
          }
          break;
        }
        case 'usage':
          return;
        case 'complete':
          if (!['completed', 'failed', 'cancelled', 'interrupted'].includes(data.request?.state))
            throw new Error('Invalid completion event');
          terminal = true;
          break;
        case 'error':
          if (typeof data.error?.message !== 'string' || typeof data.error.code !== 'string')
            throw new Error('Invalid generation error');
          failure = new ApiError(502, { error: { ...data.error, retryable: false, details: {} } });
          terminal = true;
          break;
        default:
          throw new Error('Invalid generation event');
      }
      if (!accepted && event !== 'error') {
        accepted = true;
        onAccepted?.();
        assertApiConnection(revision, signal);
      }
      onEvent(frame);
    },
    signal,
  );
  assertApiConnection(revision, signal);
  if (failure) throw failure;
  if (!terminal) throw new Error('TyloInfer Server stream ended before response completion');
}
