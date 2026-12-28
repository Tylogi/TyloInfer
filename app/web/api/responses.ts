import type { SamplingParams, StreamRequest } from '@contracts/api';
import type { GenerationOptions } from '@contracts/api/protocol';
import { ApiError, apiConnectionRevision, assertApiConnection, requestResponse } from './client';
import { readEventStream } from './eventStream';
import { validateResponseFrame, type ResponseFrame } from './responseProtocol';
import { selectModel } from './state';
import { inputMessage } from './sessions';
import { record, text } from '@contracts/format/native';

function generationOptions(s: Partial<SamplingParams>): GenerationOptions {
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

export async function streamResponse(
  sessionId: string,
  body: StreamRequest,
  onFrame: (frame: ResponseFrame) => void,
  signal: AbortSignal,
  onAccepted?: () => void,
): Promise<void> {
  const revision = apiConnectionRevision();
  const model = await selectModel(body.model);
  assertApiConnection(revision, signal);
  const options = {
    ...generationOptions(body.sampling),
    systemPrompt: body.system_prompt ?? undefined,
    includeReasoningHistory: body.include_reasoning_history,
    tools: body.tools,
    toolChoice: body.tool_choice,
  };
  const response = await requestResponse(
    `/api/sessions/${encodeURIComponent(sessionId)}/generate`,
    {
      method: 'POST',
      headers: { Accept: 'text/event-stream' },
      body: JSON.stringify({
        requestId: body.request_id,
        expectedRevision: body.expected_revision,
        model: model.id,
        messages: body.input?.length ? [inputMessage(body.input_role ?? 'user', body.input)] : [],
        options,
        stream: true,
      }),
      signal,
    },
  );
  assertApiConnection(revision, signal);
  onAccepted?.();
  const stream: { error?: ApiError; terminal: boolean } = { terminal: false };
  let sequence = -1;
  let responseId: string | null = null;
  await readEventStream<unknown>(
    response,
    (value) => {
      const event = record(value),
        delta = record(event.delta);
      if (event.requestId !== undefined && event.requestId !== body.request_id)
        throw new Error('TyloInfer Server returned a different request');
      if (record(event.session).id !== undefined && record(event.session).id !== sessionId)
        throw new Error('TyloInfer Server returned a different session');
      if (
        record(event.request).requestId !== undefined &&
        record(event.request).requestId !== body.request_id
      )
        throw new Error('TyloInfer Server returned a different request');
      const frames: ResponseFrame['payload'][] = [];
      if (event.error) {
        const error = record(event.error);
        frames.push({
          type: 'error',
          error: {
            code: text(error.code, 'generation_failed'),
            message: text(error.message, 'Generation failed'),
            retryable: false,
            details: {},
          },
        });
      } else if (record(event.request).state) {
        const result = record(event.result),
          request = record(event.request);
        if (request.state === 'completed')
          frames.push({
            type: 'response.completed',
            response_id: body.request_id,
            finish_reason: text(result.finishReason, 'stop'),
          });
        else
          frames.push({
            type: 'response.interrupted',
            response_id: body.request_id,
            reason: String(request.state),
          });
      } else if (event.session && typeof record(event.session).revision === 'number') {
        frames.push({
          type: 'session.state',
          state: 'processing',
          revision: Number(record(event.session).revision),
        });
      }
      if (typeof delta.reasoning_content === 'string')
        frames.push({
          type: 'response.reasoning.delta',
          response_id: body.request_id,
          delta: delta.reasoning_content,
        });
      if (typeof delta.content === 'string')
        frames.push({
          type: 'response.text.delta',
          response_id: body.request_id,
          delta: delta.content,
        });
      if (Array.isArray(delta.tool_calls))
        for (const raw of delta.tool_calls) {
          const call = record(raw);
          frames.push({
            type: 'response.tool_call.delta',
            response_id: body.request_id,
            index: Number(call.index),
            arguments_delta: text(record(call.function).arguments),
          });
        }
      for (const payload of frames) {
        const frame = validateResponseFrame(
          {
            session_id: sessionId,
            sequence: sequence + 1,
            timestamp: new Date().toISOString(),
            payload,
          },
          sessionId,
        );
        if (frame.sequence !== sequence + 1)
          throw new Error('TyloInfer Server returned an out-of-order response event');
        sequence = frame.sequence;
        if ('response_id' in frame.payload) {
          if (responseId && responseId !== frame.payload.response_id)
            throw new Error('TyloInfer Server mixed response identifiers');
          responseId = frame.payload.response_id;
        }
        if (stream.terminal && frame.payload.type.startsWith('response.'))
          throw new Error('TyloInfer Server returned response data after completion');
        onFrame(frame);
        if (frame.payload.type === 'error') {
          stream.error = new ApiError(502, { error: frame.payload.error });
          stream.terminal = true;
        }
        if (
          frame.payload.type === 'response.completed' ||
          frame.payload.type === 'response.interrupted'
        )
          stream.terminal = true;
      }
    },
    signal,
  );
  if (stream.error) throw stream.error;
  if (!stream.terminal) throw new Error('TyloInfer Server stream ended before response completion');
}
