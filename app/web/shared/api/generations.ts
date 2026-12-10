import type { GenerationRequest } from '@shared/types/api';
import { apiUrl, authorizedHeaders, errorFromResponse } from './client';
import { readEventStream } from './eventStream';
import { validateGenerationFrame, type GenerationFrame } from './generationProtocol';

export async function streamGeneration(
  sessionId: string,
  body: GenerationRequest,
  onFrame: (frame: GenerationFrame) => void,
  signal: AbortSignal,
  onAccepted?: () => void,
): Promise<void> {
  const response = await fetch(apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}/generate`), {
    method: 'POST', headers: authorizedHeaders({ Accept: 'text/event-stream', 'Content-Type': 'application/json' }), body: JSON.stringify(body), signal,
  });
  if (!response.ok) throw await errorFromResponse(response);
  let terminal = false;
  let streamError: Error | undefined;
  let accepted = false;
  const consume = (value: unknown, eventName: string) => {
    if (terminal) throw new Error('Server returned generation data after completion');
    const frame = validateGenerationFrame(value, eventName, sessionId, body.requestId);
    if (frame.type === 'accepted' || frame.type === 'complete') {
      if (!accepted) { accepted = true; onAccepted?.(); }
    }
    if (frame.type === 'error') { streamError = new Error(frame.error.message); terminal = true; }
    if (frame.type === 'complete') terminal = true;
    onFrame(frame);
  };
  if (response.headers.get('content-type')?.includes('application/json')) consume(await response.json(), 'complete');
  else await readEventStream(response, consume, signal);
  if (streamError) throw streamError;
  if (!terminal) throw new Error('Server stream ended before generation completion');
}
