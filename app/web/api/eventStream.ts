export async function readEventStream<T extends { event: string; data: unknown }>(
  response: Response,
  onEvent: (event: T) => void,
  signal?: AbortSignal,
): Promise<void> {
  if (!response.body || !response.headers.get('content-type')?.includes('text/event-stream')) {
    throw new Error('TyloInfer Server returned an invalid streaming response');
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let line = '';
  let event = '';
  let data: string[] = [];
  let afterCarriageReturn = false;
  let ended = false;
  const finishLine = () => {
    if (!line) {
      if (data.length) {
        const payload = data.join('\n');
        data = [];
        if (payload) {
          onEvent({ event: event || 'message', data: JSON.parse(payload) as unknown } as T);
          signal?.throwIfAborted();
        }
      }
      event = '';
    } else if (line === 'event' || line.startsWith('event:')) {
      event = line.slice(6).replace(/^ /, '');
    } else if (line === 'data' || line.startsWith('data:')) {
      const value = line === 'data' ? '' : line.slice(5);
      data.push(value.startsWith(' ') ? value.slice(1) : value);
    }
    line = '';
  };
  const consume = (text: string) => {
    for (const character of text) {
      if (afterCarriageReturn && character === '\n') {
        afterCarriageReturn = false;
        continue;
      }
      afterCarriageReturn = character === '\r';
      if (character === '\r' || character === '\n') finishLine();
      else line += character;
    }
  };
  const cancel = () => {
    void reader.cancel(signal?.reason).catch(() => undefined);
  };
  signal?.addEventListener('abort', cancel, { once: true });
  try {
    signal?.throwIfAborted();
    for (;;) {
      const { value, done } = await reader.read();
      signal?.throwIfAborted();
      consume(decoder.decode(value, { stream: !done }));
      if (done) {
        ended = true;
        break;
      }
    }
    if (data.length || line.startsWith('data:') || line === 'data') {
      throw new Error('TyloInfer Server stream ended with an incomplete event');
    }
  } finally {
    signal?.removeEventListener('abort', cancel);
    if (!ended) await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}
