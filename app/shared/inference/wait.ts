// Stop waiting without cancelling work that may still have other consumers.
export async function waitWithSignal<T>(pending: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return pending;
  const cancelled = Promise.withResolvers<never>();
  const abort = () => {
    cancelled.reject(signal.reason);
  };
  signal.addEventListener('abort', abort, { once: true });
  try {
    if (signal.aborted) abort();
    return await Promise.race([pending, cancelled.promise]);
  } finally {
    signal.removeEventListener('abort', abort);
  }
}

// Readers cancel independently. Only the last one may stop the underlying operation.
export class SharedRead<T> {
  private readonly controller = new AbortController();
  private readonly value: Promise<T>;
  private readers = 0;
  private readonly discard: () => void;
  settled = false;

  constructor(read: (signal: AbortSignal) => Promise<T>, discard: () => void) {
    this.discard = discard;
    this.value = read(this.controller.signal);
    void this.value.then(
      () => {
        this.settled = true;
      },
      () => {
        this.settled = true;
        discard();
      },
    );
  }

  async wait(signal?: AbortSignal): Promise<T> {
    this.readers++;
    try {
      return await waitWithSignal(this.value, signal);
    } finally {
      if (!--this.readers && !this.settled && signal?.aborted) {
        this.discard();
        this.controller.abort(signal.reason);
      }
    }
  }
}

// Release parent listeners on completion instead of leaving composite signals
// attached to a model that can stay loaded for the lifetime of the service.
export class RequestLifetime {
  private readonly controller = new AbortController();
  readonly signal = this.controller.signal;
  private readonly sources: AbortSignal[] = [];
  private readonly forward = (event: Event) => this.abort((event.target as AbortSignal).reason);

  constructor(...sources: (AbortSignal | undefined)[]) {
    for (const source of sources) {
      if (!source) continue;
      if (source.aborted) {
        this.abort(source.reason);
        break;
      }
      source.addEventListener('abort', this.forward, { once: true });
      this.sources.push(source);
    }
  }

  abort(reason?: unknown): void {
    this[Symbol.dispose]();
    this.controller.abort(reason);
  }

  [Symbol.dispose](): void {
    for (const source of this.sources) source.removeEventListener('abort', this.forward);
    this.sources.length = 0;
  }
}
