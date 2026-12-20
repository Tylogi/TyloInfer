// Stop waiting without cancelling work that may still have other consumers.
export async function waitWithSignal<T>(pending: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return pending;
  const cancelled = Promise.withResolvers<never>();
  const abort = () => { cancelled.reject(signal.reason); };
  signal.addEventListener('abort', abort, { once: true });
  try {
    if (signal.aborted) abort();
    return await Promise.race([pending, cancelled.promise]);
  } finally {
    signal.removeEventListener('abort', abort);
  }
}
