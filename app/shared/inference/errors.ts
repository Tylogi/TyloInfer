export class ServerError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = 'ServerError';
    this.status = status;
    this.code = code;
  }
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

// Diagnostics run on the worker's transport callbacks. A failed observer must
// never interrupt the stream or roll back a completed request.
export function guardObserver<Args extends unknown[]>(
  name: string,
  observer: (...args: Args) => unknown,
) {
  let warned = false;
  const report = () => {
    if (warned) return;
    warned = true;
    process.emitWarning(name + ' unavailable. Inference will continue.', {
      code: 'TYLOINFER_OBSERVER',
    });
  };
  return (...args: Args): void => {
    try {
      const result = observer(...args);
      if (result instanceof Promise) void result.catch(report);
    } catch {
      report();
    }
  };
}

export function storageFailure(error: unknown): ServerError | undefined {
  if (!(error instanceof Error)) return;
  const { code, errcode } = error as NodeJS.ErrnoException & { errcode?: number };
  // SQLite's extended result codes carry the primary code in the low byte.
  const sqlite = code === 'ERR_SQLITE_ERROR' && errcode !== undefined ? errcode & 0xff : 0;
  if (code === 'ENOSPC' || code === 'EDQUOT' || sqlite === 13)
    return new ServerError(
      507,
      'storage_full',
      'Storage is full. Free space and check the last saved turn before retrying.',
    );
  if (sqlite === 5 || sqlite === 6)
    return new ServerError(
      503,
      'storage_busy',
      'The database is busy. Check the last saved turn before retrying.',
    );
}
