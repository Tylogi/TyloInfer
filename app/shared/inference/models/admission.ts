import { ServerError } from '../errors.ts';
import { MAX_MEDIA_BYTES } from '../media/media.ts';
import { waitWithSignal } from '../wait.ts';

// Keep at most one native queue's worth of inputs per model, including
// callers waiting for a preparation slot. The byte budget spans all models.
export const maxInFlightRequests = 64;
const maxInputBytes = 2 * MAX_MEDIA_BYTES;

function inputBytes(value: unknown, depth = 0): number {
  if (depth > 128) throw new ServerError(400, 'invalid_input', 'Input nesting is too deep');
  if (typeof value === 'string') return Buffer.byteLength(value);
  if (ArrayBuffer.isView(value) || value instanceof ArrayBuffer) return value.byteLength;
  if (!value || typeof value !== 'object' || value instanceof AbortSignal) return 8;
  let size = 16;
  for (const key in value) {
    if (!Object.hasOwn(value, key)) continue;
    size +=
      Buffer.byteLength(key) + 8 + inputBytes((value as Record<string, unknown>)[key], depth + 1);
    if (size > maxInputBytes) break;
  }
  return size;
}

export class InputBudget {
  private used = 0;
  private reading = 0;

  // The model is not known until the JSON body has been parsed. Bound slow
  // readers across the service without counting active generation streams.
  reserveBody(bytes: number) {
    if (this.reading >= maxInFlightRequests)
      throw new ServerError(429, 'runtime_busy', 'Too many simultaneous input uploads');
    const release = this.reserve(bytes);
    this.reading++;
    let released = false;
    return () => {
      if (released) return;
      released = true;
      this.reading--;
      release();
    };
  }

  reserve(bytes: number) {
    if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > maxInputBytes)
      throw new ServerError(413, 'input_too_large', 'Input exceeds the preparation budget');
    if (this.used + bytes > maxInputBytes)
      throw new ServerError(429, 'runtime_busy', 'Too much input is already in flight');
    this.used += bytes;
    let released = false;
    return () => {
      if (released) return;
      released = true;
      this.used -= bytes;
    };
  }
}

export class PreparationQueue {
  private running = 0;
  private readonly waiting = new Set<() => void>();

  private async enter(signal: AbortSignal, capacity: number) {
    signal.throwIfAborted();
    if (this.running >= capacity) {
      const ready = Promise.withResolvers<void>();
      this.waiting.add(ready.resolve);
      try {
        await waitWithSignal(ready.promise, signal);
      } catch (error) {
        // A simultaneous release can hand the cancelled waiter a slot.
        if (!this.waiting.delete(ready.resolve)) this.leave();
        throw error;
      }
    } else this.running++;
    return () => this.leave();
  }

  private leave() {
    const next = this.waiting.values().next().value;
    if (next) {
      this.waiting.delete(next);
      next();
    } else this.running--;
  }

  request(budget: InputBudget, input: unknown, capacity: number, signal: AbortSignal) {
    const releaseInput = budget.reserve(inputBytes(input));
    let releaseMedia: (() => void) | undefined;
    let releaseSlot: (() => void) | undefined;
    const ready = () => {
      releaseSlot?.();
      releaseSlot = undefined;
    };
    return {
      enter: async () => {
        releaseSlot ??= await this.enter(signal, capacity);
        signal.throwIfAborted();
      },
      reserveMedia: (bytes: number) => {
        releaseMedia = budget.reserve(bytes);
      },
      ready,
      release() {
        ready();
        releaseMedia?.();
        releaseInput();
      },
    };
  }
}
