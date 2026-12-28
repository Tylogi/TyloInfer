import { setImmediate } from 'node:timers/promises';

// One pipe read can contain more events than a request queue. Let consumers
// run between batches while the stream itself provides bounded backpressure.
export async function readFrames(
  stream: AsyncIterable<unknown>,
  limit: () => number,
  receive: (line: Buffer) => void,
  batch = 32,
) {
  const parts: Buffer[] = [];
  let size = 0,
    frames = 0;
  for await (const chunk of stream) {
    if (!Buffer.isBuffer(chunk)) throw new Error('Runtime stream yielded non-binary data');
    let start = 0;
    while (start < chunk.length) {
      const end = chunk.indexOf(10, start);
      const bytes = chunk.subarray(start, end < 0 ? chunk.length : end);
      size += bytes.length;
      if (size > limit()) throw new Error('Runtime frame exceeds the size limit');
      if (end < 0) {
        parts.push(bytes);
        break;
      }
      receive(parts.length ? Buffer.concat([...parts, bytes], size) : bytes);
      parts.length = 0;
      size = 0;
      start = end + 1;
      if (++frames >= batch) {
        frames = 0;
        await setImmediate();
      }
    }
  }
}
