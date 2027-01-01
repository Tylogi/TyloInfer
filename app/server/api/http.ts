import { once } from 'node:events';
import type { FastifyReply, FastifyRequest } from 'fastify';

declare module 'fastify' {
  interface FastifyRequest {
    http: HttpRequest;
  }
}

export class HttpRequest {
  readonly request: FastifyRequest;
  readonly reply: FastifyReply;
  readonly url: URL;
  readonly signal: AbortSignal;

  constructor(request: FastifyRequest, reply: FastifyReply) {
    this.request = request;
    this.reply = reply;
    this.url = new URL(request.url, 'http://localhost');
    const controller = new AbortController();
    this.signal = controller.signal;
    reply.raw.once('close', () => {
      if (!reply.raw.writableFinished) controller.abort();
    });
  }

  private stream() {
    if (!this.reply.raw.headersSent)
      this.reply.raw.writeHead(200, {
        'content-type': 'text/event-stream; charset=utf-8',
        'cache-control': 'no-store',
        'x-accel-buffering': 'no',
      });
  }

  private encodeEvent(name: string, value: unknown, id?: string): string {
    return `${id === undefined ? '' : `id: ${id}\n`}event: ${name}\ndata: ${JSON.stringify(value)}\n\n`;
  }

  async event(name: string, value: unknown, id?: string, signal = this.signal): Promise<void> {
    await this.write(this.encodeEvent(name, value, id), signal);
  }

  endEvent(name: string | undefined, value: unknown): void {
    const response = this.reply.raw;
    // The consumer may never drain. Queue the terminal frame with the end marker.
    if (!response.destroyed && !response.writableEnded)
      response.end(name ? this.encodeEvent(name, value) : `data: ${JSON.stringify(value)}\n\n`);
  }

  async data(value: unknown, signal = this.signal): Promise<void> {
    await this.write(
      `data: ${typeof value === 'string' ? value : JSON.stringify(value)}\n\n`,
      signal,
    );
  }

  private async write(value: string, signal: AbortSignal): Promise<void> {
    signal.throwIfAborted();
    this.stream();
    if (this.reply.raw.write(value)) return;
    try {
      await once(this.reply.raw, 'drain', { signal });
    } catch (error) {
      signal.throwIfAborted();
      throw error;
    }
  }
}
