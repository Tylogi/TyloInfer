import { once } from "node:events";
import type { FastifyReply, FastifyRequest } from "fastify";

declare module "fastify" {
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
    this.url = new URL(request.url, "http://localhost");
    const controller = new AbortController();
    this.signal = controller.signal;
    reply.raw.once("close", () => {
      if (!reply.raw.writableFinished) controller.abort();
    });
  }

  private stream(): void {
    if (!this.reply.raw.headersSent)
      this.reply.raw.writeHead(200, {
        "content-type": "text/event-stream; charset=utf-8",
        "cache-control": "no-store",
        "x-accel-buffering": "no",
      });
  }

  async event(name: string, value: unknown, id?: string): Promise<void> {
    this.stream();
    await this.write(
      `${id === undefined ? "" : `id: ${id}\n`}event: ${name}\ndata: ${JSON.stringify(value)}\n\n`,
    );
  }

  async data(value: unknown): Promise<void> {
    this.stream();
    await this.write(
      `data: ${typeof value === "string" ? value : JSON.stringify(value)}\n\n`,
    );
  }

  private async write(value: string): Promise<void> {
    this.signal.throwIfAborted();
    if (!this.reply.raw.write(value))
      await once(this.reply.raw, "drain", { signal: this.signal });
  }
}
