import { once } from "node:events";
import type { IncomingMessage, ServerResponse } from "node:http";
import { ServerError } from "../../shared/inference/errors.ts";

export class HttpRequest {
  readonly request: IncomingMessage;
  readonly response: ServerResponse;
  readonly url: URL;
  readonly signal: AbortSignal;
  readonly #abort = new AbortController();

  constructor(request: IncomingMessage, response: ServerResponse) {
    this.request = request;
    this.response = response;
    this.url = new URL(request.url ?? "/", "http://localhost");
    this.signal = this.#abort.signal;
    request.once("aborted", () => this.#abort.abort());
    response.once("close", () => {
      if (!response.writableFinished) this.#abort.abort();
    });
  }

  async json(limit = 8 * 1024 * 1024): Promise<unknown> {
    if (
      !(this.request.headers["content-type"] ?? "")
        .split(";")[0]
        ?.trim()
        .endsWith("/json")
    )
      throw new ServerError(415, "content_type", "Use application/json");
    const chunks: Buffer[] = [];
    let size = 0;
    // Keep the request alive so the error handler can send a 413 response.
    for await (const raw of this.request.iterator({ destroyOnReturn: false })) {
      const chunk = Buffer.from(raw as Uint8Array);
      size += chunk.length;
      if (size > limit) {
        this.request.resume();
        throw new ServerError(
          413,
          "body_too_large",
          "Request body is too large",
        );
      }
      chunks.push(chunk);
    }
    try {
      return JSON.parse(Buffer.concat(chunks).toString("utf8"));
    } catch {
      throw new ServerError(
        400,
        "invalid_json",
        "Request body must contain valid JSON",
      );
    }
  }

  send(value: unknown, status = 200): void {
    if (this.response.destroyed) return;
    this.response.writeHead(status, {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
    });
    this.response.end(JSON.stringify(value));
  }

  stream(): void {
    if (!this.response.headersSent)
      this.response.writeHead(200, {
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

  async write(value: string | Uint8Array): Promise<void> {
    this.signal.throwIfAborted();
    if (!this.response.write(value))
      await once(this.response, "drain", { signal: this.signal });
  }
}
