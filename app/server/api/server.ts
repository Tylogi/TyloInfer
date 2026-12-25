import { isLoopbackHost, normalizeHost } from "../../shared/net/listener.ts";
import manifest from "#manifest" with { type: "json" };
import Fastify, { type FastifyInstance, type FastifyReply, type FastifyRequest, type preParsingAsyncHookHandler } from "fastify";
import websocket, { type WebSocket } from "@fastify/websocket";
import { randomUUID } from "node:crypto";
import { createReadStream } from "node:fs";
import { stat, realpath } from "node:fs/promises";
import { resolve, sep, extname, dirname } from "node:path";
import { finished } from "node:stream/promises";
import { isIP, type Socket } from "node:net";
import type { Database } from "../../shared/inference/db/database.ts";
import { ServerError, storageFailure } from "../../shared/inference/errors.ts";
import type { Models } from "../../shared/inference/models/models.ts";
import type { LoadOptions } from "../../shared/inference/models/model.ts";
import type { Downloads } from "../../shared/inference/models/downloads/index.ts";
import type { Hub, HubProvider } from "../../shared/inference/models/hub.ts";
import type { Sessions } from "../sessions/sessions.ts";
import type { SessionArchive } from "../sessions/types.ts";
import type { Media } from "../../shared/inference/media/media.ts";
import type { Voice } from "../../shared/inference/voice.ts";
import type { Hardware } from "../../shared/inference/hardware.ts";
import type { CacheQuery } from "../../shared/inference/models/types.ts";
import { Auth } from "./auth.ts";
import { HttpRequest } from "./http.ts";
import { GenerationController, restoreToolInputs } from "./generation.ts";
import { integer, messages, object, string } from "./validation.ts";
import { Directories } from "../directories.ts";
import { ResourceMonitor } from "../monitor.ts";



function openAIModel(name: string) {
  return { id: name, object: "model", created: 0, owned_by: "tyloinfer" };
}

function anthropicModel(name: string) {
  return { id: name, type: "model", display_name: name, created_at: "1970-01-01T00:00:00Z" };
}

function listenerHost(host: string) {
  try { return normalizeHost(host); }
  catch { throw new ServerError(400, "invalid_host", "Expected an IP address or hostname"); }
}

type Id = { Params: { id: string } };
type RequestId = { Params: { id: string; requestId: string } };

declare module "fastify" {
  interface FastifyContextConfig {
    realtime?: boolean;
  }
}

export interface ApiOptions {
  id?: string;
  hostOverride?: string;
  database: Database;
  models: Models;
  sessions: Sessions;
  media: Media;
  downloads: Downloads;
  hub: Hub;
  token?: string;
  origins?: string[];
  webDirectory?: string;
  voice?: Voice;
  hardware?: () => Promise<Hardware>;
}

export class Api {
  readonly id: string;
  readonly auth: Auth;
  readonly #options: ApiOptions;
  readonly #generation: GenerationController;
  readonly #directories: Directories;
  readonly #monitor = new ResourceMonitor();
  readonly #startedAt = new Date().toISOString();
  readonly #connections = new Set<Socket>();
  readonly #inflight = new Set<Promise<unknown>>();
  readonly #retiring = new Set<Promise<void>>();
  #binding?: Promise<{ host: string; port: number }>;
  #closing?: Promise<void>;
  #server?: FastifyInstance;
  #host = "127.0.0.1";
  #port = 0;

  constructor(options: ApiOptions) {
    if (
      options.id &&
      !/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(
        options.id,
      )
    )
      throw new ServerError(
        400,
        "invalid_server_id",
        "Server ID must be a UUID",
      );
    this.id = options.id ?? randomUUID();
    this.#options = options;
    this.#directories = new Directories(() => options.models.options.roots);
    this.auth = new Auth(options.database, options.token);
    this.#generation = new GenerationController(
      options.models,
      options.sessions,
    );
  }

  get address(): { host: string; port: number } {
    return { host: this.#host, port: this.#port };
  }

  get configuredAddress() {
    return this.#options.database.getSetting("listener", this.address);
  }

  saveListener(input: unknown) {
    const body = object(input, ["host", "port"]);
    const saved = this.configuredAddress;
    if (body.port === undefined && body.host === undefined)
      throw new ServerError(400, "invalid_field", "Provide a host or port");
    const port = body.port === undefined ? saved.port : integer(body.port, "port", 1, 65535);
    const host = listenerHost(body.host === undefined ? saved.host : string(body.host, "host", 255));
    if (!isIP(host) && (!/[a-z]/i.test(host) || !host.replace(/\.$/, "").split(".").every(
      label => /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/i.test(label),
    ))) throw new ServerError(400, "invalid_host", "Expected an IP address or hostname");
    this.validateHost(host);
    this.#options.database.setSetting("listener", { host, port });
    return { host, port };
  }

  configureAuthentication(enabled: boolean, apiKey?: unknown) {
    if (!enabled && (this.#binding || !isLoopbackHost(this.#host) ||
        !isLoopbackHost(this.configuredAddress.host)))
      throw new ServerError(409, "authentication_required", "Authentication must remain enabled outside loopback");
    return this.auth.configure(enabled, apiKey);
  }

  async listen(
    host: string,
    port: number,
    persist = false,
  ) {
    if (this.#closing)
      throw new ServerError(503, "server_closing", "The server is shutting down");
    if (this.#binding)
      throw new ServerError(409, "listener_changing", "The listening address is already changing");
    host = listenerHost(host);
    if (this.#server && host === this.#host && port === this.#port) {
      if (persist) this.#options.database.setSetting("listener", this.address);
      return this.address;
    }
    this.#binding = this.bind(host, port, persist);
    try {
      return await this.#binding;
    } finally {
      this.#binding = undefined;
    }
  }

  private validateHost(host: string) {
    if (!isLoopbackHost(host) && !this.auth.enabled)
      throw new ServerError(
        400,
        "authentication_required",
        "A root token is required when listening outside loopback",
      );
  }

  private async bind(host: string, port: number, persist: boolean) {
    this.validateHost(host);
    integer(port, "port", 0, 65535);
    const server = Fastify({
      http: { maxHeaderSize: 16384 },
      requestTimeout: 300000,
      exposeHeadRoutes: false,
      bodyLimit: 8 * 1024 * 1024,
      routerOptions: { maxParamLength: 4096, ignoreTrailingSlash: true },
      frameworkErrors: (_error, request, reply) =>
        this.fail(new ServerError(400, "invalid_path", "Invalid URL path"), request, reply),
    });
    // Include sockets still reading headers and upgraded connections on old ports.
    server.server.on("connection", socket => {
      if (this.#closing) return socket.destroy();
      this.#connections.add(socket);
      socket.once("close", () => this.#connections.delete(socket));
    });
    await server.register(websocket, {
      options: {
        maxPayload: 16 * 1024 * 1024,
        handleProtocols: protocols => protocols.has("tyloinfer") ? "tyloinfer" : false,
      },
    });
    this.routes(server);
    try {
      await server.listen({ host, port });
      if (this.#closing)
        throw new ServerError(503, "server_closing", "The server is shutting down");
      const address = server.server.address();
      if (!address || typeof address === "string")
        throw new Error("Missing TCP listener address");
      if (persist)
        this.#options.database.setSetting("listener", {
          host,
          port: address.port,
        });
      this.#port = address.port;
    } catch (error) {
      await server.close();
      if ((error as NodeJS.ErrnoException).code === "EADDRINUSE")
        throw new ServerError(409, "listener_port_in_use", `The server port ${String(port)} is already in use. Close the other service or choose a different port.`);
      throw error;
    }
    const previous = this.#server;
    this.#server = server;
    this.#host = host;
    // The request changing the port can still be awaiting its response on the old listener.
    if (previous) {
      const closing = previous.close().catch(error => {
        process.stderr.write(`Listener shutdown: ${String(error)}\n`);
      }).finally(() => this.#retiring.delete(closing));
      this.#retiring.add(closing);
    }
    return this.address;
  }

  close() {
    return this.#closing ??= this.shutdown();
  }

  private async shutdown() {
    await this.#binding?.catch(() => {});
    const server = this.#server;
    this.#server = undefined;
    this.#options.sessions.close();
    for (const socket of this.#connections) socket.destroy();
    await Promise.all([...this.#retiring, server?.close()]);
    await Promise.allSettled(this.#inflight);
  }

  private track<T>(operation: Promise<T>) {
    this.#inflight.add(operation);
    return operation.finally(() => this.#inflight.delete(operation));
  }

  private checkOrigin(request: FastifyRequest) {
    const host = URL.parse(`http://${request.headers.host ?? ""}`)?.hostname ?? "";
    if (
      isLoopbackHost(this.#host) &&
      !isLoopbackHost(host)
    )
      throw new ServerError(
        403,
        "host_denied",
        "The local Server requires a loopback Host header",
      );
    const origin = request.headers.origin;
    if (
      origin &&
      URL.parse(origin)?.host !== request.headers.host &&
      !(this.#options.origins ?? []).includes(origin)
    )
      throw new ServerError(
        403,
        "origin_denied",
        "This browser origin is not allowed",
      );
    return origin;
  }

  private async handshake(request: FastifyRequest) {
    if (!request.ws || request.http.url.search)
      throw new ServerError(404, "not_found", "Realtime route not found");
    const protocols = (request.headers["sec-websocket-protocol"] ?? "")
      .split(",")
      .map((value) => value.trim());
    if (!protocols.includes("tyloinfer"))
      throw new ServerError(
        400,
        "realtime_protocol",
        "Use the tyloinfer WebSocket protocol",
      );
    const credential = protocols.find((protocol) =>
      protocol.startsWith("auth."),
    );
    if (credential)
      request.headers.authorization = `Bearer ${Buffer.from(credential.slice(5), "base64url").toString("utf8")}`;
  }

  private async realtime(socket: WebSocket, id: string): Promise<void> {
    let channel:
      | Awaited<ReturnType<Awaited<ReturnType<Models["get"]>>["realtime"]>>
      | undefined;
    let received = Promise.resolve();
    let queued = 0;
    const disconnect = new AbortController();
    const ready = this.#options.models
      .get(id, disconnect.signal)
      .then((model) => model.realtime(disconnect.signal))
      .then((value) => {
        channel = value;
        return value;
      });
    socket.once("close", () => {
      disconnect.abort();
    });
    socket.on("message", (data, binary) => {
      if (disconnect.signal.aborted) return;
      if (binary || ++queued > 64) {
        disconnect.abort();
        socket.close(1009, "Use bounded JSON audio frames");
        return;
      }
      received = received
        .then(async () => {
          try {
            if (disconnect.signal.aborted) return;
            const value = object(JSON.parse(data.toString()));
            const connection = await ready;
            if (!disconnect.signal.aborted) await connection.send(value);
          } finally {
            queued--;
          }
        })
        .catch(() => {
          disconnect.abort();
          socket.close(1008, "Invalid realtime input");
        });
    });
    try {
      channel = await ready;
      if (disconnect.signal.aborted) return;
      for await (const event of channel.events()) {
        if (disconnect.signal.aborted) break;
        if (socket.bufferedAmount > 8 * 1024 * 1024)
          throw new ServerError(
            429,
            "slow_client",
            "Realtime client is not consuming output",
          );
        await new Promise<void>((resolve, reject) => { socket.send(JSON.stringify(event), (error) =>
            error ? reject(error) : resolve(),
          ); },
        );
      }
      socket.close(1000);
    } catch (error) {
      if (socket.readyState === socket.OPEN) {
        socket.send(
          JSON.stringify({
            type: "error",
            error: {
              code:
                error instanceof ServerError ? error.code : "realtime_error",
              message:
                error instanceof ServerError
                  ? error.message
                  : "Realtime generation failed",
            },
          }),
        );
        socket.close(1011);
      }
    } finally {
      await received;
      await channel?.close().catch(() => {});
    }
  }

  private async begin(request: FastifyRequest, reply: FastifyReply) {
    try {
      request.http = new HttpRequest(request, reply);
    } catch {
      throw new ServerError(400, "invalid_url", "Invalid request URL");
    }
    if (request.ws && !request.routeOptions.config.realtime)
      throw new ServerError(404, "not_found", "Realtime route not found");
    reply.raw.setHeader("x-content-type-options", "nosniff");
    reply.raw.setHeader("x-tyloinfer-server", this.id);
    reply.raw.setHeader("cache-control", "no-store");
    const origin = this.checkOrigin(request);
    if (origin) {
      reply.raw.setHeader("access-control-allow-origin", origin);
      reply.raw.setHeader("vary", "origin");
    }
    if (request.method === "OPTIONS") return;
    if (
      request.headers["x-tyloinfer-server"] &&
      request.headers["x-tyloinfer-server"] !== this.id
    )
      throw new ServerError(
        409,
        "server_changed",
        "The Server identity changed. Reconnect before sending another request.",
      );
  }

  private async fail(error: unknown, request: FastifyRequest, reply: FastifyReply) {
    if (reply.raw.destroyed) return;
    if (error instanceof Error && "code" in error) {
      switch (error.code) {
        case "FST_ERR_CTP_BODY_TOO_LARGE":
          // Fastify closes the connection on parse errors. Discard in-flight bytes
          // first so an active upload can receive the 413 instead of a TCP reset.
          if (!request.raw.readableEnded && !request.raw.destroyed) {
            const drained = finished(request.raw, { cleanup: true, signal: AbortSignal.timeout(1500) });
            request.raw.resume();
            await drained.catch(() => {});
            if (reply.raw.destroyed) return;
          }
          error = new ServerError(413, "body_too_large", "Request body is too large");
          break;
        case "FST_ERR_CTP_INVALID_MEDIA_TYPE":
          error = new ServerError(415, "content_type", "Use application/json");
          break;
        case "FST_ERR_CTP_INVALID_JSON_BODY":
        case "FST_ERR_CTP_EMPTY_JSON_BODY":
        case "FST_ERR_CTP_INVALID_CONTENT_LENGTH":
          error = new ServerError(400, "invalid_json", "Request body must contain valid JSON");
      }
    }
    const known = error instanceof ServerError ? error : storageFailure(error);
    const code = known?.code ?? "internal_error";
    const message = known?.message ?? "The request could not be completed";
    const status = known?.status ?? 500;
    const anthropic =
      request.url.startsWith("/v1/messages") ||
      (request.url.startsWith("/v1/models") &&
        !!(
          request.headers["anthropic-version"] || request.headers["x-api-key"]
        ));
    const type =
      status === 401
        ? "authentication_error"
        : status === 403
          ? "permission_error"
          : status === 404
            ? "not_found_error"
            : status === 413
              ? "request_too_large"
              : status === 429
                ? "rate_limit_error"
                : status >= 500
                  ? "api_error"
                  : "invalid_request_error";
    const payload = anthropic
      ? { type: "error", error: { type, message } }
      : {
          error: {
            code,
            message,
            ...(request.url.startsWith("/v1/")
              ? { type, param: null }
              : {}),
          },
        };
    if (!known)
      process.stderr.write(
        `${error instanceof Error ? error.stack : String(error)}\n`,
      );
    if (reply.raw.headersSent) {
      request.http.endEvent("error", payload);
    } else reply.code(status).send(payload);
  }

  private routes(app: FastifyInstance): void {
    app.decorateRequest("http");
    app.removeAllContentTypeParsers();
    const parseJson = app.getDefaultJsonParser("error", "error");
    app.addContentTypeParser<string>(/^[^/;]+\/json(?:;|$)/i, { parseAs: "string" }, (request, body, done) => {
      // Studio also sends a JSON content type on bodyless actions such as cancel and delete.
      if (body.length === 0) done(null, undefined);
      else if (request.routeOptions.url === "/v1/messages") {
        parseJson(request, body, (error, value) => {
          if (!error) {
            try { restoreToolInputs(value, body); }
            catch { return done(new ServerError(400, "invalid_tool_arguments", "Invalid tool call history")); }
          }
          done(error, value);
        });
      } else parseJson(request, body, done);
    });
    app.addHook("onRequest", this.begin.bind(this));
    app.setErrorHandler(this.fail.bind(this));
    app.options("*", async (_request, reply) => {
      reply.code(204).headers({
        "access-control-allow-methods":
          "GET, POST, PUT, PATCH, DELETE, OPTIONS",
        "access-control-allow-headers":
          "authorization, content-type, x-file-name, x-tyloinfer-server, x-tyloinfer-session-id, x-tyloinfer-output-budget, last-event-id, x-api-key, anthropic-version",
      });
    });
    app.setNotFoundHandler(async ({ http, method }) => {
      if (method === "GET" && (await this.static(http))) return;
      throw new ServerError(404, "not_found", "Route not found");
    });

    app.get("/health", async () => ({
      status: "ok",
      server: this.id,
      version: manifest.version,
      pid: process.pid,
    }));
    this.serverRoutes(app);
    this.modelRoutes(app);
    app.register(async group => { this.sessionRoutes(group); });
    app.register(async group => { this.mediaRoutes(group); });
    app.register(async group => { this.downloadRoutes(group); });
  }

  readonly #admitBody: preParsingAsyncHookHandler = async (request, reply, payload) => {
    const limit = request.routeOptions.bodyLimit;
    const bytes = Number(request.headers["content-length"] ?? limit);
    // Fastify rejects oversized declared lengths before buffering the body.
    const finished = () => payload.destroyed || payload.readableEnded || reply.raw.destroyed || reply.raw.closed;
    if (bytes > limit || finished()) return payload;
    const release = this.#options.models.inputBudget.reserveBody(bytes);
    const done = () => {
      payload.off("end", done);
      payload.off("close", done);
      payload.off("error", done);
      reply.raw.off("close", done);
      release();
    };
    payload.once("end", done);
    payload.once("close", done);
    payload.once("error", done);
    reply.raw.once("close", done);
    if (finished()) done();
    return payload;
  };

  private modelRoutes(app: FastifyInstance): void {
    const { models } = this.#options;
    const read = { onRequest: this.auth.authorize("models:read") };
    const write = { onRequest: this.auth.authorize("models:write") };
    const generate = { onRequest: this.auth.authorize("generate"), preParsing: this.#admitBody };
    const decisions = { ...generate, bodyLimit: 16 * 1024 * 1024 };
    const admin = { onRequest: this.auth.authorize("admin") };
    const sessionAccess = this.auth.authorize("sessions");

    app.post("/v1/chat/completions", {
      preParsing: this.#admitBody,
      onRequest: [generate.onRequest, async request => {
        if (request.headers["x-tyloinfer-session-id"] !== undefined)
          await sessionAccess(request);
      }],
    }, ({ http }) => this.track(this.#generation.openai(http)));
    app.post("/v1/messages", generate, ({ http }) => this.track(this.#generation.anthropic(http)));
    for (const path of ["/v1/systemone", "/v1/decisions"])
      app.post(path, decisions, ({ http }) => this.track(this.#generation.decide(http)));
    app.get("/v1/models", read, async ({ http, headers }) => {
      let names = await models.listPublicNames(http.signal);
      if (headers["anthropic-version"] || headers["x-api-key"]) {
        const limit = integer(this.queryInt(http, "limit", 20), "limit", 1, 1000);
        for (const key of ["after_id", "before_id"]) {
          const id = http.url.searchParams.get(key);
          if (!id) continue;
          const index = names.indexOf(id);
          if (index < 0)
            throw new ServerError(400, "model_cursor", "Unknown or ambiguous model cursor");
          names = key === "after_id" ? names.slice(index + 1) : names.slice(0, index);
        }
        const backward = http.url.searchParams.get("before_id") && !http.url.searchParams.get("after_id");
        const data = (backward ? names.slice(-limit) : names.slice(0, limit)).map(anthropicModel);
        return {
          data,
          has_more: names.length > limit,
          first_id: data[0]?.id ?? null,
          last_id: data.at(-1)?.id ?? null,
        };
      }
      return { object: "list", data: names.map(openAIModel) };
    });
    app.get<{ Params: { "*": string } }>("/v1/models/*", read, async ({ params, headers, http }) => {
      const selector = params["*"];
      await models.get(selector, http.signal, "public");
      return headers["anthropic-version"] || headers["x-api-key"]
        ? anthropicModel(selector) : openAIModel(selector);
    });

    app.get("/api/models", read, async ({ http }) => {
      return {
        models: await models.list({
          refresh: http.url.searchParams.get("refresh") === "true",
          includeComponents: http.url.searchParams.get("components") === "true",
        }, http.signal),
      };
    });
    app.post("/api/models", write, async ({ body: input }, reply) => {
      const body = object(input, ["path", "name"]);
      reply.code(201);
      return (await models.register(string(body.path, "path"),
        body.name === undefined ? undefined : string(body.name, "name", 512))).describe();
    });
    app.post("/api/models/discover", write, async ({ body: input }) => {
      const body = object(input, ["directory"]);
      return {
        models: await models.discover(string(body.directory, "directory")),
      };
    });
    app.get("/api/models/configuration", read, async () => models.configuration());
    app.put("/api/models/configuration", write, async ({ body: input }) =>
      models.configure(object(input)));
    app.post<Id>("/api/models/:id/generate", generate, ({ http, params }) =>
      this.track(this.#generation.generate(http, params.id)));
    app.post<Id>("/api/models/:id/decide", decisions, ({ http, params }) =>
      this.track(this.#generation.decide(http, params.id)));
    app.get<Id>("/api/models/:id/realtime", {
      websocket: true,
      config: { realtime: true },
      onRequest: [this.handshake, generate.onRequest],
    }, (socket, { params }) => {
      return this.track(this.realtime(socket, params.id));
    });
    app.get<Id>("/api/models/:id", read, async ({ params: { id } }) => {
      const model = await models.get(id);
      return model.describe();
    });
    app.get<Id>("/api/models/:id/status", read, async ({ params: { id }, http }) => {
      const model = await models.get(id, http.signal);
      return this.track(model.status(http.signal));
    });
    app.post<Id>("/api/models/:id/load", write, async ({ params: { id }, body: input }) => {
      const model = await models.get(id);
      const options = object(input);
      await model.load(options as LoadOptions);
      return model.describe();
    });
    app.post<Id>("/api/models/:id/unload", write, async ({ params: { id }, body: input }) => {
      const model = await models.get(id);
      const body = object(input, ["force"]);
      if (body.force !== undefined && typeof body.force !== "boolean")
        throw new ServerError(
          400,
          "invalid_force",
          "force must be boolean",
        );
      await model.unload({ force: body.force as boolean | undefined });
      return model.describe();
    });
    app.put<Id>("/api/models/:id/configuration", write, async ({ params: { id }, body: input }) => {
      const model = await models.get(id);
      return model.configure(object(input) as LoadOptions);
    });
    app.get<Id>("/api/models/:id/analysis", read, async ({ params: { id }, http }) => {
      const model = await models.get(id, http.signal);
      return this.track(model.analysis(http.signal));
    });
    app.post<Id>("/api/models/:id/load-plan", write, async ({ params: { id }, body: input, http }) => {
      const model = await models.get(id, http.signal);
      return this.track(model.loadPlan(object(input) as LoadOptions, undefined, http.signal));
    });
    app.get<Id>("/api/models/:id/files", read, async ({ params: { id } }) => {
      const model = await models.get(id);
      return { files: await model.files() };
    });
    app.get<Id>("/api/models/:id/directory", admin, async ({ params: { id } }) => {
      const model = await models.get(id);
      const files = await model.files() as { path: string }[];
      if (!files[0]) throw new ServerError(404, "model_files_missing", "Model files are unavailable");
      return this.#directories.browse(dirname(files[0].path));
    });
    app.get<Id>("/api/models/:id/capabilities", read, async ({ params: { id }, http }) => {
      const model = await models.get(id, http.signal);
      return this.track(model.capabilities(http.signal));
    });
    app.get<Id>("/api/models/:id/logs", read, async ({ params: { id } }) => {
      const model = await models.get(id);
      return { logs: model.logs() };
    });
    app.get<Id>("/api/models/:id/deletion", read, async ({ params: { id } }) => {
      const model = await models.get(id);
      return model.deletion();
    });
    app.delete<Id>("/api/models/:id", write, async ({ params: { id }, body: input }) => {
      const model = await models.get(id);
      const body = object(input, ["token"]);
      await model.delete(string(body.token, "token"));
      return { deleted: id };
    });
    app.post<Id>("/api/models/:id/cache", write, async ({ params: { id }, body: input }) => {
      const model = await models.get(id);
      const body = object(input, ["action", "parameters"]);
      const operation = string(body.action, "action");
      if (!["clear", "trim", "budget", "refresh"].includes(operation))
        throw new ServerError(400, "cache_action", "Unknown cache action");
      return model.cache(
        operation as "clear" | "trim" | "budget" | "refresh",
        body.parameters === undefined ? {} : object(body.parameters),
      );
    });
    app.get<Id>("/api/models/:id/cache/entries", read, async ({ params: { id }, http }) => {
      const model = await models.get(id, http.signal);
      const query: Record<string, unknown> = Object.fromEntries(
        http.url.searchParams,
      );
      object(query, [
        "namespace",
        "offset",
        "limit",
        "query",
        "searchIn",
        "text",
        "chain",
        "sort",
      ]);
      for (const key of ["offset", "limit"])
        if (query[key] !== undefined)
          query[key] = this.queryInt(http, key, 0);
      return this.track(model.cacheEntries(query as CacheQuery, http.signal));
    });
    app.delete<Id>("/api/models/:id/cache/entries", write, async ({ params: { id }, http }) => {
      const model = await models.get(id);
      return model.purgeCache(
        http.url.searchParams.get("namespace") ?? undefined,
      );
    });
    app.get<Id>("/api/models/:id/cache/text", read, async ({ params: { id }, http }) => {
      const model = await models.get(id, http.signal);
      return this.track(model.cacheText(
        string(http.url.searchParams.get("namespace"), "namespace"),
        string(http.url.searchParams.get("id"), "id"),
        this.queryInt(http, "offset", 0),
        this.queryInt(http, "limit", 1024), http.signal,
      ));
    });

    app.get("/api/aliases", read, async () => ({ aliases: models.aliases() }));
    app.put<Id>("/api/aliases/:id", write, async ({ params: { id }, body: input }) => {
      const body = object(input, ["model"]);
      await models.setAlias(id, string(body.model, "model"));
      return { alias: id, model: body.model };
    });
    app.delete<Id>("/api/aliases/:id", write, async ({ params: { id } }) => {
      models.removeAlias(id);
      return { deleted: id };
    });
    app.get("/api/profiles", read, async () => ({ profiles: models.profiles() }));
    app.post("/api/profiles", write, async ({ body }, reply) => {
      reply.code(201);
      return this.saveProfile(body);
    });
    app.put<Id>("/api/profiles/:id", write, ({ body, params }) => this.saveProfile(body, params.id));
    app.delete<Id>("/api/profiles/:id", write, async ({ params: { id } }) => {
      models.deleteProfile(id);
      return { deleted: id };
    });
  }

  private serverRoutes(app: FastifyInstance): void {
    const { models } = this.#options;
    const read = { onRequest: this.auth.authorize("models:read") };
    const admin = { onRequest: this.auth.authorize("admin") };
    const downloadAccess = { onRequest: this.auth.authorize("downloads") };

    app.get("/api/server", read, async () => {
      const configured = this.configuredAddress;
      return {
        id: this.id,
        version: manifest.version,
        listener: this.address,
        configuredPort: configured.port,
        configuredHost: configured.host,
        hostOverride: this.#options.hostOverride,
        authentication: this.auth.enabled,
        authenticationEnvironment: this.auth.environment,
      };
    });
    app.get("/api/server/policy", read, async () => models.policy.snapshot());
    app.put("/api/server/policy", admin, ({ body }) =>
      this.track(models.policy.configure(object(body))));
    app.get("/api/directories", admin, async ({ http }) =>
      this.#directories.browse(http.url.searchParams.get("path") ?? undefined));
    app.post("/api/directories/open", admin, async ({ body: input }) => {
      const body = object(input, ["path"]);
      return this.#directories.open(string(body.path, "path"));
    });
    app.put("/api/server/authentication", admin, async ({ body: input }) => {
      const body = object(input, ["enabled", "apiKey"]);
      if (typeof body.enabled !== "boolean")
        throw new ServerError(
          400,
          "invalid_authentication",
          "enabled must be boolean",
        );
      return this.configureAuthentication(body.enabled, body.apiKey);
    });
    app.put("/api/server/listener", admin, ({ body }) => this.saveListener(body));
    app.get("/api/keys", admin, async () => ({ keys: this.auth.list() }));
    app.post("/api/keys", admin, async ({ body: input }, reply) => {
      const body = object(input, ["name", "scopes", "expiresAt"]);
      if (
        !Array.isArray(body.scopes) ||
        body.scopes.some((value) => typeof value !== "string")
      )
        throw new ServerError(
          400,
          "invalid_scopes",
          "scopes must be an array of strings",
        );
      reply.code(201);
      return this.auth.create(
        string(body.name, "name", 128),
        body.scopes as string[],
        body.expiresAt === undefined
          ? undefined
          : string(body.expiresAt, "expiresAt", 64),
      );
    });
    app.delete<Id>("/api/keys/:id", admin, async ({ params: { id } }) => {
      this.auth.revoke(id);
      return { deleted: id };
    });
    app.post<Id>("/api/keys/:id/rotate", admin, async ({ params: { id } }) => this.auth.rotate(id));

    app.get("/api/optimizations", admin, async ({ http }) =>
      models.optimizations.list(http.url.searchParams.get("refresh") === "true"));
    app.get<Id>("/api/optimizations/:id", admin, async ({ params: { id } }) =>
      models.optimizations.status(id));
    app.post<Id>("/api/optimizations/:id", admin, async ({ params: { id }, body: input }, reply) => {
      const body = object(input, ["version"]);
      reply.code(202);
      return models.optimizations.install(id, string(body.version, "version", 128));
    });
    app.put<Id>("/api/optimizations/:id", admin, async ({ params: { id }, body: input }) => {
      const body = object(input, ["enabled"]);
      if (typeof body.enabled !== "boolean")
        throw new ServerError(400, "invalid_setting", "enabled must be boolean");
      return models.optimizations.configure(id, body.enabled);
    });
    app.get("/api/hardware", read, async () => {
      if (!this.#options.hardware)
        throw new ServerError(
          503,
          "hardware_unavailable",
          "Hardware probing is unavailable",
        );
      return this.#options.hardware();
    });
    app.get("/api/voice", read, async () => this.voice.status());
    app.post("/api/voice/download", downloadAccess, async ({ body: input }, reply) => {
      object(input, []);
      reply.code(202);
      return this.voice.download();
    });

    app.get("/api/nodes", admin, async ({ http }) => {
      return {
        nodes: await models.listNodes(
          http.url.searchParams.get("refresh") === "true",
        ),
      };
    });
    app.put<Id>("/api/nodes/:id", admin, async ({ params: { id }, body: input }) => {
      const body = object(input, [
        "name",
        "url",
        "enabled",
        "keyEnvironment",
        "models",
      ]);
      return models.saveNode({ ...body, id } as Parameters<
        Models["saveNode"]
      >[0]);
    });
    app.delete<Id>("/api/nodes/:id", admin, async ({ params: { id } }) => {
      await models.removeNode(id);
      return { deleted: id };
    });
    app.get("/api/resources/monitor", read, async () => this.#monitor.sample());
    app.get("/api/resources", read, async () => models.resources());
    app.get("/api/metrics/summary", read, async ({ http }) => {
      const since = http.url.searchParams.get("since") ?? (http.url.searchParams.get("scope") === "session" ? this.#startedAt : undefined);
      return { ...models.metricTotals(since), sessionStartedAt: this.#startedAt };
    });
    app.get("/api/metrics", read, async ({ http }) => {
      return {
        metrics: models.metrics(
          http.url.searchParams.get("model") ?? undefined,
          this.queryInt(http, "limit", 100),
        ),
      };
    });
  }

  private sessionRoutes(app: FastifyInstance): void {
    const { sessions } = this.#options;
    app.addHook("onRequest", this.auth.authorize("sessions"));

    app.get("/api/sessions", async ({ http }) => {
      return {
        sessions: sessions.list({
          limit: this.queryInt(http, "limit", 100),
          offset: this.queryInt(http, "offset", 0),
          archived: http.url.searchParams.get("archived") === "true",
        }),
      };
    });
    app.post("/api/sessions", async ({ body: input }, reply) => {
      const body = object(input, ["title", "metadata"]);
      reply.code(201);
      return sessions.create(body).snapshot();
    });
    app.post("/api/sessions/import", { bodyLimit: 768 * 1024 * 1024 }, async ({ body, http }, reply) => {
      const session = await this.track(sessions.import(body as SessionArchive, http.signal));
      reply.code(201);
      return session.snapshot();
    });
    app.post<Id>("/api/sessions/:id/generate", {
      preParsing: this.#admitBody,
      onRequest: this.auth.authorize("generate"),
    }, ({ http, params }) => this.track(this.#generation.session(http, params.id)));
    app.get<Id>("/api/sessions/:id", async ({ params: { id } }) =>
      sessions.get(id).snapshot());
    app.patch<Id>("/api/sessions/:id", async ({ params: { id }, body: input }) =>
      sessions.get(id).update(object(input, ["title", "metadata"])));
    app.delete<Id>("/api/sessions/:id", async ({ params: { id } }) => {
      const session = sessions.get(id);
      const modelIds = session.contextModels();
      session.delete();
      await this.closeContexts(modelIds, id);
      return { deleted: id };
    });
    app.get<Id>("/api/sessions/:id/messages", async ({ params: { id } }) =>
      ({ messages: sessions.get(id).messages() }));
    app.post<Id>("/api/sessions/:id/messages", async ({ params: { id }, body: input }) => {
      const body = object(input, [
        "messages",
        "expectedRevision",
      ]);
      return sessions.get(id).append(
        messages(body.messages),
        integer(body.expectedRevision, "expectedRevision"),
      );
    });
    app.get<Id>("/api/sessions/:id/requests", async ({ params: { id } }) =>
      ({ requests: sessions.get(id).requests() }));
    app.post<Id>("/api/sessions/:id/fork", async ({ params: { id }, body: input }, reply) => {
      const session = sessions.get(id);
      const body = object(input, ["messageId", "title", "expectedRevision"]);
      reply.code(201);
      return session
        .fork(string(body.messageId, "messageId"), {
          title:
            body.title === undefined
              ? undefined
              : string(body.title, "title"),
          expectedRevision:
            body.expectedRevision === undefined
              ? undefined
              : integer(body.expectedRevision, "expectedRevision"),
        })
        .snapshot();
    });
    app.post<Id>("/api/sessions/:id/rewind", async ({ params: { id }, body: input }) => {
      const session = sessions.get(id);
      const body = object(input, [
        "messageId",
        "expectedRevision",
      ]);
      const modelIds = session.contextModels();
      const snapshot = session.rewind(
        body.messageId === null
          ? null
          : string(body.messageId, "messageId"),
        integer(body.expectedRevision, "expectedRevision"),
      );
      await this.closeContexts(modelIds, id);
      return snapshot;
    });
    app.post<Id>("/api/sessions/:id/archive", async ({ params: { id } }) =>
      sessions.get(id).archive());
    app.get<Id>("/api/sessions/:id/export", async ({ params: { id }, http }) =>
      this.track(sessions.get(id).export(http.signal)));
    app.get<RequestId>("/api/sessions/:id/requests/:requestId", async ({ params }) =>
      sessions.get(params.id).request(params.requestId));
    app.post<RequestId>("/api/sessions/:id/requests/:requestId/cancel", async ({ params }) =>
      sessions.get(params.id).cancel(params.requestId));
    app.get("/api/presets", async () => ({ presets: sessions.presets.list() }));
    app.post("/api/presets", async ({ body: input }, reply) => {
      reply.code(201);
      return sessions.presets.create(
        object(input) as Parameters<
          typeof sessions.presets.create
        >[0],
      );
    });
    app.put<Id>("/api/presets/:id", async ({ params: { id }, body: input }) => {
      const body = object(input, [
        "name",
        "model",
        "systemPrompt",
        "options",
        "metadata",
      ]);
      return sessions.presets.update(id, {
        ...body,
        name: string(body.name, "name"),
      });
    });
    app.delete<Id>("/api/presets/:id", async ({ params: { id } }) => {
      sessions.presets.delete(id);
      return { deleted: id };
    });
  }

  private mediaRoutes(app: FastifyInstance): void {
    const { media } = this.#options;
    app.addHook("onRequest", this.auth.authorize("media"));
    app.register(async uploads => {
      uploads.removeAllContentTypeParsers();
      uploads.addContentTypeParser("*", (_request, stream, done) => { done(null, stream); });
      uploads.post("/api/media", async ({ raw, headers, http }, reply) => {
        const name = headers["x-file-name"];
        let filename = "upload";
        try {
          if (typeof name === "string") filename = decodeURIComponent(name);
        } catch {
          throw new ServerError(
            400,
            "invalid_filename",
            "File name must be URL encoded",
          );
        }
        reply.code(201);
        return this.track(media.put(raw, {
          name: filename,
          mimeType: (headers["content-type"] ?? "application/octet-stream").split(";")[0]!,
        }, http.signal));
      });
    });
    app.get<Id>("/api/media/:id/metadata", async ({ params }) => media.get(params.id));
    app.get<Id>("/api/media/:id", async ({ params, http }, reply) => {
      const info = media.get(params.id);
      const handle = await this.track(media.open(params.id, http.signal));
      reply.headers({
        "content-type": info.mimeType,
        "content-length": info.size,
        "content-disposition": `attachment; filename*=UTF-8''${encodeURIComponent(info.name)}`,
        "content-security-policy": "default-src 'none'; sandbox",
      });
      return handle.createReadStream();
    });
    app.post("/api/documents", async ({ body: input, http }, reply) => {
      const body = object(input, ["mediaId"]);
      reply.code(201);
      return this.track(media.extractDocument(string(body.mediaId, "mediaId"), { signal: http.signal }));
    });
    app.get<Id>("/api/documents/:id", async ({ params: { id } }) =>
      media.documents.get(id));
  }

  private downloadRoutes(app: FastifyInstance): void {
    const { downloads, hub } = this.#options;
    app.addHook("onRequest", this.auth.authorize("downloads"));

    app.get("/api/downloads", async ({ http }) => {
      return {
        downloads: downloads.list({
          limit: this.queryInt(http, "limit", 100),
          offset: this.queryInt(http, "offset", 0),
        }),
      };
    });
    app.post("/api/downloads", async ({ body: input }, reply) => {
      reply.code(202);
      return downloads.create(await this.downloadInput(input)).snapshot();
    });
    app.post("/api/downloads/reuse", async ({ body: input }) => {
      return {
        files: await downloads.reuse(await this.downloadInput(input)),
      };
    });
    app.put("/api/downloads/storage", async ({ body: input }) => {
      const body = object(input, ["evictPrefixCache"]);
      return { directory: downloads.configureStorage(body.evictPrefixCache as boolean) };
    });
    app.get("/api/downloads/directory", async () =>
      ({ directory: downloads.directory() }));
    app.put("/api/downloads/directory", async ({ body: input }) => {
      const body = object(input, ["path"]);
      await downloads.setDirectory(string(body.path, "path"));
      return { directory: downloads.directory() };
    });
    app.get<Id>("/api/downloads/:id", async ({ params: { id } }) =>
      downloads.get(id).snapshot());
    app.delete<Id>("/api/downloads/:id", async ({ params: { id } }) => {
      downloads.remove(id);
      return { deleted: id };
    });
    app.post<Id>("/api/downloads/:id/cancel", async ({ params: { id } }) =>
      downloads.get(id).cancel());
    app.post<Id>("/api/downloads/:id/retry", async ({ params: { id } }) =>
      downloads.get(id).retry());
    app.get<Id>("/api/downloads/:id/events", async ({ params: { id }, http, headers }) => {
      const download = downloads.get(id);
      const after = this.queryInt(
        http,
        "after",
        Number(headers["last-event-id"] ?? 0),
      );
      if (headers.accept?.includes("text/event-stream")) {
        for await (const event of download.watch(after, http.signal))
          await http.event("download", event, String(event.sequence));
        http.reply.raw.end();
      } else return { events: download.events(after) };
    });

    app.post("/api/hub/resolve", async ({ body: input }) => {
      const body = object(input, ["reference", "provider"]);
      return hub.resolve(
        string(body.reference, "reference"),
        body.provider === undefined
          ? undefined
          : this.provider(body.provider),
      );
    });
    app.get("/api/hub/official", async ({ http }) =>
      hub.official(http.url.searchParams.get("refresh") === "true"));
    app.get("/api/hub/official/local", async () => hub.officialLocal());
    app.post("/api/hub/probe", async ({ body: input }) => {
      const body = object(input, [
        "provider",
        "repository",
        "revision",
        "paths",
      ]);
      if (
        body.paths !== undefined &&
        (!Array.isArray(body.paths) ||
          body.paths.length > 20 ||
          body.paths.some((value) => typeof value !== "string"))
      )
        throw new ServerError(
          400,
          "invalid_paths",
          "paths must contain at most 20 repository paths",
        );
      return {
        files: await hub.probe(
          this.provider(body.provider),
          string(body.repository, "repository"),
          body.revision === undefined
            ? undefined
            : string(body.revision, "revision"),
          body.paths as string[] | undefined,
        ),
      };
    });
    app.post("/api/hub/speed", async ({ body: input }) => {
      const body = object(input, ["provider", "repository", "revision"]);
      return hub.measure(
        this.provider(body.provider),
        string(body.repository, "repository"),
        body.revision === undefined ? undefined : string(body.revision, "revision"),
      );
    });
    for (const provider of ["huggingface", "modelscope"] as const) {
      app.get<Id>(`/api/hub/${provider}/:id/readme`, async ({ http, params }) => {
        const revision = http.url.searchParams.get("revision") ?? undefined;
        return { text: await hub.readme(provider, params.id, revision) };
      });
      app.get<Id>(`/api/hub/${provider}/:id`, async ({ http, params }) =>
        hub.get(provider, params.id, http.url.searchParams.get("revision") ?? undefined));
      app.get(`/api/hub/${provider}`, async ({ http }) => {
        const format = http.url.searchParams.get("format") ?? undefined;
        const sort = http.url.searchParams.get("sort") ?? undefined;
        if (
          (format && !["tq", "gguf", "hf", "mlx"].includes(format)) ||
          (sort && !["downloads", "likes", "updated"].includes(sort))
        )
          throw new ServerError(
            400,
            "invalid_filter",
            "Unknown model search filter",
          );
        return hub.search(provider, http.url.searchParams.get("q") ?? "", {
          limit: this.queryInt(http, "limit", 20),
          cursor: http.url.searchParams.get("cursor") ?? undefined,
          format: format as "tq" | "gguf" | "hf" | "mlx" | undefined,
          sort: sort as "downloads" | "likes" | "updated" | undefined,
        });
      });
    }
  }

  private get voice() {
    if (!this.#options.voice)
      throw new ServerError(
        503,
        "voice_unavailable",
        "Voice installation is unavailable",
      );
    return this.#options.voice;
  }

  private async saveProfile(value: unknown, id?: string) {
    const body = object(value, ["name", "modelId", "options"]);
    const profileId = await this.#options.models.saveProfile({
      id,
      name: string(body.name, "name"),
      modelId: string(body.modelId, "modelId"),
      options: object(body.options) as LoadOptions,
    });
    return { id: profileId };
  }

  private queryInt(http: HttpRequest, name: string, fallback: number) {
    return integer(
      http.url.searchParams.has(name)
        ? Number(http.url.searchParams.get(name))
        : fallback,
      name,
    );
  }
  private provider(value: unknown): HubProvider {
    if (value !== "huggingface" && value !== "modelscope")
      throw new ServerError(
        400,
        "invalid_provider",
        "Use huggingface or modelscope",
      );
    return value;
  }

  private async downloadInput(value: unknown) {
    const body = object(value, [
      "provider",
      "repository",
      "revision",
      "directory",
      "files",
    ]);
    const provider = this.provider(body.provider);
    const repository = string(body.repository, "repository");
    const revision =
      body.revision === undefined
        ? undefined
        : string(body.revision, "revision");
    return this.#options.hub.downloadInput({
      provider, repository, revision,
      directory: string(body.directory, "directory"),
      files: body.files as string[] | undefined,
    });
  }

  private async closeContexts(
    modelIds: string[],
    sessionId: string,
  ) {
    const results = await Promise.allSettled(
      modelIds.map(async (id) =>
        (await this.#options.models.get(id)).closeContext(sessionId),
      ),
    );
    for (const result of results)
      if (
        result.status === "rejected" &&
        !(result.reason instanceof ServerError && result.reason.status === 404)
      )
        process.stderr.write(
          "Model context cleanup failed after a committed session change\n",
        );
  }

  private async static(http: HttpRequest): Promise<boolean> {
    if (!this.#options.webDirectory) return false;
    const root = await realpath(this.#options.webDirectory);
    let pathname: string;
    try {
      pathname = decodeURIComponent(http.url.pathname);
    } catch {
      return false;
    }
    if (/^\/(api|v1)(\/|$)/.test(pathname)) return false;
    const candidate = resolve(root, `.${pathname}`);
    if (candidate !== root && !candidate.startsWith(root + sep)) return false;
    let file: string;
    try {
      file = await realpath(candidate);
      if (!(await stat(file)).isFile())
        file = await realpath(resolve(root, "index.html"));
    } catch {
      if (
        extname(pathname) ||
        !/^\/(?:inference|chat|models|runtime|resources|logs|versions|analysis|model-hub)(?:\/|$)/.test(
          pathname,
        )
      )
        return false;
      file = await realpath(resolve(root, "index.html"));
    }
    if (!file.startsWith(root + sep)) return false;
    const mime: Record<string, string> = {
      ".html": "text/html; charset=utf-8",
      ".js": "text/javascript",
      ".css": "text/css",
      ".svg": "image/svg+xml",
      ".png": "image/png",
      ".woff2": "font/woff2",
      ".json": "application/json",
    };
    http.reply.headers({
      "content-type": mime[extname(file)] ?? "application/octet-stream",
      "content-security-policy":
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self' http: https: ws: wss:",
    });
    await http.reply.send(createReadStream(file));
    return true;
  }
}
