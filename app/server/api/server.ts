import manifest from "#manifest" with { type: "json" };
import {
  createServer,
  type Server as HttpServer,
  type IncomingMessage,
  type ServerResponse,
} from "node:http";
import { randomUUID } from "node:crypto";
import { createReadStream } from "node:fs";
import { stat, realpath } from "node:fs/promises";
import { resolve, sep, extname, dirname } from "node:path";
import { pipeline } from "node:stream/promises";
import { WebSocketServer, WebSocket } from "ws";
import type { Duplex } from "node:stream";
import type { Database } from "../../shared/inference/db/database.ts";
import { ServerError } from "../../shared/inference/errors.ts";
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
import { Auth, type Scope } from "./auth.ts";
import { HttpRequest } from "./http.ts";
import { GenerationController } from "./generation.ts";
import { decision, integer, messages, object, string } from "./validation.ts";
import { Directories } from "../directories.ts";
import { ResourceMonitor } from "../monitor.ts";

export interface ApiOptions {
  id?: string;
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
  readonly #connections = new Set<AbortController>();
  readonly #webSockets = new WebSocketServer({
    noServer: true,
    maxPayload: 16 * 1024 * 1024,
    handleProtocols: (protocols) =>
      protocols.has("tyloinfer") ? "tyloinfer" : false,
  });
  readonly #realtime = new Set<Promise<void>>();
  #server?: HttpServer;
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

  async listen(
    host: string,
    port: number,
    persist = false,
  ): Promise<{ host: string; port: number }> {
    if (!["127.0.0.1", "::1", "localhost"].includes(host) && !this.auth.enabled)
      throw new ServerError(
        400,
        "authentication_required",
        "A root token is required when listening outside loopback",
      );
    integer(port, "port", 0, 65535);
    const server = createServer(
      { maxHeaderSize: 16384, requestTimeout: 300000 },
      (request, response) => {
        void this.handle(request, response);
      },
    );
    server.on("upgrade", (request, socket, head) => {
      this.upgrade(request, socket, head);
    });
    server.on("clientError", (_error, socket) =>
      socket.end("HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n"),
    );
    await new Promise<void>((accept, reject) => {
      server.once("error", reject);
      server.listen(port, host, () => {
        server.off("error", reject);
        accept();
      });
    });
    const address = server.address();
    if (!address || typeof address === "string")
      throw new Error("Missing TCP listener address");
    try {
      if (persist)
        this.#options.database.setSetting("listener", {
          host,
          port: address.port,
        });
    } catch (error) {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      throw error;
    }
    const previous = this.#server;
    this.#server = server;
    this.#host = host;
    this.#port = address.port;
    previous?.close();
    return this.address;
  }

  async close(): Promise<void> {
    for (const controller of this.#connections) controller.abort();
    for (const socket of this.#webSockets.clients) socket.terminate();
    await Promise.allSettled(this.#realtime);
    const server = this.#server;
    this.#server = undefined;
    if (!server) return;
    await new Promise<void>((accept, reject) => {
      server.close((error) => (error ? reject(error) : accept()));
      server.closeAllConnections();
    });
  }

  private scope(request: IncomingMessage, scope: Scope): void {
    this.auth.require(request, scope);
  }

  private checkOrigin(request: IncomingMessage): string | undefined {
    const host = new URL(`http://${request.headers.host ?? ""}`).hostname;
    if (
      ["127.0.0.1", "::1", "localhost"].includes(this.#host) &&
      !["127.0.0.1", "localhost", "[::1]"].includes(host)
    )
      throw new ServerError(
        403,
        "host_denied",
        "The local Server requires a loopback Host header",
      );
    const origin = request.headers.origin;
    if (
      origin &&
      new URL(origin).host !== request.headers.host &&
      !(this.#options.origins ?? []).includes(origin)
    )
      throw new ServerError(
        403,
        "origin_denied",
        "This browser origin is not allowed",
      );
    return origin;
  }

  private upgrade(
    request: IncomingMessage,
    socket: Duplex,
    head: Buffer,
  ): void {
    try {
      const url = new URL(request.url ?? "/", "http://localhost");
      const match = /^\/api\/models\/([^/]+)\/realtime$/.exec(url.pathname);
      if (!match || url.search)
        throw new ServerError(404, "not_found", "Realtime route not found");
      this.checkOrigin(request);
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
      this.scope(request, "generate");
      this.#webSockets.handleUpgrade(request, socket, head, (connection) => {
        const operation = this.realtime(
          connection,
          decodeURIComponent(match[1]!),
        );
        this.#realtime.add(operation);
        void operation
          .finally(() => this.#realtime.delete(operation))
          .catch(() => connection.terminate());
      });
    } catch (error) {
      const status = error instanceof ServerError ? error.status : 400;
      socket.end(
        `HTTP/1.1 ${status} Rejected\r\nConnection: close\r\nContent-Length: 0\r\n\r\n`,
      );
    }
  }

  private async realtime(socket: WebSocket, id: string): Promise<void> {
    let channel:
      | Awaited<ReturnType<Awaited<ReturnType<Models["get"]>>["realtime"]>>
      | undefined;
    let received = Promise.resolve();
    let queued = 0;
    let closed = false;
    const ready = this.#options.models
      .get(id)
      .then((model) => model.realtime())
      .then((value) => {
        channel = value;
        return value;
      });
    socket.once("close", () => {
      closed = true;
      void ready.then((value) => value.close()).catch(() => {});
    });
    socket.on("error", () => {
      socket.terminate();
    });
    socket.on("message", (data, binary) => {
      if (binary || ++queued > 64) {
        socket.close(1009, "Use bounded JSON audio frames");
        return;
      }
      received = received
        .then(async () => {
          try {
            const value = object(JSON.parse(data.toString()));
            if (!closed) await (await ready).send(value);
          } finally {
            queued--;
          }
        })
        .catch(() => {
          socket.close(1008, "Invalid realtime input");
        });
    });
    try {
      channel = await ready;
      if (closed) return;
      for await (const event of channel.events()) {
        if (closed) break;
        if (socket.bufferedAmount > 8 * 1024 * 1024)
          throw new ServerError(
            429,
            "slow_client",
            "Realtime client is not consuming output",
          );
        await new Promise<void>((resolve, reject) =>
          socket.send(JSON.stringify(event), (error) =>
            error ? reject(error) : resolve(),
          ),
        );
      }
      socket.close(1000);
    } catch (error) {
      if (socket.readyState === WebSocket.OPEN) {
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

  private async handle(
    request: IncomingMessage,
    response: ServerResponse,
  ): Promise<void> {
    let http: HttpRequest;
    try {
      http = new HttpRequest(request, response);
    } catch {
      response.writeHead(400, { "content-type": "application/json" });
      response.end(
        JSON.stringify({
          error: { code: "invalid_url", message: "Invalid request URL" },
        }),
      );
      return;
    }
    const connection = new AbortController();
    const close = () => response.destroy();
    connection.signal.addEventListener("abort", close, { once: true });
    this.#connections.add(connection);
    response.setHeader("x-content-type-options", "nosniff");
    response.setHeader("x-tyloinfer-server", this.id);
    try {
      const origin = this.checkOrigin(request);
      if (origin) {
        response.setHeader("access-control-allow-origin", origin);
        response.setHeader("vary", "origin");
      }
      if (request.method === "OPTIONS") {
        response.writeHead(204, {
          "access-control-allow-methods":
            "GET, POST, PUT, PATCH, DELETE, OPTIONS",
          "access-control-allow-headers":
            "authorization, content-type, x-file-name, x-tyloinfer-server, x-tyloinfer-session-id, last-event-id, x-api-key, anthropic-version",
        });
        response.end();
        return;
      }
      if (
        request.headers["x-tyloinfer-server"] &&
        request.headers["x-tyloinfer-server"] !== this.id
      )
        throw new ServerError(
          409,
          "server_changed",
          "The Server identity changed. Reconnect before sending another request.",
        );
      await this.route(http);
    } catch (error) {
      if (http.signal.aborted || response.destroyed) return;
      const known = error instanceof ServerError;
      const code = known ? error.code : "internal_error";
      const message = known
        ? error.message
        : "The request could not be completed";
      const status = known ? error.status : 500;
      const anthropic =
        http.url.pathname.startsWith("/v1/messages") ||
        (http.url.pathname.startsWith("/v1/models") &&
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
              ...(http.url.pathname.startsWith("/v1/")
                ? { type, param: null }
                : {}),
            },
          };
      if (!known)
        process.stderr.write(
          `${error instanceof Error ? error.stack : String(error)}\n`,
        );
      if (response.headersSent) {
        await http.event("error", payload).catch(() => {});
        response.end();
      } else http.send(payload, status);
    } finally {
      this.#connections.delete(connection);
      connection.signal.removeEventListener("abort", close);
    }
  }

  private async route(http: HttpRequest): Promise<void> {
    const { request } = http;
    const method = request.method ?? "GET";
    const path = http.url.pathname;
    const { models, sessions, media, downloads, hub, database } = this.#options;
    if (method === "GET" && path === "/health") {
      http.send({
        status: "ok",
        server: this.id,
        version: manifest.version,
        pid: process.pid,
      });
      return;
    }
    if (path === "/v1/chat/completions" && method === "POST") {
      this.scope(request, "generate");
      if (request.headers["x-tyloinfer-session-id"] !== undefined) this.scope(request, "sessions");
      await this.#generation.openai(http);
      return;
    }
    if (path === "/v1/messages" && method === "POST") {
      this.scope(request, "generate");
      await this.#generation.anthropic(http);
      return;
    }
    if (path === "/v1/models" && method === "GET") {
      this.scope(request, "models:read");
      let items = await models.list();
      if (
        request.headers["anthropic-version"] ||
        request.headers["x-api-key"]
      ) {
        const limit = integer(
          this.queryInt(http, "limit", 20),
          "limit",
          1,
          1000,
        );
        for (const key of ["after_id", "before_id"]) {
          const id = http.url.searchParams.get(key);
          if (!id) continue;
          const index = items.findIndex((item) => item.id === id);
          if (index < 0)
            throw new ServerError(400, "model_cursor", "Unknown model cursor");
          items =
            key === "after_id" ? items.slice(index + 1) : items.slice(0, index);
        }
        const data = items
          .slice(0, limit)
          .map((model) => ({
            id: model.id,
            type: "model",
            display_name: model.name,
            created_at: "1970-01-01T00:00:00Z",
          }));
        http.send({
          data,
          has_more: items.length > limit,
          first_id: data[0]?.id ?? null,
          last_id: data.at(-1)?.id ?? null,
        });
      } else
        http.send({
          object: "list",
          data: items.map((model) => ({
            id: model.id,
            object: "model",
            created: 0,
            owned_by: "tyloinfer",
          })),
        });
      return;
    }
    if (/^\/v1\/models\/[^/]+$/.test(path) && method === "GET") {
      this.scope(request, "models:read");
      const model = (
        await models.get(decodeURIComponent(path.slice("/v1/models/".length)))
      ).describe();
      http.send(
        request.headers["anthropic-version"] || request.headers["x-api-key"]
          ? {
              id: model.id,
              type: "model",
              display_name: model.name,
              created_at: "1970-01-01T00:00:00Z",
            }
          : {
              id: model.id,
              object: "model",
              created: 0,
              owned_by: "tyloinfer",
            },
      );
      return;
    }
    if (path === "/api/server" && method === "GET") {
      this.scope(request, "models:read");
      http.send({
        id: this.id,
        version: manifest.version,
        listener: this.address,
        authentication: this.auth.enabled,
        authenticationEnvironment: this.auth.environment,
      });
      return;
    }
    if (path === "/api/server/policy" && (method === "GET" || method === "PUT")) {
      this.scope(request, method === "GET" ? "models:read" : "admin");
      http.send(method === "GET" ? models.policy.snapshot() : await models.policy.configure(object(await http.json())));
      return;
    }
    if (path === "/api/directories" && method === "GET") {
      this.scope(request, "admin");
      http.send(await this.#directories.browse(http.url.searchParams.get("path") ?? undefined));
      return;
    }
    if (path === "/api/directories/open" && method === "POST") {
      this.scope(request, "admin");
      const body = object(await http.json(), ["path"]);
      http.send(await this.#directories.open(string(body.path, "path")));
      return;
    }
    if (path === "/api/server/authentication" && method === "PUT") {
      this.scope(request, "admin");
      const body = object(await http.json(), ["enabled"]);
      if (typeof body.enabled !== "boolean")
        throw new ServerError(
          400,
          "invalid_authentication",
          "enabled must be boolean",
        );
      if (
        !body.enabled &&
        !["127.0.0.1", "::1", "localhost"].includes(this.#host)
      )
        throw new ServerError(
          409,
          "authentication_required",
          "Authentication must remain enabled outside loopback",
        );
      http.send(this.auth.configure(body.enabled));
      return;
    }
    if (path === "/api/server/listener" && method === "PUT") {
      this.scope(request, "admin");
      const body = object(await http.json(), ["host", "port"]);
      const address = await this.listen(
        string(body.host, "host", 255),
        integer(body.port, "port", 1, 65535),
        true,
      );
      http.send(address);
      return;
    }
    if (path === "/api/keys") {
      this.scope(request, "admin");
      if (method === "GET") {
        http.send({ keys: this.auth.list() });
        return;
      }
      if (method === "POST") {
        const body = object(await http.json(), ["name", "scopes", "expiresAt"]);
        if (
          !Array.isArray(body.scopes) ||
          body.scopes.some((value) => typeof value !== "string")
        )
          throw new ServerError(
            400,
            "invalid_scopes",
            "scopes must be an array of strings",
          );
        http.send(
          this.auth.create(
            string(body.name, "name", 128),
            body.scopes as string[],
            body.expiresAt === undefined
              ? undefined
              : string(body.expiresAt, "expiresAt", 64),
          ),
          201,
        );
        return;
      }
    }
    const parts = path
      .split("/")
      .filter(Boolean)
      .map((value) => {
        try {
          return decodeURIComponent(value);
        } catch {
          throw new ServerError(400, "invalid_path", "Invalid URL path");
        }
      });
    if (parts[0] !== "api") {
      if (
        method === "GET" &&
        !path.startsWith("/v1/") &&
        (await this.static(http))
      )
        return;
      throw new ServerError(404, "not_found", "Route not found");
    }
    const resource = parts[1];
    const id = parts[2];
    const action = parts[3];
    if (
      parts.length > 4 &&
      !(resource === "models" && action === "cache" && parts.length === 5) &&
      !(
        resource === "sessions" &&
        action === "requests" &&
        (parts.length === 5 || (parts.length === 6 && parts[5] === "cancel"))
      ) &&
      !(resource === "hub" && parts.length === 5 && parts[4] === "readme")
    )
      throw new ServerError(404, "not_found", "Route not found");
    if (
      action &&
      ["aliases", "nodes", "profiles", "presets", "documents"].includes(
        resource ?? "",
      )
    )
      throw new ServerError(404, "not_found", "Route not found");
    if (resource === "optimizations" && !action) {
      this.scope(request, "admin");
      if (method === "GET") {
        http.send(id ? models.optimizations.status(id) :
          await models.optimizations.list(http.url.searchParams.get("refresh") === "true"));
        return;
      }
      if (id && method === "POST") {
        const body = object(await http.json(), ["version"]);
        http.send(models.optimizations.install(id, string(body.version, "version", 128)), 202);
        return;
      }
      if (id && method === "PUT") {
        const body = object(await http.json(), ["enabled"]);
        if (typeof body.enabled !== "boolean")
          throw new ServerError(400, "invalid_setting", "enabled must be boolean");
        http.send(models.optimizations.configure(id, body.enabled));
        return;
      }
    }
    if (resource === "hardware" && !id && method === "GET") {
      this.scope(request, "models:read");
      if (!this.#options.hardware)
        throw new ServerError(
          503,
          "hardware_unavailable",
          "Hardware probing is unavailable",
        );
      http.send(await this.#options.hardware());
      return;
    }
    if (resource === "voice" && !action) {
      this.scope(request, method === "GET" ? "models:read" : "downloads");
      if (!this.#options.voice)
        throw new ServerError(
          503,
          "voice_unavailable",
          "Voice installation is unavailable",
        );
      if (!id && method === "GET") {
        http.send(this.#options.voice.status());
        return;
      }
      if (id === "download" && method === "POST") {
        object(await http.json(), []);
        http.send(await this.#options.voice.download(), 202);
        return;
      }
    }
    if (
      resource === "keys" &&
      id &&
      parts.length === 3 &&
      method === "DELETE"
    ) {
      this.scope(request, "admin");
      this.auth.revoke(id);
      http.send({ deleted: id });
      return;
    }
    if (
      resource === "keys" &&
      id &&
      action === "rotate" &&
      parts.length === 4 &&
      method === "POST"
    ) {
      this.scope(request, "admin");
      http.send(this.auth.rotate(id));
      return;
    }
    if (resource === "models") {
      this.scope(
        request,
        method === "GET"
          ? "models:read"
          : action === "generate" || action === "decide"
            ? "generate"
            : "models:write",
      );
      if (!id && method === "GET") {
        http.send({
          models: await models.list({
            refresh: http.url.searchParams.get("refresh") === "true",
          }),
        });
        return;
      }
      if (!id && method === "POST") {
        const body = object(await http.json(), ["path"]);
        http.send(
          (await models.register(string(body.path, "path"))).describe(),
          201,
        );
        return;
      }
      if (id === "discover" && !action && method === "POST") {
        const body = object(await http.json(), ["directory"]);
        http.send({
          models: await models.discover(string(body.directory, "directory")),
        });
        return;
      }
      if (id === "configuration" && !action) {
        if (method === "GET") {
          http.send(models.configuration());
          return;
        }
        if (method === "PUT") {
          http.send(models.configure(object(await http.json())));
          return;
        }
      }
      if (id) {
        if (action === "generate" && method === "POST") {
          await this.#generation.generate(http, id);
          return;
        }
        const model = await models.get(id);
        if (!action && method === "GET") {
          http.send(model.describe());
          return;
        }
        if (action === "status" && method === "GET") {
          http.send(await model.status());
          return;
        }
        if (action === "load" && method === "POST") {
          const options = object(await http.json());
          await model.load(options as LoadOptions);
          http.send(model.describe());
          return;
        }
        if (action === "unload" && method === "POST") {
          const body = object(await http.json(), ["force"]);
          if (body.force !== undefined && typeof body.force !== "boolean")
            throw new ServerError(
              400,
              "invalid_force",
              "force must be boolean",
            );
          await model.unload({ force: body.force as boolean | undefined });
          http.send(model.describe());
          return;
        }
        if (action === "configuration" && method === "PUT") {
          http.send(
            await model.configure(object(await http.json()) as LoadOptions),
          );
          return;
        }
        if (action === "analysis" && method === "GET") {
          http.send(await model.analysis());
          return;
        }
        if (action === "load-plan" && method === "POST") {
          http.send(
            await model.loadPlan(object(await http.json()) as LoadOptions),
          );
          return;
        }
        if (action === "files" && method === "GET") {
          http.send({ files: await model.files() });
          return;
        }
        if (action === "directory" && method === "GET") {
          this.scope(request, "admin");
          const files = await model.files() as Array<{ path: string }>;
          if (!files[0]) throw new ServerError(404, "model_files_missing", "Model files are unavailable");
          http.send(await this.#directories.browse(dirname(files[0].path)));
          return;
        }
        if (action === "capabilities" && method === "GET") {
          http.send(await model.capabilities());
          return;
        }
        if (action === "logs" && method === "GET") {
          http.send({ logs: model.logs() });
          return;
        }
        if (action === "deletion" && method === "GET") {
          http.send(await model.deletion());
          return;
        }
        if (!action && method === "DELETE") {
          const body = object(await http.json(), ["token"]);
          await model.delete(string(body.token, "token"));
          http.send({ deleted: id });
          return;
        }
        if (action === "cache" && !parts[4] && method === "POST") {
          const body = object(await http.json(), ["action", "parameters"]);
          const operation = string(body.action, "action");
          if (!["clear", "trim", "budget", "refresh"].includes(operation))
            throw new ServerError(400, "cache_action", "Unknown cache action");
          http.send(
            await model.cache(
              operation as "clear" | "trim" | "budget" | "refresh",
              body.parameters === undefined ? {} : object(body.parameters),
            ),
          );
          return;
        }
        if (action === "cache" && parts[4] === "entries" && method === "GET") {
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
          http.send(await model.cacheEntries(query as CacheQuery));
          return;
        }
        if (
          action === "cache" &&
          parts[4] === "entries" &&
          method === "DELETE"
        ) {
          http.send(
            await model.purgeCache(
              http.url.searchParams.get("namespace") ?? undefined,
            ),
          );
          return;
        }
        if (action === "cache" && parts[4] === "text" && method === "GET") {
          http.send(
            await model.cacheText(
              string(http.url.searchParams.get("namespace"), "namespace"),
              string(http.url.searchParams.get("id"), "id"),
              this.queryInt(http, "offset", 0),
              this.queryInt(http, "limit", 1024),
            ),
          );
          return;
        }
        if (action === "decide" && method === "POST") {
          http.send(
            await model.decide(decision(await http.json(16 * 1024 * 1024)), {
              signal: http.signal,
            }),
          );
          return;
        }
      }
    }
    if (resource === "aliases") {
      this.scope(request, method === "GET" ? "models:read" : "models:write");
      if (!id && method === "GET") {
        http.send({ aliases: models.aliases() });
        return;
      }
      if (id && method === "PUT") {
        const body = object(await http.json(), ["model"]);
        await models.setAlias(id, string(body.model, "model"));
        http.send({ alias: id, model: body.model });
        return;
      }
      if (id && method === "DELETE") {
        models.removeAlias(id);
        http.send({ deleted: id });
        return;
      }
    }
    if (resource === "nodes") {
      this.scope(request, "admin");
      if (!id && method === "GET") {
        http.send({
          nodes: await models.listNodes(
            http.url.searchParams.get("refresh") === "true",
          ),
        });
        return;
      }
      if (method === "PUT" && id) {
        const body = object(await http.json(), [
          "name",
          "url",
          "enabled",
          "keyEnvironment",
          "models",
        ]);
        http.send(
          await models.saveNode({ ...body, id } as Parameters<
            Models["saveNode"]
          >[0]),
        );
        return;
      }
      if (method === "DELETE" && id) {
        await models.removeNode(id);
        http.send({ deleted: id });
        return;
      }
    }
    if (resource === "resources" && id === "monitor" && method === "GET") {
      this.scope(request, "models:read");
      http.send(await this.#monitor.sample());
      return;
    }
    if (resource === "resources" && !id && method === "GET") {
      this.scope(request, "models:read");
      http.send(models.resources());
      return;
    }
    if (resource === "metrics" && id === "summary" && method === "GET") {
      this.scope(request, "models:read");
      const since = http.url.searchParams.get("since") ?? (http.url.searchParams.get("scope") === "session" ? this.#startedAt : undefined);
      http.send({ ...models.metricTotals(since), sessionStartedAt: this.#startedAt });
      return;
    }
    if (resource === "metrics" && !id && method === "GET") {
      this.scope(request, "models:read");
      http.send({
        metrics: models.metrics(
          http.url.searchParams.get("model") ?? undefined,
          this.queryInt(http, "limit", 100),
        ),
      });
      return;
    }
    if (resource === "profiles") {
      this.scope(request, method === "GET" ? "models:read" : "models:write");
      if (!id && method === "GET") {
        http.send({ profiles: models.profiles() });
        return;
      }
      if ((!id && method === "POST") || (id && method === "PUT")) {
        const body = object(await http.json(), ["name", "modelId", "options"]);
        const profileId = await models.saveProfile({
          id,
          name: string(body.name, "name"),
          modelId: string(body.modelId, "modelId"),
          options: object(body.options) as LoadOptions,
        });
        http.send({ id: profileId }, id ? 200 : 201);
        return;
      }
      if (id && method === "DELETE") {
        models.deleteProfile(id);
        http.send({ deleted: id });
        return;
      }
    }
    if (resource === "sessions") {
      this.scope(request, "sessions");
      if (!id && method === "GET") {
        http.send({
          sessions: sessions.list({
            limit: this.queryInt(http, "limit", 100),
            offset: this.queryInt(http, "offset", 0),
            archived: http.url.searchParams.get("archived") === "true",
          }),
        });
        return;
      }
      if (!id && method === "POST") {
        const body = object(await http.json(), ["title", "metadata"]);
        http.send(sessions.create(body).snapshot(), 201);
        return;
      }
      if (id === "import" && method === "POST") {
        http.send(
          (
            await sessions.import(
              (await http.json(768 * 1024 * 1024)) as SessionArchive,
            )
          ).snapshot(),
          201,
        );
        return;
      }
      if (id) {
        if (action === "generate" && method === "POST") {
          this.scope(request, "generate");
          await this.#generation.session(http, id);
          return;
        }
        const session = sessions.get(id);
        if (!action && method === "GET") {
          http.send(session.snapshot());
          return;
        }
        if (!action && method === "PATCH") {
          http.send(
            session.update(object(await http.json(), ["title", "metadata"])),
          );
          return;
        }
        if (!action && method === "DELETE") {
          const modelIds = session.requests().map((item) => item.model);
          session.delete();
          await this.closeContexts(modelIds, id);
          http.send({ deleted: id });
          return;
        }
        if (action === "messages" && method === "GET") {
          http.send({ messages: session.messages() });
          return;
        }
        if (action === "messages" && method === "POST") {
          const body = object(await http.json(), [
            "messages",
            "expectedRevision",
          ]);
          http.send(
            session.append(
              messages(body.messages),
              integer(body.expectedRevision, "expectedRevision"),
            ),
          );
          return;
        }
        if (action === "requests" && !parts[5] && method === "GET") {
          http.send(
            parts[4]
              ? session.request(parts[4])
              : { requests: session.requests() },
          );
          return;
        }
        if (
          action === "requests" &&
          parts[4] &&
          parts[5] === "cancel" &&
          method === "POST"
        ) {
          http.send(session.cancel(parts[4]));
          return;
        }
        if (action === "fork" && method === "POST") {
          const body = object(await http.json(), [
            "messageId",
            "title",
            "expectedRevision",
          ]);
          http.send(
            session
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
              .snapshot(),
            201,
          );
          return;
        }
        if (action === "rewind" && method === "POST") {
          const body = object(await http.json(), [
            "messageId",
            "expectedRevision",
          ]);
          const modelIds = session.requests().map((item) => item.model);
          const snapshot = session.rewind(
            body.messageId === null
              ? null
              : string(body.messageId, "messageId"),
            integer(body.expectedRevision, "expectedRevision"),
          );
          await this.closeContexts(modelIds, id);
          http.send(snapshot);
          return;
        }
        if (action === "archive" && method === "POST") {
          http.send(session.archive());
          return;
        }
        if (action === "export" && method === "GET") {
          http.send(await session.export());
          return;
        }
      }
    }
    if (resource === "presets") {
      this.scope(request, "sessions");
      if (!id && method === "GET") {
        http.send({ presets: sessions.presets.list() });
        return;
      }
      if (!id && method === "POST") {
        http.send(
          sessions.presets.create(
            object(await http.json()) as Parameters<
              typeof sessions.presets.create
            >[0],
          ),
          201,
        );
        return;
      }
      if (id && method === "PUT") {
        const body = object(await http.json(), [
          "name",
          "model",
          "systemPrompt",
          "options",
          "metadata",
        ]);
        http.send(
          sessions.presets.update(id, {
            ...body,
            name: string(body.name, "name"),
          }),
        );
        return;
      }
      if (id && method === "DELETE") {
        sessions.presets.delete(id);
        http.send({ deleted: id });
        return;
      }
    }
    if (resource === "media") {
      this.scope(request, "media");
      if (!id && method === "POST") {
        const name = request.headers["x-file-name"];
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
        http.send(
          await media.put(request, {
            name: filename,
            mimeType: (
              request.headers["content-type"] ?? "application/octet-stream"
            ).split(";")[0]!,
          }),
          201,
        );
        return;
      }
      if (id && (!action || action === "metadata") && method === "GET") {
        if (action === "metadata") {
          http.send(media.get(id));
          return;
        }
        const info = media.get(id);
        const handle = await media.open(id);
        http.response.writeHead(200, {
          "content-type": info.mimeType,
          "content-length": info.size,
          "content-disposition": `attachment; filename*=UTF-8''${encodeURIComponent(info.name)}`,
          "content-security-policy": "default-src 'none'; sandbox",
        });
        try {
          await pipeline(handle.createReadStream(), http.response, {
            signal: http.signal,
          });
        } finally {
          await handle.close();
        }
        return;
      }
    }
    if (resource === "documents") {
      this.scope(request, "media");
      if (!id && method === "POST") {
        const body = object(await http.json(), ["mediaId"]);
        http.send(
          await media.extractDocument(string(body.mediaId, "mediaId")),
          201,
        );
        return;
      }
      if (id && method === "GET") {
        http.send(media.documents.get(id));
        return;
      }
    }
    if (resource === "downloads") {
      this.scope(request, "downloads");
      if (!id && method === "GET") {
        http.send({
          downloads: downloads.list({
            limit: this.queryInt(http, "limit", 100),
            offset: this.queryInt(http, "offset", 0),
          }),
        });
        return;
      }
      if (!id && method === "POST") {
        http.send(
          downloads.create(await this.downloadInput(http)).snapshot(),
          202,
        );
        return;
      }
      if (id === "reuse" && !action && method === "POST") {
        http.send({
          files: await downloads.reuse(await this.downloadInput(http)),
        });
        return;
      }
      if (id === "storage" && !action && method === "PUT") {
        const body = object(await http.json(), ["evictPrefixCache"]);
        http.send({ directory: downloads.configureStorage(body.evictPrefixCache as boolean) });
        return;
      }
      if (id === "directory" && !action) {
        if (method === "GET") {
          http.send({ directory: downloads.directory() });
          return;
        }
        if (method === "PUT") {
          const body = object(await http.json(), ["path"]);
          await downloads.setDirectory(string(body.path, "path"));
          http.send({ directory: downloads.directory() });
          return;
        }
      }
      if (id) {
        const download = downloads.get(id);
        if (!action && method === "GET") {
          http.send(download.snapshot());
          return;
        }
        if (!action && method === "DELETE") {
          await downloads.remove(id);
          http.send({ deleted: id });
          return;
        }
        if (action === "cancel" && method === "POST") {
          http.send(await download.cancel());
          return;
        }
        if (action === "retry" && method === "POST") {
          http.send(await download.retry());
          return;
        }
        if (action === "events" && method === "GET") {
          const after = this.queryInt(
            http,
            "after",
            Number(request.headers["last-event-id"] ?? 0),
          );
          if (request.headers.accept?.includes("text/event-stream")) {
            for await (const event of download.watch(after, http.signal))
              await http.event("download", event, String(event.sequence));
            http.response.end();
          } else http.send({ events: download.events(after) });
          return;
        }
      }
    }
    if (resource === "hub") {
      this.scope(request, "downloads");
      if (id === "resolve" && !action && method === "POST") {
        const body = object(await http.json(), ["reference", "provider"]);
        http.send(
          hub.resolve(
            string(body.reference, "reference"),
            body.provider === undefined
              ? undefined
              : this.provider(body.provider),
          ),
        );
        return;
      }
      if (
        id === "official" &&
        method === "GET" &&
        (!action || action === "local")
      ) {
        http.send(
          action === "local"
            ? hub.officialLocal()
            : await hub.official(
                http.url.searchParams.get("refresh") === "true",
              ),
        );
        return;
      }
      if (id === "probe" && !action && method === "POST") {
        const body = object(await http.json(), [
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
        http.send({
          files: await hub.probe(
            this.provider(body.provider),
            string(body.repository, "repository"),
            body.revision === undefined
              ? undefined
              : string(body.revision, "revision"),
            body.paths as string[] | undefined,
          ),
        });
        return;
      }
      if (id === "speed" && !action && method === "POST") {
        const body = object(await http.json(), ["provider", "repository", "revision"]);
        http.send(await hub.measure(this.provider(body.provider), string(body.repository, "repository"),
          body.revision === undefined ? undefined : string(body.revision, "revision")));
        return;
      }
      if ((id === "huggingface" || id === "modelscope") && method === "GET") {
        if (action) {
          const revision = http.url.searchParams.get("revision") ?? undefined;
          if (parts[4] === "readme" && parts.length === 5)
            http.send({ text: await hub.readme(id, action, revision) });
          else if (parts.length === 4)
            http.send(await hub.get(id, action, revision));
          else throw new ServerError(404, "not_found", "Route not found");
        } else {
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
          http.send(
            await hub.search(id, http.url.searchParams.get("q") ?? "", {
              limit: this.queryInt(http, "limit", 20),
              cursor: http.url.searchParams.get("cursor") ?? undefined,
              format: format as "tq" | "gguf" | "hf" | "mlx" | undefined,
              sort: sort as "downloads" | "likes" | "updated" | undefined,
            }),
          );
        }
        return;
      }
    }
    throw new ServerError(404, "not_found", "Route not found");
  }

  private queryInt(http: HttpRequest, name: string, fallback: number): number {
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

  private async downloadInput(http: HttpRequest) {
    const body = object(await http.json(), [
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
  ): Promise<void> {
    const results = await Promise.allSettled(
      [...new Set(modelIds)].map(async (id) =>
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
    http.response.writeHead(200, {
      "content-type": mime[extname(file)] ?? "application/octet-stream",
      "content-security-policy":
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self' http: https: ws: wss:",
    });
    await pipeline(createReadStream(file), http.response, {
      signal: http.signal,
    });
    return true;
  }
}
