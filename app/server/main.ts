import { parseArgs } from "node:util";
import { resolve, join } from "node:path";
import { homedir } from "node:os";
import { Database } from "./db/database.ts";
import { DirectoryLock } from "./db/lock.ts";
import { Models } from "./models/models.ts";
import { Media } from "./media/media.ts";
import { Sessions } from "./sessions/sessions.ts";
import { Downloads } from "./models/downloads/index.ts";
import { Hub } from "./models/hub.ts";
import { Api } from "./api/server.ts";
import { ModelAdapter } from "./model-adapter.ts";
import { Voice } from "./voice.ts";

export async function main(args = process.argv.slice(2)): Promise<void> {
  const { values } = parseArgs({
    args,
    strict: true,
    options: {
      id: { type: "string" },
      host: { type: "string" },
      port: { type: "string" },
      "data-dir": { type: "string", default: join(homedir(), ".tyloinfer-ts") },
      models: { type: "string", multiple: true, default: [] },
      runtime: { type: "string" },
      "adapter-python": { type: "string" },
      "runtime-argument": { type: "string", multiple: true, default: [] },
      "max-models": { type: "string", default: "1" },
      "max-requests": { type: "string", default: "8" },
      "memory-budget": { type: "string" },
      "token-env": { type: "string", default: "TYLOINFER_TOKEN" },
      origin: { type: "string", multiple: true, default: [] },
      web: { type: "string" },
      "exit-on-stdin-close": { type: "boolean", default: false },
      help: { type: "boolean", short: "h" },
    },
  });
  if (values.help) {
    process.stdout.write(
      "TyloInfer TS Server\n\nnode main.ts --models /models --runtime /path/to/native-engine\n\n--id UUID --host ADDRESS --port PORT --data-dir DIRECTORY --models DIRECTORY (repeatable)\n--runtime EXECUTABLE --runtime-argument ARGUMENT (repeatable)\n--adapter-python EXECUTABLE\n--max-models COUNT --max-requests COUNT --memory-budget BYTES\n--token-env NAME --origin URL (repeatable) --web DIRECTORY --exit-on-stdin-close\n\nThe TS Server uses a new database. Old private routes and data formats are not supported.\n",
    );
    return;
  }
  const directory = resolve(values["data-dir"]);
  const lock = new DirectoryLock(directory);
  let database: Database | undefined;
  let models: Models | undefined;
  let downloads: Downloads | undefined;
  let api: Api | undefined;
  let closing: Promise<void> | undefined;
  const close = (): Promise<void> =>
    (closing ??= (async () => {
      if (values["exit-on-stdin-close"]) {
        process.stdin.pause();
        process.stdin.destroy();
      }
      const failures = await Promise.allSettled([
        api?.close(),
        models?.close(),
        downloads?.close(),
      ]);
      try {
        database?.close();
      } finally {
        lock.release();
      }
      for (const failure of failures)
        if (failure.status === "rejected")
          process.stderr.write(`Shutdown: ${String(failure.reason)}\n`);
    })());
  try {
    database = new Database(join(directory, "server.sqlite"));
    const media = new Media(database, join(directory, "media"));
    downloads = new Downloads(database, join(directory, "models"), {
      onComplete: async (path) => {
        if (models) await models.discover(path);
      },
    });
    const voice = new Voice(database, downloads);
    const adapter = new ModelAdapter(values["adapter-python"], () =>
      voice.assets(),
    );
    models = new Models(database, {
      roots: values.models.length ? values.models : [join(directory, "models")],
      executable: values.runtime,
      runtimeArguments: values["runtime-argument"],
      maxInstances: Number(values["max-models"]),
      maxRequests: Number(values["max-requests"]),
      memoryBudgetBytes:
        values["memory-budget"] === undefined
          ? undefined
          : Number(values["memory-budget"]),
      cacheDirectory: join(directory, "cache"),
      inputAdapter: adapter,
      hardware: () => adapter.hardware(),
      media,
    });
    const sessions = new Sessions(database, media);
    await downloads.start();
    api = new Api({
      id: values.id,
      database,
      models,
      media,
      sessions,
      downloads,
      voice,
      hardware: () => adapter.hardware(),
      hub: new Hub({ database }),
      token: process.env[values["token-env"]],
      origins: values.origin,
      webDirectory: values.web,
    });
    const listener = database.getSetting("listener", {
      host: "127.0.0.1",
      port: 11435,
    });
    const address = await api.listen(
      values.host ?? listener.host,
      values.port === undefined ? listener.port : Number(values.port),
    );
    process.stdout.write(
      `${JSON.stringify({ event: "listening", server: api.id, ...address })}\n`,
    );
    process.once("SIGINT", () => {
      void close();
    });
    process.once("SIGTERM", () => {
      void close();
    });
    if (values["exit-on-stdin-close"]) {
      process.stdin.resume();
      process.stdin.once("end", () => {
        void close();
      });
    }
  } catch (error) {
    await close();
    throw error;
  }
}

if (import.meta.main)
  main().catch((error) => {
    process.stderr.write(
      `${error instanceof Error ? error.message : String(error)}\n`,
    );
    process.exitCode = 1;
  });
