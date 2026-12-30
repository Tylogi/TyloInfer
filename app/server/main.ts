import { parseArgs } from 'node:util';
import { resolve } from 'node:path';
import { dataPaths } from '../inference/data-dir.ts';
import { InferenceService } from '../inference/service.ts';
import { Sessions } from './sessions/sessions.ts';
import { DEFAULT_SERVER_PORT, LOOPBACK_HOST } from '../contracts/rules/network.ts';
import { Api } from './api/server.ts';

export async function main(args = process.argv.slice(2)) {
  const { values } = parseArgs({
    args,
    strict: true,
    options: {
      id: { type: 'string' },
      host: { type: 'string' },
      port: { type: 'string' },
      'data-dir': { type: 'string' },
      models: { type: 'string', multiple: true, default: [] },
      runtime: { type: 'string' },
      'runtime-argument': { type: 'string', multiple: true, default: [] },
      'max-models': { type: 'string', default: '1' },
      'max-requests': { type: 'string' },
      'memory-budget': { type: 'string' },
      'token-env': { type: 'string', default: 'TYLOINFER_TOKEN' },
      origin: { type: 'string', multiple: true, default: [] },
      web: { type: 'string' },
      'exit-on-stdin-close': { type: 'boolean', default: false },
      help: { type: 'boolean', short: 'h' },
    },
  });
  if (values.help) {
    process.stdout.write(
      'TyloInfer TS Server\n\nnode main.ts --models /models --runtime /path/to/tyloi-host\n\n--id UUID --host ADDRESS --port PORT --data-dir DIRECTORY --models DIRECTORY (repeatable)\n--runtime EXECUTABLE --runtime-argument ARGUMENT (repeatable)\n--max-models COUNT --max-requests COUNT --memory-budget BYTES\n--token-env NAME --origin URL (repeatable) --web DIRECTORY --exit-on-stdin-close\n\nThe TS Server uses a new database. Old private routes and data formats are not supported.\n',
    );
    return;
  }
  const directory = resolve(values['data-dir'] ?? dataPaths().cliDir);
  let inference: InferenceService | undefined;
  let api: Api | undefined;
  let closing: Promise<void> | undefined;
  const startup = new AbortController();
  const onSignal = () => {
    if (inference) void close();
    else startup.abort();
  };
  const close = () =>
    (closing ??= (async () => {
      process.off('SIGINT', onSignal);
      process.off('SIGTERM', onSignal);
      if (values['exit-on-stdin-close']) {
        process.stdin.off('end', onSignal);
        process.stdin.pause();
        process.stdin.destroy();
      }
      for (const resource of [api, inference]) {
        try {
          await resource?.close();
        } catch (error) {
          process.stderr.write(`Shutdown: ${String(error)}\n`);
        }
      }
    })());
  process.once('SIGINT', onSignal);
  process.once('SIGTERM', onSignal);
  if (values['exit-on-stdin-close']) {
    process.stdin.once('end', onSignal);
    process.stdin.resume();
  }
  try {
    inference = await InferenceService.open(
      {
        directory,
        roots: values.models,
        executable: values.runtime,
        runtimeArguments: values['runtime-argument'],
        maxInstances: Number(values['max-models']),
        maxRequests:
          values['max-requests'] === undefined ? undefined : Number(values['max-requests']),
        memoryBudgetBytes:
          values['memory-budget'] === undefined ? undefined : Number(values['memory-budget']),
      },
      startup.signal,
    );
    if (startup.signal.aborted) {
      await close();
      return;
    }
    const { database, models, media, downloads, voice, hardware, monitor, hub } = inference;
    const sessions = new Sessions(database, media);
    api = new Api({
      id: values.id,
      hostOverride: values.host,
      database,
      models,
      media,
      sessions,
      downloads,
      voice,
      hardware,
      monitor,
      hub,
      token: process.env[values['token-env']],
      origins: values.origin,
      webDirectory: values.web,
    });
    const listener = database.getSetting('listener', {
      host: LOOPBACK_HOST,
      port: DEFAULT_SERVER_PORT,
    });
    const address = await api.listen(
      values.host ?? listener.host,
      values.port === undefined ? listener.port : Number(values.port),
    );
    if (closing) {
      await closing;
      return;
    }
    process.stdout.write(`${JSON.stringify({ event: 'listening', server: api.id, ...address })}\n`);
  } catch (error) {
    const stopping = startup.signal.aborted || !!closing;
    await close();
    if (!stopping) throw error;
  }
}

if (import.meta.main === undefined)
  throw new Error(
    'This Node.js version lacks import.meta.main. Check engines.node in package.json.',
  );

if (import.meta.main)
  main().catch((error) => {
    process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
    process.exitCode = 1;
  });
