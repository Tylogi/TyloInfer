import { readFileSync, writeFileSync } from 'node:fs';
import z from '@deepseek-ai/schemastery';
import { dataPaths } from '../../shared/inference/data-dir.ts';
import { InferenceService } from '../../shared/inference/service.ts';
import { EngineAdapter, PROVIDER, type GenerationDefaults } from './engine.ts';
import { createRpcHandler } from './rpc.ts';
import { PluginService } from './service.ts';
import { installLoopNotice } from './loop-notice.ts';

// Cordis declares FiberState.ACTIVE as a compile-time enum, not a JS export.
const ACTIVE_STATE = 2;
const manifest = JSON.parse(readFileSync(new URL('../../package.json', import.meta.url), 'utf8'));
const runtimeVersion = process.env.TYLOINFER_DSH_VERSION;
const dshVersion =
  typeof runtimeVersion === 'string' &&
  /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/.test(runtimeVersion)
    ? runtimeVersion
    : null;

interface HostConfig {
  connectionFile: string;
  requestTimeoutMs: number;
  maintenanceTimeoutMs: number;
  generation: { get(): Record<string, GenerationDefaults> };
}
export const name = 'tyloinfer-host';
export const inject = ['settings', 'webServer', 'connection', 'loader', 'llm'];
export const Config: z = z.object({
  generation: z
    .dict(
      z.object({
        reasoningEffort: z.string(),
        maxTokens: z.natural().min(1),
        temperature: z.number().min(0),
        topP: z.number().min(0).max(1),
        topK: z.natural(),
        presencePenalty: z.number(),
        frequencyPenalty: z.number(),
        repetitionPenalty: z.number().min(0),
        seed: z.natural(),
      }),
    )
    .default({})
    .volatile(),
  connectionFile: z.string().default(''),
  requestTimeoutMs: z.natural().min(1).max(300000).default(5000),
  maintenanceTimeoutMs: z.natural().min(1).max(300000).default(300000),
});

// shortcut: ctx is the official Cordis context; type it when Cordis becomes a direct dependency.
export async function apply(ctx: any, config: HostConfig) {
  const inference = await InferenceService.open({
    directory: process.env.TYLOINFER_DATA_DIR || dataPaths().cliDir,
    executable: process.env.TYLOINFER_RUNTIME,
  });
  const service = new PluginService(inference);
  try {
    await service.start();
  } catch (error) {
    await inference.close();
    throw error;
  }
  ctx.effect(() => () => service.close().finally(() => inference.close()));
  const takeNotice = installLoopNotice(ctx);
  const adapter = new EngineAdapter(
    inference.models,
    async (ref, signal) => {
      const attachments = ctx.get('attachments');
      if (!attachments) throw new Error('Image input requires the attachment service');
      return attachments.readImage(ref, signal);
    },
    (id) => config.generation.get()[id] ?? {},
    (id) => ctx.get('agents')?.get(id)?.whenIdle(),
    takeNotice,
  );
  ctx.llm.registerAdapter([PROVIDER], adapter);
  ctx.llm.registerConfigurableProviders([
    {
      provider: PROVIDER,
      displayName: adapter.providerInfo(PROVIDER).name,
      settingsNs: name,
      settingsPath: ['generation'],
    },
  ]);
  let catalog = '[]';
  const lifetime = new AbortController();
  let discoveryTimer: ReturnType<typeof setTimeout> | undefined;
  let discoveryRunning = false;
  let discoveryRequested = false;
  async function syncProviderModels() {
    const available = await adapter.listModels(PROVIDER);
    if (lifetime.signal.aborted) return;
    const next = JSON.stringify(available);
    if (next !== catalog) {
      catalog = next;
      ctx.emit('llm/models-updated', PROVIDER);
    }
    const defaults = ctx.get('agentDefaultModel');
    const selection = defaults?.currentSelection();
    if (available.length && selection?.provider === PROVIDER && !selection.model) {
      await defaults.saveSelection({ provider: PROVIDER, model: available[0]!.id });
    }
  }
  function scheduleDiscovery(delay = 0) {
    if (lifetime.signal.aborted) return;
    clearTimeout(discoveryTimer);
    discoveryTimer = setTimeout(() => void discover(), delay);
  }
  async function discover() {
    if (discoveryRunning) {
      discoveryRequested = true;
      return;
    }
    discoveryRunning = true;
    let nextDelay = 5000;
    try {
      await syncProviderModels();
    } catch {
      nextDelay = 15000;
    } finally {
      discoveryRunning = false;
      const delay = discoveryRequested ? 0 : nextDelay;
      discoveryRequested = false;
      scheduleDiscovery(delay);
    }
  }
  ctx.effect(() => () => {
    lifetime.abort();
    clearTimeout(discoveryTimer);
  });
  void ctx.loader
    .await()
    .then(() => {
      scheduleDiscovery();
    })
    .catch((error: Error) => ctx.logger.error(error));
  const status = async () => ({
    plugin: manifest.name,
    version: manifest.version,
    dsh_compatibility: manifest.engines.dsh,
    dsh_version: dshVersion,
    core: { connected: true, reason: null },
    provider: PROVIDER,
    configured_models: (await inference.models.list()).length,
    settings_namespaces: ctx.settings.describe({ redactSecrets: true }).map((row: any) => row.ns),
    entries: [...ctx.loader.entries()].map((entry: any) => ({
      id: entry.options.id,
      active: entry.fiber?.state === ACTIVE_STATE,
    })),
  });
  const invoke = createRpcHandler(
    inference,
    manifest.version,
    config.requestTimeoutMs,
    config.maintenanceTimeoutMs,
    service,
  );
  ctx.effect(() =>
    ctx.connection.rpc.handle(
      '/tyloinfer',
      async (endpoint: string, payload: any, signal: AbortSignal, peer: any) => {
        const result = await invoke(endpoint, payload, signal, peer);
        if (!result.ok) return result;
        if (
          endpoint.startsWith('models/') ||
          endpoint.startsWith('aliases/') ||
          endpoint.startsWith('nodes/')
        ) {
          scheduleDiscovery();
        }
        return result;
      },
    ),
  );
  ctx.effect(() =>
    ctx.webServer.register({
      kind: 'exact',
      path: '/tyloinfer/status',
      async handler(req: any, res: any) {
        if (req.method !== 'GET') {
          res.writeHead(405);
          res.end();
          return;
        }
        try {
          const value = await status();
          res.writeHead(200, { 'content-type': 'application/json', 'cache-control': 'no-store' });
          res.end(JSON.stringify(value));
        } catch {
          res.writeHead(503);
          res.end();
        }
      },
    }),
  );
  if (config.connectionFile) {
    let disposed = false;
    ctx.effect(() => () => {
      disposed = true;
    });
    void ctx.loader
      .await()
      .then(() => {
        if (disposed) return;
        const origin = ctx.webServer.getOrigin();
        const entries: { open: boolean; url: string }[] = [];
        ctx.emit(ctx.webServer, 'webserver/entry-url', origin, entries);
        const entry = entries.find((entry) => entry.open);
        if (!entry) throw new Error('The Web Host did not supply a browser entry URL.');
        writeFileSync(
          config.connectionFile,
          JSON.stringify({
            url: entry.url,
            origin,
            profile: ctx.get('profileContext')?.name ?? 'tyloinfer',
          }),
          { mode: 0o600 },
        );
      })
      .catch((error: any) =>
        ctx.logger.error('TyloInfer connection handoff failed: %s', error.name),
      );
  }
}
