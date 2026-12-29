import { readFileSync, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import {
  initProfile,
  loadLayeredEnv,
  loadProfileDirectory,
  resolveProfileDir,
} from '@deepseek-ai/dsh-app-boot';
import { runProfile } from '@deepseek-ai/dsh/profile-boot';

const base = '@deepseek-ai/dsh-base';
const web = '@deepseek-ai/dsh-web-app';
const plugin = '@tyloinfer/dsh-plugin';
const privacyPatch = fileURLToPath(
  new URL(`./node_modules/${plugin}/privacy.patch.yml`, import.meta.url),
);
if (!statSync(privacyPatch).isFile()) throw new Error('Missing Agent privacy settings.');

// boot.mjs is staged as a standalone entry alongside the bundled packages.
function object(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function manifest(name: string) {
  const value: unknown = JSON.parse(
    readFileSync(new URL(`./node_modules/${name}/package.json`, import.meta.url), 'utf8'),
  );
  if (!object(value) || typeof value.version !== 'string' || !value.version)
    throw new Error(`Invalid package manifest: ${name}`);
  return { version: value.version, data: value };
}

function pluginManifest() {
  const {
    data: { engines, exports, dsh },
  } = manifest(plugin);
  if (
    !object(engines) ||
    typeof engines.dsh !== 'string' ||
    !object(exports) ||
    !object(exports['.']) ||
    typeof exports['.'].default !== 'string' ||
    typeof exports['./client'] !== 'string' ||
    !object(dsh) ||
    !object(dsh.bundle) ||
    typeof dsh.bundle.patch !== 'string'
  )
    throw new Error('Invalid TyloInfer plugin manifest.');
  return {
    engine: engines.dsh,
    files: [exports['.'].default, exports['./client'], dsh.bundle.patch],
  };
}

interface WebServer {
  getOrigin(): unknown;
}
interface WebEvents {
  emit(server: WebServer, event: 'webserver/entry-url', origin: string, entries: unknown[]): void;
}
function isWebServer(value: unknown): value is WebServer {
  return object(value) && typeof value.getOrigin === 'function';
}
function hasWebEvents(value: unknown): value is WebEvents {
  return object(value) && typeof value.emit === 'function';
}

const dsh = manifest('@deepseek-ai/dsh');
const bundle = pluginManifest();
if (
  [
    manifest(base).version,
    manifest(web).version,
    manifest('@deepseek-ai/dsh-app-boot').version,
    bundle.engine,
  ].some((version) => version !== dsh.version)
) {
  throw new Error('The bundled DSH, Web and TyloInfer plugin versions are incompatible.');
}
for (const path of bundle.files) {
  if (!statSync(new URL(`./node_modules/${plugin}/${path}`, import.meta.url)).isFile())
    throw new Error('Incomplete TyloInfer plugin.');
}

// With no arguments the package builder checks the payload without creating user state.
if (process.argv[2] === 'launch') {
  if (!process.env.DSH_HOME) throw new Error('The Agent must have a dedicated DSH_HOME.');
  const name = 'tyloinfer-agent';
  const dir = resolveProfileDir(name);
  const bundles = [base, web, plugin];
  initProfile(dir, bundles);
  // User state lives outside the installation; the resolver must start at the app's dependency graph.
  const installAnchor = fileURLToPath(new URL('package.json', import.meta.url));
  const profile = loadProfileDirectory('dsh', dir, installAnchor);
  if (bundles.some((bundle) => !profile.layers.some((layer) => layer.packageName === bundle))) {
    throw new Error('The Agent profile is missing a bundled package.');
  }
  process.env.TYLOINFER_DSH_VERSION = dsh.version;
  process.env.DSH_TELEMETRY_DISABLED = '1';
  process.env.OTEL_SDK_DISABLED = 'true';

  // EOF works on Windows too and reaches the same graceful shutdown path as SIGTERM.
  process.stdin.once('end', () => {
    if (!process.emit('SIGTERM', 'SIGTERM')) process.exit(0);
  });
  process.stdin.resume();
  process.stdin.unref?.();
  const { ctx, shutdown } = await runProfile({
    environment: loadLayeredEnv('dsh'),
    profile: name,
    resolvedProfile: { profile, installAnchor },
    args: ['--host', '127.0.0.1', '--port', '0', '--no-open'],
    // DSH applies command-line overlays after home and profile settings on every reload.
    patchFiles: [privacyPatch],
  });
  // Cordis exposes ACTIVE as a compile-time enum, with value 2.
  const plugins = [...ctx.get('loader')!.entries()];
  const activeState: NonNullable<(typeof plugins)[number]['fiber']>['state'] = 2;
  const active = plugins.some(
    (entry) => entry.options.id === 'tyloinfer-host' && entry.fiber?.state === activeState,
  );
  if (!active) {
    process.stderr.write(
      'The TyloInfer engine plugin did not start. Check the data directory and the plugin errors above.\n',
    );
    await shutdown.shutdown(1);
    throw new Error('The TyloInfer engine plugin did not start.');
  }
  const events: unknown = ctx;
  const webServer: unknown = ctx.get('webServer');
  if (!isWebServer(webServer) || !hasWebEvents(events)) {
    await shutdown.shutdown(1);
    throw new Error('The Agent profile did not start the Web Host.');
  }
  const origin = webServer.getOrigin();
  if (typeof origin !== 'string') {
    await shutdown.shutdown(1);
    throw new Error('Invalid Web Host origin.');
  }
  const entries: unknown[] = [];
  events.emit(webServer, 'webserver/entry-url', origin, entries);
  const entry = entries.find((entry) => object(entry) && entry.open === true);
  if (!object(entry) || typeof entry.url !== 'string') {
    await shutdown.shutdown(1);
    throw new Error('The Web Host did not supply a browser entry URL.');
  }
  process.stdout.write(`tyloinfer-agent ready: ${JSON.stringify({ url: entry.url })}\n`);
}
