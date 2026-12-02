import { readFileSync, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { initProfile, loadLayeredEnv, loadProfileDirectory, resolveProfileDir } from '@deepseek-ai/dsh-app-boot';
import { runProfile } from '@deepseek-ai/dsh/profile-boot';

const base = '@deepseek-ai/dsh-base';
const web = '@deepseek-ai/dsh-web-app';
const plugin = '@tyloinfer/dsh-plugin';

interface PluginManifest {
  engines: { dsh: string };
  exports: { '.': { default: string }; './client': string };
  dsh: { bundle: { patch: string } };
}

type Entry = { open: boolean; url: string };
type WebServer = { getOrigin(): string };
interface WebProfile {
  get(name: 'webServer'): WebServer | undefined;
  get(name: 'settings'): {
    describe(options: { redactSecrets: boolean }): {
      ns: string;
      value?: { providers?: { tyloinfer?: { baseURL?: string } } };
    }[];
  } | undefined;
  emit(server: WebServer, event: 'webserver/entry-url', origin: string, entries: Entry[]): void;
}

function manifest<T = { version: string }>(name: string): T {
  return JSON.parse(readFileSync(new URL(`./node_modules/${name}/package.json`, import.meta.url), 'utf8')) as T;
}
const dsh = manifest('@deepseek-ai/dsh');
const bundle = manifest<PluginManifest>(plugin);
if ([manifest(base).version, manifest(web).version, manifest('@deepseek-ai/dsh-app-boot').version, bundle.engines.dsh].some(version => version !== dsh.version)) {
  throw new Error('The bundled DSH, Web and TyloInfer plugin versions are incompatible.');
}
for (const path of [bundle.exports['.'].default, bundle.exports['./client'], bundle.dsh.bundle.patch]) {
  if (!statSync(new URL(`./node_modules/${plugin}/${path}`, import.meta.url)).isFile()) throw new Error('Incomplete TyloInfer plugin.');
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
  if (bundles.some(bundle => !profile.layers.some(layer => layer.packageName === bundle))) {
    throw new Error('The Agent profile is missing a bundled package.');
  }
  process.env.TYLOINFER_DSH_VERSION = dsh.version;

  // EOF works on Windows too and reaches the same graceful shutdown path as SIGTERM.
  process.stdin.once('end', () => { if (!process.emit('SIGTERM', 'SIGTERM')) process.exit(0); });
  process.stdin.resume();
  process.stdin.unref?.();
  const { ctx, shutdown } = await runProfile({
    environment: loadLayeredEnv('dsh'),
    profile: name,
    resolvedProfile: { profile, installAnchor },
    args: ['--host', '127.0.0.1', '--port', '0', '--no-open'],
    patchFiles: [],
  });
  // The Web profile supplies these services dynamically through its bundles.
  const webProfile = ctx as unknown as WebProfile;
  const webServer = webProfile.get('webServer');
  if (!webServer) {
    await shutdown.shutdown(1);
    throw new Error('The Agent profile did not start the Web Host.');
  }
  const entries: Entry[] = [];
  webProfile.emit(webServer, 'webserver/entry-url', webServer.getOrigin(), entries);
  const entry = entries.find(entry => entry.open);
  if (!entry) {
    await shutdown.shutdown(1);
    throw new Error('The Web Host did not supply a browser entry URL.');
  }
  const provider = webProfile.get('settings')?.describe({ redactSecrets: true }).find(row => row.ns === 'llm-pi-ai')?.value?.providers?.tyloinfer;
  const port = Number(/^http:\/\/(?:127\.0\.0\.1|localhost):([1-9]\d{0,4})(?:\/v1)?\/?$/.exec(provider?.baseURL ?? '')?.[1]);
  process.stdout.write(`tyloinfer-agent ready: ${JSON.stringify({
    url: entry.url,
    core_port: port <= 65535 ? port : null,
  })}\n`);
}
