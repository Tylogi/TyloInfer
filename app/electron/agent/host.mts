import { spawn } from 'node:child_process';
import { closeSync, mkdirSync, openSync } from 'node:fs';
import { delimiter, join } from 'node:path';
import { createInterface } from 'node:readline';

const prefix = 'tyloinfer-agent ready: ';

interface HostReady {
  url: URL;
  corePort: number | null;
}

export function readyMessage(line: string): HostReady | undefined {
  if (!line.startsWith(prefix)) return;
  let message: { url?: unknown; core_port?: unknown } | null;
  try { message = JSON.parse(line.slice(prefix.length)); } catch { return; }
  const announcement = message?.url;
  const corePort = message?.core_port ?? null;
  if (typeof announcement !== 'string' ||
      (corePort !== null && (typeof corePort !== 'number' || !Number.isInteger(corePort) || corePort < 1 || corePort > 65535))) return;
  if (announcement !== announcement.trim() || !/^http:\/\/127\.0\.0\.1:\d{1,5}\/\?[^\s#]+$/.test(announcement)) return;
  const url = URL.parse(announcement);
  if (url?.port && url.port !== '0' && url.searchParams.size === 1 && url.searchParams.get('token')) return { url, corePort };
}

export function startHost(runtime: string, home: string, workspace: string) {
  mkdirSync(home, { recursive: true });
  const windows = process.platform === 'win32';
  const env = Object.fromEntries(Object.entries(process.env)
    .filter(([key]) => !['PATH', 'NODE_PATH', 'NODE_OPTIONS', 'DSH_HOME'].includes(key.toUpperCase())));
  const inheritedPath = process.env.PATH;
  env.PATH = inheritedPath ? runtime + delimiter + inheritedPath : runtime;
  env.DSH_HOME = home;
  const diagnostics = openSync(join(home, 'agent-startup.log'), 'w', 0o600);
  let child;
  try {
    child = spawn(join(runtime, windows ? 'node.exe' : 'node'), [join(runtime, 'boot.mjs'), 'launch'], {
      cwd: workspace, env, windowsHide: true, stdio: ['pipe', 'pipe', diagnostics],
    });
  } finally {
    closeSync(diagnostics);
  }
  const stdin = child.stdin!;
  stdin.on('error', () => {});
  const lines = createInterface({ input: child.stdout! });
  const closed = new Promise<void>(resolve => child.once('close', () => resolve()));
  const ready = new Promise<HostReady>((resolve, reject) => {
    const timeout = setTimeout(() => finish(new Error('The bundled DSH did not become ready. Check the Agent profile or reinstall the app.')), 30_000);
    function finish(result: Error | HostReady) {
      clearTimeout(timeout);
      lines.off('line', onLine);
      if (result instanceof Error) reject(result);
      else resolve(result);
    }
    function onLine(line: string) {
      const launch = readyMessage(line);
      if (launch) finish(launch);
    }
    lines.on('line', onLine);
    child.once('error', () => finish(new Error('Could not start the bundled DSH.')));
    void closed.then(() => finish(new Error('The bundled DSH stopped before it became ready.')));
  });

  let stopping: Promise<void> | undefined;
  return {
    ready,
    stop() {
      stopping ??= (async () => {
        stdin.end();
        const kill = setTimeout(() => child.kill('SIGKILL'), 6_000);
        try {
          await closed;
        } finally {
          clearTimeout(kill);
        }
      })();
      return stopping;
    },
  };
}
