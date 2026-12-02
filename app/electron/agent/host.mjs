import { spawn } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import { delimiter, join } from 'node:path';
import { createInterface } from 'node:readline';

const prefix = 'tyloinfer-agent ready: ';

export function readyUrl(line) {
  if (!line.startsWith(prefix)) return;
  const announcement = line.slice(prefix.length);
  if (announcement !== announcement.trim() || !/^http:\/\/127\.0\.0\.1:\d{1,5}\/\?[^\s#]+$/.test(announcement)) return;
  const url = URL.parse(announcement);
  if (url?.port && url.port !== '0' && url.searchParams.size === 1 && url.searchParams.get('token')) return url;
}

export function startHost(runtime, home, workspace) {
  mkdirSync(home, { recursive: true });
  const windows = process.platform === 'win32';
  const env = Object.fromEntries(Object.entries(process.env)
    .filter(([key]) => !['PATH', 'NODE_PATH', 'NODE_OPTIONS', 'DSH_HOME'].includes(key.toUpperCase())));
  const inheritedPath = process.env.PATH;
  env.PATH = inheritedPath ? runtime + delimiter + inheritedPath : runtime;
  env.DSH_HOME = home;
  const child = spawn(join(runtime, windows ? 'node.exe' : 'node'), [join(runtime, 'boot.mjs'), 'launch'], {
    cwd: workspace, env, windowsHide: true, stdio: ['pipe', 'pipe', 'ignore'],
  });
  child.stdin.on('error', () => {});
  const lines = createInterface({ input: child.stdout });
  const closed = new Promise(resolve => child.once('close', resolve));
  const ready = new Promise((resolve, reject) => {
    const timeout = setTimeout(() => finish(new Error('The bundled DSH did not become ready. Check the Agent profile or reinstall the app.')), 30_000);
    function finish(error, url) {
      clearTimeout(timeout);
      lines.off('line', onLine);
      if (error) reject(error);
      else resolve(url);
    }
    function onLine(line) {
      const url = readyUrl(line);
      if (url) finish(null, url);
    }
    lines.on('line', onLine);
    child.once('error', () => finish(new Error('Could not start the bundled DSH.')));
    void closed.then(() => finish(new Error('The bundled DSH stopped before it became ready.')));
  });

  let stopping;
  return {
    ready,
    stop() {
      stopping ??= (async () => {
        child.stdin.end();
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
