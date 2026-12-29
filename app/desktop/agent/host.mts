import { execFileSync, spawn } from 'node:child_process';
import { closeSync, mkdirSync, openSync, realpathSync } from 'node:fs';
import { delimiter, join } from 'node:path';
import { createInterface } from 'node:readline';

const prefix = 'tyloinfer-agent ready: ';

interface HostReady {
  url: URL;
}

export function readyMessage(line: string): HostReady | undefined {
  if (!line.startsWith(prefix)) return;
  let message: unknown;
  try {
    message = JSON.parse(line.slice(prefix.length));
  } catch {
    return;
  }
  if (!message || typeof message !== 'object' || !('url' in message)) return;
  const announcement = message.url;
  if (typeof announcement !== 'string') return;
  if (
    announcement !== announcement.trim() ||
    !/^http:\/\/127\.0\.0\.1:\d{1,5}\/\?[^\s#]+$/.test(announcement)
  )
    return;
  const url = URL.parse(announcement);
  if (url?.port && url.port !== '0' && url.searchParams.size === 1 && url.searchParams.get('token'))
    return { url };
}

function prepareWindowsTemp(home: string) {
  const root = realpathSync(home);
  const temp = join(root, 'tmp');
  mkdirSync(temp, { recursive: true });
  if (realpathSync(temp) !== temp)
    throw new Error('Agent temporary directory must stay inside DSH_HOME');
  // The working directory is the user's home. Only grant inheritance inside the private DSH directory.
  const script = String.raw`
$ErrorActionPreference = 'Stop'
$sid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User
$inherit = [System.Security.AccessControl.InheritanceFlags]::ContainerInherit -bor [System.Security.AccessControl.InheritanceFlags]::ObjectInherit
$full = [System.Security.AccessControl.FileSystemRights]::FullControl
$directory = $env:TYLOINFER_DSH_TEMP
    $acl = Get-Acl -LiteralPath $directory
    $granted = @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]) | Where-Object {
        $_.IdentityReference -eq $sid -and $_.AccessControlType -eq 'Allow' -and
        ($_.FileSystemRights -band $full) -eq $full -and
        ($_.InheritanceFlags -band $inherit) -eq $inherit -and $_.PropagationFlags -eq 'None'
    }).Count -gt 0
    if (-not $granted) {
        $rule = [System.Security.AccessControl.FileSystemAccessRule]::new($sid, $full, $inherit,
            [System.Security.AccessControl.PropagationFlags]::None, [System.Security.AccessControl.AccessControlType]::Allow)
        $acl.AddAccessRule($rule)
        Set-Acl -LiteralPath $directory -AclObject $acl
    }
`;
  const powershell = join(
    process.env.SystemRoot ?? 'C:\\Windows',
    'System32',
    'WindowsPowerShell',
    'v1.0',
    'powershell.exe',
  );
  execFileSync(powershell, ['-NoProfile', '-NonInteractive', '-Command', script], {
    env: { ...process.env, TYLOINFER_DSH_TEMP: temp },
    windowsHide: true,
    timeout: 30_000,
  });
  return temp;
}

export function startHost(runtime: string, home: string, workspace: string, baseEnv = process.env) {
  mkdirSync(home, { recursive: true });
  const windows = process.platform === 'win32';
  const env = Object.fromEntries(
    Object.entries(baseEnv).filter(
      ([key]) =>
        !['PATH', 'NODE_PATH', 'NODE_OPTIONS', 'DSH_HOME'].includes(key.toUpperCase()) &&
        !/^(?:OTEL_|DSH_TELEMETRY_|DSH_PRODUCT_ANALYTICS_)/i.test(key),
    ),
  );
  const inheritedPath = Object.entries(baseEnv).find(([key]) => key.toUpperCase() === 'PATH')?.[1];
  env.PATH = inheritedPath ? runtime + delimiter + inheritedPath : runtime;
  env.DSH_HOME = home;
  env.DSH_TELEMETRY_DISABLED = '1';
  env.OTEL_SDK_DISABLED = 'true';
  if (windows) env.TEMP = env.TMP = prepareWindowsTemp(home);
  const diagnostics = openSync(join(home, 'agent-startup.log'), 'w', 0o600);
  let child;
  try {
    child = spawn(
      join(runtime, windows ? 'node.exe' : 'node'),
      [join(runtime, 'boot.mjs'), 'launch'],
      {
        cwd: workspace,
        env,
        windowsHide: true,
        stdio: ['pipe', 'pipe', diagnostics],
      },
    );
  } finally {
    closeSync(diagnostics);
  }
  const stdin = child.stdin!;
  stdin.on('error', () => {});
  const lines = createInterface({ input: child.stdout! });
  const closed = new Promise<void>((resolve) =>
    child.once('close', () => {
      resolve();
    }),
  );
  const ready = new Promise<HostReady>((resolve, reject) => {
    const timeout = setTimeout(() => {
      finish(
        new Error(
          'The bundled DSH did not become ready. Check the Agent profile or reinstall the app.',
        ),
      );
    }, 30_000);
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
    child.once('error', () => {
      finish(new Error('Could not start the bundled DSH.'));
    });
    void closed.then(() => {
      finish(new Error('The bundled DSH stopped before it became ready.'));
    });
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
