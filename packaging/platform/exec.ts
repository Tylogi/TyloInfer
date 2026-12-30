import { spawnSync } from 'node:child_process';
import { statSync } from 'node:fs';
import { delimiter, resolve } from 'node:path';

export interface RunOptions {
  cwd?: string;
  env?: NodeJS.ProcessEnv;
  capture?: boolean;
}

export function isFile(path: string): boolean {
  return statSync(path, { throwIfNoEntry: false })?.isFile() ?? false;
}

export function isDirectory(path: string): boolean {
  return statSync(path, { throwIfNoEntry: false })?.isDirectory() ?? false;
}

function findEnvKey(
  env: NodeJS.ProcessEnv,
  name: string,
  caseInsensitive: boolean,
): string | undefined {
  if (!caseInsensitive) return Object.hasOwn(env, name) ? name : undefined;
  const upper = name.toUpperCase();
  return Object.keys(env).find((key) => key.toUpperCase() === upper);
}

export function getEnv(
  env: NodeJS.ProcessEnv,
  name: string,
  caseInsensitive = process.platform === 'win32',
): string | undefined {
  const key = findEnvKey(env, name, caseInsensitive);
  return key ? env[key] : undefined;
}

export function setEnv(
  env: NodeJS.ProcessEnv,
  name: string,
  value: string,
  caseInsensitive = process.platform === 'win32',
): void {
  const existing = findEnvKey(env, name, caseInsensitive);
  if (existing && existing !== name) delete env[existing];
  env[existing ?? name] = value;
}

export function deleteEnv(
  env: NodeJS.ProcessEnv,
  name: string,
  caseInsensitive = process.platform === 'win32',
): void {
  if (!caseInsensitive) {
    delete env[name];
    return;
  }
  const upper = name.toUpperCase();
  for (const key of Object.keys(env)) {
    if (key.toUpperCase() === upper) delete env[key];
  }
}

export function prependPath(
  env: NodeJS.ProcessEnv,
  directory: string,
  windows = process.platform === 'win32',
): void {
  if (!isDirectory(directory)) return;
  const sep = windows ? ';' : delimiter;
  const current = getEnv(env, 'PATH', windows) ?? '';
  const entries = current.split(sep).filter((entry) => entry && entry !== directory);
  setEnv(env, 'PATH', [directory, ...entries].join(sep), windows);
}

export function run(
  [command, ...args]: readonly [string, ...string[]],
  { cwd, env, capture = false }: RunOptions = {},
): string {
  let executable = command;
  let finalArgs = args;
  if (command === 'pnpm' && process.platform === 'win32') {
    executable = 'cmd.exe';
    finalArgs = ['/d', '/v:off', '/c', 'pnpm.cmd', ...args];
  }
  const result = spawnSync(executable, finalArgs, {
    cwd,
    env,
    encoding: 'utf8',
    windowsHide: true,
    stdio: capture ? ['ignore', 'pipe', 'pipe'] : 'inherit',
  });
  const display = [executable, ...finalArgs].join(' ');
  if (result.error) throw new Error(`could not run ${display}: ${result.error.message}`);
  if (result.status !== 0) {
    const details = [result.stdout, result.stderr]
      .map((part) => part?.trim())
      .filter(Boolean)
      .join('\n');
    throw new Error(
      `command failed (${result.status ?? result.signal}): ${display}${details ? '\n' + details : ''}`,
    );
  }
  return capture ? result.stdout.trim() : '';
}

export function powerShell(script: string, env: NodeJS.ProcessEnv, capture = false): string {
  return run(
    [
      'powershell.exe',
      '-NoProfile',
      '-NonInteractive',
      '-Command',
      `$ErrorActionPreference = 'Stop'; [Console]::OutputEncoding = [Text.Encoding]::UTF8; ${script}`,
    ],
    { env, capture },
  );
}

export function findCommand(
  name: string,
  context: { windows: boolean; env: NodeJS.ProcessEnv },
): string | undefined {
  if (context.windows) {
    const pathValue = getEnv(context.env, 'PATH', true) ?? '';
    for (const entry of pathValue.split(';').filter(Boolean)) {
      const candidate = resolve(entry.replace(/^"(.*)"$/, '$1'), name);
      if (isFile(candidate)) return candidate;
    }
    return undefined;
  }
  const result = spawnSync('/bin/sh', ['-c', 'command -v "$1"', 'sh', name], {
    env: context.env,
    encoding: 'utf8',
  });
  return result.status === 0 ? result.stdout.trim() : undefined;
}
