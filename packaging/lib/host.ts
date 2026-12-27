import { spawnSync } from 'node:child_process';
import {
  closeSync,
  mkdirSync,
  openSync,
  readdirSync,
  readSync,
  realpathSync,
  statSync,
} from 'node:fs';
import { availableParallelism, totalmem } from 'node:os';
import { delimiter, dirname, join, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { parseArgs } from 'node:util';

export const PACKAGING_DIR = resolve(import.meta.dirname, '..');
export const PROJECT_DIR = dirname(PACKAGING_DIR);
export const APP_DIR = join(PROJECT_DIR, 'app');
export const DESKTOP_DIR = join(APP_DIR, 'desktop');
export const SERVER_NAME = 'tyloinfer-server';
// Keep Ada PTX for forward compatibility alongside native desktop GPU binaries.
const WINDOWS_CUDA_ARCHITECTURES = '80-real;86-real;89;120-real';

const THIN_MACH_O_MAGICS = new Set([0xfeedface, 0xfeedfacf, 0xcefaedfe, 0xcffaedfe]);
const FAT_MACH_O_BIG = new Set([0xcafebabe, 0xcafebabf]);
const FAT_MACH_O_LITTLE = new Set([0xbebafeca, 0xbfbafeca]);
const NODE_ENTITLEMENTS = join(PACKAGING_DIR, 'macos', 'node-entitlements.plist');

export type AppProduct = 'studio' | 'agent';
export type ReleaseTarget = 'macos' | 'windows';

export interface ParsedArguments {
  help?: boolean;
  app?: AppProduct;
  target?: ReleaseTarget;
  clean?: boolean;
}

export interface ReleaseOptions {
  app: AppProduct;
  target: ReleaseTarget;
  clean: boolean;
}

export interface ReleaseContext {
  windows: boolean;
  app: AppProduct;
  target: ReleaseTarget;
  clean: boolean;
  env: NodeJS.ProcessEnv;
  buildRoot: string;
  build: string;
  resources: string;
  serverDir: string;
  sidecars: string;
  frameworks: string;
  windowsRuntime: string;
  output: string;
  desktopBuild: string;
  nativeBuild: string;
  nativeTarget: string;
  hostTarget: string;
  sidecar: string;
  hostSidecar: string;
  deploymentTarget: string;
  signingIdentity: string;
  cudaArchitectures: string;
  jobs: string;
}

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

export function resolveSigningIdentity(
  env: NodeJS.ProcessEnv,
  caseInsensitive = process.platform === 'win32',
): string {
  return (
    getEnv(env, 'TYLOINFER_RELEASE_SIGNING_IDENTITY', caseInsensitive) ||
    getEnv(env, 'APPLE_SIGNING_IDENTITY', caseInsensitive) ||
    '-'
  );
}

export function isDeveloperSigning(identity: string): boolean {
  return Boolean(identity && identity !== '-');
}

export function parseArguments(
  args: readonly string[],
  platform: NodeJS.Platform = process.platform,
): ParsedArguments {
  const { values } = parseArgs({
    args: [...args],
    options: {
      app: { type: 'string', default: 'studio' },
      target: { type: 'string' },
      clean: { type: 'boolean' },
      help: { type: 'boolean', short: 'h' },
    },
  });
  if (values.help) return { help: true };
  const app = values.app;
  const clean = values.clean ?? false;
  const target =
    values.target ??
    ({ darwin: 'macos', win32: 'windows' } as Record<string, string | undefined>)[platform];
  if (app !== 'studio' && app !== 'agent') throw new Error('--app must be studio or agent');
  if (target !== 'macos' && target !== 'windows')
    throw new Error('--target must be macos or windows');
  return { app, target, clean };
}

export function createContext(
  { app, target, clean }: ReleaseOptions,
  environment: NodeJS.ProcessEnv = process.env,
): ReleaseContext {
  const windows = target === 'windows';
  const env: NodeJS.ProcessEnv = { ...environment };
  const buildRoot = join(PACKAGING_DIR, 'build');
  const build = join(buildRoot, 'shared');
  const resources = join(build, 'Resources');
  const serverDir = join(resources, SERVER_NAME);
  const sidecars = join(build, 'sidecars');
  const frameworks = join(build, 'Frameworks');
  const windowsRuntime = join(build, 'windows-runtime');
  const suffix = windows ? '.exe' : '';
  const nativeTarget = 'tyloi-engine';
  const hostTarget = 'tyloi-host';
  const cpus = availableParallelism();
  const jobs =
    getEnv(env, 'TYLOINFER_RELEASE_JOBS', windows) ||
    String(windows ? Math.max(1, Math.min(cpus, Math.floor(totalmem() / (5 * 1024 ** 3)))) : cpus);
  const outputOverride = getEnv(env, 'TYLOINFER_RELEASE_OUTPUT_DIR', windows);

  return {
    windows,
    app,
    target,
    clean,
    env,
    buildRoot,
    build,
    resources,
    serverDir,
    sidecars,
    frameworks,
    windowsRuntime,
    output: resolve(outputOverride || join(PACKAGING_DIR, 'dist', app === 'agent' ? 'agent' : '')),
    desktopBuild: join(buildRoot, app),
    nativeBuild: join(build, 'runtime'),
    nativeTarget,
    hostTarget,
    sidecar: join(windows ? windowsRuntime : sidecars, `${nativeTarget}${suffix}`),
    hostSidecar: join(windows ? windowsRuntime : sidecars, `${hostTarget}${suffix}`),
    deploymentTarget: getEnv(env, 'TYLOINFER_RELEASE_MACOS_DEPLOYMENT_TARGET', windows) ?? '26.2',
    signingIdentity: resolveSigningIdentity(env, windows),
    cudaArchitectures:
      getEnv(env, 'TYLOINFER_RELEASE_CUDA_ARCHITECTURES', windows) || WINDOWS_CUDA_ARCHITECTURES,
    jobs,
  };
}

export function resolveBuildVersion(baseVersion: string, cwd = PROJECT_DIR): string {
  function git(...args: string[]): string {
    const result = spawnSync('git', args, { cwd, encoding: 'utf8', windowsHide: true });
    return result.status === 0 ? result.stdout.trim() : '';
  }
  const modified = Boolean(git('status', '--porcelain', '--untracked-files=normal'));
  if (!modified && git('tag', '--points-at', 'HEAD').split(/\r?\n/).includes(`v${baseVersion}`))
    return baseVersion;
  return `${baseVersion}+dev.${git('rev-parse', '--short=8', 'HEAD') || 'local'}${modified ? '.modified' : ''}`;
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
  context: Pick<ReleaseContext, 'windows' | 'env'>,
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

export const NODE_RANGE = '^24.22.3 || >=26.13.1';

export function isSupportedNodeVersion(version: string): boolean {
  if (!/^v?\d+\.\d+\.\d+$/.test(version)) return false;
  const [major = 0, minor = 0, patch = 0] = version.replace(/^v/, '').split('.').map(Number);
  if (major === 24) return minor > 22 || (minor === 22 && patch >= 3);
  if (major === 26) return minor > 13 || (minor === 13 && patch >= 1);
  return major > 26;
}

function requireSupportedNode(version: string): void {
  if (!isSupportedNodeVersion(version)) {
    throw new Error(`Packaging requires official Node.js ${NODE_RANGE}. Found v${version}`);
  }
}

// Older Node releases silently skip every CLI guarded by import.meta.main.
if (import.meta.main === undefined) requireSupportedNode(process.versions.node);

export function verifyNodeDistribution(
  version = process.versions.node,
  execPath = process.execPath,
): string {
  requireSupportedNode(version);
  const bin = dirname(execPath);
  const license = [join(bin, 'LICENSE'), join(bin, '..', 'LICENSE')].find((path) =>
    statSync(path, { throwIfNoEntry: false })?.isFile(),
  );
  if (!license) throw new Error('Use the official Node.js archive including its LICENSE.');
  return license;
}

export function checkCudaTargets(architectures: string, gpuCodes: string): void {
  const available = new Set(gpuCodes.split(/\s+/));
  const missing: string[] = [];
  for (const target of architectures.split(';')) {
    // CMake expands symbolic targets and handles PTX-only entries separately.
    const match = /^(\d+)(?:-real)?$/.exec(target.trim());
    if (match && !available.has(`sm_${match[1]}`)) missing.push(`sm_${match[1]}`);
  }
  if (missing.length) {
    throw new Error(
      `nvcc cannot generate ${missing.join(', ')}. Select a newer CUDA Toolkit or set ` +
        'TYLOINFER_RELEASE_CUDA_ARCHITECTURES to the targets supported by this release.',
    );
  }
}

export function preflight(context: ReleaseContext): { cudaRoot?: string } {
  const { windows, env } = context;
  if (windows && (process.platform !== 'win32' || process.arch !== 'x64')) {
    throw new Error('this release target requires x64 Windows');
  }
  if (!windows && (process.platform !== 'darwin' || process.arch !== 'arm64')) {
    throw new Error('this release target requires native Apple Silicon macOS');
  }

  const commands = windows
    ? [
        'cmake.exe',
        'ninja.exe',
        'pnpm.cmd',
        'powershell.exe',
        'cl.exe',
        'nvcc.exe',
        ...(context.app === 'studio' ? ['makensis.exe'] : []),
      ]
    : ['cmake', 'ninja', 'pnpm', 'codesign', 'hdiutil', 'install_name_tool', 'lipo', 'xcrun'];
  for (const name of commands) {
    if (!findCommand(name, context))
      throw new Error(`${name} is required on PATH; prepare the build toolchain`);
  }
  if (!windows) {
    for (const shader of ['metal', 'metallib'])
      run(['xcrun', '--find', shader], { env, capture: true });
    return {};
  }

  const cudaEnv = getEnv(env, 'CUDA_PATH', true);
  const cudaRoot = cudaEnv && resolve(cudaEnv);
  const nvcc = cudaRoot && join(cudaRoot, 'bin', 'nvcc.exe');
  if (!nvcc || !isFile(nvcc))
    throw new Error('set CUDA_PATH to the CUDA Toolkit to package (must contain bin/nvcc.exe)');
  const configuredNvcc = findCommand('nvcc.exe', context);
  if (
    !configuredNvcc ||
    realpathSync(configuredNvcc).toLowerCase() !== realpathSync(nvcc).toLowerCase()
  ) {
    throw new Error(
      'nvcc on PATH must match CUDA_PATH; select one CUDA Toolkit in the build terminal',
    );
  }
  checkCudaTargets(
    context.cudaArchitectures,
    run([nvcc, '--list-gpu-code'], { env, capture: true }),
  );
  const vcRedist = getEnv(env, 'VCToolsRedistDir', true);
  if (!vcRedist || !isDirectory(join(vcRedist, 'x64'))) {
    throw new Error(
      'VCToolsRedistDir must point to the MSVC redistributables; use an x64 VS developer terminal',
    );
  }
  return { cudaRoot };
}

export class BuildLockedError extends Error {
  readonly code = 'build_locked';

  constructor() {
    super('Another TyloInfer package build is running in this checkout.');
    this.name = 'BuildLockedError';
  }
}

export class BuildLock {
  readonly #connection: DatabaseSync;
  #released = false;

  constructor(directory: string) {
    mkdirSync(directory, { recursive: true, mode: 0o700 });
    this.#connection = new DatabaseSync(join(directory, '.build-lock.sqlite'));
    try {
      this.#connection.exec('PRAGMA busy_timeout=0; BEGIN EXCLUSIVE');
    } catch (error) {
      this.#connection.close();
      if ((error as { errcode?: number }).errcode === 5) throw new BuildLockedError();
      throw error;
    }
  }

  release(): void {
    if (this.#released) return;
    this.#released = true;
    this.#connection.close();
  }
}

export function isMachOFile(path: string): boolean {
  const header = Buffer.alloc(8);
  const fd = openSync(path, 'r');
  try {
    const bytesRead = readSync(fd, header, 0, 8, 0);
    if (bytesRead < 4) return false;
    const magic = header.readUInt32BE(0);
    if (THIN_MACH_O_MAGICS.has(magic)) return true;
    if (bytesRead < 8) return false;
    if (FAT_MACH_O_BIG.has(magic)) {
      const archCount = header.readUInt32BE(4);
      return archCount >= 1 && archCount <= 20;
    }
    if (FAT_MACH_O_LITTLE.has(magic)) {
      const archCount = header.readUInt32LE(4);
      return archCount >= 1 && archCount <= 20;
    }
    return false;
  } finally {
    closeSync(fd);
  }
}

export function signBinary(
  path: string,
  identity: string,
  env: NodeJS.ProcessEnv,
  { entitlements, cwd }: { entitlements?: string; cwd?: string } = {},
): void {
  const hardened = isDeveloperSigning(identity);
  const args = [
    'codesign',
    '--force',
    '--sign',
    identity,
    ...(hardened ? ['--options', 'runtime', '--timestamp'] : []),
    ...(hardened && entitlements ? ['--entitlements', entitlements] : []),
    path,
  ] as [string, ...string[]];
  run(args, { cwd, env });
  run(['codesign', '--verify', '--strict', '--verbose=2', path], { cwd, env, capture: true });
}

export function signMacRuntime(
  stage: string,
  nodePath: string,
  extraBinaries: readonly string[],
  env: NodeJS.ProcessEnv,
): void {
  if (process.platform !== 'darwin') return;
  const identity = resolveSigningIdentity(env, false);

  function signDirectory(dir: string): void {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory() && !entry.name.endsWith('.app')) {
        signDirectory(path);
        continue;
      }
      if (!entry.isFile()) continue;
      if (!/\.(node|dylib|so)$/.test(entry.name) && !(statSync(path).mode & 0o111)) continue;
      if (isMachOFile(path)) signBinary(path, identity, env, { cwd: stage });
    }
  }

  signDirectory(join(stage, 'node_modules'));
  for (const binary of extraBinaries) signBinary(binary, identity, env, { cwd: stage });
  signBinary(nodePath, identity, env, { cwd: stage, entitlements: NODE_ENTITLEMENTS });
}

export function verifyMacAppBundle(appBundlePath: string, env: NodeJS.ProcessEnv): void {
  run(['codesign', '--verify', '--deep', '--strict', '--verbose=2', appBundlePath], { env });
}
