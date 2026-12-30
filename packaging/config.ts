import { spawnSync } from 'node:child_process';
import { availableParallelism, totalmem } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { getEnv } from './platform/exec.ts';
import { resolveSigningIdentity } from './platform/macos-sign.ts';

export const PACKAGING_DIR = resolve(import.meta.dirname);
export const PROJECT_DIR = dirname(PACKAGING_DIR);
export const APP_DIR = join(PROJECT_DIR, 'app');
export const DESKTOP_DIR = join(APP_DIR, 'desktop');
export const SERVER_NAME = 'tyloinfer-server';
export const PRODUCT_NAMES = { agent: 'TyloInfer Agent', studio: 'TyloInfer' } as const;
export const AGENT_PROFILE_BUNDLES = ['@deepseek-ai/dsh-base', '@deepseek-ai/dsh-web-app'] as const;

// Keep Ada PTX for forward compatibility alongside native desktop GPU binaries.
const WINDOWS_CUDA_ARCHITECTURES = '80-real;86-real;89;120-real';

export type AppProduct = 'studio' | 'agent';
export type ReleaseTarget = 'macos' | 'windows';
export type BuildStage = 'all' | 'js' | 'native' | 'runtime' | 'desktop';

const VALID_STAGES = new Set<BuildStage>(['all', 'js', 'native', 'runtime', 'desktop']);

export interface ParsedArguments {
  help?: boolean;
  app?: AppProduct;
  target?: ReleaseTarget;
  stage?: BuildStage;
  clean?: boolean;
}

export interface ReleaseOptions {
  app: AppProduct;
  target: ReleaseTarget;
  clean: boolean;
  stage?: BuildStage;
}

export interface ReleaseContext {
  windows: boolean;
  app: AppProduct;
  target: ReleaseTarget;
  stage: BuildStage;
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

export function parseArguments(
  args: readonly string[],
  platform: NodeJS.Platform = process.platform,
): ParsedArguments {
  const { values } = parseArgs({
    args: [...args],
    options: {
      app: { type: 'string', default: 'studio' },
      target: { type: 'string' },
      stage: { type: 'string', default: 'all' },
      clean: { type: 'boolean' },
      help: { type: 'boolean', short: 'h' },
    },
  });
  if (values.help) return { help: true };
  const app = values.app;
  const stage = values.stage as BuildStage;
  const clean = values.clean ?? false;
  const target =
    values.target ??
    ({ darwin: 'macos', win32: 'windows' } as Record<string, string | undefined>)[platform];
  if (app !== 'studio' && app !== 'agent') throw new Error('--app must be studio or agent');
  if (target !== 'macos' && target !== 'windows')
    throw new Error('--target must be macos or windows');
  if (!VALID_STAGES.has(stage))
    throw new Error('--stage must be one of: all, js, native, runtime, desktop');
  return { app, target, stage, clean };
}

export function createContext(
  { app, target, clean, stage = 'all' }: ReleaseOptions,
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
    stage,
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
