import { copyFileSync, mkdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { createContext, parseArguments, PROJECT_DIR, type ReleaseContext } from './config.ts';
import { prependPath, run, setEnv } from './platform/exec.ts';
import { BuildLock, BuildLockedError } from './platform/lock.ts';
import { preflight, verifyNodeDistribution } from './platform/preflight.ts';
import { buildDesktop, collectInstaller, desktopConfig } from './stages/build-desktop.ts';
import { buildNodeBundles } from './stages/build-js.ts';
import {
  buildNative,
  cudaHostOption,
  nativeTestEnvironment,
  stageMacRuntime,
  stageWindowsRuntime,
} from './stages/build-native.ts';
import { buildPortable, nsisString, portablePayload } from './stages/build-portable.ts';
import { stageAgent, stageServer } from './stages/stage-runtime.ts';

// Older Node releases silently skip every CLI guarded by import.meta.main.
if (import.meta.main === undefined) throw new Error('Packaging requires Node.js >=24.');

export {
  createContext as newContext,
  createContext,
  cudaHostOption,
  desktopConfig,
  nativeTestEnvironment,
  nsisString,
  parseArguments,
  portablePayload,
};

function initializeStaging(context: ReleaseContext): void {
  const { windows, clean, build, resources, frameworks, sidecars, windowsRuntime, env, stage } =
    context;
  if (clean) {
    // Published artifacts live outside staging.
    rmSync(build, { recursive: true, force: true });
    rmSync(context.desktopBuild, { recursive: true, force: true });
  }
  if (stage === 'all' || stage === 'native') {
    // Keep only the compiler cache between releases, never stale staged files.
    for (const path of [resources, sidecars, frameworks, windowsRuntime]) {
      rmSync(path, { recursive: true, force: true });
    }
  }
  for (const path of [
    context.nativeBuild,
    sidecars,
    resources,
    context.output,
    windows ? windowsRuntime : frameworks,
  ]) {
    mkdirSync(path, { recursive: true });
  }
  if (windows) {
    const temporary = join(build, 'tmp');
    mkdirSync(temporary, { recursive: true });
    setEnv(env, 'TEMP', temporary, true);
    setEnv(env, 'TMP', temporary, true);
  }
}

export function ffmpegCopyrightPath(nativeBuild: string): string {
  const cachePath = join(nativeBuild, 'CMakeCache.txt');
  const cache = readFileSync(cachePath, 'utf8');
  const installedDir = /^VCPKG_INSTALLED_DIR:[^=]*=(.*)$/m.exec(cache)?.[1]?.trim();
  const triplet = /^VCPKG_TARGET_TRIPLET:[^=]*=(.*)$/m.exec(cache)?.[1]?.trim();
  if (!installedDir || !triplet) {
    throw new Error(
      `CMakeCache.txt at ${cachePath} has no VCPKG install directory or target triplet`,
    );
  }
  const license = join(resolve(nativeBuild, installedDir), triplet, 'share', 'ffmpeg', 'copyright');
  if (!statSync(license, { throwIfNoEntry: false })?.isFile()) {
    throw new Error(`Missing official vcpkg FFmpeg license at ${license}`);
  }
  return license;
}

function stageLicenses(context: ReleaseContext): void {
  const licenses = join(context.resources, 'licenses');
  mkdirSync(licenses, { recursive: true });
  copyFileSync(join(PROJECT_DIR, 'LICENSE'), join(licenses, 'TyloInfer-Apache-2.0.txt'));
  copyFileSync(join(PROJECT_DIR, 'NOTICE'), join(licenses, 'NOTICE.txt'));
  copyFileSync(ffmpegCopyrightPath(context.nativeBuild), join(licenses, 'FFmpeg-copyright.txt'));
}

async function runJsStage(context: ReleaseContext): Promise<void> {
  const { env, app } = context;
  run(['pnpm', 'install', '--frozen-lockfile', '--prod=false'], {
    cwd: PROJECT_DIR,
    env: { ...env, CI: 'true' },
  });
  run(['pnpm', 'run', 'check:types'], { cwd: PROJECT_DIR, env });
  await buildNodeBundles(app);
  if (app === 'studio') {
    run(['pnpm', 'run', 'build:studio'], { cwd: PROJECT_DIR, env });
  } else {
    run(['pnpm', 'run', 'build:plugins'], { cwd: PROJECT_DIR, env });
  }
}

async function runNativeStage(context: ReleaseContext, cudaRoot?: string): Promise<void> {
  buildNative(context, cudaRoot);
  if (context.windows) stageWindowsRuntime(context, cudaRoot!);
  else await stageMacRuntime(context);
}

function runReleaseTests(context: ReleaseContext): void {
  const testEnv = nativeTestEnvironment(context);
  const testScripts =
    context.app === 'studio'
      ? ['test:server', 'test:packaging', 'test:studio', 'test:electron']
      : ['test:server', 'test:packaging', 'test:plugins:built', 'test:electron'];
  for (const script of testScripts) {
    run(['pnpm', 'run', script], { cwd: PROJECT_DIR, env: testEnv });
  }
}

function runRuntimeStage(context: ReleaseContext, license: string): void {
  if (context.app === 'studio') stageServer(context.serverDir, license, context.env);
  else stageAgent(context.desktopBuild, license, context.env);
}

async function runDesktopStage(context: ReleaseContext): Promise<void> {
  const { artifact, version } = buildDesktop(context);
  console.log(`built ${await collectInstaller(context, artifact)}`);
  if (context.windows && context.app === 'studio') await buildPortable(context, version);
}

export async function buildRelease(context: ReleaseContext): Promise<void> {
  const license = verifyNodeDistribution();
  const { env, windows, stage } = context;
  prependPath(env, dirname(process.execPath), windows);
  const { cudaRoot } = stage === 'js' ? {} : preflight(context);

  const lock = new BuildLock(context.buildRoot);
  try {
    initializeStaging(context);
    if (!windows) env.APPLE_SIGNING_IDENTITY = context.signingIdentity;

    if (stage === 'all' || stage === 'js') await runJsStage(context);
    if (stage === 'all' || stage === 'native') await runNativeStage(context, cudaRoot);
    if (stage === 'all' || stage === 'native' || stage === 'desktop') stageLicenses(context);
    if (stage === 'all') runReleaseTests(context);
    if (stage === 'all' || stage === 'runtime') runRuntimeStage(context, license);
    if (stage === 'all' || stage === 'desktop') await runDesktopStage(context);
  } finally {
    lock.release();
  }
}

if (import.meta.main) {
  try {
    const args = parseArguments(process.argv.slice(2));
    if (args.help) {
      console.log(`Build self-contained Studio or Agent desktop releases on the target OS.

Usage: node packaging/build.ts [--app studio|agent] [--target macos|windows] [--stage all|js|native|runtime|desktop] [--clean]

  --app      Desktop app to package (default: studio).
  --target   Defaults to the current macOS or Windows host.
  --stage    Run the full pipeline or one stage (default: all).
  --clean    Rebuild staging and the native engine from scratch.`);
    } else {
      await buildRelease(
        createContext({
          app: args.app!,
          target: args.target!,
          stage: args.stage,
          clean: args.clean!,
        }),
      );
    }
  } catch (error) {
    console.error(
      error instanceof BuildLockedError
        ? error.message
        : `error: ${error instanceof Error ? error.message : String(error)}`,
    );
    process.exitCode = 1;
  }
}
