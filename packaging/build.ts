import { copyFileSync, mkdirSync, readdirSync, rmSync } from 'node:fs';
import { dirname, join } from 'node:path';
import {
  BuildLock,
  BuildLockedError,
  createContext,
  parseArguments,
  preflight,
  prependPath,
  PROJECT_DIR,
  run,
  setEnv,
  verifyNodeDistribution,
  type ReleaseContext,
} from './lib/host.ts';
import { buildDesktop, collectInstaller, desktopConfig } from './lib/desktop.ts';
import {
  buildNative,
  cudaHostOption,
  nativeTestEnvironment,
  stageMacRuntime,
  stageWindowsRuntime,
} from './lib/native.ts';
import { buildPortable, nsisString, portablePayload } from './lib/portable.ts';
import { stageAgent } from './staging/agent.ts';
import { stageServer } from './staging/server.ts';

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
  const { windows, clean, build, resources, frameworks, sidecars, windowsRuntime, env } = context;
  if (clean) {
    // Published artifacts live outside staging.
    rmSync(build, { recursive: true, force: true });
    rmSync(context.desktopBuild, { recursive: true, force: true });
  }
  // Keep only the compiler cache between releases, never stale staged files.
  for (const path of [resources, sidecars, frameworks, windowsRuntime]) {
    rmSync(path, { recursive: true, force: true });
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

function stageLicenses(context: ReleaseContext): void {
  const licenses = join(context.resources, 'licenses');
  mkdirSync(licenses, { recursive: true });
  copyFileSync(join(PROJECT_DIR, 'LICENSE'), join(licenses, 'TyloInfer-Apache-2.0.txt'));
  copyFileSync(join(PROJECT_DIR, 'NOTICE'), join(licenses, 'NOTICE.txt'));
  for (const name of readdirSync(join(PROJECT_DIR, 'LICENSES'))
    .filter((name) => name.endsWith('.txt'))
    .sort()) {
    copyFileSync(join(PROJECT_DIR, 'LICENSES', name), join(licenses, name));
  }
}

export async function buildRelease(context: ReleaseContext): Promise<void> {
  const license = verifyNodeDistribution();
  const { env, windows, app } = context;
  prependPath(env, dirname(process.execPath), windows);
  const { cudaRoot } = preflight(context);

  // Both products write the same dist and native build tree, even without --clean.
  const lock = new BuildLock(context.buildRoot);
  try {
    initializeStaging(context);
    stageLicenses(context);
    if (!windows) env.APPLE_SIGNING_IDENTITY = context.signingIdentity;

    run(['pnpm', 'install', '--frozen-lockfile', '--prod=false'], {
      cwd: PROJECT_DIR,
      env: { ...env, CI: 'true' },
    });
    run(['pnpm', 'run', 'typecheck'], { cwd: PROJECT_DIR, env });
    if (app === 'studio') {
      run(['pnpm', 'run', 'build:node'], { cwd: PROJECT_DIR, env });
      run(['pnpm', 'run', 'build:studio'], { cwd: PROJECT_DIR, env });
    } else {
      run(['pnpm', 'run', 'build:plugins'], { cwd: PROJECT_DIR, env });
    }

    buildNative(context, cudaRoot);
    if (windows) stageWindowsRuntime(context, cudaRoot!);
    else await stageMacRuntime(context);

    const testEnv = nativeTestEnvironment(context);
    const testScripts =
      app === 'studio'
        ? ['test:server', 'test:studio', 'test:electron']
        : ['test:server', 'test:plugins:built', 'test:electron'];
    for (const script of testScripts) {
      run(['pnpm', 'run', script], { cwd: PROJECT_DIR, env: testEnv });
    }

    if (app === 'studio') stageServer(context.serverDir, license, env);
    else stageAgent(context.desktopBuild, license, env);

    const { artifact, version } = buildDesktop(context);
    console.log(`built ${await collectInstaller(context, artifact)}`);
    if (windows && app === 'studio') await buildPortable(context, version);
  } finally {
    lock.release();
  }
}

if (import.meta.main) {
  try {
    const args = parseArguments(process.argv.slice(2));
    if (args.help) {
      console.log(`Build self-contained Studio or Agent desktop releases on the target OS.

Usage: node packaging/build.ts [--app studio|agent] [--target macos|windows] [--clean]

  --app      Desktop app to package (default: studio).
  --target   Defaults to the current macOS or Windows host.
  --clean    Rebuild staging and the native engine from scratch.`);
    } else {
      await buildRelease(
        createContext({ app: args.app!, target: args.target!, clean: args.clean! }),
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
