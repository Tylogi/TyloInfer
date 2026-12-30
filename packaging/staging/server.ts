import { cpSync } from 'node:fs';
import { basename, join, resolve } from 'node:path';
import { PROJECT_DIR, run, signMacRuntime, verifyNodeDistribution } from '../lib/host.ts';
import { runtimeDependencies, stageDependencies } from './dependencies.ts';
import {
  pruneNativeModules,
  stageMediaBinaries,
  stageNode,
  verifyRuntime,
  withAtomicStage,
} from './runtime.ts';

const excludeDeclarations = (source: string) => !/\.d\.[cm]?ts$/.test(source);

export function stageServer(destination: string, license: string, env: NodeJS.ProcessEnv): void {
  if (basename(destination) !== 'tyloinfer-server') {
    throw new Error('The staging directory must be named tyloinfer-server.');
  }
  if (!['darwin', 'win32', 'linux'].includes(process.platform)) {
    throw new Error('Unsupported Server platform.');
  }
  const dependencies = runtimeDependencies(
    'server/**/*.js',
    'shared/contracts/**/*.js',
    'shared/inference/**/*.js',
  );
  withAtomicStage(destination, (stage) => {
    stageDependencies(stage, dependencies, env);
    pruneNativeModules(join(stage, 'node_modules'));
    const mediaBinaries = stageMediaBinaries(stage, env);
    cpSync(join(PROJECT_DIR, 'dist/server'), join(stage, 'dist'), {
      recursive: true,
      filter: excludeDeclarations,
    });
    cpSync(join(PROJECT_DIR, 'dist/shared/contracts'), join(stage, 'shared/contracts'), {
      recursive: true,
      filter: excludeDeclarations,
    });
    cpSync(join(PROJECT_DIR, 'dist/shared/inference'), join(stage, 'shared/inference'), {
      recursive: true,
      filter: excludeDeclarations,
    });
    const node = stageNode(stage, license);
    signMacRuntime(stage, node, mediaBinaries, env);
    verifyRuntime(stage, false, env);
  });
  console.log(`Staged Server at ${destination}`);
}

if (import.meta.main) {
  const license = verifyNodeDistribution();
  run(['pnpm', 'build:server'], { cwd: PROJECT_DIR });
  stageServer(
    resolve(
      process.argv[2] ?? join(import.meta.dirname, '../build/shared/Resources/tyloinfer-server'),
    ),
    license,
    process.env,
  );
}
