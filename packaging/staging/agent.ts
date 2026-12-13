import { copyFileSync, cpSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { APP_DIR, run, signMacRuntime, verifyNodeDistribution } from '../lib/host.ts';
import { agentBootDependencies, stageDependencies } from './dependencies.ts';
import { pruneNativeModules, stageMediaBinaries, stageNode, verifyRuntime, withAtomicStage } from './runtime.ts';

export function stageAgent(build: string, license: string, env: NodeJS.ProcessEnv): void {
  if (!((process.platform === 'darwin' && process.arch === 'arm64') || (process.platform === 'win32' && process.arch === 'x64'))) {
    throw new Error('Stage the Agent on Apple Silicon or Windows x64.');
  }
  const pluginDirectory = join(APP_DIR, 'plugins/dist/dsh');
  const plugin = JSON.parse(readFileSync(join(pluginDirectory, 'package.json'), 'utf8')) as {
    name: string;
    version: string;
    dependencies: Record<string, string>;
  };

  withAtomicStage(join(build, 'runtime'), stage => {
    stageDependencies(stage, {
      ...plugin.dependencies,
      ...agentBootDependencies(),
    }, env);
    pruneNativeModules(join(stage, 'node_modules'));
    const mediaBinaries = stageMediaBinaries(stage, env);

    cpSync(pluginDirectory, join(stage, 'node_modules', plugin.name), { recursive: true });
    const manifestPath = join(stage, 'package.json');
    const runtime = JSON.parse(readFileSync(manifestPath, 'utf8')) as { dependencies: Record<string, string> };
    runtime.dependencies[plugin.name] = plugin.version;
    writeFileSync(manifestPath, JSON.stringify(runtime, null, 2) + '\n');

    const node = stageNode(stage, license);
    copyFileSync(join(APP_DIR, 'dist/desktop/agent/boot.mjs'), join(stage, 'boot.mjs'));
    signMacRuntime(stage, node, mediaBinaries, env);
    verifyRuntime(stage, true, env);
  });
}

if (import.meta.main) {
  const license = verifyNodeDistribution();
  run(['pnpm', 'run', 'build:plugins'], { cwd: APP_DIR });
  stageAgent(join(import.meta.dirname, '../build/agent'), license, process.env);
}
