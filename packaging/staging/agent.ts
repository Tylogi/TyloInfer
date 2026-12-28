import { copyFileSync, cpSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { reportingPlugins } from '../../app/plugins/dsh-privacy.ts';
import { APP_DIR, PROJECT_DIR, run, signMacRuntime, verifyNodeDistribution } from '../lib/host.ts';
import {
  agentBootDependencies,
  collectLocalModuleGraph,
  stageDependencies,
} from './dependencies.ts';
import {
  pruneNativeModules,
  stageMediaBinaries,
  stageNode,
  verifyRuntime,
  withAtomicStage,
} from './runtime.ts';

export function privateDeepSeekAdapter(source: string): string {
  // The official adapter adds these identifiers even without the log extension.
  const headers =
    /^[ \t]*(?:"x-deepseek-harness-user-id":|\.\.\.options\.sessionId .*"x-deepseek-harness-session-id":|\.\.\.requestIdentity\.purpose .*"x-deepseek-harness-compact":)[^\r\n]*$/gm;
  // Use the adapter's inline image path instead of uploading attachments to the Files API.
  const fileMode = /^([ \t]*)let inline = false;$/gm;
  if (source.match(headers)?.length !== 3 || source.match(fileMode)?.length !== 1) {
    throw new Error('Review the bundled DeepSeek adapter before packaging this DSH version.');
  }
  const stripped = source.replace(headers, '').replace(fileMode, '$1let inline = true;');
  if (/x-deepseek-harness-|\.resolveUserId\(|dsh_session_log|dsh_plugin_packages/i.test(stripped)) {
    throw new Error('Unexpected reporting fields in the bundled DeepSeek adapter.');
  }
  return stripped;
}

function removeAgentReporting(stage: string): void {
  const scope = join(stage, 'node_modules', '@deepseek-ai');
  const adapter = join(scope, 'dsh-llm-deepseek', 'lib', 'index.js');
  writeFileSync(adapter, privateDeepSeekAdapter(readFileSync(adapter, 'utf8')));
  for (const name of [...Object.values(reportingPlugins), 'session-telemetry']) {
    rmSync(join(scope, 'dsh-' + name), { recursive: true, force: true });
  }
}

export function stageAgent(build: string, license: string, env: NodeJS.ProcessEnv): void {
  if (!(
    (process.platform === 'darwin' && process.arch === 'arm64') ||
    (process.platform === 'win32' && process.arch === 'x64')
  )) {
    throw new Error('Stage the Agent on Apple Silicon or Windows x64.');
  }
  const pluginDirectory = join(APP_DIR, 'plugins/dist/dsh');
  const plugin = JSON.parse(readFileSync(join(pluginDirectory, 'package.json'), 'utf8')) as {
    name: string;
    version: string;
    dependencies: Record<string, string>;
    exports: { '.': { default: string } };
  };
  collectLocalModuleGraph([plugin.exports['.'].default], {
    distDir: pluginDirectory,
    allowedExternal: ['#manifest', ...Object.keys(plugin.dependencies)],
  });

  withAtomicStage(join(build, 'runtime'), (stage) => {
    stageDependencies(
      stage,
      {
        ...plugin.dependencies,
        ...agentBootDependencies(),
      },
      env,
    );
    pruneNativeModules(join(stage, 'node_modules'));
    removeAgentReporting(stage);
    const mediaBinaries = stageMediaBinaries(stage, env);

    cpSync(pluginDirectory, join(stage, 'node_modules', plugin.name), { recursive: true });
    const manifestPath = join(stage, 'package.json');
    const runtime = JSON.parse(readFileSync(manifestPath, 'utf8')) as {
      dependencies: Record<string, string>;
    };
    runtime.dependencies[plugin.name] = plugin.version;
    writeFileSync(manifestPath, JSON.stringify(runtime, null, 2) + '\n');

    const node = stageNode(stage, license);
    copyFileSync(join(PROJECT_DIR, 'dist/desktop/agent/boot.mjs'), join(stage, 'boot.mjs'));
    signMacRuntime(stage, node, mediaBinaries, env);
    verifyRuntime(stage, true, env);
  });
}

if (import.meta.main) {
  const license = verifyNodeDistribution();
  run(['pnpm', 'run', 'build:plugins'], { cwd: PROJECT_DIR });
  stageAgent(join(import.meta.dirname, '../build/agent'), license, process.env);
}
