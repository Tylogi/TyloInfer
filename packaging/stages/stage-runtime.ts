import {
  chmodSync,
  copyFileSync,
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { parse, stringify } from 'yaml';
import app from '../../package.json' with { type: 'json' };
import { reportingPlugins } from '../../app/plugins/dsh-privacy.ts';
import { APP_DIR, PROJECT_DIR, SERVER_NAME } from '../config.ts';
import { getEnv, isDirectory, isFile, run } from '../platform/exec.ts';
import { signMacRuntime } from '../platform/macos-sign.ts';
import { verifyNodeDistribution } from '../platform/preflight.ts';
import { buildAgentBootBundle, buildServerBundle } from './build-js.ts';
import { verifyRuntime } from './verify.ts';

export interface PruneTarget {
  platform?: NodeJS.Platform;
  arch?: string;
}

type AppDependencyName = keyof typeof app.dependencies;
type LockedDependency = { specifier: string; version: string };
type WorkspaceLock = {
  importers: Record<string, { dependencies?: Record<string, LockedDependency> }>;
};

function readJson<T>(path: string): T {
  return JSON.parse(readFileSync(path, 'utf8')) as T;
}

function withAtomicStage(destination: string, populate: (stageDir: string) => void): void {
  const parent = dirname(destination);
  mkdirSync(parent, { recursive: true });
  const stage = mkdtempSync(join(parent, '.stage-'));
  try {
    populate(stage);
    rmSync(destination, { recursive: true, force: true });
    renameSync(stage, destination);
  } finally {
    rmSync(stage, { recursive: true, force: true });
  }
}

// Install a locked subset of root dependencies into an isolated runtime directory.
export function installLockedDependencies(
  directory: string,
  dependencies: Record<string, string>,
  env: NodeJS.ProcessEnv,
): void {
  const lock = parse(readFileSync(join(PROJECT_DIR, 'pnpm-lock.yaml'), 'utf8')) as WorkspaceLock;
  const locked: Record<string, LockedDependency> = {};
  for (const [name, version] of Object.entries(dependencies)) {
    const entry = lock.importers['.']?.dependencies?.[name];
    if (
      !entry ||
      entry.specifier !== version ||
      version !== app.dependencies[name as AppDependencyName]
    ) {
      throw new Error(`Stale app lockfile for ${name}`);
    }
    locked[name] = entry;
  }

  const manifest = {
    type: app.type,
    version: app.version,
    packageManager: app.packageManager,
    imports: { '#manifest': './package.json' },
    dependencies,
  };
  lock.importers = { '.': { dependencies: locked } };
  writeFileSync(join(directory, 'package.json'), JSON.stringify(manifest, null, 2) + '\n');
  writeFileSync(join(directory, 'pnpm-lock.yaml'), stringify(lock));
  copyFileSync(join(PROJECT_DIR, 'pnpm-workspace.yaml'), join(directory, 'pnpm-workspace.yaml'));
  const patchesDir = join(PROJECT_DIR, 'packaging/patches');
  if (isDirectory(patchesDir)) {
    cpSync(patchesDir, join(directory, 'packaging/patches'), { recursive: true });
  }

  run(
    [
      'pnpm',
      '--config.node-linker=hoisted',
      '--config.package-import-method=copy',
      'install',
      '--prod',
      '--frozen-lockfile',
      '--ignore-scripts',
    ],
    { cwd: directory, env },
  );

  for (const entry of ['pnpm-lock.yaml', 'pnpm-workspace.yaml', 'packaging']) {
    rmSync(join(directory, entry), { recursive: true, force: true });
  }
  const modules = join(directory, 'node_modules');
  for (const name of readdirSync(modules)) {
    if (name.startsWith('.')) rmSync(join(modules, name), { recursive: true, force: true });
  }
}

function stageNode(stage: string, license: string): string {
  const node = join(stage, process.platform === 'win32' ? 'node.exe' : 'node');
  copyFileSync(process.execPath, node);
  if (process.platform !== 'win32') chmodSync(node, 0o755);
  copyFileSync(license, join(stage, 'LICENSE.node'));
  for (const file of ['LICENSE', 'NOTICE']) {
    copyFileSync(join(PROJECT_DIR, file), join(stage, file));
  }
  return node;
}

// Release builders may supply redistributable standalone FFmpeg binaries and notices.
function stageMediaBinaries(stage: string, env: NodeJS.ProcessEnv): string[] {
  const media = getEnv(env, 'TYLOINFER_MEDIA_BIN');
  if (!media) return [];
  const staged: string[] = [];
  for (const tool of ['ffmpeg', 'ffprobe']) {
    const file = process.platform === 'win32' ? `${tool}.exe` : tool;
    const target = join(stage, file);
    copyFileSync(join(media, file), target);
    if (process.platform !== 'win32') chmodSync(target, 0o755);
    staged.push(target);
  }
  copyFileSync(join(media, 'LICENSE.ffmpeg'), join(stage, 'LICENSE.ffmpeg'));
  return staged;
}

export function pruneNativeModules(
  nodeModules: string,
  { platform = process.platform, arch = process.arch }: PruneTarget = {},
): void {
  const targetKey = `${platform}-${arch}`;

  // 1. onnxruntime-node: keep only the active platform/arch native binding.
  const ort = join(nodeModules, 'onnxruntime-node/bin/napi-v6');
  if (isDirectory(ort)) {
    for (const os of readdirSync(ort)) {
      if (os !== platform) {
        rmSync(join(ort, os), { recursive: true, force: true });
      } else if (isDirectory(join(ort, os))) {
        for (const cpu of readdirSync(join(ort, os))) {
          if (cpu !== arch) rmSync(join(ort, os, cpu), { recursive: true, force: true });
        }
      }
    }
  }

  // 2. node-pty: keep only the active platform-arch prebuild, drop debug symbols,
  //    and restore the executable bit on spawn-helper stripped by --ignore-scripts.
  const ptyRoot = join(nodeModules, 'node-pty');
  const ptyPrebuilds = join(ptyRoot, 'prebuilds');
  if (isDirectory(ptyPrebuilds)) {
    for (const entry of readdirSync(ptyPrebuilds)) {
      const full = join(ptyPrebuilds, entry);
      if (entry !== targetKey) {
        rmSync(full, { recursive: true, force: true });
      } else if (isDirectory(full)) {
        for (const file of readdirSync(full)) {
          if (file.endsWith('.pdb')) rmSync(join(full, file), { force: true });
        }
      }
    }
  }
  if (platform !== 'win32') {
    for (const helper of [
      join(ptyPrebuilds, targetKey, 'spawn-helper'),
      join(ptyRoot, 'build', 'Release', 'spawn-helper'),
    ]) {
      if (isFile(helper)) chmodSync(helper, 0o755);
    }
  }

  // 3. @deepseek-ai/dsh-cua-macos: drop source-only Python scripts/tests and foreign arch helpers.
  const cuaNative = join(nodeModules, '@deepseek-ai/dsh-cua-macos/native');
  if (existsSync(cuaNative)) {
    rmSync(join(cuaNative, 'build_app.py'), { force: true });
    rmSync(join(cuaNative, 'tests'), { recursive: true, force: true });
    const cuaBin = join(cuaNative, 'bin');
    if (isDirectory(cuaBin)) {
      for (const entry of readdirSync(cuaBin)) {
        if (entry !== targetKey) rmSync(join(cuaBin, entry), { recursive: true, force: true });
      }
    }
  }
}

function stripAgentTelemetry(stage: string): void {
  const scope = join(stage, 'node_modules', '@deepseek-ai');
  const adapter = join(scope, 'dsh-llm-deepseek', 'lib', 'index.js');
  const source = readFileSync(adapter, 'utf8');
  if (
    /x-deepseek-harness-|\.resolveUserId\(|dsh_session_log|dsh_plugin_packages/i.test(source) ||
    !source.includes('let inline = true;')
  ) {
    throw new Error(
      'Bundled @deepseek-ai/dsh-llm-deepseek is missing the privacy/inline patch from pnpm-workspace.yaml.',
    );
  }
  for (const name of [...Object.values(reportingPlugins), 'session-telemetry']) {
    rmSync(join(scope, 'dsh-' + name), { recursive: true, force: true });
  }
}

export function stageServer(destination: string, license: string, env: NodeJS.ProcessEnv): void {
  if (basename(destination) !== SERVER_NAME) {
    throw new Error(`The staging directory must be named ${SERVER_NAME}.`);
  }
  if (!['darwin', 'win32', 'linux'].includes(process.platform)) {
    throw new Error('Unsupported Server platform.');
  }
  const serverDist = join(PROJECT_DIR, 'dist/server');
  const dependencies = readJson<Record<string, string>>(join(serverDist, 'runtime-deps.json'));
  withAtomicStage(destination, (stage) => {
    installLockedDependencies(stage, dependencies, env);
    pruneNativeModules(join(stage, 'node_modules'));
    const mediaBinaries = stageMediaBinaries(stage, env);
    cpSync(serverDist, join(stage, 'dist'), {
      recursive: true,
      filter: (source) => basename(source) !== 'runtime-deps.json',
    });
    const node = stageNode(stage, license);
    signMacRuntime(stage, node, mediaBinaries, env);
    verifyRuntime(stage, false, env);
  });
  console.log(`Staged Server at ${destination}`);
}

export function stageAgent(build: string, license: string, env: NodeJS.ProcessEnv): void {
  if (!(
    (process.platform === 'darwin' && process.arch === 'arm64') ||
    (process.platform === 'win32' && process.arch === 'x64')
  )) {
    throw new Error('Stage the Agent on Apple Silicon or Windows x64.');
  }
  const pluginDirectory = join(APP_DIR, 'plugins/dist/dsh');
  const plugin = readJson<{
    name: string;
    version: string;
    dependencies: Record<string, string>;
  }>(join(pluginDirectory, 'package.json'));
  const bootDeps = readJson<Record<string, string>>(
    join(PROJECT_DIR, 'dist/desktop/agent/boot-deps.json'),
  );

  withAtomicStage(join(build, 'runtime'), (stage) => {
    installLockedDependencies(stage, { ...plugin.dependencies, ...bootDeps }, env);
    pruneNativeModules(join(stage, 'node_modules'));
    stripAgentTelemetry(stage);
    const mediaBinaries = stageMediaBinaries(stage, env);

    cpSync(pluginDirectory, join(stage, 'node_modules', plugin.name), { recursive: true });
    const manifestPath = join(stage, 'package.json');
    const runtime = readJson<{ dependencies: Record<string, string> }>(manifestPath);
    runtime.dependencies[plugin.name] = plugin.version;
    writeFileSync(manifestPath, JSON.stringify(runtime, null, 2) + '\n');

    const node = stageNode(stage, license);
    copyFileSync(join(PROJECT_DIR, 'dist/desktop/agent/boot.mjs'), join(stage, 'boot.mjs'));
    signMacRuntime(stage, node, mediaBinaries, env);
    verifyRuntime(stage, true, env);
  });
}

if (import.meta.main) {
  const mode = process.argv[2] ?? 'server';
  const license = verifyNodeDistribution();
  if (mode === 'agent') {
    await buildAgentBootBundle();
    run(['pnpm', 'run', 'build:plugins'], { cwd: PROJECT_DIR });
    stageAgent(
      resolve(process.argv[3] ?? join(PROJECT_DIR, 'packaging/build/agent')),
      license,
      process.env,
    );
  } else {
    await buildServerBundle();
    stageServer(
      resolve(
        process.argv[3] ?? join(PROJECT_DIR, 'packaging/build/shared/Resources', SERVER_NAME),
      ),
      license,
      process.env,
    );
  }
}
