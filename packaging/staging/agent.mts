import { stageDependencies } from './dependencies.mts';
import { spawnSync } from 'node:child_process';
import { chmodSync, closeSync, cpSync, copyFileSync, existsSync, mkdirSync, mkdtempSync, openSync, readdirSync, readFileSync, readSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';

const packaging = dirname(import.meta.dirname);
const app = resolve(packaging, '../app');
const root = resolve(app, '..');
const windows = process.platform === 'win32';
const platform = windows ? 'windows' : process.platform;
const [major, minor = 0, patch = 0] = process.versions.node.split('.').map(Number);
if (major !== 24 || minor < 22 || (minor === 22 && patch < 3)) throw new Error('Build with the official Node.js 24 distribution (24.22.3 or newer).');
if (!((platform === 'darwin' && process.arch === 'arm64') || (windows && process.arch === 'x64'))) {
  throw new Error('Stage the Agent with native Node on the target architecture (Apple Silicon or Windows x64).');
}
const nodeDir = dirname(process.execPath);
const nodeLicense = [join(nodeDir, 'LICENSE'), join(nodeDir, '..', 'LICENSE')].find(existsSync);
if (!nodeLicense) throw new Error('Use the official Node.js archive with its LICENSE alongside node.exe or above bin/node.');

function run(command: string, args: string[], cwd: string) {
  // Windows pnpm is a .cmd file; only fixed commands and shell-safe relative arguments use cmd.
  const cmd = windows && command === 'pnpm';
  const result = spawnSync(cmd ? 'cmd.exe' : command, cmd ? ['/d', '/c', command, ...args] : args, { cwd, stdio: 'inherit' });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`${command} failed (exit ${result.status ?? result.signal}).`);
}

function signMacRuntime(stage: string, node: string) {
  const identity = process.env.APPLE_SIGNING_IDENTITY;
  if (platform !== 'darwin' || !identity || identity === '-') return;
  const sign = (path: string, options: string[] = []) => run('codesign', ['--force', '--sign', identity, '--options', 'runtime', '--timestamp', ...options, path], stage);
  const machO = new Set([0xfeedface, 0xfeedfacf, 0xcefaedfe, 0xcffaedfe, 0xcafebabe, 0xcafebabf, 0xbebafeca, 0xbfbafeca]);
  const magic = Buffer.alloc(4);
  function signNative(dir: string) {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      // Keep upstream-signed helpers (including their entitlements and TCC identity) intact.
      if (entry.isDirectory() && !entry.name.endsWith('.app')) signNative(path);
      if (!entry.isFile() || (!/\.(node|dylib|so)$/.test(entry.name) && !(statSync(path).mode & 0o111))) continue;
      const fd = openSync(path, 'r');
      try {
        if (readSync(fd, magic, 0, 4, 0) === 4 && machO.has(magic.readUInt32BE())) sign(path);
      } finally {
        closeSync(fd);
      }
    }
  }
  signNative(join(stage, 'node_modules'));
  if (process.env.TYLOINFER_MEDIA_BIN) for (const tool of ['ffmpeg','ffprobe']) sign(join(stage,tool));
  sign(node, ['--entitlements', join(packaging, 'macos', 'node-entitlements.plist')]);
}

const build = join(packaging, 'build', 'agent');
mkdirSync(build, { recursive: true });
const stage = mkdtempSync(join(build, '.stage-'));
try {
  run('pnpm', ['run', 'build:plugins'], app);
  stageDependencies(stage, ['@deepseek-ai/dsh', '@deepseek-ai/dsh-app-boot', '@deepseek-ai/dsh-base', '@deepseek-ai/dsh-web-app', '@deepseek-ai/schemastery', '@deepseek-ai/dsh-llm', 'onnxruntime-node', 'fflate', 'pdfjs-dist', 'saxes'], run);
  // The installed DSH helper uses native/bin. Its source-only builder and tests are unused.
  const helper = join(stage, 'node_modules/@deepseek-ai/dsh-cua-macos/native');
  rmSync(join(helper, 'build_app.py'), { force: true });
  rmSync(join(helper, 'tests'), { recursive: true, force: true });
  const pluginDirectory = join(app, 'plugins/dist/dsh');
  const plugin = JSON.parse(readFileSync(join(pluginDirectory, 'package.json'), 'utf8')) as { name: string; version: string };
  cpSync(pluginDirectory, join(stage, 'node_modules', plugin.name), { recursive: true });
  // DSH discovers modules by traversing declared installation dependencies.
  const manifestPath = join(stage, 'package.json');
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8')) as { dependencies: Record<string, string> };
  manifest.dependencies[plugin.name] = plugin.version;
  writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + '\n');

  const node = join(stage, windows ? 'node.exe' : 'node');
  copyFileSync(process.execPath, node);
  if (!windows) chmodSync(node, 0o755);
  copyFileSync(nodeLicense, join(stage, 'LICENSE.node'));
  for (const file of ['LICENSE', 'NOTICE']) copyFileSync(join(root, file), join(stage, file));
  copyFileSync(join(app, 'dist/desktop/agent/boot.mjs'), join(stage, 'boot.mjs'));
  run(node, ['node_modules/@deepseek-ai/dsh-subprocess-local/scripts/ensure-spawn-helper.mjs'], stage);
  run(node, ['boot.mjs'], stage);
  signMacRuntime(stage, node);
  const runtime = join(build, 'runtime');
  rmSync(runtime, { recursive: true, force: true });
  renameSync(stage, runtime);
} finally {
  rmSync(stage, { recursive: true, force: true });
}
