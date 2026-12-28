import {
  chmodSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
} from 'node:fs';
import { dirname, join } from 'node:path';
import { APP_DIR, getEnv, isDirectory, isFile, PROJECT_DIR, run } from '../lib/host.ts';

export interface PruneTarget {
  platform?: NodeJS.Platform;
  arch?: string;
}

export function withAtomicStage(destination: string, populate: (stageDir: string) => void): void {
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

export function stageNode(stage: string, license: string): string {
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
export function stageMediaBinaries(stage: string, env: NodeJS.ProcessEnv): string[] {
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

export function verifyRuntime(directory: string, agent: boolean, env: NodeJS.ProcessEnv): void {
  const manifest = JSON.parse(readFileSync(join(directory, 'package.json'), 'utf8')) as {
    dependencies?: Record<string, string>;
  };
  for (const name of Object.keys(manifest.dependencies ?? {})) {
    if (
      !statSync(join(directory, 'node_modules', name, 'package.json'), {
        throwIfNoEntry: false,
      })?.isFile()
    ) {
      throw new Error(`Missing runtime dependency ${name} in ${directory}`);
    }
  }
  const node = join(directory, process.platform === 'win32' ? 'node.exe' : 'node');
  run([node, ...(agent ? ['boot.mjs'] : ['dist/main.js', '--help'])], {
    cwd: directory,
    env,
    capture: true,
  });
}

export { APP_DIR };
