import type { App } from 'electron';
import type * as fs from 'node:fs';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { dataPaths } from '../../inference/data-dir.ts';

export interface FileSystemAccess {
  fs: typeof fs;
}
export type RuntimeLookup = FileSystemAccess & {
  execPath: string;
  resourceDir: string;
  platform: NodeJS.Platform;
  development?: boolean;
};

export function configureDesktopData(app: Pick<App, 'setPath'>, profile: 'studio' | 'agent') {
  const directory = join(dataPaths().root, profile);
  mkdirSync(directory, { recursive: true, mode: 0o700 });
  app.setPath('userData', directory);
  app.setPath('sessionData', directory);
}

function dirnameOf(value: string) {
  const index = Math.max(value.lastIndexOf('/'), value.lastIndexOf('\\'));
  return index <= 0 ? value : value.slice(0, index);
}

export function usableProgram({ fs }: FileSystemAccess, candidate: string, execPath: string) {
  let real;
  try {
    real = fs.realpathSync(candidate);
    if (!fs.statSync(real).isFile()) return false;
  } catch {
    return false;
  }
  try {
    return real !== fs.realpathSync(execPath);
  } catch {
    return true;
  } // execPath unresolvable: nothing to compare against
}

export function packagedRuntime({
  fs,
  platform,
  execPath,
  resourceDir,
  development = false,
}: RuntimeLookup) {
  const name = platform === 'win32' ? 'tyloi-host.exe' : 'tyloi-host';
  const directories = [`${resourceDir}/runtime`, resourceDir];
  if (execPath) directories.unshift(dirnameOf(execPath));
  if (development) {
    const build = join(resourceDir, '..', 'build');
    directories.push(platform === 'darwin' ? join(build, 'metal') : build);
  }
  for (const directory of directories) {
    const path = join(directory, name);
    if (usableProgram({ fs }, path, execPath)) return path;
  }
  return null;
}

type EngineEnvironmentOptions = RuntimeLookup & {
  pathSeparator: string;
  baseEnv: NodeJS.ProcessEnv;
  runtimePath: string | null;
};

export function engineEnvironment({
  fs,
  platform,
  pathSeparator,
  baseEnv,
  resourceDir,
  execPath,
  runtimePath,
}: EngineEnvironmentOptions) {
  const env = { ...baseEnv };
  if (platform === 'win32' && runtimePath) {
    const dllDir = dirnameOf(runtimePath);
    const pathKey = Object.keys(env).find((key) => key.toUpperCase() === 'PATH') ?? 'PATH';
    env[pathKey] = [dllDir, env[pathKey]].filter(Boolean).join(pathSeparator);
  }
  const metallib = `${resourceDir}/mlx.metallib`;
  if (fs.existsSync(metallib)) env.TYLOINFER_MLX_METALLIB = metallib;
  if (platform === 'darwin' && execPath) {
    const library = `${dirnameOf(dirnameOf(execPath))}/Frameworks/libmfq_avfoundation_video.dylib`;
    if (fs.existsSync(library)) env.TYLOINFER_AVFOUNDATION_VIDEO_LIBRARY = library;
  }
  return env;
}
