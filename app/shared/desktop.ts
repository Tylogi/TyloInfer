import { dirname, join } from 'node:path';

type FileSystem = typeof import('node:fs');
export type RuntimeLookup = { execPath: string; resourceDir: string; fs: FileSystem; platform: NodeJS.Platform; development?: boolean };

export function coreDataDir(app: { getPath(name: 'appData' | 'home'): string }, platform = process.platform, env = process.env) {
  const appId = 'com.tylogi.tyloinfer';
  if (platform === 'win32') return join(env.LOCALAPPDATA || join(dirname(app.getPath('appData')), 'Local'), appId);
  if (platform === 'darwin') return join(app.getPath('appData'), appId);
  return join(env.XDG_DATA_HOME || join(app.getPath('home'), '.local', 'share'), appId);
}
function dirnameOf(value: string) {
  const index = Math.max(value.lastIndexOf('/'), value.lastIndexOf('\\'));
  return index <= 0 ? value : value.slice(0, index);
}

export function usableProgram({ fs }: { fs: FileSystem }, candidate: string, execPath: string) {
  let real;
  try {
    real = fs.realpathSync(candidate);
    if (!fs.statSync(real).isFile()) return false;
  } catch { return false; }
  try { return real !== fs.realpathSync(execPath); }
  catch { return true; } // execPath unresolvable: nothing to compare against
}

export function packagedRuntime({ fs, platform, execPath, resourceDir, development = false }: RuntimeLookup) {
  const names = platform === 'darwin' ? ['mfq-decode-metal']
    : platform === 'win32' ? ['mfq-runtime.exe'] : ['mfq-runtime'];
  // Windows keeps mfq-runtime.exe next to its CUDA/PyTorch/MSVC DLLs in
  // <resources>/runtime; macOS ships mfq-decode-metal beside the executable.
  const directories = [`${resourceDir}/runtime`, resourceDir];
  if (execPath) directories.unshift(dirnameOf(execPath));
  if (development) {
    const build = join(resourceDir, '..', 'build');
    directories.push(platform === 'darwin' ? join(build, 'metal') : build);
  }
  for (const directory of directories) {
    for (const name of names) {
      const path = join(directory, name);
      if (usableProgram({ fs }, path, execPath)) return path;
    }
  }
  return null;
}

export function engineEnvironment({ fs, platform, pathSeparator, baseEnv, resourceDir, execPath, runtimePath }:
  RuntimeLookup & { pathSeparator: string; baseEnv: NodeJS.ProcessEnv; runtimePath: string | null }) {
  const env = { ...baseEnv };
  if (platform === 'win32' && runtimePath) {
    const dllDir = dirnameOf(runtimePath);
    const pathKey = Object.keys(env).find(key => key.toUpperCase() === 'PATH') ?? 'PATH';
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
