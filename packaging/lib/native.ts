import { createHash } from 'node:crypto';
import fs, {
  accessSync,
  chmodSync,
  constants,
  copyFileSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  realpathSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { join, parse, resolve } from 'node:path';
import { engineEnvironment } from '../../app/desktop/common/runtime.ts';
import {
  deleteEnv,
  getEnv,
  isDirectory,
  isFile,
  powerShell,
  PROJECT_DIR,
  run,
  setEnv,
  signBinary,
  type ReleaseContext,
} from './host.ts';

function readJson<T>(path: string): T {
  return JSON.parse(readFileSync(path, 'utf8')) as T;
}

function matchingFiles(directory: string, pattern: RegExp): string[] {
  return isDirectory(directory)
    ? readdirSync(directory).filter((name) => pattern.test(name) && isFile(join(directory, name)))
    : [];
}

function copyMatching(source: string, destination: string, pattern: RegExp): void {
  for (const name of matchingFiles(source, pattern)) {
    copyFileSync(join(source, name), join(destination, name));
  }
}

export function cudaHostOption(flag: string): string {
  // NVCC consumes the outer quoting and forwards the inner quotes to MSVC.
  if (flag.includes(',')) throw new Error('CUDA release path mappings cannot contain commas');
  const inner = `"${flag}"`;
  const escaped = inner.replace(/(\\*)"/g, (_, slashes: string) => `${slashes}${slashes}\\"`);
  return `--compiler-options=${/[ \t]/.test(inner) ? '"' + escaped + '"' : escaped}`;
}

function shellQuote(value: string): string {
  return /^[\w@%+=:,./-]+$/.test(value)
    ? value
    : "'" + value.replaceAll("'", () => "'\"'\"'") + "'";
}

function realPathOrResolved(path: string): string {
  try {
    return realpathSync(path);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
    return resolve(path);
  }
}

export function createNativeCompilerEnv(context: ReleaseContext): NodeJS.ProcessEnv {
  const { windows } = context;
  const env: NodeJS.ProcessEnv = { ...context.env };
  let native: string[] = [];

  if (windows) {
    native.push('/experimental:deterministic');
    const userProfile = getEnv(env, 'USERPROFILE', true);
    for (const [source, target] of [
      [PROJECT_DIR, '/mfq-src'],
      [userProfile, '/mfq-build/home'],
    ] as const) {
      if (!source) continue;
      const short = powerShell(
        'if ([IO.Directory]::Exists($env:TYLOINFER_SHORT_PATH)) { (New-Object -ComObject Scripting.FileSystemObject).GetFolder($env:TYLOINFER_SHORT_PATH).ShortPath }',
        { ...env, TYLOINFER_SHORT_PATH: source },
        true,
      );
      for (const spelling of new Set([
        source,
        source.replaceAll('\\', '/'),
        short,
        short.replaceAll('\\', '/'),
      ])) {
        if (spelling) native.push(`/pathmap:${spelling}=${target}`);
      }
    }
    const existingCuda = getEnv(env, 'CUDAFLAGS', true);
    setEnv(
      env,
      'CUDAFLAGS',
      [existingCuda, ...native.map(cudaHostOption)].filter(Boolean).join(' '),
      true,
    );
    native = native.map((flag) => `"${flag}"`);
    for (const name of ['CFLAGS', 'CXXFLAGS'] as const) {
      const base = getEnv(env, name, true);
      setEnv(env, name, [base, ...native].filter(Boolean).join(' ').trim(), true);
    }
    return env;
  }

  deleteEnv(env, 'TYLOINFER_MLX_ROOT', false);
  for (const [source, target] of [
    [env.HOME, '/mfq-build/home'],
    [PROJECT_DIR, '/mfq-src'],
  ] as const) {
    if (!source) continue;
    const resolved = realPathOrResolved(source);
    if (resolved === parse(resolved).root) throw new Error('refusing to remap the filesystem root');
    for (const spelling of new Set([source.replace(/[/\\]+$/, ''), resolved])) {
      native.push(`-ffile-prefix-map=${shellQuote(spelling)}=${target}`);
    }
  }
  const objective = env.OBJCXXFLAGS || env.CXXFLAGS;
  for (const [name, base] of [
    ['CFLAGS', env.CFLAGS],
    ['CXXFLAGS', env.CXXFLAGS],
    ['OBJCXXFLAGS', objective],
  ] as const) {
    env[name] = [base, ...native].filter(Boolean).join(' ').trim();
  }
  return env;
}

export function buildNative(context: ReleaseContext, cudaRoot?: string): void {
  const { windows, nativeBuild, hostTarget } = context;
  const env = createNativeCompilerEnv(context);

  const options = windows
    ? [
        `-DCMAKE_CUDA_FLAGS=${getEnv(env, 'CUDAFLAGS', true) ?? ''}`,
        `-DCMAKE_CUDA_COMPILER=${join(cudaRoot!, 'bin', 'nvcc.exe')}`,
        `-DCMAKE_CUDA_ARCHITECTURES=${context.cudaArchitectures}`,
        `-DTYLOINFER_CUDA_ARCHITECTURES=${context.cudaArchitectures}`,
        '-DTYLOINFER_BUILD_METAL_RUNTIME=OFF',
        '-DTYLOINFER_BUILD_CUDA_ENGINE=ON',
      ]
    : [
        `-DCMAKE_OBJCXX_FLAGS=${env.OBJCXXFLAGS ?? ''}`,
        '-DCMAKE_OSX_ARCHITECTURES=arm64',
        `-DCMAKE_OSX_DEPLOYMENT_TARGET=${context.deploymentTarget}`,
        '-DTYLOINFER_BUILD_METAL_RUNTIME=ON',
        '-DTYLOINFER_BUILD_PRECOMPILED_METAL=ON',
        '-DTYLOINFER_MLX_ROOT:PATH=',
        '-DTYLOINFER_MLX_METALLIB_DEFAULT:STRING=',
      ];

  run(
    [
      'cmake',
      '-S',
      join(PROJECT_DIR, 'csrc'),
      '-B',
      nativeBuild,
      '-G',
      'Ninja',
      '-DCMAKE_BUILD_TYPE=Release',
      '-DBUILD_TESTING=OFF',
      // Refresh CFLAGS and CXXFLAGS from the environment without replacing CMake's MSVC defaults (/EHsc).
      '-UCMAKE_C_FLAGS',
      '-UCMAKE_CXX_FLAGS',
      '-DTYLOINFER_BUILD_TRANSPORT=ON',
      '-DTYLOINFER_BUILD_RPC=ON',
      ...options,
    ],
    { env },
  );
  run(['cmake', '--build', nativeBuild, '--target', hostTarget, '--parallel', context.jobs], {
    env,
  });
}

export function macLibraries(context: Pick<ReleaseContext, 'nativeBuild'>): string[] {
  const libraries = ['libmlx.dylib', 'libmfq_avfoundation_video.dylib'];
  if (
    statSync(join(context.nativeBuild, 'metal/lib/libjaccl.dylib'), {
      throwIfNoEntry: false,
    })?.isFile()
  ) {
    libraries.push('libjaccl.dylib');
  }
  return libraries;
}

export function selfTestMetal(
  sidecar: string,
  metallib: string,
  environment: NodeJS.ProcessEnv,
  frameworks?: string,
): void {
  const env: NodeJS.ProcessEnv = { ...environment, TYLOINFER_MLX_METALLIB: metallib };
  if (frameworks) env.DYLD_LIBRARY_PATH = frameworks;
  run([sidecar, '--self-test-metal'], { env });
}

export function stageWindowsRuntime(context: ReleaseContext, cudaRoot: string): void {
  const { nativeBuild, nativeTarget, hostTarget, windowsRuntime, sidecar, hostSidecar, env } =
    context;
  const executable = join(nativeBuild, `${nativeTarget}.exe`);
  const host = join(nativeBuild, `${hostTarget}.exe`);
  if (!isFile(executable)) throw new Error(`native build did not create ${executable}`);
  if (!isFile(host)) throw new Error(`native build did not create ${host}`);
  copyFileSync(executable, sidecar);
  copyFileSync(host, hostSidecar);
  copyMatching(nativeBuild, windowsRuntime, /\.dll$/i);

  const cudaLibraries = [/^cudart64_.*\.dll$/i, /^cublas64_.*\.dll$/i, /^cublasLt64_.*\.dll$/i];
  const runtime = [join(cudaRoot, 'bin', 'x64'), join(cudaRoot, 'bin')].find(
    (path) => matchingFiles(path, cudaLibraries[0]!).length > 0,
  );
  if (!runtime)
    throw new Error(`the CUDA Toolkit runtime DLL directory is missing from ${cudaRoot}`);
  for (const pattern of cudaLibraries) {
    copyMatching(runtime, windowsRuntime, pattern);
    if (!matchingFiles(windowsRuntime, pattern).length) {
      throw new Error(`the CUDA Toolkit did not provide ${pattern}`);
    }
  }

  const vcRedist = getEnv(env, 'VCToolsRedistDir', true)!;
  const redist = join(vcRedist, 'x64');
  const redistributables = readdirSync(redist).filter((name) => isDirectory(join(redist, name)));
  const crt = redistributables.find((name) => /^Microsoft\.VC\d+\.CRT$/i.test(name));
  if (!crt) throw new Error(`the Visual C++ x64 CRT redistributable is missing from ${redist}`);
  copyMatching(join(redist, crt), windowsRuntime, /\.dll$/i);
  for (const name of redistributables.filter((name) => /^Microsoft\.VC\d+\.OpenMP$/i.test(name))) {
    copyMatching(join(redist, name), windowsRuntime, /\.dll$/i);
  }
  if (!isFile(join(windowsRuntime, 'tyloi-runtime.dll')))
    throw new Error('Missing staged tyloi-runtime.dll');
  // Check the staged binaries before parallel tests race their first launch on Windows.
  run([hostSidecar, '--help'], { env, capture: true });
}

export function stageMacRuntime(context: ReleaseContext): void {
  const {
    env,
    nativeBuild,
    hostTarget,
    sidecar,
    hostSidecar,
    frameworks,
    resources,
    signingIdentity,
  } = context;
  const backend = join(nativeBuild, 'metal');
  const executable = join(backend, 'tyloi-engine');
  const host = join(backend, hostTarget);
  accessSync(executable, constants.X_OK);
  copyFileSync(executable, sidecar);
  chmodSync(sidecar, 0o755);
  accessSync(host, constants.X_OK);
  copyFileSync(host, hostSidecar);
  chmodSync(hostSidecar, 0o755);

  const libs = macLibraries(context);
  for (const name of libs) {
    const video = name === 'libmfq_avfoundation_video.dylib';
    const target = join(frameworks, name);
    copyFileSync(join(video ? backend : join(backend, 'lib'), name), target);
    chmodSync(target, video ? 0o755 : 0o644);
  }

  const metallib = join(resources, 'mlx.metallib');
  copyFileSync(join(backend, 'lib', 'mlx.metallib'), metallib);
  const metalSource = join(backend, 'lib', 'mfq-metal');
  const manifest = join(metalSource, 'manifest.json');
  const { libraries } = readJson<{ libraries?: { file: string; sha256: string }[] }>(manifest);
  if (!libraries?.length) throw new Error('Missing precompiled Metal libraries');
  const metal = join(resources, 'mfq-metal');
  mkdirSync(metal, { recursive: true });
  copyFileSync(manifest, join(metal, 'manifest.json'));
  for (const { file, sha256 } of libraries) {
    if (!/^[a-f0-9]{64}\.metallib$/.test(file)) throw new Error('Invalid Metal library name');
    const bytes = readFileSync(join(metalSource, file));
    if (createHash('sha256').update(bytes).digest('hex') !== sha256) {
      throw new Error(`Invalid Metal library: ${file}`);
    }
    writeFileSync(join(metal, file), bytes);
  }

  for (const binary of [sidecar, hostSidecar]) {
    run(['install_name_tool', '-add_rpath', '@executable_path/../Frameworks', binary], { env });
  }
  for (const binary of [...libs.map((name) => join(frameworks, name)), sidecar, hostSidecar]) {
    signBinary(binary, signingIdentity, env);
  }
  for (const binary of [sidecar, hostSidecar]) {
    if (!run(['lipo', '-archs', binary], { env, capture: true }).split(/\s+/).includes('arm64')) {
      throw new Error(`${binary} is not arm64`);
    }
  }
  selfTestMetal(hostSidecar, metallib, env, frameworks);
}

export function nativeTestEnvironment(context: ReleaseContext): NodeJS.ProcessEnv {
  const env = engineEnvironment({
    fs,
    platform: context.windows ? 'win32' : 'darwin',
    pathSeparator: context.windows ? ';' : ':',
    baseEnv: context.env,
    resourceDir: context.resources,
    execPath: context.hostSidecar,
    runtimePath: context.hostSidecar,
  });
  env.TYLOINFER_TEST_HOST = context.hostSidecar;
  if (!context.windows) env.TYLOINFER_METAL_LIBRARY_DIR = join(context.resources, 'mfq-metal');
  return env;
}
