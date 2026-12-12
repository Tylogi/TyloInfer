import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  accessSync, chmodSync, constants, copyFileSync, cpSync, createReadStream, mkdirSync,
  mkdtempSync, readFileSync, readdirSync, realpathSync, renameSync, rmSync, rmdirSync,
  statSync, writeFileSync,
} from 'node:fs';
import { availableParallelism, tmpdir, totalmem } from 'node:os';
import { basename, delimiter, dirname, join, parse, posix, relative, resolve, sep } from 'node:path';
import { parseArgs } from 'node:util';

const PACKAGING = import.meta.dirname;
const PROJECT = dirname(PACKAGING);
const APP = join(PROJECT, 'app');
const DESKTOP = join(APP, 'desktop');
const DESKTOP_DIST = join(APP, 'dist', 'desktop');
const SERVER_NAME = 'tyloinfer-server';
const ADAPTER_NAME = 'model-adapter';

const flags = (flag, names) => names.flatMap(name => [flag, name]);
const PYINSTALLER_ARGS = [
  ...flags('--collect-data', ['tyloinfer.server', 'tyloinfer._gyro']),
  ...flags('--collect-all', [
    'av', 'PIL', 'pydantic', 'pyarrow', 'pandas', 'sympy', 'regex', 'loguru', 'antlr4', 'yaml',
    'huggingface_hub', 'modelscope_hub', 'transformers', 'soundfile', 's3tokenizer', 'stepaudio2',
    'hyperpyyaml', 'onnxruntime',
  ]),
  ...flags('--copy-metadata', ['huggingface-hub', 'modelscope-hub']),
  ...flags('--exclude-module', ['tiktoken', 'minicpmo_utils']),
];

export function parseArguments(args, platform = process.platform) {
  const { values } = parseArgs({
    args,
    options: {
      app: { type: 'string', default: 'studio' },
      target: { type: 'string' },
      clean: { type: 'boolean' },
      help: { type: 'boolean', short: 'h' },
    },
  });
  if (values.help) return { help: true };
  const { app, clean = false } = values;
  const target = values.target ?? { darwin: 'macos', win32: 'windows' }[platform];
  if (!['studio', 'agent'].includes(app)) throw new Error('--app must be studio or agent');
  if (!['macos', 'windows'].includes(target)) throw new Error('--target must be macos or windows');
  return { app, target, clean };
}

export function newContext({ app, target, clean }, environment = process.env) {
  const windows = target === 'windows';
  const env = Object.fromEntries(Object.entries(environment).map(([key, value]) => [
    windows ? key.toUpperCase() : key, value,
  ]));
  const buildRoot = join(PACKAGING, 'build');
  const build = join(buildRoot, 'shared');
  const resources = join(build, 'Resources');
  const serverDir = join(resources, SERVER_NAME);
  const sidecars = join(build, 'sidecars');
  const frameworks = join(build, 'Frameworks');
  const windowsRuntime = join(build, 'windows-runtime');
  const venv = resolve(env.TYLOINFER_RELEASE_VENV || join(PACKAGING, '.venv'));
  const venvBin = join(venv, windows ? 'Scripts' : 'bin');
  const suffix = windows ? '.exe' : '';
  const nativeTarget = 'tyloi-engine';
  const hostTarget = 'tyloi-host';
  // The largest CUDA translation units need several GiB each.
  const cpus = availableParallelism();
  const jobs = env.TYLOINFER_RELEASE_JOBS ||
    String(windows ? Math.max(1, Math.min(cpus, Math.floor(totalmem() / (5 * 1024 ** 3)))) : cpus);
  return {
    windows, app, env, build, resources, serverDir, sidecars, frameworks, windowsRuntime,
    clean: clean || (!windows && app === 'studio'),
    output: resolve(env.TYLOINFER_RELEASE_OUTPUT_DIR ||
      join(PACKAGING, 'dist', app === 'agent' ? 'agent' : '')),
    desktopBuild: join(buildRoot, app),
    venv, venvBin, python: join(venvBin, `python${suffix}`), pyinstaller: join(venvBin, `pyinstaller${suffix}`),
    server: join(serverDir, `node${suffix}`), serverEntry: join(serverDir, 'dist', 'main.js'),
    modelAdapter: join(app === 'agent' ? resources : serverDir, ADAPTER_NAME, `${ADAPTER_NAME}${suffix}`),
    nativeBuild: join(build, 'runtime'), nativeTarget, hostTarget,
    sidecar: join(windows ? windowsRuntime : sidecars, `${nativeTarget}${suffix}`),
    hostSidecar: join(windows ? windowsRuntime : sidecars, `${hostTarget}${suffix}`),
    pyinstallerBuild: join(build, 'pyinstaller'), spec: join(build, 'spec'),
    deploymentTarget: env.TYLOINFER_RELEASE_MACOS_DEPLOYMENT_TARGET ?? '26.2',
    signingIdentity: env.TYLOINFER_RELEASE_SIGNING_IDENTITY || env.APPLE_SIGNING_IDENTITY || '-',
    cudaArchitectures: env.TYLOINFER_RELEASE_CUDA_ARCHITECTURES || '80-real;86-real;89',
    jobs,
  };
}

function run([command, ...args], { cwd, env, capture = false } = {}) {
  const result = spawnSync(command, args, {
    cwd, env, encoding: 'utf8', windowsHide: true,
    stdio: capture ? ['ignore', 'pipe', 'pipe'] : 'inherit',
  });
  const display = [command, ...args].join(' ');
  if (result.error) throw new Error(`could not run ${display}: ${result.error.message}`);
  if (result.status !== 0) {
    const details = [result.stdout, result.stderr].map(part => part?.trim()).filter(Boolean).join('\n');
    throw new Error(`command failed (${result.status ?? result.signal}): ${display}${details ? '\n' + details : ''}`);
  }
  return capture ? result.stdout.trim() : '';
}

function runPnpm(context, args, env = context.env) {
  // Only fixed command tokens go through cmd.exe. Paths go in cwd or to Node directly.
  const command = context.windows ? ['cmd.exe', '/d', '/v:off', '/c', 'pnpm.cmd'] : ['pnpm'];
  run([...command, ...args], { cwd: APP, env });
}

function powerShell(script, env, capture = false) {
  return run([
    'powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
    `$ErrorActionPreference = 'Stop'; [Console]::OutputEncoding = [Text.Encoding]::UTF8; ${script}`,
  ], { env, capture });
}

const isFile = path => statSync(path, { throwIfNoEntry: false })?.isFile() ?? false;
const isDirectory = path => statSync(path, { throwIfNoEntry: false })?.isDirectory() ?? false;
const mkdir = path => mkdirSync(path, { recursive: true });
const removeDirectory = path => rmSync(path, { recursive: true, force: true });
const readJson = path => JSON.parse(readFileSync(path, 'utf8'));

function findCommand(name, context) {
  if (context.windows) {
    for (const entry of (context.env.PATH ?? '').split(delimiter).filter(Boolean)) {
      const path = resolve(entry.replace(/^"(.*)"$/, '$1'), name);
      if (isFile(path)) return path;
    }
    return undefined;
  }
  const result = spawnSync('/bin/sh', ['-c', 'command -v "$1"', 'sh', name], {
    env: context.env, encoding: 'utf8',
  });
  return result.status === 0 ? result.stdout.trim() : undefined;
}

function addToPath(env, directory) {
  if (!isDirectory(directory)) return;
  const entries = (env.PATH ?? '').split(delimiter).filter(entry => entry && entry !== directory);
  env.PATH = [directory, ...entries].join(delimiter);
}

function preflight(context) {
  const { windows, env } = context;
  if (windows && (process.platform !== 'win32' || process.arch !== 'x64')) {
    throw new Error('this release target requires x64 Windows');
  }
  if (!windows && (process.platform !== 'darwin' || process.arch !== 'arm64')) {
    throw new Error('this release target requires native Apple Silicon macOS');
  }

  const commands = windows ? [
    'uv.exe', 'cmake.exe', 'ninja.exe', 'pnpm.cmd', 'powershell.exe', 'cl.exe', 'nvcc.exe',
    ...(context.app === 'studio' ? ['makensis.exe'] : []),
  ] : ['uv', 'cmake', 'ninja', 'pnpm', 'codesign', 'hdiutil', 'install_name_tool', 'lipo', 'xcrun'];
  for (const name of commands) {
    if (!findCommand(name, context)) throw new Error(`${name} is required on PATH; prepare the build toolchain`);
  }
  if (!windows) {
    for (const shader of ['metal', 'metallib']) run(['xcrun', '--find', shader], { env, capture: true });
    return;
  }

  const cuda = env.CUDA_PATH && resolve(env.CUDA_PATH);
  const nvcc = cuda && join(cuda, 'bin', 'nvcc.exe');
  if (!nvcc || !isFile(nvcc)) throw new Error('set CUDA_PATH to the CUDA Toolkit to package (must contain bin/nvcc.exe)');
  const configuredNvcc = findCommand('nvcc.exe', context);
  if (!configuredNvcc || realpathSync(configuredNvcc).toLowerCase() !== realpathSync(nvcc).toLowerCase()) {
    throw new Error('nvcc on PATH must match CUDA_PATH; select one CUDA Toolkit in the build terminal');
  }
  if (!env.VCTOOLSREDISTDIR || !isDirectory(join(env.VCTOOLSREDISTDIR, 'x64'))) {
    throw new Error('VCToolsRedistDir must point to the MSVC redistributables; use an x64 VS developer terminal');
  }
  context.cuda = cuda;
}

function initializeStaging(context) {
  const { windows, clean, build, resources, frameworks, sidecars, windowsRuntime, env } = context;
  if (clean) {
    // Published artifacts live outside staging.
    removeDirectory(build);
    removeDirectory(context.desktopBuild);
  }
  for (const path of [context.nativeBuild, context.pyinstallerBuild, context.spec,
    sidecars, resources, context.output, windows ? windowsRuntime : frameworks]) mkdir(path);
  if (windows) {
    const temporary = join(build, 'tmp');
    mkdir(temporary);
    env.TEMP = temporary;
    env.TMP = temporary;
    env.PYINSTALLER_CONFIG_DIR = join(build, 'pyinstaller-cache');
  }
}

function createReleaseEnvironment(context) {
  const { env, python, venv, venvBin, windows, pyinstaller } = context;
  env.VIRTUAL_ENV = venv;
  env.TYLOINFER_ADAPTER_PYTHON = python;
  addToPath(env, venvBin);
  if (env.TYLOINFER_RELEASE_REUSE_VENV === '1') {
    for (const path of [python, pyinstaller]) {
      try {
        accessSync(path, windows ? constants.R_OK : constants.X_OK);
      } catch {
        throw new Error(`reused release environment has no usable ${basename(path)}: ${path}`);
      }
    }
    return;
  }
  if (windows && isFile(python)) {
    // Exclusive write access detects a running release Python before uv clears the environment.
    try {
      powerShell("[IO.File]::Open($env:TYLOINFER_CHECK_FILE, 'Open', 'Write', 'None').Dispose()",
        { ...env, TYLOINFER_CHECK_FILE: python }, true);
    } catch (error) {
      throw new Error(`release Python environment is in use or not writable: ${venv}\n${error.message}`);
    }
  }
  run(['uv', 'venv', '--clear', '--python', env.TYLOINFER_RELEASE_PYTHON ?? '3.12', venv], { cwd: PROJECT, env });
  run(['uv', 'sync', '--project', join(PROJECT, 'tyloinfer'), '--locked', '--active', '--no-default-groups',
    '--no-editable', '--group', 'release', ...(windows ? [] : ['--extra', 'metal']),
    '--extra', 'minicpmo45-realtime'], { cwd: PROJECT, env });
  for (const path of [python, pyinstaller]) {
    if (!isFile(path)) throw new Error(`uv did not install ${basename(path)} into the release environment`);
  }
}

export function cudaHostOption(flag) {
  // NVCC consumes the outer quoting and forwards the inner quotes to MSVC.
  if (flag.includes(',')) throw new Error('CUDA release path mappings cannot contain commas');
  const inner = `"${flag}"`;
  const escaped = inner.replace(/(\\*)"/g, (_, slashes) => `${slashes}${slashes}\\"`);
  return `--compiler-options=${/[ \t]/.test(inner) ? '"' + escaped + '"' : escaped}`;
}

function shellQuote(value) {
  return /^[\w@%+=:,./-]+$/.test(value) ? value : "'" + value.replaceAll("'", () => "'\"'\"'") + "'";
}

function realPathOrResolved(path) {
  try {
    return realpathSync(path);
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
    return resolve(path);
  }
}

function configureReleasePaths(context) {
  const { env, windows } = context;
  let native = [];
  if (windows) {
    native.push('/experimental:deterministic');
    for (const [source, target] of [[PROJECT, '/mfq-src'], [env.USERPROFILE, '/mfq-build/home']]) {
      if (!source) continue;
      const short = powerShell(
        "if ([IO.Directory]::Exists($env:TYLOINFER_SHORT_PATH)) { (New-Object -ComObject Scripting.FileSystemObject).GetFolder($env:TYLOINFER_SHORT_PATH).ShortPath }",
        { ...env, TYLOINFER_SHORT_PATH: source }, true,
      );
      for (const spelling of new Set([source, source.replaceAll('\\', '/'), short, short.replaceAll('\\', '/')])) {
        if (spelling) native.push(`/pathmap:${spelling}=${target}`);
      }
    }
    env.CUDAFLAGS = [env.CUDAFLAGS, ...native.map(cudaHostOption)].filter(Boolean).join(' ');
    native = native.map(flag => `"${flag}"`);
  } else {
    const pythonRoot = run([context.python, '-c', 'import sys; print(sys.base_prefix)'], { env, capture: true });
    for (const [source, target] of [[env.HOME, '/mfq-build/home'], [pythonRoot, '/mfq-build/python'],
      [context.venv, '/mfq-build/venv'], [PROJECT, '/mfq-src']]) {
      if (!source) continue;
      const resolved = realPathOrResolved(source);
      if (resolved === parse(resolved).root) throw new Error('refusing to remap the filesystem root');
      for (const spelling of new Set([source.replace(/[/\\]+$/, ''), resolved])) {
        native.push(`-ffile-prefix-map=${shellQuote(spelling)}=${target}`);
      }
    }
  }
  const objective = env.OBJCXXFLAGS || env.CXXFLAGS;
  for (const [name, base] of [['CFLAGS', env.CFLAGS], ['CXXFLAGS', env.CXXFLAGS], ['OBJCXXFLAGS', objective]]) {
    env[name] = [base, ...native].filter(Boolean).join(' ').trim();
  }
}

function stageLicenses(context) {
  const licenses = join(context.resources, 'licenses');
  mkdir(licenses);
  copyFileSync(join(PROJECT, 'LICENSE'), join(licenses, 'TyloInfer-Apache-2.0.txt'));
  copyFileSync(join(PROJECT, 'NOTICE'), join(licenses, 'NOTICE.txt'));
  for (const name of readdirSync(join(PROJECT, 'LICENSES')).filter(name => name.endsWith('.txt')).sort()) {
    copyFileSync(join(PROJECT, 'LICENSES', name), join(licenses, name));
  }
}

function mlxRoot(context) {
  const root = run([context.python, '-c', 'import mlx; print(next(iter(mlx.__path__)))'], {
    env: context.env, capture: true,
  });
  for (const name of ['libmlx.dylib', 'libjaccl.dylib', 'mlx.metallib']) {
    const file = join(root, 'lib', name);
    if (!isFile(file)) throw new Error(`missing MLX runtime file: ${file}`);
  }
  return root;
}

function buildNative(context, mlx) {
  const { windows, env, nativeBuild, hostTarget } = context;
  const options = windows ? [
    `-DCMAKE_CUDA_FLAGS=${env.CUDAFLAGS ?? ''}`,
    `-DCMAKE_CUDA_COMPILER=${join(context.cuda, 'bin', 'nvcc.exe')}`,
    `-DCMAKE_CUDA_ARCHITECTURES=${context.cudaArchitectures}`,
    `-DTYLOINFER_CUDA_ARCHITECTURES=${context.cudaArchitectures}`,
    '-DTYLOINFER_BUILD_METAL_RUNTIME=OFF', '-DTYLOINFER_BUILD_CUDA_ENGINE=ON',
  ] : [
    `-DCMAKE_OBJCXX_FLAGS=${env.OBJCXXFLAGS}`, '-DCMAKE_OSX_ARCHITECTURES=arm64',
    `-DCMAKE_OSX_DEPLOYMENT_TARGET=${context.deploymentTarget}`,
    '-DTYLOINFER_BUILD_METAL_RUNTIME=ON', '-DTYLOINFER_BUILD_PRECOMPILED_METAL=ON',
    `-DTYLOINFER_MLX_ROOT=${mlx}`, '-DTYLOINFER_MLX_METALLIB_DEFAULT:STRING=',
  ];
  run(['cmake', '-S', join(PROJECT, 'csrc'), '-B', nativeBuild, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
    `-DCMAKE_C_FLAGS=${env.CFLAGS}`, `-DCMAKE_CXX_FLAGS=${env.CXXFLAGS}`,
    '-DTYLOINFER_BUILD_TRANSPORT=ON', ...options], { env });
  run(['cmake', '--build', nativeBuild, '--target', hostTarget,
    ...(windows ? ['--config', 'Release'] : []), '--parallel', context.jobs], { env });
}

const matchingFiles = (directory, pattern) => isDirectory(directory)
  ? readdirSync(directory).filter(name => pattern.test(name) && isFile(join(directory, name)))
  : [];

function copyMatching(source, destination, pattern) {
  for (const name of matchingFiles(source, pattern)) {
    copyFileSync(join(source, name), join(destination, name));
  }
}

function stageWindowsRuntime(context) {
  const { nativeBuild, nativeTarget, hostTarget, windowsRuntime, sidecar, hostSidecar, cuda, env } = context;
  const executable = join(nativeBuild, `${nativeTarget}.exe`);
  const host = join(nativeBuild, `${hostTarget}.exe`);
  if (!isFile(executable)) throw new Error(`native build did not create ${executable}`);
  if (!isFile(host)) throw new Error(`native build did not create ${host}`);
  removeDirectory(windowsRuntime);
  mkdir(windowsRuntime);
  copyFileSync(executable, sidecar);
  copyFileSync(host, hostSidecar);
  copyMatching(nativeBuild, windowsRuntime, /\.dll$/i);

  const cudaLibraries = [/^cudart64_.*\.dll$/i, /^cublas64_.*\.dll$/i, /^cublasLt64_.*\.dll$/i];
  const runtime = [join(cuda, 'bin', 'x64'), join(cuda, 'bin')]
    .find(path => matchingFiles(path, cudaLibraries[0]).length > 0);
  if (!runtime) throw new Error(`the CUDA Toolkit runtime DLL directory is missing from ${cuda}`);
  for (const pattern of cudaLibraries) {
    copyMatching(runtime, windowsRuntime, pattern);
    if (!matchingFiles(windowsRuntime, pattern).length) throw new Error(`the CUDA Toolkit did not provide ${pattern}`);
  }

  const redist = join(env.VCTOOLSREDISTDIR, 'x64');
  const redistributables = readdirSync(redist).filter(name => isDirectory(join(redist, name)));
  const crt = redistributables.find(name => /^Microsoft\.VC\d+\.CRT$/i.test(name));
  if (!crt) throw new Error(`the Visual C++ x64 CRT redistributable is missing from ${redist}`);
  copyMatching(join(redist, crt), windowsRuntime, /\.dll$/i);
  for (const name of redistributables.filter(name => /^Microsoft\.VC\d+\.OpenMP$/i.test(name))) {
    copyMatching(join(redist, name), windowsRuntime, /\.dll$/i);
  }
  if (!matchingFiles(windowsRuntime, /\.dll$/i).length) throw new Error('no native runtime DLLs were staged');
}

function selfTestMetal(sidecar, metallib, environment, frameworks) {
  const env = { ...environment, TYLOINFER_MLX_METALLIB: metallib };
  if (frameworks) env.DYLD_LIBRARY_PATH = frameworks;
  run([sidecar, '--self-test-metal'], { env });
}

const MAC_LIBRARIES = ['libmlx.dylib', 'libjaccl.dylib', 'libmfq_avfoundation_video.dylib'];

function stageMacRuntime(context, mlx) {
  const { env, nativeBuild, hostTarget, sidecar, hostSidecar, frameworks, resources, signingIdentity } = context;
  const backend = join(nativeBuild, 'metal');
  const executable = join(backend, 'tyloi-engine');
  const host = join(backend, hostTarget);
  accessSync(executable, constants.X_OK);
  copyFileSync(executable, sidecar);
  chmodSync(sidecar, 0o755);
  accessSync(host, constants.X_OK);
  copyFileSync(host, hostSidecar);
  chmodSync(hostSidecar, 0o755);
  for (const name of MAC_LIBRARIES) {
    const video = name === 'libmfq_avfoundation_video.dylib';
    const target = join(frameworks, name);
    copyFileSync(join(video ? backend : join(mlx, 'lib'), name), target);
    chmodSync(target, video ? 0o755 : 0o644);
  }
  const metallib = join(resources, 'mlx.metallib');
  copyFileSync(join(mlx, 'lib', 'mlx.metallib'), metallib);
  const metalSource = join(backend, 'lib', 'mfq-metal');
  const manifest = statSync(join(metalSource, 'manifest.json'), { throwIfNoEntry: false });
  if (!manifest?.isFile() || !manifest.size) {
    throw new Error('native build did not create the precompiled MFQ Metal libraries');
  }
  const metal = join(resources, 'mfq-metal');
  removeDirectory(metal);
  cpSync(metalSource, metal, { recursive: true, dereference: true });

  for (const binary of [sidecar, hostSidecar]) {
    run(['install_name_tool', '-add_rpath', '@executable_path/../Frameworks', binary], { env });
  }
  for (const binary of [...MAC_LIBRARIES.map(name => join(frameworks, name)), sidecar, hostSidecar]) {
    run(['codesign', '--force', '--sign', signingIdentity, binary], { env });
    run(['codesign', '--verify', '--strict', '--verbose=2', binary], { env });
  }
  for (const binary of [sidecar, hostSidecar]) {
    if (!run(['lipo', '-archs', binary], { env, capture: true }).split(/\s+/).includes('arm64'))
      throw new Error(`${binary} is not arm64`);
  }
  selfTestMetal(hostSidecar, metallib, env, frameworks);
}

function buildServer(context) {
  const { env, signingIdentity, serverDir, server, serverEntry } = context;
  run([process.execPath, join(PACKAGING, 'staging', 'server.mjs'), serverDir], {
    env: { ...env, APPLE_SIGNING_IDENTITY: signingIdentity },
  });
  run([server, serverEntry, '--help'], { env });
  console.log(`built ${server}`);
}

function buildModelAdapter(context) {
  const { env, windows, signingIdentity, pyinstaller, modelAdapter } = context;
  const extras = windows ? ['--collect-all', 'tokenizers'] : [
    '--target-architecture', 'arm64', ...flags('--collect-all', ['mlx', 'mlx_lm', 'socksio']),
    '--copy-metadata', 'requests',
  ];
  if (!windows && signingIdentity !== '-') extras.push('--codesign-identity', signingIdentity);
  run([pyinstaller, '--noconfirm', '--clean', '--onedir', '--name', ADAPTER_NAME,
    ...PYINSTALLER_ARGS, ...extras, '--distpath', dirname(dirname(modelAdapter)),
    '--workpath', context.pyinstallerBuild, '--specpath', context.spec,
    join(APP, 'python', 'adapters', 'model_worker.py')], { env });

  if (!isFile(modelAdapter)) throw new Error(`PyInstaller did not create ${modelAdapter}`);
  if (!windows) {
    // libmlx resolves its metallib next to the dylib, which PyInstaller hoists to _internal.
    const internal = join(dirname(modelAdapter), '_internal');
    const metallib = join(internal, 'mlx', 'lib', 'mlx.metallib');
    if (!isFile(metallib)) throw new Error('PyInstaller did not collect the MLX default metallib');
    renameSync(metallib, join(internal, 'mlx.metallib'));
    run(['codesign', '--verify', '--strict', '--verbose=2', modelAdapter], { env });
  }
  console.log(`built ${modelAdapter}`);
}

function studioVersion(version) {
  function git(...args) {
    const result = spawnSync('git', args, { cwd: PROJECT, encoding: 'utf8', windowsHide: true });
    return result.status === 0 ? result.stdout.trim() : '';
  }
  const modified = Boolean(git('status', '--porcelain', '--untracked-files=normal'));
  if (!modified && git('tag', '--points-at', 'HEAD').split(/\r?\n/).includes(`v${version}`)) return version;
  return `${version}+dev.${git('rev-parse', '--short=8', 'HEAD') || 'local'}${modified ? '.modified' : ''}`;
}

export function desktopConfig(context, electronVersion) {
  const agent = context.app === 'agent';
  const assets = join(PACKAGING, context.windows ? 'windows' : 'macos');
  const icon = join(assets, context.windows ? 'icon.ico' : 'icon.icns');
  const resource = (from, to) => ({ from, to });
  const product = agent ? 'TyloInfer Agent' : 'TyloInfer';
  const config = {
    appId: agent ? 'com.tylogi.tyloinfer.agent' : 'com.tylogi.tyloinfer',
    productName: product,
    electronVersion,
    npmRebuild: false,
    directories: { output: join(context.desktopBuild, 'out'), buildResources: assets },
    extraResources: [
      agent ? resource(dirname(context.modelAdapter), ADAPTER_NAME) : resource(context.serverDir, SERVER_NAME),
      resource(join(context.resources, 'licenses'), 'licenses'),
      agent ? resource(join(context.desktopBuild, 'runtime'), 'agent-runtime') : resource(join(APP, 'web', 'dist'), 'web-ui'),
    ],
  };
  if (context.windows) {
    config.win = { icon, executableName: agent ? 'tyloinfer-agent' : 'tyloinfer' };
    config.nsis = {
      artifactName: product + '_${version}_x64-setup.exe',
      differentialPackage: false,
      installerIcon: icon,
      uninstallerIcon: icon,
      installerLanguages: ['en_US', 'zh_CN'],
    };
    config.extraResources.push(resource(context.windowsRuntime, 'runtime'));
  } else {
    const signed = context.signingIdentity !== '-';
    config.mac = {
      icon,
      identity: context.signingIdentity.replace(/^Developer ID Application: /, ''),
      hardenedRuntime: signed,
      notarize: signed,
      minimumSystemVersion: context.deploymentTarget,
      // Staging has already signed the standalone Node runtimes with their JIT entitlements.
      signIgnore: agent ? ['/Resources/agent-runtime/', `/Resources/${ADAPTER_NAME}/`] : [`/Resources/${SERVER_NAME}/`],
    };
    config.dmg = { artifactName: product + '_${version}_arm64.dmg' };
    config.extraResources.push(...['mlx.metallib', 'mfq-metal'].map(name => resource(join(context.resources, name), name)));
    config.extraFiles = [
      resource(context.sidecar, `MacOS/${basename(context.sidecar)}`),
      resource(context.hostSidecar, `MacOS/${basename(context.hostSidecar)}`),
      ...MAC_LIBRARIES.map(name => resource(join(context.frameworks, name), `Frameworks/${name}`)),
    ];
  }
  return config;
}

function buildDesktop(context) {
  const { windows, app, desktopBuild } = context;
  const agent = app === 'agent';
  const manifest = readJson(join(APP, 'package.json'));
  const { version } = manifest;
  const versionId = agent ? null : studioVersion(version);
  const config = desktopConfig(context, manifest.devDependencies.electron);
  const env = { ...context.env, CI: 'true' };
  if (!windows) env.APPLE_SIGNING_IDENTITY = context.signingIdentity;
  if (agent) run([process.execPath, join(PACKAGING, 'staging', 'agent.mts')], { cwd: APP, env });
  else runPnpm(context, ['run', 'build:studio'], env);
  if (windows) removeDirectory(context.pyinstallerBuild);

  const stage = join(desktopBuild, 'app');
  removeDirectory(stage);
  mkdir(stage);
  const packaged = {
    name: agent ? 'tyloinfer-agent' : 'tyloinfer',
    description: agent ? 'TyloInfer Agent' : 'TyloInfer Studio',
    version, author: 'Tylogi AI Lab contributors', type: 'module',
    main: `desktop/${app}/main.mjs`,
  };
  mkdir(join(stage, 'shared'));
  copyFileSync(join(APP, 'dist/shared/desktop.js'), join(stage, 'shared/desktop.js'));
  const desktop = join(stage, 'desktop', app);
  mkdir(desktop);
  const files = agent ? ['main.mjs', 'host.mjs'] : ['main.mjs', 'studio-core.mjs', 'studio-preload.cjs', 'updates.mjs'];
  for (const name of files) {
    copyFileSync(join(DESKTOP_DIST, app, name), join(desktop, name));
  }
  if (agent) {
    cpSync(join(DESKTOP, 'agent', 'ui'), join(desktop, 'ui'), { recursive: true, dereference: true });
  } else {
    packaged.serverVersion = version;
    packaged.studioVersion = versionId;
  }
  writeFileSync(join(stage, 'package.json'), JSON.stringify(packaged));
  const configFile = join(desktopBuild, 'electron-builder.json');
  writeFileSync(configFile, JSON.stringify(config));
  const target = windows ? ['--win', 'nsis', '--x64'] : ['--mac', 'dmg', '--arm64'];
  const pattern = (windows ? config.nsis : config.dmg).artifactName;
  const artifact = join(config.directories.output, pattern.replace('${version}', version));
  rmSync(artifact, { force: true });
  const builder = join(APP, 'node_modules', 'electron-builder');
  const entry = readJson(join(builder, 'package.json')).bin['electron-builder'];
  run([process.execPath, join(builder, entry), '--projectDir', stage, '--config', configFile,
    ...target, '--publish', 'never'], { cwd: APP, env });
  if (!isFile(artifact)) throw new Error(`Electron did not create ${artifact}`);
  return { artifact, version };
}

function collectInstaller(context, artifact) {
  const { env, windows } = context;
  if (!windows) {
    run(['hdiutil', 'verify', artifact], { env });
    const mount = mkdtempSync(join(tmpdir(), 'mfq-release-verify.'));
    try {
      run(['hdiutil', 'attach', '-readonly', '-nobrowse', '-mountpoint', mount, artifact], { env, capture: true });
      try {
        const contents = join(mount, context.app === 'agent' ? 'TyloInfer Agent.app' : 'TyloInfer.app', 'Contents');
        run(['codesign', '--verify', '--deep', '--strict', '--verbose=2', dirname(contents)], { env });
        selfTestMetal(join(contents, 'MacOS', 'tyloi-host'), join(contents, 'Resources', 'mlx.metallib'), env);
        if (!isFile(join(contents, 'MacOS', 'tyloi-engine'))) throw new Error('The native worker is missing');
        const resources = join(contents, 'Resources');
        if (context.app === 'agent') {
          const runtime = join(resources, 'agent-runtime');
          run([join(runtime, 'node'), join(runtime, 'boot.mjs')], { env, capture: true });
          if (!isFile(join(resources, ADAPTER_NAME, ADAPTER_NAME))) throw new Error('The Agent model adapter is missing');
        } else {
          const server = join(resources, SERVER_NAME);
          run([join(server, 'node'), join(server, 'dist', 'main.js'), '--help'], { env, capture: true });
        }
      } finally {
        run(['hdiutil', 'detach', mount], { env, capture: true });
      }
    } finally {
      // A failed detach can leave a mounted image. Only remove an empty mount directory.
      try { rmdirSync(mount); } catch (error) {
        if (!['ENOENT', 'ENOTEMPTY', 'EBUSY'].includes(error.code)) throw error;
      }
    }
  }
  const release = join(context.output, basename(artifact));
  copyFileSync(artifact, release);
  return release;
}

export function portablePayload(unpacked) {
  const files = new Map();
  for (const entry of readdirSync(unpacked, { recursive: true, withFileTypes: true })) {
    const path = join(entry.parentPath, entry.name);
    if (entry.isFile() || (entry.isSymbolicLink() && isFile(path))) {
      files.set(relative(unpacked, path).split(sep).join('/'), path);
    }
  }
  for (const required of ['tyloinfer.exe', 'resources/app.asar', 'resources/runtime/tyloi-engine.exe',
    'resources/runtime/tyloi-host.exe',
    'resources/tyloinfer-server/node.exe', 'resources/tyloinfer-server/dist/main.js',
    'resources/tyloinfer-server/model-adapter/model-adapter.exe', 'resources/web-ui/index.html']) {
    if (!files.has(required)) throw new Error(`missing portable resource: ${required}`);
  }
  return files;
}

export function nsisString(value) {
  const escaped = { '$': '$$', '"': '$\\"', '\r': '$\\r', '\n': '$\\n' };
  return value.replace(/[$"\r\n]/g, character => escaped[character]);
}

async function sha256File(path) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest();
}

async function writeChecksum(path) {
  const checksum = (await sha256File(path)).toString('hex');
  writeFileSync(`${path}.sha256`, `${checksum}  ${basename(path)}\n`);
}

async function buildPortable(context, version) {
  const { env, output, desktopBuild, build } = context;
  const files = portablePayload(join(desktopBuild, 'out', 'win-unpacked'));
  const makensis = findCommand('makensis.exe', context);
  if (!makensis) throw new Error('makensis is required to build the single-file app');

  const digest = createHash('sha256');
  const instructions = [];
  let directory;
  for (const name of [...files.keys()].sort()) {
    const path = files.get(name);
    digest.update(`${name}\0`).update(await sha256File(path));
    const parent = posix.dirname(name).replaceAll('/', '\\');
    if (parent !== directory) {
      instructions.push(`  SetOutPath "$Stage\\${nsisString(parent)}"`);
      directory = parent;
    }
    instructions.push(`  File "/oname=${nsisString(posix.basename(name))}" "${nsisString(realpathSync(path))}"`, '  IfErrors failed');
  }
  const destination = join(output, `TyloInfer_${version}_x64.exe`);
  const partial = destination + '.partial';
  const script = join(build, 'standalone', 'launcher.nsi');
  mkdir(dirname(script));
  const replacements = {
    OUTPUT: nsisString(partial), VERSION: version, ICON: nsisString(join(PACKAGING, 'windows', 'icon.ico')),
    PAYLOAD_ID: `${version}-${digest.digest('hex').slice(0, 16)}`, PAYLOAD_FILES: instructions.join('\n'),
  };
  const template = readFileSync(join(PACKAGING, 'windows', 'standalone.nsi'), 'utf8');
  writeFileSync(script, template.replace(/@([A-Z_]+)@/g, (marker, name) => replacements[name] ?? marker));
  console.log(`Packing ${files.size} files into a standalone executable`);
  try {
    run([makensis, '-INPUTCHARSET', 'UTF8', '-V2', script], { env });
    renameSync(partial, destination);
  } finally {
    rmSync(partial, { force: true });
  }
  await writeChecksum(destination);
  console.log(`Built ${destination} (${(statSync(destination).size / 1024 ** 2).toFixed(1)} MiB)`);

  const archive = join(output, `TyloInfer_${version}_x64-portable.zip`);
  const archivePartial = archive + '.partial';
  rmSync(archivePartial, { force: true });
  try {
    // Stream the existing launcher into a ZIP with its stable updater entry name.
    powerShell(`
      Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
      $zip = [IO.Compression.ZipFile]::Open($env:TYLOINFER_ZIP_OUTPUT, 'Create')
      try {
        [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
          $zip, $env:TYLOINFER_ZIP_SOURCE, 'TyloInfer.exe', 'NoCompression')
      } finally { $zip.Dispose() }
    `, { ...env, TYLOINFER_ZIP_OUTPUT: archivePartial, TYLOINFER_ZIP_SOURCE: destination }, true);
    renameSync(archivePartial, archive);
  } finally {
    rmSync(archivePartial, { force: true });
  }
  await writeChecksum(archive);
  console.log(`Built ${archive} (one executable)`);
}

async function buildRelease(context) {
  addToPath(context.env, dirname(process.execPath));
  preflight(context);
  initializeStaging(context);
  createReleaseEnvironment(context);
  configureReleasePaths(context);
  stageLicenses(context);
  const mlx = context.windows ? undefined : mlxRoot(context);
  buildNative(context, mlx);
  if (context.windows) stageWindowsRuntime(context);
  else stageMacRuntime(context, mlx);
  runPnpm(context, ['install', '--frozen-lockfile', '--prod=false'], { ...context.env, CI: 'true' });
  runPnpm(context, ['run', 'check:server']);
  runPnpm(context, ['run', 'test:server']);
  if (context.app === 'studio') buildServer(context);
  buildModelAdapter(context);
  const { artifact, version } = buildDesktop(context);
  console.log(`built ${collectInstaller(context, artifact)}`);
  if (context.windows && context.app === 'studio') await buildPortable(context, version);
}

if (import.meta.main) {
  try {
    const args = parseArguments(process.argv.slice(2));
    if (args.help) {
      console.log(`Build self-contained Studio or Agent desktop releases on the target OS.

Usage: node packaging/build.mjs [--app studio|agent] [--target macos|windows] [--clean]

  --app      Desktop app to package (default: studio).
  --target   Defaults to the current macOS or Windows host.
  --clean    Rebuild staging from scratch (default for Studio on macOS).`);
    } else {
      await buildRelease(newContext(args));
    }
  } catch (error) {
    console.error(`error: ${error.message}`);
    process.exitCode = 1;
  }
}
