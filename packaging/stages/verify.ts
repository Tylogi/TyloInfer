import { createHash } from 'node:crypto';
import { accessSync, constants, readdirSync, readFileSync, statSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import type { ReleaseContext } from '../config.ts';
import { PRODUCT_NAMES, SERVER_NAME } from '../config.ts';
import { isDirectory, isFile, run } from '../platform/exec.ts';

function readJson<T>(path: string): T {
  return JSON.parse(readFileSync(path, 'utf8')) as T;
}

function matchingFiles(directory: string, pattern: RegExp): string[] {
  return isDirectory(directory)
    ? readdirSync(directory).filter((name) => pattern.test(name) && isFile(join(directory, name)))
    : [];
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

export function metalLibraries(directory: string): { file: string; sha256: string }[] {
  const { libraries } = readJson<{ libraries?: { file: string; sha256: string }[] }>(
    join(directory, 'manifest.json'),
  );
  if (!libraries?.length) throw new Error('Missing precompiled Metal libraries');
  for (const { file } of libraries)
    if (!/^[a-f0-9]{64}\.metallib$/.test(file)) throw new Error('Invalid Metal library name');
  return libraries;
}

export function verifyRuntime(directory: string, agent: boolean, env: NodeJS.ProcessEnv): void {
  const manifest = readJson<{ dependencies?: Record<string, string> }>(
    join(directory, 'package.json'),
  );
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

export async function verifyMacRuntime(
  context: Pick<ReleaseContext, 'nativeBuild' | 'env'>,
  native: string,
  desktopExecutable?: string,
): Promise<void> {
  const host = join(native, 'tyloi-host');
  const worker = join(native, 'tyloi-engine');
  const resources = join(native, '..', 'Resources');
  const frameworks = join(native, '..', 'Frameworks');
  const libs = macLibraries(context);
  const binaries = [host, worker, ...libs.map((name) => join(frameworks, name))];
  for (const file of [...binaries, join(resources, 'mlx.metallib')]) {
    if (!isFile(file)) throw new Error(`Missing native file: ${file}`);
  }
  for (const file of [host, worker]) accessSync(file, constants.X_OK);
  for (const name of readdirSync(native))
    if (name !== 'tyloi-host' && name !== 'tyloi-engine' && name !== desktopExecutable)
      throw new Error(`Unexpected native file: ${name}`);
  for (const name of matchingFiles(frameworks, /\.dylib$/))
    if (!libs.includes(name)) throw new Error(`Unexpected native library: ${name}`);

  const metal = join(resources, 'mfq-metal');
  const expected = new Set(['manifest.json']);
  for (const { file, sha256 } of metalLibraries(metal)) {
    expected.add(file);
    const bytes = readFileSync(join(metal, file));
    if (createHash('sha256').update(bytes).digest('hex') !== sha256)
      throw new Error(`Invalid Metal library: ${file}`);
  }
  for (const name of readdirSync(metal))
    if (!expected.has(name)) throw new Error(`Unexpected Metal file: ${name}`);

  const linked = run(['xcrun', 'otool', '-L', ...binaries], { env: context.env, capture: true });
  const locations = [
    '@rpath',
    '@loader_path',
    '@loader_path/../Frameworks',
    '@executable_path/../Frameworks',
  ];
  for (const line of linked.split('\n')) {
    if (!/^\s/.test(line)) continue;
    const dependency = line.trim().split(' (compatibility version')[0]!;
    if (dependency.startsWith('/usr/lib/') || dependency.startsWith('/System/Library/')) continue;
    if (!locations.includes(dirname(dependency)) || !libs.includes(basename(dependency)))
      throw new Error(`Unexpected native dependency: ${dependency}`);
  }

  const { HostRpcClient } = await import('../../app/shared/inference/rpc/client.ts');
  const hardware = await HostRpcClient.probe(host);
  if (hardware.os !== 'macos' || hardware.backend !== 'metal' || !hardware.pluginAbi)
    throw new Error(
      `Unexpected host hardware: ${hardware.os}/${hardware.backend}, ABI ${hardware.pluginAbi}`,
    );
}

export async function verifyDesktop(
  context: Pick<ReleaseContext, 'windows' | 'app' | 'env' | 'nativeBuild'>,
  root: string,
): Promise<void> {
  const { windows, app, env } = context;
  const agent = app === 'agent';
  const resources = join(root, windows ? 'resources' : 'Resources');
  const native = windows ? join(resources, 'runtime') : join(root, 'MacOS');
  if (!isFile(join(resources, 'app.asar'))) throw new Error('Missing Electron app');
  if (!agent && !isFile(join(resources, 'web-ui/index.html')))
    throw new Error('Missing Studio Web UI');
  if (windows) {
    for (const name of ['tyloi-host.exe', 'tyloi-engine.exe', 'tyloi-runtime.dll'])
      if (!isFile(join(native, name))) throw new Error(`Missing packaged ${name}`);
  } else await verifyMacRuntime(context, native, PRODUCT_NAMES[app]);
  verifyRuntime(join(resources, agent ? 'agent-runtime' : SERVER_NAME), agent, env);
}
