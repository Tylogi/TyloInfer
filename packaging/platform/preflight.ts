import { realpathSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import type { ReleaseContext } from '../config.ts';
import { findCommand, getEnv, isDirectory, isFile, run } from './exec.ts';

export function verifyNodeDistribution(
  version = process.versions.node,
  execPath = process.execPath,
): string {
  const major = Number(version.replace(/^v/, '').split('.')[0]);
  if (!Number.isInteger(major) || major < 24) {
    throw new Error(`Packaging requires Node.js >=24. Found v${version}`);
  }
  const bin = dirname(execPath);
  const license = [join(bin, 'LICENSE'), join(bin, '..', 'LICENSE')].find((path) =>
    statSync(path, { throwIfNoEntry: false })?.isFile(),
  );
  if (!license) throw new Error('Use the official Node.js archive including its LICENSE.');
  return license;
}

export function checkCudaTargets(architectures: string, gpuCodes: string): void {
  const available = new Set(gpuCodes.split(/\s+/));
  const missing: string[] = [];
  for (const target of architectures.split(';')) {
    // CMake expands symbolic targets and handles PTX-only entries separately.
    const match = /^(\d+)(?:-real)?$/.exec(target.trim());
    if (match && !available.has(`sm_${match[1]}`)) missing.push(`sm_${match[1]}`);
  }
  if (missing.length) {
    throw new Error(
      `nvcc cannot generate ${missing.join(', ')}. Select a newer CUDA Toolkit or set ` +
        'TYLOINFER_RELEASE_CUDA_ARCHITECTURES to the targets supported by this release.',
    );
  }
}

export function preflight(context: ReleaseContext): { cudaRoot?: string } {
  const { windows, env } = context;
  if (windows && (process.platform !== 'win32' || process.arch !== 'x64')) {
    throw new Error('this release target requires x64 Windows');
  }
  if (!windows && (process.platform !== 'darwin' || process.arch !== 'arm64')) {
    throw new Error('this release target requires native Apple Silicon macOS');
  }

  const commands = windows
    ? [
        'cmake.exe',
        'ninja.exe',
        'pnpm.cmd',
        'powershell.exe',
        'cl.exe',
        'nvcc.exe',
        ...(context.app === 'studio' ? ['makensis.exe'] : []),
      ]
    : ['cmake', 'ninja', 'pnpm', 'codesign', 'hdiutil', 'install_name_tool', 'lipo', 'xcrun'];
  for (const name of commands) {
    if (!findCommand(name, context))
      throw new Error(`${name} is required on PATH; prepare the build toolchain`);
  }
  if (!windows) {
    for (const shader of ['metal', 'metallib'])
      run(['xcrun', '--find', shader], { env, capture: true });
    return {};
  }

  const cudaEnv = getEnv(env, 'CUDA_PATH', true);
  const cudaRoot = cudaEnv && resolve(cudaEnv);
  const nvcc = cudaRoot && join(cudaRoot, 'bin', 'nvcc.exe');
  if (!nvcc || !isFile(nvcc))
    throw new Error('set CUDA_PATH to the CUDA Toolkit to package (must contain bin/nvcc.exe)');
  const configuredNvcc = findCommand('nvcc.exe', context);
  if (
    !configuredNvcc ||
    realpathSync(configuredNvcc).toLowerCase() !== realpathSync(nvcc).toLowerCase()
  ) {
    throw new Error(
      'nvcc on PATH must match CUDA_PATH; select one CUDA Toolkit in the build terminal',
    );
  }
  checkCudaTargets(
    context.cudaArchitectures,
    run([nvcc, '--list-gpu-code'], { env, capture: true }),
  );
  const vcRedist = getEnv(env, 'VCToolsRedistDir', true);
  if (!vcRedist || !isDirectory(join(vcRedist, 'x64'))) {
    throw new Error(
      'VCToolsRedistDir must point to the MSVC redistributables; use an x64 VS developer terminal',
    );
  }
  return { cudaRoot };
}
