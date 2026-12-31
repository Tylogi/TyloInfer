import { closeSync, openSync, readdirSync, readSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { getEnv, run } from './exec.ts';

const THIN_MACH_O_MAGICS = new Set([0xfeedface, 0xfeedfacf, 0xcefaedfe, 0xcffaedfe]);
const FAT_MACH_O_BIG = new Set([0xcafebabe, 0xcafebabf]);
const FAT_MACH_O_LITTLE = new Set([0xbebafeca, 0xbfbafeca]);
const NODE_ENTITLEMENTS = join(import.meta.dirname, '..', 'macos', 'node-entitlements.plist');

export function resolveSigningIdentity(
  env: NodeJS.ProcessEnv,
  caseInsensitive = process.platform === 'win32',
): string {
  return (
    getEnv(env, 'TYLOINFER_RELEASE_SIGNING_IDENTITY', caseInsensitive) ||
    getEnv(env, 'APPLE_SIGNING_IDENTITY', caseInsensitive) ||
    '-'
  );
}

export function isDeveloperSigning(identity: string): boolean {
  return Boolean(identity && identity !== '-');
}

export function isMachOFile(path: string): boolean {
  const header = Buffer.alloc(8);
  const fd = openSync(path, 'r');
  try {
    const bytesRead = readSync(fd, header, 0, 8, 0);
    if (bytesRead < 4) return false;
    const magic = header.readUInt32BE(0);
    if (THIN_MACH_O_MAGICS.has(magic)) return true;
    if (bytesRead < 8) return false;
    if (FAT_MACH_O_BIG.has(magic)) {
      const archCount = header.readUInt32BE(4);
      return archCount >= 1 && archCount <= 20;
    }
    if (FAT_MACH_O_LITTLE.has(magic)) {
      const archCount = header.readUInt32LE(4);
      return archCount >= 1 && archCount <= 20;
    }
    return false;
  } finally {
    closeSync(fd);
  }
}

export function signBinary(
  path: string,
  identity: string,
  env: NodeJS.ProcessEnv,
  { entitlements, cwd }: { entitlements?: string; cwd?: string } = {},
): void {
  const hardened = isDeveloperSigning(identity);
  const args = [
    'codesign',
    '--force',
    '--sign',
    identity,
    ...(hardened ? ['--options', 'runtime', '--timestamp'] : []),
    ...(hardened && entitlements ? ['--entitlements', entitlements] : []),
    path,
  ] as [string, ...string[]];
  run(args, { cwd, env });
  run(['codesign', '--verify', '--strict', '--verbose=2', path], { cwd, env, capture: true });
}

export function signMacRuntime(
  stage: string,
  nodePath: string,
  extraBinaries: readonly string[],
  env: NodeJS.ProcessEnv,
): void {
  if (process.platform !== 'darwin') return;
  const identity = resolveSigningIdentity(env, false);

  function signDirectory(dir: string): void {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory() && !entry.name.endsWith('.app')) {
        signDirectory(path);
        continue;
      }
      if (!entry.isFile()) continue;
      if (!/\.(node|dylib|so)$/.test(entry.name) && !(statSync(path).mode & 0o111)) continue;
      if (isMachOFile(path)) signBinary(path, identity, env, { cwd: stage });
    }
  }

  signDirectory(join(stage, 'node_modules'));
  for (const binary of extraBinaries) signBinary(binary, identity, env, { cwd: stage });
  signBinary(nodePath, identity, env, { cwd: stage, entitlements: NODE_ENTITLEMENTS });
}

export function verifyMacAppBundle(appBundlePath: string, env: NodeJS.ProcessEnv): void {
  run(['codesign', '--verify', '--deep', '--strict', '--verbose=2', appBundlePath], { env });
}
