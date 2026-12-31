import { createHash } from 'node:crypto';
import {
  createReadStream,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join, posix, relative, sep } from 'node:path';
import type { ReleaseContext } from '../config.ts';
import { PACKAGING_DIR } from '../config.ts';
import { findCommand, isFile, powerShell, run } from '../platform/exec.ts';
import { verifyDesktop } from './verify.ts';

export const PORTABLE_REQUIRED_FILES = [
  'tyloinfer.exe',
  'resources/app.asar',
  'resources/runtime/tyloi-engine.exe',
  'resources/runtime/tyloi-host.exe',
  'resources/runtime/tyloi-runtime.dll',
  'resources/tyloinfer-server/node.exe',
  'resources/tyloinfer-server/dist/main.js',
  'resources/tyloinfer-server/package.json',
  'resources/web-ui/index.html',
] as const;

export function portablePayload(unpacked: string): Map<string, string> {
  const files = new Map<string, string>();
  for (const entry of readdirSync(unpacked, { recursive: true, withFileTypes: true })) {
    const path = join(entry.parentPath, entry.name);
    if (entry.isFile() || (entry.isSymbolicLink() && isFile(path))) {
      files.set(relative(unpacked, path).split(sep).join('/'), path);
    }
  }
  for (const required of PORTABLE_REQUIRED_FILES) {
    if (!files.has(required)) throw new Error(`missing portable resource: ${required}`);
  }
  return files;
}

export function nsisString(value: string): string {
  const escaped: Record<string, string> = { $: '$$', '"': '$\\"', '\r': '$\\r', '\n': '$\\n' };
  return value.replace(/[$"\r\n]/g, (character) => escaped[character]!);
}

async function sha256File(path: string): Promise<Buffer> {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk as Uint8Array);
  return hash.digest();
}

export async function writeChecksum(path: string): Promise<void> {
  const checksum = (await sha256File(path)).toString('hex');
  writeFileSync(`${path}.sha256`, `${checksum}  ${basename(path)}\n`);
}

export async function buildPortable(context: ReleaseContext, version: string): Promise<void> {
  const { env, output, desktopBuild, build } = context;
  const files = portablePayload(join(desktopBuild, 'out', 'win-unpacked'));
  const makensis = findCommand('makensis.exe', context);
  if (!makensis) throw new Error('makensis is required to build the single-file app');

  const digest = createHash('sha256');
  const instructions: string[] = [];
  let directory: string | undefined;
  for (const name of [...files.keys()].sort()) {
    const path = files.get(name)!;
    digest.update(`${name}\0`).update(await sha256File(path));
    const parent = posix.dirname(name).replaceAll('/', '\\');
    if (parent !== directory) {
      instructions.push(`  SetOutPath "$Stage\\${nsisString(parent)}"`);
      directory = parent;
    }
    instructions.push(
      `  File "/oname=${nsisString(posix.basename(name))}" "${nsisString(realpathSync(path))}"`,
      '  IfErrors failed',
    );
  }

  const destination = join(output, `TyloInfer_${version}_x64.exe`);
  const partial = destination + '.partial.exe';
  const script = join(build, 'standalone', 'launcher.nsi');
  mkdirSync(dirname(script), { recursive: true });
  const payloadId = `${version}-${digest.digest('hex').slice(0, 16)}`;
  const replacements: Record<string, string> = {
    OUTPUT: nsisString(partial),
    VERSION: version,
    ICON: nsisString(join(PACKAGING_DIR, 'windows', 'icon.ico')),
    CACHE_CHECKS: PORTABLE_REQUIRED_FILES.map(
      (name) => `  IfFileExists "$CachePath\\${nsisString(name.replaceAll('/', '\\'))}" 0 extract`,
    ).join('\n'),
    PAYLOAD_ID: payloadId,
    PAYLOAD_FILES: instructions.join('\n'),
  };
  const template = readFileSync(join(PACKAGING_DIR, 'windows', 'standalone.nsi'), 'utf8');
  writeFileSync(
    script,
    template.replace(/@([A-Z_]+)@/g, (marker, name: string) => replacements[name] ?? marker),
  );

  console.log(`Packing ${files.size} files into a standalone executable`);
  try {
    run([makensis, '-INPUTCHARSET', 'UTF8', '-V2', script], { env });
    const cache = mkdtempSync(join(tmpdir(), 'tylo-portable-'));
    try {
      run([partial, '/EXTRACT_ONLY'], { env: { ...env, TYLOINFER_STUDIO_RUNTIME_CACHE: cache } });
      await verifyDesktop(context, join(cache, payloadId));
    } finally {
      rmSync(cache, { recursive: true, force: true });
    }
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
    powerShell(
      `
      Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
      $zip = [IO.Compression.ZipFile]::Open($env:TYLOINFER_ZIP_OUTPUT, 'Create')
      try {
        [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
          $zip, $env:TYLOINFER_ZIP_SOURCE, 'TyloInfer.exe', 'NoCompression')
      } finally { $zip.Dispose() }
    `,
      { ...env, TYLOINFER_ZIP_OUTPUT: archivePartial, TYLOINFER_ZIP_SOURCE: destination },
      true,
    );
    renameSync(archivePartial, archive);
  } finally {
    rmSync(archivePartial, { force: true });
  }
  await writeChecksum(archive);
  console.log(`Built ${archive} (one executable)`);
}
