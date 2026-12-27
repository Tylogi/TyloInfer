import type { Stats } from 'node:fs';
import { lstat, readdir, readFile, realpath, rm, rmdir } from 'node:fs/promises';
import { basename, dirname, extname, join, normalize } from 'node:path';
import { ServerError } from '../errors.ts';
import { ggufShard } from '../../../contracts/catalog/checkpoint.ts';

export function checkpointFile(name: string) {
  return /\.(tq|gguf)$/i.test(name) || ggufShard(name)?.raw === true;
}

function tqShard(name: string) {
  const match = /^(.+)-(\d{5})-of-(\d{5})(\.tq)$/i.exec(name);
  if (!match || !Number(match[2]) || Number(match[2]) > Number(match[3])) return;
  return { stem: match[1]!, index: Number(match[2]), total: match[3]!, extension: match[4]! };
}

export function checkpointEntry(name: string) {
  if (!checkpointFile(name) || isSharedTable(name) || /^tokenizer\.gguf$/i.test(name)) return false;
  return ((tqShard(name) ?? ggufShard(name))?.index ?? 1) === 1;
}

function isSharedTable(name: string) {
  return /^.+-Engram-.+-\d{5}-of-\d{5}\.tq$/i.test(name);
}

// Only the native loader knows which shared tables satisfied missing shard indices.
export function tqSources(entry: string, paths: unknown): string[] | undefined {
  if (!Array.isArray(paths) || paths.length < 2) return;
  const main = tqShard(basename(entry));
  const stem = main?.stem ?? basename(entry, extname(entry));
  const folder = dirname(entry);
  const parts = new Set<string>();
  for (const source of paths) {
    if (typeof source !== 'string') continue;
    const path = normalize(source);
    const name = basename(path);
    const part = tqShard(name);
    if (path === entry || !part || part.index < 2 || (main && main.total !== part.total)) continue;
    if (dirname(path) === folder && part.stem === stem) parts.add(path);
    else if (
      isSharedTable(name) &&
      stem.startsWith(part.stem.split(/-Engram-/i)[0]! + '-') &&
      [folder, join(folder, 'Engram'), join(dirname(folder), 'Engram')].includes(dirname(path))
    )
      parts.add(path);
  }
  return parts.size ? [...parts] : undefined;
}

export async function tqManifest(entry: FileEntry, parts?: string[], removable = false) {
  const files = [entry];
  const checked = parts?.length ? tqSources(entry.path, [entry.path, ...parts]) : undefined;
  if (parts?.length && checked?.length !== parts.length)
    throw new ServerError(409, 'model_shard_missing', 'TQ shard list no longer matches this model');
  for (const path of checked ?? []) {
    if (removable && isSharedTable(basename(path))) continue;
    const info = await lstat(path).catch((error: NodeJS.ErrnoException) => {
      if (error.code === 'ENOENT' || error.code === 'ENOTDIR')
        throw new ServerError(409, 'model_shard_missing', 'One or more TQ shards are missing');
      throw error;
    });
    if (!info.isFile() || info.isSymbolicLink())
      throw new ServerError(409, 'model_shard_missing', 'Every TQ shard must be a regular file');
    files.push({ path, bytes: info.size, modified: info.mtimeMs, inode: info.ino });
  }
  return files;
}

import type { FileEntry } from '../../../contracts/api/native.ts';
export type { FileEntry } from '../../../contracts/api/native.ts';

export function storageUnavailable(error: unknown) {
  const code = (error as NodeJS.ErrnoException)?.code;
  return (
    !!code &&
    [
      'ENOENT',
      'ENOTDIR',
      'EACCES',
      'EPERM',
      'EIO',
      'ESTALE',
      'ENODEV',
      'ENXIO',
      'ENOTCONN',
      'ENETUNREACH',
      'EHOSTUNREACH',
      'ETIMEDOUT',
    ].includes(code)
  );
}

export async function missing(path: string, kind: 'directory' | 'file') {
  try {
    const info = await lstat(path);
    return kind === 'directory' ? !info.isDirectory() : !info.isFile();
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code !== 'ENOENT' && code !== 'ENOTDIR') return false;
    // An offline drive also reports ENOENT. Only prune a missing child when
    // the enclosing directory is still reachable.
    return lstat(dirname(path)).then(
      (parent) => parent.isDirectory(),
      () => false,
    );
  }
}

async function collect(
  path: string,
  info: Stats,
  files: Map<string, FileEntry>,
  weightsOnly = false,
) {
  if (info.isSymbolicLink())
    throw new ServerError(409, 'model_symlink', 'Model deletion does not follow symbolic links');
  if (info.isDirectory()) {
    for (const name of await readdir(path)) {
      if (weightsOnly && checkpointFile(name) && !/^tokenizer\.gguf$/i.test(name)) continue;
      const child = join(path, name);
      if (!files.has(child)) await collect(child, await lstat(child), files, weightsOnly);
    }
    return;
  }
  if (!info.isFile())
    throw new ServerError(409, 'model_file_type', 'Model contains a non-regular file');

  const shard = ggufShard(basename(path));
  if (!shard?.extension) {
    files.set(path, { path, bytes: info.size, modified: info.mtimeMs, inode: info.ino });
    return;
  }
  let width = shard.digits.length;
  const filename = (i: number) => {
    const index = String(i).padStart(width, '0');
    const suffix = index + '-of-' + shard.total;
    return shard.raw
      ? shard.stem + shard.extension + '.part-' + suffix
      : shard.stem + '-' + suffix + shard.extension;
  };
  // An unpadded series may be opened at its tenth or later part.
  if (shard.raw && width > 1 && !shard.digits.startsWith('0')) {
    try {
      await lstat(join(dirname(path), filename(1)));
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
      width = 1;
    }
  }
  for (let i = 1; i <= shard.count; i++) {
    const name = filename(i);
    const part = join(dirname(path), name);
    const item =
      part === path
        ? info
        : await lstat(part).catch((error: NodeJS.ErrnoException) => {
            if (error.code === 'ENOENT')
              throw new ServerError(
                409,
                'model_shard_missing',
                'One or more GGUF shards are missing',
              );
            throw error;
          });
    if (!item.isFile() || item.isSymbolicLink())
      throw new ServerError(409, 'model_shard_missing', 'Every GGUF shard must be a regular file');
    files.set(part, { path: part, bytes: item.size, modified: item.mtimeMs, inode: item.ino });
  }
}

export async function modelFiles(path: string, weightsOnly = false): Promise<FileEntry[]> {
  return manifestFor(path, await lstat(path), weightsOnly);
}

async function manifestFor(path: string, info: Stats, weightsOnly: boolean) {
  const files = new Map<string, FileEntry>();
  await collect(path, info, files, weightsOnly);
  return [...files.values()];
}

export async function checkpoint(path: string) {
  const selected = await realpath(path);
  let canonical = selected;
  let info = await lstat(canonical);
  const tq = info.isFile() && tqShard(basename(canonical));
  if (tq && isSharedTable(basename(canonical)))
    throw new ServerError(
      422,
      'model_component',
      'An Engram table must be loaded with its main model',
    );
  if (tq && tq.index !== 1) {
    const base = join(dirname(canonical), tq.stem);
    canonical = base + '-00001-of-' + tq.total + tq.extension;
    try {
      info = await lstat(canonical);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
      canonical = base + tq.extension;
      info = await lstat(canonical).catch((error: NodeJS.ErrnoException) => {
        if (error.code !== 'ENOENT') throw error;
        throw new ServerError(409, 'model_shard_missing', 'Missing first TQ shard');
      });
    }
    if (!info.isFile() || info.isSymbolicLink())
      throw new ServerError(
        409,
        'model_shard_missing',
        'The first TQ shard must be a regular file',
      );
  }
  const extension = extname(canonical).toLowerCase();
  let format: 'gguf' | 'tq' | 'safetensors';
  if (info.isDirectory()) {
    const names = await readdir(canonical);
    if (!names.includes('config.json') || !names.some((name) => name.endsWith('.safetensors')))
      throw new ServerError(400, 'invalid_model', 'Expected a config.json and safetensors weights');
    format = 'safetensors';
  } else if (info.isFile() && (extension === '.gguf' || ggufShard(basename(canonical))?.raw))
    format = 'gguf';
  else if (info.isFile() && extension === '.tq') format = 'tq';
  else
    throw new ServerError(
      400,
      'invalid_model',
      'Expected a TQ/GGUF file or a safetensors model directory',
    );

  const manifest = await manifestFor(canonical, info, info.isDirectory());
  const shard = format === 'gguf' ? ggufShard(basename(canonical)) : tq || null;
  return {
    path: shard ? manifest[0]!.path : canonical,
    name: info.isDirectory()
      ? basename(canonical)
      : (shard?.stem ?? basename(canonical, extname(canonical))),
    format,
    manifest,
    selectedPart: selected !== canonical ? selected : undefined,
  };
}

export async function validateConfig(directory: string) {
  const raw = await readFile(join(directory, 'config.json'), 'utf8');
  let config: unknown;
  try {
    config = JSON.parse(raw);
  } catch {
    throw new ServerError(400, 'invalid_model', 'Invalid model config JSON');
  }
  if (!config || typeof config !== 'object' || Array.isArray(config))
    throw new ServerError(400, 'invalid_model', 'Model config must be an object');
}

export async function removeModelFiles(path: string, files: FileEntry[]) {
  const directory = (await lstat(path)).isDirectory();
  for (const file of files) {
    const current = await lstat(file.path);
    if (
      !current.isFile() ||
      current.isSymbolicLink() ||
      current.ino !== file.inode ||
      current.mtimeMs !== file.modified ||
      current.size !== file.bytes
    )
      throw new ServerError(409, 'deletion_changed', 'Model files changed during deletion');
    await rm(file.path);
  }
  if (directory) await removeEmptyDirectories(path);
}

async function removeEmptyDirectories(path: string): Promise<void> {
  for (const entry of await readdir(path, { withFileTypes: true })) {
    if (!entry.isDirectory() || entry.isSymbolicLink())
      throw new ServerError(409, 'deletion_changed', 'New files appeared during deletion');
    await removeEmptyDirectories(join(path, entry.name));
  }
  await rmdir(path);
}
