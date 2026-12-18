import type { Stats } from 'node:fs';
import { lstat, readdir, readFile, realpath, rm, rmdir } from 'node:fs/promises';
import { basename, dirname, extname, join } from 'node:path';
import { ServerError } from '../errors.ts';
import { ggufShard } from './gguf-shard.ts';

export interface FileEntry {
  path: string;
  bytes: number;
  modified: number;
  inode: number;
}

export async function missing(path: string, kind: 'directory' | 'file') {
  try {
    const info = await lstat(path);
    return kind === 'directory' ? !info.isDirectory() : !info.isFile();
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    return code === 'ENOENT' || code === 'ENOTDIR';
  }
}

async function collect(path: string, info: Stats, files: Map<string, FileEntry>) {
  if (info.isSymbolicLink())
    throw new ServerError(409, 'model_symlink', 'Model deletion does not follow symbolic links');
  if (info.isDirectory()) {
    for (const name of await readdir(path)) {
      const child = join(path, name);
      if (!files.has(child)) await collect(child, await lstat(child), files);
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
  for (let i = 1; i <= shard.count; i++) {
    const name = `${shard.stem}-${String(i).padStart(5, '0')}-of-${shard.total}${shard.extension}`;
    const part = join(dirname(path), name);
    const item = part === path ? info : await lstat(part).catch(error => {
      if (error.code === 'ENOENT')
        throw new ServerError(409, 'model_shard_missing', 'One or more GGUF shards are missing');
      throw error;
    });
    if (!item.isFile() || item.isSymbolicLink())
      throw new ServerError(409, 'model_shard_missing', 'Every GGUF shard must be a regular file');
    files.set(part, { path: part, bytes: item.size, modified: item.mtimeMs, inode: item.ino });
  }
}

export async function modelFiles(path: string): Promise<FileEntry[]> {
  const files = new Map<string, FileEntry>();
  await collect(path, await lstat(path), files);
  return [...files.values()];
}

export async function checkpoint(path: string) {
  const canonical = await realpath(path);
  const info = await lstat(canonical);
  const extension = extname(canonical).toLowerCase();
  let format: 'gguf' | 'tq' | 'safetensors';
  if (info.isDirectory()) {
    const names = await readdir(canonical);
    if (!names.includes('config.json') || !names.some(name => name.endsWith('.safetensors')))
      throw new ServerError(400, 'invalid_model', 'Expected a config.json and safetensors weights');
    format = 'safetensors';
  } else if (info.isFile() && extension === '.gguf') format = 'gguf';
  else if (info.isFile() && extension === '.tq') format = 'tq';
  else throw new ServerError(400, 'invalid_model', 'Expected a TQ/GGUF file or a safetensors model directory');

  const files = new Map<string, FileEntry>();
  await collect(canonical, info, files);
  const manifest = [...files.values()];
  const shard = format === 'gguf' ? ggufShard(basename(canonical)) : null;
  return {
    path: shard ? manifest[0]!.path : canonical,
    name: shard?.stem ?? basename(canonical, extname(canonical)),
    format, manifest,
  };
}

export async function validateConfig(directory: string) {
  const raw = await readFile(join(directory, 'config.json'), 'utf8');
  let config: unknown;
  try { config = JSON.parse(raw); }
  catch { throw new ServerError(400, 'invalid_model', 'Invalid model config JSON'); }
  if (!config || typeof config !== 'object' || Array.isArray(config))
    throw new ServerError(400, 'invalid_model', 'Model config must be an object');
}

export async function removeModelFiles(path: string, files: FileEntry[]) {
  const directory = (await lstat(path)).isDirectory();
  for (const file of files) {
    const current = await lstat(file.path);
    if (!current.isFile() || current.isSymbolicLink() || current.ino !== file.inode ||
        current.mtimeMs !== file.modified || current.size !== file.bytes)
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
