import { constants } from 'node:fs';
import { open, readdir, lstat, unlink, realpath } from 'node:fs/promises';
import { join, toNamespacedPath } from 'node:path';
import { createHash } from 'node:crypto';
import type { Stats } from 'node:fs';
import { ServerError } from '../errors.ts';
import type { CacheEntry, CacheInventory, CacheQuery } from '../../../contracts/api/native.ts';

const hash = /^[a-f0-9]{64}$/;
const zero = '0'.repeat(64);
const blockHeader = 152;
const textHeader = 108;
interface Block {
  path: string;
  namespace: string;
  id: string;
  parent: string;
  tokens: number;
  payloadBytes: number;
  size: number;
  stat: Stats;
  text?: Stats;
}

// Native cache files are accepted only after validating their directory, identity,
// fixed header and recorded size. Model ownership is read from the engine identity.
export class ModelCache {
  readonly directory: string;
  readonly modelPath: string;
  readonly decode: ((tokens: number[], signal?: AbortSignal) => Promise<string>) | undefined;
  constructor(
    directory: string,
    modelPath: string,
    decode?: (tokens: number[], signal?: AbortSignal) => Promise<string>,
  ) {
    this.directory = directory;
    this.modelPath = modelPath;
    this.decode = decode;
  }

  private async header(path: string, size: number): Promise<{ data: Buffer; stat: Stats }> {
    const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    try {
      const stat = await file.stat();
      if (!stat.isFile() || stat.size < size) throw new Error('Invalid cache file');
      const data = Buffer.alloc(size);
      if ((await file.read(data, 0, size, 0)).bytesRead !== size)
        throw new Error('Incomplete cache header');
      return { data, stat };
    } finally {
      await file.close();
    }
  }

  private async owns(namespace: string): Promise<boolean> {
    if (!hash.test(namespace)) return false;
    const directory = join(this.directory, namespace);
    try {
      if (
        (await lstat(directory)).isSymbolicLink() ||
        (await realpath(directory)) !== join(await realpath(this.directory), namespace)
      )
        return false;
      const file = await open(
        join(directory, 'identity.txt'),
        constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0),
      );
      try {
        if ((await file.stat()).size > 32768) return false;
        const lines = (await file.readFile('utf8')).split(/\r?\n/);
        return (
          lines[0] === 'mfq-cache-identity' &&
          lines[1] === `namespace=${namespace}` &&
          (lines.includes(`model_path=${this.modelPath}`) ||
            lines.includes(`model_path=${toNamespacedPath(this.modelPath)}`))
        );
      } finally {
        await file.close();
      }
    } catch {
      return false;
    }
  }

  private async scan(namespace?: string, signal?: AbortSignal): Promise<Block[]> {
    signal?.throwIfAborted();
    if (namespace !== undefined && !hash.test(namespace))
      throw new ServerError(400, 'invalid_cache_id', 'Invalid cache namespace');
    let namespaces;
    try {
      namespaces = await readdir(this.directory, { withFileTypes: true });
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return [];
      throw error;
    }
    const blocks: Block[] = [];
    for (const item of namespaces) {
      signal?.throwIfAborted();
      if (
        !item.isDirectory() ||
        item.isSymbolicLink() ||
        (namespace && item.name !== namespace) ||
        !(await this.owns(item.name))
      )
        continue;
      for (const bucket of await readdir(join(this.directory, item.name), {
        withFileTypes: true,
      })) {
        signal?.throwIfAborted();
        if (!bucket.isDirectory() || bucket.isSymbolicLink() || !/^[a-f0-9]{2}$/.test(bucket.name))
          continue;
        for (const file of await readdir(join(this.directory, item.name, bucket.name), {
          withFileTypes: true,
        })) {
          signal?.throwIfAborted();
          if (
            !file.isFile() ||
            file.isSymbolicLink() ||
            !/^[a-f0-9]{64}\.(tqkv|mfqkv)$/.test(file.name)
          )
            continue;
          const path = join(this.directory, item.name, bucket.name, file.name);
          try {
            const { data, stat } = await this.header(path, blockHeader);
            const id = data.subarray(40, 72).toString('hex'),
              parent = data.subarray(72, 104).toString('hex');
            const size = data.readUInt32LE(104),
              tokens = data.readUInt32LE(108),
              payloadBytes = Number(data.readBigUInt64LE(112));
            if (
              data.subarray(0, 8).toString() !== 'MFQKVB\0\0' ||
              data.subarray(8, 40).toString('hex') !== item.name ||
              !file.name.startsWith(id + '.') ||
              bucket.name !== id.slice(0, 2) ||
              !(tokens > 0 && tokens <= size && size <= 65536) ||
              !Number.isSafeInteger(payloadBytes) ||
              stat.size !== blockHeader + payloadBytes
            )
              continue;
            const block: Block = {
              path,
              namespace: item.name,
              id,
              parent,
              tokens,
              payloadBytes,
              size: stat.size,
              stat,
            };
            try {
              const text = await this.header(path + '.tokens', textHeader);
              if (this.validText(text.data, block) && text.stat.size === textHeader + tokens * 8) {
                block.text = text.stat;
                block.size += text.stat.size;
              }
            } catch {
              /* Missing or incomplete text sidecars do not invalidate KV blocks. */
            }
            blocks.push(block);
          } catch {
            /* Native eviction can remove a block during this read. */
          }
        }
      }
    }
    signal?.throwIfAborted();
    return blocks;
  }

  private validText(data: Buffer, block: Block): boolean {
    return (
      data.subarray(0, 8).toString() === 'MFQTXT\0\0' &&
      data.subarray(8, 40).toString('hex') === block.namespace &&
      data.subarray(40, 72).toString('hex') === block.id &&
      data.readUInt32LE(72) === block.tokens
    );
  }

  private chain(
    block: Block,
    all: Map<string, Block>,
    lengths?: Map<string, number>,
  ): { blocks: Block[]; complete: boolean; tokens: number } {
    const blocks: Block[] = [],
      seen = new Set<string>();
    let current = block.id,
      tokens = 0;
    while (current !== zero) {
      const cached = lengths?.get(current);
      if (cached !== undefined && tokens + cached <= 1048576) {
        tokens += cached;
        break;
      }
      const item = all.get(current);
      if (!item || seen.has(current) || tokens + item.tokens > 1048576)
        return { blocks, complete: false, tokens };
      seen.add(current);
      blocks.push(item);
      tokens += item.tokens;
      current = item.parent;
    }
    if (lengths) {
      let length = tokens;
      for (const item of blocks) {
        lengths.set(item.id, length);
        length -= item.tokens;
      }
    }
    return { blocks: blocks.reverse(), complete: true, tokens };
  }

  private async tokens(block: Block): Promise<number[]> {
    if (!block.text)
      throw new ServerError(404, 'cache_text_missing', 'This cache block has no saved tokens');
    const file = await open(
      block.path + '.tokens',
      constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0),
    );
    try {
      const stat = await file.stat();
      if (stat.size !== textHeader + block.tokens * 8) throw new Error('Invalid cache token size');
      const data = await file.readFile(),
        payload = data.subarray(textHeader);
      if (
        !this.validText(data, block) ||
        !createHash('sha256').update(payload).digest().equals(data.subarray(76, 108))
      )
        throw new Error('Invalid cache token checksum');
      const tokens: number[] = [];
      for (let i = 0; i < block.tokens; i++) {
        const token = data.readBigInt64LE(textHeader + i * 8);
        if (token < 0 || token > 0xffffffff) throw new Error('Invalid cache token');
        tokens.push(Number(token));
      }
      return tokens;
    } catch (error) {
      if (error instanceof ServerError) throw error;
      throw new ServerError(
        409,
        'cache_text_changed',
        error instanceof Error ? error.message : String(error),
      );
    } finally {
      await file.close();
    }
  }

  async entries(query: CacheQuery = {}, signal?: AbortSignal): Promise<CacheInventory> {
    const offset = query.offset ?? 0,
      limit = query.limit ?? 100;
    if (
      !Number.isSafeInteger(offset) ||
      offset < 0 ||
      !Number.isSafeInteger(limit) ||
      limit < 1 ||
      limit > 500
    )
      throw new ServerError(400, 'cache_pagination', 'Invalid cache page');
    if (
      (query.searchIn && !['all', 'id', 'text'].includes(query.searchIn)) ||
      (query.text && !['all', 'saved', 'missing'].includes(query.text)) ||
      (query.chain && !['all', 'complete', 'incomplete'].includes(query.chain)) ||
      (query.sort && !['recent', 'oldest', 'size', 'length'].includes(query.sort))
    )
      throw new ServerError(400, 'cache_filter', 'Invalid cache filter');
    const blocks = await this.scan(query.namespace, signal);
    const groups = new Map<string, Map<string, Block>>();
    for (const block of blocks) {
      let group = groups.get(block.namespace);
      if (!group) groups.set(block.namespace, (group = new Map<string, Block>()));
      group.set(block.id, block);
    }
    const namespaces = [...groups.keys()];
    const details: CacheEntry[] = [];
    let textSearchUnavailable = false;
    for (const [namespace, group] of groups) {
      // Avoid rewalking every ancestor for every entry in a long prefix.
      const lengths = new Map<string, number>();
      for (const block of group.values()) {
        signal?.throwIfAborted();
        const chain = this.chain(block, group, lengths),
          textAvailable = !!block.text;
        if (query.text && query.text !== 'all' && textAvailable !== (query.text === 'saved'))
          continue;
        if (query.chain && query.chain !== 'all' && chain.complete !== (query.chain === 'complete'))
          continue;
        const needle = query.query?.trim().toLocaleLowerCase();
        if (needle && !(query.searchIn !== 'text' && block.id.includes(needle))) {
          if (query.searchIn === 'id' || !textAvailable) continue;
          if (!this.decode) {
            textSearchUnavailable = true;
            continue;
          }
          try {
            const tokens = await this.tokens(block);
            signal?.throwIfAborted();
            const text = await this.decode(tokens, signal);
            signal?.throwIfAborted();
            if (!text.toLocaleLowerCase().includes(needle)) continue;
          } catch {
            signal?.throwIfAborted();
            textSearchUnavailable = true;
            continue;
          }
        }
        details.push({
          namespace,
          id: block.id,
          parent: block.parent,
          tokens: block.tokens,
          prefixTokens: chain.tokens,
          completeChain: chain.complete,
          payloadBytes: block.payloadBytes,
          bytes: block.size,
          textAvailable,
          lastUsedAt: new Date(block.stat.mtimeMs).toISOString(),
        });
      }
    }
    details.sort((a, b) =>
      query.sort === 'size'
        ? b.bytes - a.bytes
        : query.sort === 'length'
          ? b.prefixTokens - a.prefixTokens
          : query.sort === 'oldest'
            ? a.lastUsedAt.localeCompare(b.lastUsedAt)
            : b.lastUsedAt.localeCompare(a.lastUsedAt),
    );
    return {
      bytes: blocks.reduce((sum, b) => sum + b.size, 0),
      count: blocks.length,
      namespaces,
      entries: details.slice(offset, offset + limit),
      matched: details.length,
      offset,
      limit,
      textSearchUnavailable,
    };
  }

  async text(
    namespace: string,
    id: string,
    offset = 0,
    limit = 16384,
    signal?: AbortSignal,
  ): Promise<{ text: string; tokens: number; characters: number; offset: number; limit: number }> {
    if (
      !hash.test(id) ||
      !Number.isSafeInteger(offset) ||
      offset < 0 ||
      !Number.isSafeInteger(limit) ||
      limit < 1 ||
      limit > 65536
    )
      throw new ServerError(400, 'invalid_cache_query', 'Invalid cache text query');
    if (!this.decode)
      throw new ServerError(
        503,
        'tokenizer_unavailable',
        'Cache text requires the model tokenizer',
      );
    const blocks = new Map((await this.scan(namespace, signal)).map((block) => [block.id, block])),
      block = blocks.get(id);
    if (!block)
      throw new ServerError(404, 'cache_not_found', 'Cache block does not belong to this model');
    const chain = this.chain(block, blocks);
    if (!chain.complete)
      throw new ServerError(
        409,
        'cache_chain_incomplete',
        'Cache prefix has missing or cyclic blocks',
      );
    // Keep the open file count bounded even for thousands of blocks.
    const tokens: number[] = [];
    const width = 16;
    for (let i = 0; i < chain.blocks.length; i += width) {
      signal?.throwIfAborted();
      const parts = await Promise.all(
        chain.blocks.slice(i, i + width).map((item) => this.tokens(item)),
      );
      for (const part of parts) for (const token of part) tokens.push(token);
    }
    signal?.throwIfAborted();
    const text = await this.decode(tokens, signal);
    signal?.throwIfAborted();
    return {
      text: text.slice(offset, offset + limit),
      tokens: tokens.length,
      characters: text.length,
      offset,
      limit,
    };
  }

  async purge(
    namespace?: string,
    releaseBytes = Infinity,
  ): Promise<{ releasedBytes: number; removed: number; failed: number }> {
    let releasedBytes = 0,
      removed = 0,
      failed = 0;
    const blocks = await this.scan(namespace);
    const children = new Map<string, number>();
    const deferred = new Map<string, Block[]>();
    if (Number.isFinite(releaseBytes)) {
      // Like the native cache, evict the least recently used leaf. A parent
      // that is still shared must survive even when it has an older timestamp.
      blocks.sort((a, b) => b.stat.mtimeMs - a.stat.mtimeMs);
      for (const block of blocks) {
        const parent = block.namespace + block.parent;
        children.set(parent, (children.get(parent) ?? 0) + 1);
      }
    }
    while (blocks.length && releasedBytes < releaseBytes) {
      const block = blocks.pop()!;
      const key = block.namespace + block.id;
      if (children.has(key)) {
        const waiting = deferred.get(key) ?? [];
        waiting.push(block);
        deferred.set(key, waiting);
        continue;
      }
      try {
        const now = await lstat(block.path);
        if (!same(now, block.stat)) {
          failed++;
          continue;
        }
        await unlink(block.path);
        const parent = block.namespace + block.parent;
        const count = children.get(parent);
        if (count === 1) {
          children.delete(parent);
          // Already skipped parents are older than every unvisited block.
          const waiting = deferred.get(parent);
          if (waiting) {
            blocks.push(...waiting.reverse());
            deferred.delete(parent);
          }
        } else if (count) children.set(parent, count - 1);
        releasedBytes += now.size;
        removed++;
        if (block.text) {
          try {
            const text = await lstat(block.path + '.tokens');
            if (same(text, block.text)) {
              await unlink(block.path + '.tokens');
              releasedBytes += text.size;
            } else failed++;
          } catch (error) {
            if ((error as NodeJS.ErrnoException).code !== 'ENOENT') failed++;
          }
        }
      } catch {
        failed++;
      }
    }
    return { releasedBytes, removed, failed };
  }
}
function same(a: Stats, b: Stats): boolean {
  return (
    a.isFile() &&
    !a.isSymbolicLink() &&
    a.dev === b.dev &&
    a.ino === b.ino &&
    a.mtimeMs === b.mtimeMs &&
    a.size === b.size
  );
}
