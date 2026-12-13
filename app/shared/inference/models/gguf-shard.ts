/** Parse a GGUF shard filename or its extension-free catalog name. */
export function ggufShard(name: string) {
  const match = /^(.*)-(\d{5})-of-(\d{5})(\.gguf)?$/i.exec(name);
  if (!match || !match[1]) return null;
  const index = Number(match[2]), count = Number(match[3]);
  if (index < 1 || index > count) return null;
  return { stem: match[1], index, count, total: match[3], extension: match[4] ?? '' };
}
