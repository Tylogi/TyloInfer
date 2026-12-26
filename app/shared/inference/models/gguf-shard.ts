/** Parse a GGUF shard filename or its extension-free catalog name. */
export function ggufShard(name: string) {
  const raw = /^(.+)(\.gguf)\.part-(\d{1,5})-of-(\d{1,5})$/.exec(name);
  if (raw) {
    const index = Number(raw[3]),
      count = Number(raw[4]);
    if (index < 1 || index > count) return null;
    return {
      stem: raw[1]!,
      index,
      count,
      total: raw[4]!,
      extension: raw[2]!,
      raw: true,
      digits: raw[3]!,
    };
  }
  const match = /^(.*)-(\d{5})-of-(\d{5})(\.gguf)?$/i.exec(name);
  if (!match?.[1]) return null;
  const index = Number(match[2]),
    count = Number(match[3]);
  if (index < 1 || index > count) return null;
  return {
    stem: match[1],
    index,
    count,
    total: match[3],
    extension: match[4] ?? '',
    raw: false,
    digits: match[2]!,
  };
}
