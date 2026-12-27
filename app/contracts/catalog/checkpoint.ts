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

const quantizationSuffix =
  /(?:^|[-_\s.])(?:EWQ?|MFQ|GGUF|MLX|EXL[23]|GSQ(?:[-_]RCO)?|UD|Gyro|BF16|FP(?:8|16|32)|MXFP[48]|NVFP4|F(?:16|32)|NINT(?:v\d+)?\d*|NVQ\d+J?|TQ(?:K|P)?\d*(?:[._]\d+)?|I?Q\d+(?:\.\d+)?|oQ\d+(?:\.\d+)?e|S\d+[-_](?:XXS|XS|XL|S|M|L)|V\d+[-_](?:XXS|XS|XL|S|M|L)|\d+(?:\.\d+)?(?:bits?|bpw))(?=$|[-_\s.])/i;

export function isQuantization(name: string): boolean {
  return quantizationSuffix.exec(name)?.index === 0;
}

export function checkpointModelName(name: string): string {
  const basename = name.split(/[\\/]/).pop()?.trim() || name;
  const clean = (ggufShard(basename)?.stem ?? basename).replace(
    /\.(?:gguf|mfq|tq|safetensors)$/i,
    '',
  );
  const suffix = quantizationSuffix.exec(clean);
  const base = suffix && suffix.index > 0 ? clean.slice(0, suffix.index) : clean;
  return base.replace(/[-_\s]+$/, '');
}

export function checkpointKey(name: string): string {
  return checkpointModelName(name)
    .replace(/[_\s]+/g, '-')
    .toLowerCase();
}
