import { ggufShard } from './gguf-shard.ts';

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
