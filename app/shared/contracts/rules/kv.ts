export const KV_BITS = [2, 2.5, 3, 3.5, 4, 6, 8] as const;
export const KV_ALLOCATIONS = ['dynamic', 'preallocated', 'safe', 'streaming'] as const;
export const KV_PLACEMENTS = ['auto', 'vram', 'ram', 'auto_ssd'] as const;
export const QSA_MODES = ['legacy', 'auto', 'fp16', 'affine8', 'tq4'] as const;
export type KvBits = (typeof KV_BITS)[number];
export type KvAllocation = (typeof KV_ALLOCATIONS)[number];
export type KvPlacement = (typeof KV_PLACEMENTS)[number];
export type QsaCacheMode = (typeof QSA_MODES)[number];
export const isKvBits = (v: unknown): v is KvBits => KV_BITS.some((bits) => bits === v);

const standard = {
  bits: KV_BITS,
  allocations: ['dynamic', 'preallocated'],
  placements: ['auto', 'vram', 'ram'],
  qsa: ['legacy'],
} as const;
export const KV_SUPPORT = {
  cuda: { bits: KV_BITS, allocations: KV_ALLOCATIONS, placements: KV_PLACEMENTS, qsa: QSA_MODES },
  metal: standard,
  hip: standard,
} as const;
export type KvBackend = keyof typeof KV_SUPPORT;

export function kvBackend(backend: string | undefined, cuda = false): KvBackend {
  if (backend === 'hip' || backend === 'metal' || backend === 'cuda') return backend;
  return backend === undefined && cuda ? 'cuda' : 'metal';
}
export function supportsQsa(backend: KvBackend) {
  return KV_SUPPORT[backend].qsa.length > 1;
}
export function supportsKvPlacement(
  backend: KvBackend,
  placement: unknown,
): placement is KvPlacement {
  return KV_SUPPORT[backend].placements.some((value) => value === placement);
}
export function supportsKvAllocation(
  backend: KvBackend,
  allocation: unknown,
): allocation is KvAllocation {
  return KV_SUPPORT[backend].allocations.some((value) => value === allocation);
}
export function requiresPreallocation(placement: unknown): boolean {
  return placement === 'ram' || placement === 'auto_ssd';
}

export function usesLatentKv(kind: unknown): boolean {
  return kind === 'hy_v4_flash';
}
export function usesRelativeKv(kind: unknown): boolean {
  return kind === 'inkling2_loop';
}
export function nativeKvPrecisions(
  kind: unknown,
  decision = false,
  backend: KvBackend = 'metal',
): KvBits[] {
  if (decision && (kind === 'lfm3' || kind === 'lfm3_d1')) return [];
  if (usesRelativeKv(kind)) return backend === 'cuda' ? [8] : [];
  return KV_SUPPORT[backend].bits
    .filter((bits) => !usesLatentKv(kind) || Number.isInteger(bits))
    .reverse();
}
