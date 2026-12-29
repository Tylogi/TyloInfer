import type { KvBackend } from '../rules/kv.ts';
import type { LoadOptions } from '../api/native.ts';
import { nativeCacheOptions } from '../format/native.ts';
export async function normalizeNativeLoad(
  options: LoadOptions,
  model: {
    architecture?: unknown;
    qsa_cache_supported?: boolean;
    structured_decisions?: boolean;
  },
  backend: KvBackend,
  list: () => Promise<readonly { id: string }[]>,
  files: (id: string) => Promise<readonly { path: string }[]>,
) {
  const result = nativeCacheOptions(
    options,
    !!model.qsa_cache_supported,
    model.architecture,
    model.structured_decisions,
    backend,
  );
  if (result.companionPaths?.length) {
    const models = await list();
    result.companionPaths = (
      await Promise.all(
        result.companionPaths.map(async (path) =>
          models.some((model) => model.id === path)
            ? (await files(path)).map((file) => file.path)
            : path,
        ),
      )
    ).flat();
  }
  return result;
}
