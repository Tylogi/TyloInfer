import { readFile, realpath, stat } from 'node:fs/promises';
import { join, dirname, basename } from 'node:path';
import { ServerError } from '../errors.ts';
import { cacheProfile, decisionWeightMemory } from './cache-profile.ts';
import type { ModelRecord } from './models.ts';
import type { CacheProfile } from './types.ts';

async function modelDirectory({ path, format }: ModelRecord) {
  if (!path) return;
  if (format) return format === 'safetensors' ? path : undefined;
  if ((await stat(path).catch(() => null))?.isDirectory()) return path;
}

export async function launchOptions(
  record: ModelRecord,
  executable: string,
): Promise<{ arguments?: string[]; environment?: Record<string, string> }> {
  if (!record.path) return {};
  const name = basename(executable).toLowerCase();
  const backend = (/metal|hip|cuda/.exec(name))?.[0] ??
    basename(dirname(executable)).toLowerCase();
  const hip = backend === 'hip';
  const metal =
    backend === 'metal' ||
    (process.platform === 'darwin' && !hip && backend !== 'cuda');
  const environment: Record<string, string> = {};
  if (metal) {
    const root = dirname(await realpath(executable).catch(() => executable));
    for (const [key, file] of [
      ['TYLOINFER_MLX_METALLIB', 'mlx.metallib'],
      [
        'TYLOINFER_AVFOUNDATION_VIDEO_LIBRARY',
        'libmfq_avfoundation_video.dylib',
      ],
    ] as const) {
      if (process.env[key]) continue;
      for (const folder of [
        root,
        join(root, 'lib'),
        join(root, '..', 'Resources'),
        join(root, '..', 'Frameworks'),
      ]) {
        const path = join(folder, file);
        if ((await stat(path).catch(() => null))?.isFile()) {
          environment[key] = path;
          break;
        }
      }
    }
  }
  const directory = await modelDirectory(record);
  let tokenizer: string | undefined;
  if (directory) {
    const bundled = join(directory, 'tokenizer.gguf');
    if ((await stat(bundled).catch(() => null))?.isFile()) tokenizer = bundled;
  }
  return {
    arguments: tokenizer ? ['--tokenizer', tokenizer] : [],
    environment,
  };
}

async function directoryConfig(path: string) {
  const file = join(path, 'config.json');
  const info = await stat(file).catch(() => null);
  if (!info?.isFile())
    throw new ServerError(422, 'model_adapter', 'Missing model configuration');
  if (info.size > 4 * 1024 * 1024)
    throw new ServerError(
      422,
      'model_adapter',
      'Model configuration exceeds 4 MiB',
    );
  try {
    return JSON.parse(await readFile(file, 'utf8'));
  } catch {
    throw new ServerError(422, 'model_adapter', 'Cannot read model configuration');
  }
}

export async function profileFor(
  record: ModelRecord,
  inspection: Record<string, unknown>,
  cuda = process.platform !== 'darwin',
): Promise<CacheProfile | null> {
  let { config } = inspection;
  if (
    !config ||
    (typeof config === 'object' && !Object.keys(config).length)
  ) {
    const directory = await modelDirectory(record);
    if (!directory) return null;
    config = await directoryConfig(directory);
  }
  const profile = cacheProfile(
    config,
    Object.keys(inspection.tensors ?? {}),
    cuda,
  );
  if (profile && inspection.structured_decisions) {
    const memory = decisionWeightMemory(config, inspection);
    if (memory) profile.weight_memory = memory;
  }
  return profile;
}
