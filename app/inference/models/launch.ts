import { realpath, stat } from 'node:fs/promises';
import { join, dirname, basename } from 'node:path';
import type { ModelRecord } from './models.ts';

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
  const backend = /metal|hip|cuda/.exec(name)?.[0] ?? basename(dirname(executable)).toLowerCase();
  const hip = backend === 'hip';
  const metal =
    backend === 'metal' || (process.platform === 'darwin' && !hip && backend !== 'cuda');
  const environment: Record<string, string> = {};
  if (metal) {
    const root = dirname(await realpath(executable).catch(() => executable));
    for (const [key, file] of [
      ['TYLOINFER_MLX_METALLIB', 'mlx.metallib'],
      ['TYLOINFER_AVFOUNDATION_VIDEO_LIBRARY', 'libmfq_avfoundation_video.dylib'],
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
