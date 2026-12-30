import { randomUUID } from 'node:crypto';
import { statSync } from 'node:fs';
import { join } from 'node:path';
import type { Database } from './db/database.ts';
import { ServerError } from './errors.ts';
import type { Downloads } from './models/downloads/index.ts';
import type { DownloadSnapshot, RecordData } from './models/downloads/types.ts';

const repository = 'openbmb/MiniCPM-o-4_5';
const revision = '503e754207c94da6bb26850b4469f367c9ea3582';
// The two weight archives are ONNX external data. Graph offsets match this revision only.
const manifest = [
  [
    'assets/system_ref_audio.wav',
    539032,
    '2c4109b2d685e1923ed66433eb08c92047a1f67510629a27edf49af4e5c606dd',
  ],
  [
    'assets/token2wav/campplus.onnx',
    28303423,
    'a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73',
  ],
  [
    'assets/token2wav/flow.pt',
    623466603,
    '15ccff24256ff61537c7f8b51e025116b83405f3fb017b54b008fc97da115446',
  ],
  [
    'assets/token2wav/hift.pt',
    83390254,
    '3386cc880324d4e98e05987b99107f49e40ed925b8ecc87c1f4939432d429879',
  ],
  [
    'assets/token2wav/speech_tokenizer_v2_25hz.onnx',
    496082973,
    'd43342aa12163a80bf07bffb94c9de2e120a8df2f9917cd2f642e7f4219c6f71',
  ],
] as const;

function current(record: RecordData) {
  return manifest.every(([path, size, sha256]) =>
    record.files.some(
      (file) =>
        file.path === path && file.size === size && (file.sha256 ?? file.checksum) === sha256,
    ),
  );
}

function ready(record: RecordData) {
  if (record.status !== 'completed' || !current(record)) return false;
  try {
    return manifest.every(([path, size]) => {
      const file = statSync(join(record.root, record.directory, path));
      return file.isFile() && file.size === size;
    });
  } catch {
    return false;
  }
}

export interface VoiceStatus {
  state: 'missing' | 'downloading' | 'ready' | 'failed';
  downloadId?: string;
  totalBytes: number;
  error?: string;
}

export class Voice {
  readonly #database: Database;
  readonly #downloads: Downloads;
  #installation?: Promise<DownloadSnapshot>;

  constructor(database: Database, downloads: Downloads) {
    this.#database = database;
    this.#downloads = downloads;
  }

  private downloadRecord(): RecordData | undefined {
    const id = this.#database.getSetting<string | null>('voice.download', null);
    if (!id) return;
    try {
      return this.#downloads.record(id);
    } catch (error) {
      if (error instanceof ServerError && error.status === 404) return;
      throw error;
    }
  }

  status(): VoiceStatus {
    const download = this.downloadRecord();
    const result: VoiceStatus = {
      state: 'missing',
      totalBytes: manifest.reduce((sum, file) => sum + file[1], 0),
      downloadId: download?.id,
    };
    if (!download) return result;
    if (download.status === 'queued' || download.status === 'downloading')
      return { ...result, state: 'downloading' };
    if (download.status === 'failed')
      return {
        ...result,
        state: 'failed',
        error: download.error ?? 'Voice download failed',
      };
    if (ready(download)) return { ...result, state: 'ready' };
    return result;
  }

  download(): Promise<DownloadSnapshot> {
    return (this.#installation ??= this.install().finally(() => {
      this.#installation = undefined;
    }));
  }

  private async install(): Promise<DownloadSnapshot> {
    const previous = this.downloadRecord();
    if (previous && current(previous) && (previous.status !== 'completed' || ready(previous))) {
      if (previous.status === 'failed' || previous.status === 'canceled')
        return this.#downloads.get(previous.id).retry();
      return this.#downloads.snapshot(previous);
    }
    const download = this.#downloads.create({
      directory:
        previous?.status === 'completed' && !current(previous)
          ? previous.directory
          : `voice/minicpmo45-onnx-${randomUUID()}`,
      source: { provider: 'huggingface', repository, revision },
      files: manifest.map(([path, size, sha256]) => ({
        sha256,
        path,
        size,
        url: `https://huggingface.co/${repository}/resolve/${revision}/${path}`,
      })),
    });
    this.#database.setSetting('voice.download', download.id);
    return download.snapshot();
  }

  assets(): string {
    const download = this.downloadRecord();
    if (!download || !ready(download))
      throw new ServerError(
        409,
        'voice_missing',
        'Install the voice component before starting audio',
      );
    return join(download.root, download.directory);
  }
}
