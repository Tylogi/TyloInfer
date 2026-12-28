import { execFile } from 'node:child_process';
import { createHash, randomBytes } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdtemp, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { promisify } from 'node:util';
import { isRecord } from '../../contracts/api/protocol.ts';
import { ServerError } from '../errors.ts';
import { waitWithSignal } from '../wait.ts';
import { inlineData, validateMediaInput } from './validation.ts';
import type { ModelsOptions } from '../models/models.ts';
import type { NativeHost } from '../native-host.ts';
import type { Message, MessagePart } from '../types.ts';
import { MAX_MEDIA_BYTES } from './media.ts';

const run = promisify(execFile);
const formats =
  'png_pipe,jpeg_pipe,bmp_pipe,webp_pipe,tiff_pipe,gif,apng,avi,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mpeg,mpegts,flv,ogg,mp3,wav,flac,aac,aiff';
const invalid = (message: string): never => {
  throw new ServerError(422, 'media_invalid', message);
};

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === 'string');
}

async function execute(name: string, args: string[], signal?: AbortSignal) {
  const bundled = join(
    dirname(process.execPath),
    process.platform === 'win32' ? name + '.exe' : name,
  );
  try {
    return (
      await run(existsSync(bundled) ? bundled : name, ['-v', 'error', ...args], {
        timeout: 120000,
        maxBuffer: 8 << 20,
        signal,
        windowsHide: true,
      })
    ).stdout;
  } catch (error) {
    signal?.throwIfAborted();
    if ((error as NodeJS.ErrnoException).code === 'ENOENT')
      throw new ServerError(
        503,
        'decoder_unavailable',
        'Install FFmpeg with ffprobe for media inputs',
      );
    return invalid('Media decoding failed or exceeded its limit');
  }
}

export async function decodeMedia(
  directory: string,
  index: number,
  type: string,
  data: Buffer,
  budget: number,
  signal?: AbortSignal,
  selectFrames?: (times: number[], fps: number) => Promise<number[]>,
) {
  const source = join(directory, index + '.input');
  const output = join(directory, index + '.raw');
  await writeFile(source, data, { mode: 0o600, flag: 'wx', signal });
  const input = [
    '-protocol_whitelist',
    'file',
    '-format_whitelist',
    formats,
    '-max_pixels',
    '33554432',
    '-threads',
    '2',
    '-i',
    source,
  ];
  if (type === 'input_audio') {
    const limit = Math.min(600 * 16000 * 4, budget);
    await execute(
      'ffmpeg',
      [
        '-nostdin',
        ...input,
        '-map',
        '0:a:0',
        '-ac',
        '1',
        '-ar',
        '16000',
        '-f',
        'f32le',
        '-fs',
        String(limit + 4),
        output,
      ],
      signal,
    );
    const size = (await stat(output)).size;
    if (!size || size > limit) invalid('Invalid or oversized audio');
    return { type, size };
  }
  const video = type === 'video_url';
  const parsed: unknown = JSON.parse(
    await execute(
      'ffprobe',
      [
        ...input,
        '-select_streams',
        'v:0',
        '-show_entries',
        'stream=width,height,avg_frame_rate,r_frame_rate,duration' +
          (video ? ':frame=best_effort_timestamp_time' : ''),
        '-of',
        'json',
      ],
      signal,
    ),
  );
  if (!isRecord(parsed) || !Array.isArray(parsed.streams) || !isRecord(parsed.streams[0]))
    return invalid('Invalid media stream');
  const { width, height, avg_frame_rate, r_frame_rate, duration: seconds } = parsed.streams[0];
  if (typeof width !== 'number' || typeof height !== 'number')
    return invalid('Invalid image dimensions');
  if (!(width > 0 && height > 0 && width <= 32768 && height <= 32768 && width * height <= 33554432))
    invalid('Invalid image dimensions');
  const rate = (value: unknown) => {
    const [a, b] = String(value).split('/').map(Number);
    return a! / b!;
  };
  const fps = video
    ? [rate(avg_frame_rate), rate(r_frame_rate)].find((n) => Number.isFinite(n) && n > 0)
    : 1;
  if (!fps) return invalid('Invalid frame rate');
  const frames = parsed.frames ?? [];
  if (!Array.isArray(frames) || !frames.every(isRecord)) return invalid('Invalid media frame data');
  // The container may start at a nonzero PTS. Keep the measured spacing of variable-rate frames.
  const start = Number(frames[0]?.best_effort_timestamp_time ?? 0);
  const times = video
    ? frames.map(({ best_effort_timestamp_time: pts }, i) =>
        pts == null ? i / fps : Number(pts) - start,
      )
    : [0];
  if (!times.length || !times.every((t) => Number.isFinite(t) && t >= 0))
    invalid('Invalid video timestamps');
  const duration = Number(seconds) > 0 ? Number(seconds) : times.length / fps;
  const indices = video ? await selectFrames?.(times, fps) : [0];
  if (
    !indices?.length ||
    indices.some(
      (n, i) =>
        !Number.isInteger(n) || n < 0 || n >= times.length || (i > 0 && n <= indices[i - 1]!),
    )
  )
    return invalid('Invalid video frame selection');
  const size = width * height * 3 * indices.length;
  if (size > budget)
    throw new ServerError(413, 'media_too_large', 'Decoded video or image exceeds its limit');
  const select = video
    ? ['-vf', 'select=' + indices.map((i) => 'eq(n\\,' + i + ')').join('+')]
    : [];
  await execute(
    'ffmpeg',
    [
      '-nostdin',
      '-noautorotate',
      ...input,
      '-map',
      '0:v:0',
      ...select,
      '-frames:v',
      String(indices.length),
      '-fps_mode',
      'passthrough',
      '-pix_fmt',
      'rgb24',
      '-f',
      'rawvideo',
      '-fs',
      String(size),
      output,
    ],
    signal,
  );
  if ((await stat(output)).size !== size) invalid('Incomplete video or image');
  return {
    type,
    width,
    height,
    fps,
    duration,
    indices,
    timestamps: indices.map((i) => times[i]!),
    size,
  };
}

type MediaInput = Awaited<ReturnType<typeof decodeMedia>> & { cached_hash?: string };
export type VideoCache = Map<string, { lastIndex: number; input: MediaInput }>;

export type MediaCache = { sessionId: string; videos: VideoCache };

export async function prepareMedia(
  host: NativeHost,
  processor: string,
  messages: Message[],
  signal?: AbortSignal,
  storage?: ModelsOptions['media'],
  cache?: MediaCache,
) {
  signal?.throwIfAborted();
  const texts: string[] = [];
  const parts: MessagePart[] = [];
  const inputs: { type: string; role: string }[] = [];
  for (const { content, role } of messages) {
    if (typeof content === 'string') texts.push(content);
    if (!Array.isArray(content)) continue;
    for (const part of content) {
      if (part.type === 'text') texts.push(part.text ?? '');
      else {
        parts.push(part);
        inputs.push({
          type:
            part.type === 'video'
              ? 'video_url'
              : part.type === 'image'
                ? 'image_url'
                : part.type === 'audio'
                  ? 'input_audio'
                  : part.type,
          role,
        });
      }
    }
  }
  validateMediaInput(messages, storage);
  let separator: string | undefined;
  const plan = async (videoIndex?: number, times?: number[], fps?: number) => {
    const result = await host.request(
      'model.plan_media',
      {
        processor,
        inputs,
        texts,
        ...(videoIndex === undefined
          ? { validate_only: true }
          : { video_index: videoIndex, times, fps }),
      },
      undefined,
      undefined,
      signal,
    );
    signal?.throwIfAborted();
    if (
      typeof result.separator !== 'string' ||
      (videoIndex !== undefined && !Array.isArray(result.indices))
    )
      throw new ServerError(502, 'runtime_protocol', 'Invalid media plan');
    separator = result.separator;
    return (result.indices ?? []) as number[];
  };
  if (!inputs.some((input) => input.type === 'video_url')) await plan();
  const directory = await mkdtemp(join(tmpdir(), 'tylo-media-'));
  const cleanup = () => rm(directory, { recursive: true, force: true, maxRetries: 3 });
  let preparing: ReturnType<NativeHost['request']> | undefined;
  try {
    const decoded: MediaInput[] = [];
    const videos: { key: string; index: number }[] = [];
    let budget = MAX_MEDIA_BYTES;
    let usedReferences = false;
    for (const [index, part] of parts.entries()) {
      signal?.throwIfAborted();
      const type = inputs[index]!.type;
      const video = type === 'video_url';
      const id =
        part.type.endsWith('_url') || part.type === 'input_audio' ? undefined : part.mediaId;
      const inline = id ? undefined : Buffer.from(inlineData(part), 'base64');
      if (cache && video) {
        const digest = id ?? createHash('sha256').update(inline!).digest('hex');
        const key = cache.sessionId + ':' + digest;
        videos.push({ key, index });
        const previous = cache.videos.get(key);
        // A new occurrence of an old video still needs pixels.
        if (previous && index <= previous.lastIndex) {
          decoded.push(previous.input);
          usedReferences = true;
          continue;
        }
      }
      const data = inline ?? (await waitWithSignal(storage!.read(id!, signal), signal));
      if (id && data.length !== storage!.get(id).size)
        throw new ServerError(409, 'media_changed', 'Media size differs from its stored metadata');
      const input = await decodeMedia(
        directory,
        index,
        type,
        data,
        budget,
        signal,
        video ? (times, fps) => plan(index, times, fps) : undefined,
      );
      decoded.push(input);
      budget -= input.size;
    }
    if (separator === undefined) await plan();
    signal?.throwIfAborted();
    await writeFile(join(directory, 'mfq-multimodal-input.bin'), '', {
      flag: 'wx',
      mode: 0o600,
      signal,
    });
    signal?.throwIfAborted();
    preparing = host.request(
      'model.prepare',
      {
        directory,
        processor,
        token: randomBytes(32).toString('hex'),
        inputs: decoded,
      },
      120000,
    );
    const { media, placeholders, video_hashes: hashes } = await waitWithSignal(preparing, signal);
    preparing = undefined;
    signal?.throwIfAborted();
    if (!isRecord(media) || !isStringArray(placeholders) || placeholders.length !== inputs.length)
      throw new ServerError(502, 'runtime_protocol', 'Invalid prepared media');
    let rememberVideos: (() => void) | undefined;
    if (cache && hashes !== undefined) {
      if (
        !isStringArray(hashes) ||
        hashes.length !== videos.length ||
        hashes.some((hash) => !/^[a-f0-9]{64}$/.test(hash))
      )
        throw new ServerError(502, 'runtime_protocol', 'Invalid video digests');
      rememberVideos = () => {
        for (const [i, { key, index }] of videos.entries()) {
          const input = { ...decoded[index]!, cached_hash: hashes[i] };
          cache.videos.delete(key);
          cache.videos.set(key, { lastIndex: index, input });
          if (cache.videos.size > 64) cache.videos.delete(cache.videos.keys().next().value!);
        }
      };
    }
    let index = 0;
    return {
      cleanup,
      usedReferences,
      rememberVideos,
      media,
      messages: messages.map((message) =>
        Array.isArray(message.content)
          ? {
              ...message,
              content: message.content
                .map((part) => (part.type === 'text' ? part.text : placeholders[index++]))
                .filter(Boolean)
                .join(separator),
            }
          : message,
      ),
    };
  } catch (error) {
    if (preparing && signal?.aborted) {
      // The native worker can still have the tensor file open until it replies.
      void preparing.then(cleanup, cleanup).catch(() => {
        process.emitWarning('Failed to remove cancelled media files');
      });
    } else await cleanup();
    throw error;
  }
}
