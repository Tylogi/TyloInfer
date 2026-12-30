import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { Readable } from 'node:stream';
import { dirname, join } from 'node:path';
import { isRecord } from '../../contracts/api/protocol.ts';
import { ServerError } from '../errors.ts';
import { waitWithSignal } from '../wait.ts';
import { inlineData, validateMediaInput } from './validation.ts';
import type { ModelsOptions } from '../models/models.ts';
import type { Message, MessagePart } from '../types.ts';
import type {
  MediaInput as RpcMediaInput,
  PrepareMediaChunk,
  PrepareMediaResponse,
} from '../rpc/generated/inference.ts';
import { MAX_MEDIA_BYTES } from './media.ts';

const formats =
  'png_pipe,jpeg_pipe,bmp_pipe,webp_pipe,tiff_pipe,gif,apng,avi,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mpeg,mpegts,flv,ogg,mp3,wav,flac,aac,aiff';
const invalid = (message: string): never => {
  throw new ServerError(422, 'media_invalid', message);
};

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === 'string');
}

async function execute(
  name: string,
  args: string[],
  input: Uint8Array,
  signal?: AbortSignal,
  maxOutput = 8 << 20,
): Promise<Buffer> {
  const bundled = join(
    dirname(process.execPath),
    process.platform === 'win32' ? name + '.exe' : name,
  );
  try {
    return await new Promise<Buffer>((resolve, reject) => {
      const child = spawn(existsSync(bundled) ? bundled : name, ['-v', 'error', ...args], {
        windowsHide: true,
        stdio: ['pipe', 'pipe', 'ignore'],
      });
      const chunks: Buffer[] = [];
      let size = 0;
      let settled = false;
      const timer = setTimeout(() => {
        child.kill();
        finish(
          new ServerError(422, 'media_invalid', 'Media decoding failed or exceeded its limit'),
        );
      }, 120000);
      const abort = () => {
        child.kill();
        finish(signal?.reason ?? new DOMException('The operation was aborted', 'AbortError'));
      };
      const finish = (error?: unknown) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        signal?.removeEventListener('abort', abort);
        if (error === undefined) resolve(Buffer.concat(chunks));
        else
          reject(
            error instanceof Error ? error : new Error('Media conversion failed', { cause: error }),
          );
      };
      child.once('error', (error) => {
        if ((error as NodeJS.ErrnoException).code === 'ENOENT')
          finish(
            new ServerError(
              503,
              'decoder_unavailable',
              'Install FFmpeg with ffprobe for media inputs',
            ),
          );
        else finish(error);
      });
      child.stdout.on('data', (chunk: Buffer) => {
        size += chunk.length;
        if (size > maxOutput) {
          child.kill();
          finish(new ServerError(413, 'media_too_large', 'Decoded media exceeds its limit'));
        } else chunks.push(chunk);
      });
      child.once('close', (code) => {
        if (settled) return;
        if (code !== 0)
          finish(
            new ServerError(422, 'media_invalid', 'Media decoding failed or exceeded its limit'),
          );
        else finish();
      });
      signal?.addEventListener('abort', abort, { once: true });
      if (signal?.aborted) return abort();
      child.stdin.end(input);
    });
  } catch (error) {
    signal?.throwIfAborted();
    if (error instanceof ServerError) throw error;
    if ((error as NodeJS.ErrnoException).code === 'ENOENT')
      throw new ServerError(
        503,
        'decoder_unavailable',
        'Install FFmpeg with ffprobe for media inputs',
      );
    return invalid('Media decoding failed or exceeded its limit');
  }
}

type Probe = {
  width: number;
  height: number;
  fps: number;
  duration: number;
  times: number[];
};

async function probeMedia(type: string, data: Buffer, signal?: AbortSignal): Promise<Probe> {
  const video = type === 'video_url';
  const parsed: unknown = JSON.parse(
    (
      await execute(
        'ffprobe',
        [
          '-protocol_whitelist',
          'pipe',
          '-format_whitelist',
          formats,
          '-max_pixels',
          '33554432',
          '-threads',
          '2',
          '-i',
          'pipe:0',
          '-select_streams',
          'v:0',
          '-show_entries',
          'stream=width,height,avg_frame_rate,r_frame_rate,duration' +
            (video ? ':frame=best_effort_timestamp_time' : ''),
          '-of',
          'json',
        ],
        data,
        signal,
      )
    ).toString(),
  );
  if (!isRecord(parsed) || !Array.isArray(parsed.streams) || !isRecord(parsed.streams[0]))
    return invalid('Invalid media stream');
  const { width, height, avg_frame_rate, r_frame_rate, duration: seconds } = parsed.streams[0];
  if (typeof width !== 'number' || typeof height !== 'number')
    return invalid('Invalid image dimensions');
  if (!(width > 0 && height > 0 && width <= 32768 && height <= 32768 && width * height <= 33554432))
    return invalid('Invalid image dimensions');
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
  const start = Number(frames[0]?.best_effort_timestamp_time ?? 0);
  const times = video
    ? frames.map(({ best_effort_timestamp_time: pts }, i) =>
        pts == null ? i / fps : Number(pts) - start,
      )
    : [0];
  if (!times.length || !times.every((time) => Number.isFinite(time) && time >= 0))
    invalid('Invalid video timestamps');
  return {
    width,
    height,
    fps,
    duration: Number(seconds) > 0 ? Number(seconds) : times.length / fps,
    times,
  };
}

function checkIndices(indices: number[] | undefined, length: number): number[] {
  if (
    !indices?.length ||
    indices.some(
      (value, index) =>
        !Number.isInteger(value) ||
        value < 0 ||
        value >= length ||
        (index > 0 && value <= indices[index - 1]!),
    )
  )
    return invalid('Invalid video frame selection');
  return indices;
}

export async function decodeMedia(
  type: string,
  data: Buffer,
  budget: number,
  signal?: AbortSignal,
  selectFrames?: (times: number[], fps: number) => Promise<number[]>,
) {
  signal?.throwIfAborted();
  if (type === 'input_audio') {
    const limit = Math.min(600 * 16000 * 4, budget);
    const raw = await execute(
      'ffmpeg',
      [
        '-nostdin',
        '-protocol_whitelist',
        'pipe',
        '-format_whitelist',
        formats,
        '-max_pixels',
        '33554432',
        '-threads',
        '2',
        '-i',
        'pipe:0',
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
        'pipe:1',
      ],
      data,
      signal,
      limit + 4,
    );
    if (!raw.length || raw.length > limit) invalid('Invalid or oversized audio');
    return { type, size: raw.length, data: raw };
  }
  const probe = await probeMedia(type, data, signal);
  const video = type === 'video_url';
  const indices = checkIndices(
    video ? await selectFrames?.(probe.times, probe.fps) : [0],
    probe.times.length,
  );
  const size = probe.width * probe.height * 3 * indices.length;
  if (size > budget)
    throw new ServerError(413, 'media_too_large', 'Decoded video or image exceeds its limit');
  const select = video
    ? ['-vf', 'select=' + indices.map((i) => 'eq(n\\,' + i + ')').join('+')]
    : [];
  const raw = await execute(
    'ffmpeg',
    [
      '-nostdin',
      '-noautorotate',
      '-protocol_whitelist',
      'pipe',
      '-format_whitelist',
      formats,
      '-max_pixels',
      '33554432',
      '-threads',
      '2',
      '-i',
      'pipe:0',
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
      'pipe:1',
    ],
    data,
    signal,
    size + 1,
  );
  if (raw.length !== size) invalid('Incomplete video or image');
  return {
    type,
    width: probe.width,
    height: probe.height,
    fps: probe.fps,
    duration: probe.duration,
    indices,
    timestamps: indices.map((index) => probe.times[index]!),
    size,
    data: raw,
  };
}

type MediaInput = {
  type: string;
  size: number;
  data: Buffer;
  width?: number;
  height?: number;
  fps?: number;
  duration?: number;
  indices?: number[];
  timestamps?: number[];
  cached_hash?: string;
  times?: number[];
};
export type VideoCache = Map<string, { lastIndex: number; input: MediaInput }>;
export type MediaCache = { sessionId: string; videos: VideoCache };

interface MediaRpc {
  prepareMedia(
    chunks: AsyncIterable<PrepareMediaChunk>,
    signal?: AbortSignal,
  ): Promise<PrepareMediaResponse>;
}

type PreparedItem = {
  type: string;
  role: string;
  width: number;
  height: number;
  fps: number;
  duration: number;
  indices: number[];
  timestamps: number[];
  cachedHash?: string;
  size: number;
};

type PrepareInput = { processor: string; texts: string[]; items: PreparedItem[] };

function byteChunks(value: Uint8Array, size = 16 * 1024 * 1024): Uint8Array[] {
  if (!value.byteLength) return [value];
  const result: Uint8Array[] = [];
  for (let offset = 0; offset < value.byteLength; offset += size)
    result.push(value.subarray(offset, Math.min(value.byteLength, offset + size)));
  return result;
}

function prepareChunk(
  instanceId: string,
  input: PrepareInput,
  planOnly = false,
  videoIndex?: number,
  times: number[] = [],
  fps = 0,
  data = new Uint8Array(),
) {
  return {
    instanceId,
    mimeType: '',
    data,
    input: {
      ...input,
      planOnly,
      ...(videoIndex === undefined ? {} : { videoIndex }),
      times,
      fps,
    } satisfies RpcMediaInput,
  };
}

function dataChunk(instanceId: string, data: Uint8Array) {
  return { instanceId, mimeType: '', data };
}

export async function prepareMedia(
  host: MediaRpc,
  processor: string,
  messages: Message[],
  signal?: AbortSignal,
  storage?: ModelsOptions['media'],
  cache?: MediaCache,
  instanceId = processor,
) {
  signal?.throwIfAborted();
  const texts: string[] = [];
  const parts: MessagePart[] = [];
  const roles: string[] = [];
  const types: string[] = [];
  for (const { content, role } of messages) {
    if (typeof content === 'string') texts.push(content);
    if (!Array.isArray(content)) continue;
    for (const part of content) {
      if (part.type === 'text') texts.push(part.text ?? '');
      else {
        parts.push(part);
        roles.push(role);
        types.push(
          part.type === 'video'
            ? 'video_url'
            : part.type === 'image'
              ? 'image_url'
              : part.type === 'audio'
                ? 'input_audio'
                : part.type,
        );
      }
    }
  }
  validateMediaInput(messages, storage);
  const decoded: (MediaInput | undefined)[] = [];
  const sources: (Buffer | undefined)[] = [];
  const videos: { key: string; index: number }[] = [];
  let usedReferences = false;
  let budget = MAX_MEDIA_BYTES;
  for (const [index, part] of parts.entries()) {
    signal?.throwIfAborted();
    const type = types[index]!;
    const video = type === 'video_url';
    const id = part.type.endsWith('_url') || part.type === 'input_audio' ? undefined : part.mediaId;
    const inline = id ? undefined : Buffer.from(inlineData(part), 'base64');
    if (cache && video) {
      const digest = id ?? createHash('sha256').update(inline!).digest('hex');
      const key = cache.sessionId + ':' + digest;
      videos.push({ key, index });
      const previous = cache.videos.get(key);
      if (previous && index <= previous.lastIndex) {
        decoded[index] = { ...previous.input, data: Buffer.alloc(0) };
        usedReferences = true;
        continue;
      }
    }
    const data = inline ?? (await waitWithSignal(storage!.read(id!, signal), signal));
    if (id && data.length !== storage!.get(id).size)
      throw new ServerError(409, 'media_changed', 'Media size differs from its stored metadata');
    sources[index] = data;
  }
  const item = (index: number): PreparedItem => {
    const value = decoded[index];
    return {
      type: types[index]!,
      role: roles[index]!,
      width: value?.width ?? 0,
      height: value?.height ?? 0,
      fps: value?.fps ?? 0,
      duration: value?.duration ?? 0,
      indices: value?.indices ?? [],
      timestamps: value?.timestamps ?? [],
      ...(value?.cached_hash ? { cachedHash: value.cached_hash } : {}),
      size: value?.cached_hash ? 0 : (value?.size ?? 0),
    };
  };
  const plan = async (videoIndex?: number, times: number[] = [], fps = 0) => {
    return await host.prepareMedia(
      Readable.from([
        prepareChunk(
          instanceId,
          { processor, texts, items: parts.map((_part, index) => item(index)) },
          true,
          videoIndex,
          times,
          fps,
        ),
      ]),
      signal,
    );
  };
  let response = await plan();
  for (const [index, type] of types.entries()) {
    if (decoded[index]?.cached_hash) continue;
    const media = await decodeMedia(
      type,
      sources[index]!,
      budget,
      signal,
      type === 'video_url'
        ? async (times, fps) => {
            const result = await plan(index, times, fps);
            response = { ...response, ...result };
            return checkIndices(result.indices, times.length);
          }
        : undefined,
    );
    decoded[index] = media;
    budget -= media.size;
  }
  const actualItems = parts.map((_part, index) => item(index));
  const chunks: PrepareMediaChunk[] = [
    prepareChunk(instanceId, { processor, texts, items: actualItems }),
  ];
  for (const value of decoded)
    for (const bytes of byteChunks(
      value?.cached_hash ? new Uint8Array() : (value?.data ?? new Uint8Array()),
    ))
      chunks.push(dataChunk(instanceId, bytes));
  const prepared = await host.prepareMedia(Readable.from(chunks), signal);
  const separator = prepared.separator ?? response.separator;
  const placeholders = prepared.placeholders;
  const hashes = prepared.videoHashes;
  if (
    typeof separator !== 'string' ||
    !isStringArray(placeholders) ||
    placeholders.length !== types.length ||
    !isStringArray(hashes) ||
    (hashes.length !== 0 &&
      hashes.length !== types.filter((type) => type === 'video_url').length) ||
    hashes.some((hash) => !/^[a-f0-9]{64}$/.test(hash)) ||
    typeof prepared.mediaHandle !== 'string' ||
    !prepared.mediaHandle ||
    typeof prepared.sha256 !== 'string' ||
    !/^[a-f0-9]{64}$/.test(prepared.sha256)
  )
    throw new ServerError(502, 'runtime_protocol', 'Invalid prepared media');
  let rememberVideos: (() => void) | undefined;
  if (cache && hashes.length) {
    rememberVideos = () => {
      for (const [i, { key, index }] of videos.entries()) {
        const cached = { ...decoded[index]!, data: Buffer.alloc(0), cached_hash: hashes[i]! };
        cache.videos.delete(key);
        cache.videos.set(key, { lastIndex: index, input: cached });
        if (cache.videos.size > 64) cache.videos.delete(cache.videos.keys().next().value!);
      }
    };
  }
  let index = 0;
  return {
    usedReferences,
    rememberVideos,
    mediaHandle: prepared.mediaHandle,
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
}
