import { execFile } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdtemp, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { promisify } from 'node:util';
import { ServerError } from '../errors.ts';
import { validateVideoInput } from './video.ts';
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

function encoded(part: MessagePart) {
  if (part.type === 'input_audio') return part.input_audio?.data;
  const image = part.type === 'image_url';
  const url = image ? part.image_url?.url : part.video_url?.url;
  if (!url?.startsWith(image ? 'data:image/' : 'data:video/')) return;
  const separator = url.indexOf(';base64,');
  if (separator > 0) return url.slice(separator + 8);
}

async function execute(name: string, args: string[], signal?: AbortSignal) {
  const bundled = join(dirname(process.execPath), process.platform === 'win32' ? name + '.exe' : name);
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
      throw new ServerError(503, 'decoder_unavailable', 'Install FFmpeg with ffprobe for media inputs');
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
  const probe = JSON.parse(
    await execute(
      'ffprobe',
      [
        ...input,
        '-select_streams',
        'v:0',
        '-show_entries',
        'stream=width,height,avg_frame_rate,duration' + (video ? ':frame=best_effort_timestamp_time' : ''),
        '-of',
        'json',
      ],
      signal,
    ),
  );
  const { width, height, avg_frame_rate, duration: seconds } = probe.streams?.[0] ?? {};
  if (!(width > 0 && height > 0 && width <= 32768 && height <= 32768 && width * height <= 33554432))
    invalid('Invalid image dimensions');
  const [a, b] = String(avg_frame_rate).split('/').map(Number);
  const fps = video ? a! / b! : 1;
  if (!Number.isFinite(fps) || fps <= 0) invalid('Invalid frame rate');
  const times: number[] = video
    ? (probe.frames ?? []).map((frame: { best_effort_timestamp_time?: string }, i: number) =>
        Number(frame.best_effort_timestamp_time ?? i / fps),
      )
    : [0];
  if (!times.length || !times.every(Number.isFinite)) invalid('Invalid video timestamps');
  const duration = Number(seconds) > 0 ? Number(seconds) : times.length / fps;
  const indices = video ? await selectFrames?.(times, fps) : [0];
  if (!indices?.length || indices.some((n, i) =>
    !Number.isInteger(n) || n < 0 || n >= times.length || (i > 0 && n <= indices[i - 1]!)))
    return invalid('Invalid video frame selection');
  const size = width * height * 3 * indices.length;
  if (size > budget) throw new ServerError(413, 'media_too_large', 'Decoded video or image exceeds its limit');
  const select = video ? ['-vf', 'select=' + indices.map((i) => 'eq(n\\,' + i + ')').join('+')] : [];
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
  return { type, width, height, fps, duration, indices, timestamps: indices.map((i) => i / fps), size };
}

export async function prepareMedia(
  host: NativeHost,
  model: string | undefined,
  messages: Message[],
  signal?: AbortSignal,
  storage?: ModelsOptions['media'],
) {
  const video = validateVideoInput(messages, storage);
  const texts: string[] = [];
  const parts: MessagePart[] = [];
  const inputs = [];
  for (const { content, role } of messages) {
    if (typeof content === 'string') texts.push(content);
    if (!Array.isArray(content)) continue;
    for (const part of content) {
      if (part.type === 'text') texts.push(part.text ?? '');
      else {
        parts.push(part);
        inputs.push({ type: part.type === 'video' ? 'video_url' : part.type, role });
      }
    }
  }
  const metadata = { architecture: model ?? '', inputs, texts };
  let separator = '';
  const plan = async (times?: number[], fps?: number) => {
    const result = await host.request('model.plan_media', { ...metadata, times, fps });
    signal?.throwIfAborted();
    if (typeof result.separator !== 'string' || (video && !Array.isArray(result.indices)))
      throw new ServerError(502, 'runtime_protocol', 'Invalid media plan');
    separator = result.separator;
    return (result.indices ?? []) as number[];
  };
  if (!video) await plan();
  const directory = await mkdtemp(join(tmpdir(), 'tylo-media-'));
  const cleanup = () => rm(directory, { recursive: true, force: true });
  try {
    const decoded = [];
    let budget = MAX_MEDIA_BYTES;
    let encodedBytes = 0;
    for (const part of parts) {
      signal?.throwIfAborted();
      let data: Buffer;
      if (part.type === 'video') {
        if (!storage || !part.mediaId)
          throw new ServerError(503, 'media_unavailable', 'Video requires a stored media reference');
        data = await storage.read(part.mediaId);
      } else {
        const value = encoded(part);
        if (!value || value.length > Math.ceil(MAX_MEDIA_BYTES / 3) * 4 || value.length % 4 ||
            !/^[A-Za-z0-9+/]+={0,2}$/.test(value))
          return invalid('Expected base64 media data');
        data = Buffer.from(value, 'base64');
      }
      encodedBytes += data.length;
      if (encodedBytes > MAX_MEDIA_BYTES)
        throw new ServerError(413, 'media_too_large', 'Media inputs exceed the request size limit');
      const input = await decodeMedia(
        directory,
        decoded.length,
        inputs[decoded.length]!.type,
        data,
        budget,
        signal,
        plan,
      );
      decoded.push(input);
      budget -= input.size;
    }
    signal?.throwIfAborted();
    await writeFile(join(directory, 'mfq-multimodal-input.bin'), '', { flag: 'wx', mode: 0o600 });
    const { media, placeholders } = await host.request(
      'model.prepare',
      {
        directory,
        architecture: metadata.architecture,
        token: randomBytes(32).toString('hex'),
        inputs: decoded,
      },
      120000,
    );
    signal?.throwIfAborted();
    if (
      !media ||
      typeof media !== 'object' ||
      !Array.isArray(placeholders) ||
      placeholders.length !== inputs.length ||
      placeholders.some((token) => typeof token !== 'string')
    )
      throw new ServerError(502, 'runtime_protocol', 'Invalid prepared media');
    let index = 0;
    return {
      cleanup,
      media: media as Record<string, unknown>,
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
    await cleanup();
    throw error;
  }
}
