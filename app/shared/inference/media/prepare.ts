import { execFile } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdtemp, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { promisify } from 'node:util';
import { ServerError } from '../errors.ts';
import { outputDialect } from '../model-output.ts';
import type { NativeHost } from '../native-host.ts';
import type { Message, MessagePart } from '../types.ts';
import { MAX_MEDIA_BYTES } from './media.ts';

const run = promisify(execFile);
const formats =
  'png_pipe,jpeg_pipe,bmp_pipe,webp_pipe,tiff_pipe,gif,apng,avi,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mpeg,mpegts,flv,ogg,mp3,wav,flac,aac,aiff';
const invalid = (message: string): never => {
  throw new ServerError(422, 'media_invalid', message);
};

function family(id = '') {
  switch (outputDialect(id)) {
    case 'dsml':
      return 'deepseek_v4';
    case 'dsml41':
      return 'deepseek_v41';
    case 'glm':
      return 'glm5_next';
    case 'qwen':
      return /^qwen3[_.-]?5/i.test(id) ? 'qwen3_5' : 'qwen4_exp';
  }
  if (/^nemotron[_-]h/i.test(id)) return 'nemotron_h';
  if (/^minicpmo/i.test(id)) return 'minicpmo';
  return invalid('Model does not support media');
}

const reserved = {
  deepseek_v4: /<｜deepseek_image｜>/,
  deepseek_v41: /<｜deepseek_image｜>/,
  nemotron_h: /<\/?img>|<image>/,
  minicpmo: /<\/?(image_id|image|slice|audio)>/,
  glm5_next: /<\|(begin_of_|end_of_)?(image|video)\|>/,
  qwen3_5: /<\|(vision_start|image_pad|video_pad|vision_end)\|>/,
  qwen4_exp: /<\|(vision_start|image_pad|video_pad|vision_end)\|>/,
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

function frames(architecture: string, times: number[], fps: number, duration: number) {
  const total = times.length;
  if (architecture === 'minicpmo') {
    const result: number[] = [];
    let next = 0;
    for (let i = 0; i < total && result.length < 64; ++i)
      if (times[i]! >= next) {
        result.push(i);
        next = times[i]! + 1;
      }
    return result;
  }
  const glm = architecture === 'glm5_next';
  const count = glm
    ? Math.min(2048, Math.max(1, Math.floor(duration * 2)))
    : Math.min(total, 768, Math.max(4, Math.floor((total / fps) * 2)));
  let result: number[] = [];
  if (glm && total >= count) {
    for (let i = 0; i < total; ++i) {
      if (i / fps >= result.length / 2) result.push(i);
      if (result.length / 2 >= Math.floor(duration)) break;
    }
  }
  if (result.length !== count) {
    const last = result.length < count ? (result.at(-1) ?? total - 1) : total - 1;
    result = Array.from({ length: count }, (_, i) => {
      const n = (i * last) / Math.max(1, count - 1);
      return glm || n % 2 === 0.5 ? Math.floor(n) : Math.round(n);
    });
  }
  return [...new Set(result)];
}

export async function decodeMedia(
  directory: string,
  index: number,
  type: string,
  data: Buffer,
  architecture: string,
  budget: number,
  signal?: AbortSignal,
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
  const indices = video ? frames(architecture, times, fps, duration) : [0];
  const size = width * height * 3 * indices.length;
  if (!size || size > budget) invalid('Decoded video or image exceeds its limit');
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
  if (video && architecture === 'glm5_next' && indices.length % 2) indices.push(indices.at(-1)!);
  return { type, width, height, fps, duration, indices, timestamps: indices.map((i) => i / fps), size };
}

export async function prepareMedia(
  host: NativeHost,
  model: string | undefined,
  messages: Message[],
  signal?: AbortSignal,
) {
  const architecture = family(model);
  const directory = await mkdtemp(join(tmpdir(), 'tylo-media-'));
  const cleanup = () => rm(directory, { recursive: true, force: true });
  try {
    const inputs = [];
    let budget = MAX_MEDIA_BYTES;
    let encodedBytes = 0;
    const check = (text: string) => {
      if (reserved[architecture].test(text)) invalid('Media placeholder tokens cannot be supplied as text');
    };
    for (const { content, role } of messages) {
      if (typeof content === 'string') check(content);
      if (!Array.isArray(content)) continue;
      for (const part of content) {
        if (part.type === 'text') {
          check(part.text ?? '');
          continue;
        }
        const { type } = part;
        if (
          inputs.length >= 64 ||
          (role === 'system' && architecture === 'qwen4_exp') ||
          !(
            type === 'image_url' ||
            (type === 'input_audio' && architecture === 'minicpmo') ||
            (type === 'video_url' && !architecture.startsWith('deepseek') && architecture !== 'nemotron_h')
          )
        )
          invalid('Unsupported media for this model');
        signal?.throwIfAborted();
        const value = encoded(part);
        if (
          !value ||
          value.length > Math.ceil(MAX_MEDIA_BYTES / 3) * 4 ||
          value.length % 4 ||
          !/^[A-Za-z0-9+/]+={0,2}$/.test(value)
        )
          return invalid('Expected base64 media data');
        const data = Buffer.from(value, 'base64');
        encodedBytes += data.length;
        if (encodedBytes > MAX_MEDIA_BYTES) invalid('Media inputs exceed the request size limit');
        const input = await decodeMedia(
          directory,
          inputs.length,
          type,
          data,
          architecture,
          budget,
          signal,
        );
        inputs.push(input);
        budget -= input.size;
      }
    }
    signal?.throwIfAborted();
    await writeFile(join(directory, 'mfq-multimodal-input.bin'), '', { flag: 'wx', mode: 0o600 });
    const { media, placeholders } = await host.request(
      'model.prepare',
      {
        directory,
        architecture,
        token: randomBytes(32).toString('hex'),
        inputs,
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
    const separator = architecture === 'minicpmo' ? '\n' : architecture.startsWith('deepseek') ? '\n\n' : '';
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
