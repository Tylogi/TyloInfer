import { itemAt } from '../../contracts/tests/itemAt.ts';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtemp, open, readFile, rm, stat, truncate, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  decodeMedia,
  prepareMedia,
  type VideoCache,
} from '../../shared/inference/media/prepare.ts';
import { openAudio } from '../../shared/inference/realtime-audio.ts';
import { NativeHost } from '../../shared/inference/native-host.ts';
import { executable, native } from './fixtures/native-host.ts';

void test('video planning and time markers share the clip-relative frame timestamps', async (t) => {
  if (['ffmpeg', 'ffprobe'].some((name) => spawnSync(name, ['-version']).status !== 0)) {
    t.skip('requires ffmpeg and ffprobe');
    return;
  }
  const directory = await mkdtemp(join(tmpdir(), 'tylo-media-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const file = join(directory, 'variable.mp4');
  const ffmpeg = spawnSync('ffmpeg', [
    '-v',
    'error',
    '-f',
    'lavfi',
    '-i',
    'testsrc2=size=64x64:rate=10:duration=1',
    '-vf',
    'setpts=20+if(lt(N\\,5)\\,N\\,5+(N-5)*5)',
    '-fps_mode',
    'vfr',
    '-c:v',
    'mpeg4',
    file,
  ]);
  assert.equal(ffmpeg.status, 0, ffmpeg.stderr.toString());
  let planned: number[] = [];
  const input = await decodeMedia(
    directory,
    0,
    'video_url',
    await readFile(file),
    1 << 20,
    undefined,
    (times) => {
      planned = times;
      return Promise.resolve([0, 5, 7, 9]);
    },
  );
  assert.deepEqual(input.timestamps, [0, 0.5, 1.5, 2.5]);
  assert.deepEqual(
    input.timestamps,
    input.indices?.map((i) => planned[i]),
  );
});

const shapes = {
  qwen_image: [308, 1536],
  qwen_grid: [308, 1536],
  d3: [308, 1536],
  d1: [308, 1536],
  glm_grid: [96, 1176],
  deepseek_v4: [1, 792, 588],
  deepseek_v41: [1, 1581, 588],
  radio: [1092, 768],
  minicpm: [1, 3, 14, 14350],
};

void test('native image tensors preserve patch geometry and file framing', native, async (t) => {
  const host = new NativeHost();
  const directory = await mkdtemp(join(tmpdir(), 'tylo-media-'));
  t.after(async () => {
    await host.close();
    await rm(directory, { recursive: true, force: true });
  });
  await host.start(executable);
  const inputs = [{ type: 'image_url', width: 160, height: 96 }];
  const raw = Buffer.from(Array.from({ length: 160 * 96 * 3 }, (_, i) => i % 256));
  const token = 'ab'.repeat(32);
  const path = join(directory, 'mfq-multimodal-input.bin');
  await writeFile(join(directory, '0.raw'), raw, { mode: 0o600 });
  for (const [processor, shape] of Object.entries(shapes)) {
    await writeFile(path, '', { mode: 0o600 });
    const prepared = await host.request('model.prepare', { processor, directory, inputs, token });
    const media = prepared.media as {
      binary_file: { size: number; path: string; token: string };
      pixel_values: {
        shape: number[];
        data_offset: number;
        data_length: number;
        dtype: string;
      };
    };
    const bytes = await readFile(path);
    assert.equal(bytes.toString('ascii', 0, 8), 'MFQMM\0\0\0');
    assert.equal(bytes.toString('hex', 8, 40), token);
    assert.equal(media.binary_file.size, bytes.length);
    assert.equal(media.binary_file.token, token);
    assert.deepEqual(media.pixel_values.shape, shape, processor);
    assert.equal(media.pixel_values.data_offset, 64);
    assert.equal(media.pixel_values.data_length, 4 * shape.reduce((a, b) => a * b));
    assert.equal(media.pixel_values.dtype, 'float32');
    assert.equal((prepared.placeholders as string[]).length, 1);
    if (processor === 'd1' || processor === 'd3') {
      const token = processor === 'd1' ? '<|image|>' : '<|image_pad|>';
      assert.deepEqual(prepared.placeholders, [
        '<|vision_start|>' + token.repeat(77) + '<|vision_end|>',
      ]);
    }
    if (processor.startsWith('deepseek'))
      assert.deepEqual(prepared.placeholders, ['<｜deepseek_image｜>']);
  }
  await assert.rejects(
    host.request('model.prepare', { processor: 'qwen_grid', directory: tmpdir(), inputs, token }),
  );
  await writeFile(path, '', { mode: 0o600 });
  await writeFile(join(directory, '0.raw'), raw.subarray(0, 3));
  await assert.rejects(
    host.request('model.prepare', { processor: 'qwen_grid', directory, inputs, token }),
  );
});

void test('media is local, validated and removed after generation', native, async (t) => {
  const host = new NativeHost();
  t.after(() => host.close());
  await host.start(executable);
  const prepare = (url: string, text = 'describe') =>
    prepareMedia(host, 'qwen_image', [
      {
        role: 'user',
        content: [
          { type: 'text', text },
          { type: 'image_url', image_url: { url } },
        ],
      },
    ]);
  await assert.rejects(prepare('file:///etc/hosts'), /base64/);
  await assert.rejects(prepare('https://example.invalid/image.png'), /base64/);
  const png =
    'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';
  await assert.rejects(prepare(png, '<|vision_start|>'), /placeholder/);
  if (['ffmpeg', 'ffprobe'].some((name) => spawnSync(name, ['-version']).status !== 0)) return;
  const input = await prepare(png);
  const path = (input.media.binary_file as { path: string }).path;
  try {
    const prompt = itemAt(input.messages, 0).content;
    assert.ok(typeof prompt === 'string');
    assert.match(prompt, /^describe<\|vision_start\|>/);
    if (process.platform !== 'win32') assert.equal((await stat(path)).mode & 0o777, 0o600);
  } finally {
    await input.cleanup();
  }
  await assert.rejects(stat(path), { code: 'ENOENT' });
});

void test(
  'native Mel and ONNX render a full duplex turn',
  {
    skip: native.skip || !process.env.TYLOINFER_TEST_VOICE,
    timeout: 120_000,
  },
  async (t) => {
    const host = new NativeHost();
    t.after(() => host.close());
    await host.start(executable);
    const rt = await openAudio(host, () => process.env.TYLOINFER_TEST_VOICE!, {
      tts_sampling_defaults: { token2wav_steps: 2 },
    });
    t.after(() => rt.close());
    const [init] = await rt.input({ type: 'session.init', payload: {} });
    assert.ok(init);
    assert.ok((init.payload as { reference_audio_frames: number }).reference_audio_frames > 0);
    const frames = await rt.input({
      type: 'input.append',
      input: { audio: Buffer.alloc(64000 * 6).toString('base64') },
    });
    assert.deepEqual(
      frames.slice(0, 2).map((f) => (f.input as { audio_frames: number }).audio_frames),
      [102, 104],
    );
    const [out] = await rt.output({
      kind: 'audio_tokens',
      audio_tokens: Array(25).fill(123),
      end_of_turn: true,
    });
    assert.ok(out);
    assert.equal(out.sample_rate, 24000);
    const pcm = Buffer.from(out.audio as string, 'base64');
    assert.ok(pcm.length > 0);
    for (let i = 0; i < pcm.length; i += 4) assert.ok(Number.isFinite(pcm.readFloatLE(i)));
  },
);

void test(
  'native processors prepare the same video with their own frame and token layouts',
  native,
  async (t) => {
    if (['ffmpeg', 'ffprobe'].some((name) => spawnSync(name, ['-version']).status !== 0)) {
      t.skip('requires ffmpeg and ffprobe');
      return;
    }
    const host = new NativeHost();
    const directory = await mkdtemp(join(tmpdir(), 'tylo-video-'));
    t.after(async () => {
      await host.close();
      await rm(directory, { recursive: true, force: true });
    });
    await host.start(executable);
    const file = join(directory, 'clip.mp4');
    const ffmpeg = spawnSync('ffmpeg', [
      '-v',
      'error',
      '-f',
      'lavfi',
      '-i',
      'testsrc2=size=512x256:rate=10:duration=3',
      '-f',
      'lavfi',
      '-i',
      'sine=duration=3',
      '-c:v',
      'mpeg4',
      '-c:a',
      'aac',
      file,
    ]);
    assert.equal(ffmpeg.status, 0, ffmpeg.stderr.toString());
    const url = 'data:video/mp4;base64,' + (await readFile(file)).toString('base64');
    for (const processor of ['qwen_grid', 'd1', 'd3', 'minicpm']) {
      const videos: VideoCache = new Map();
      const cache = { sessionId: 'test', videos };
      const messages = [
        {
          role: 'user' as const,
          content: [
            { type: 'text', text: 'before' },
            { type: 'video_url', video_url: { url } },
            { type: 'text', text: 'after' },
          ],
        },
      ];
      const prepare = (parts = messages) =>
        prepareMedia(host, processor, parts, undefined, undefined, cache);
      const input = await prepare();
      const media = input.media;
      const path = (media.binary_file as { path: string }).path;
      try {
        const prompt = itemAt(input.messages, 0).content;
        assert.ok(typeof prompt === 'string');
        assert.ok(prompt.startsWith('before') && prompt.endsWith('after'));
        assert.equal(media.audio_features, undefined);
        const shape = (media.pixel_values as { shape: number[] }).shape;
        if (processor !== 'minicpm') {
          assert.deepEqual(shape, [3 * 16 * 32, 1536]);
          const bytes = await readFile(path);
          const offset = (media.video_grid_thw as { data_offset: number }).data_offset;
          assert.deepEqual(
            [0, 4, 8].map((i) => bytes.readInt32LE(offset + i)),
            [3, 16, 32],
          );
          assert.deepEqual(prompt.match(/<[\d.]+ seconds>/g), [
            '<0.3 seconds>',
            '<1.4 seconds>',
            '<2.6 seconds>',
          ]);
          const token = processor === 'd1' ? '<|video|>' : '<|video_pad|>';
          assert.equal(prompt.split(token.repeat(128)).length, 4);
        }
        if (processor === 'qwen_grid') {
          assert.equal(cache.videos.size, 0);
          input.rememberVideos?.();
          const cached = await prepare();
          t.after(cached.cleanup);
          assert.deepEqual(cached.messages, input.messages);
          assert.deepEqual((cached.media.pixel_values as { shape: number[] }).shape, [0, 1536]);
          const repeated = await prepare([...messages, ...messages]);
          t.after(repeated.cleanup);
          assert.deepEqual((repeated.media.pixel_values as { shape: number[] }).shape, shape);
          assert.equal(cache.videos.size, 1);
          const replacement = spawnSync('ffmpeg', [
            '-v',
            'error',
            '-f',
            'lavfi',
            '-i',
            'color=blue:size=512x256:rate=10:duration=3',
            '-c:v',
            'mpeg4',
            '-f',
            'matroska',
            '-',
          ]);
          assert.equal(replacement.status, 0, replacement.stderr.toString());
          const changed = await prepare([
            {
              role: 'user',
              content: [
                {
                  type: 'video_url',
                  video_url: {
                    url: 'data:video/x-matroska;base64,' + replacement.stdout.toString('base64'),
                  },
                },
              ],
            },
          ]);
          t.after(changed.cleanup);
          assert.equal(changed.usedReferences, false);
          assert.deepEqual((changed.media.pixel_values as { shape: number[] }).shape, shape);
          assert.equal(cache.videos.size, 1);
          changed.rememberVideos?.();
          assert.equal(cache.videos.size, 2);
          await assert.rejects(
            prepare([
              ...messages,
              { role: 'user', content: [{ type: 'text', text: '<|video_pad|>' }] },
            ]),
            /placeholder/,
          );
        } else {
          assert.equal(cache.videos.size, 0);
          if (processor === 'minicpm') {
            assert.equal(shape[0], 3);
            assert.equal(prompt.match(/<image>/g)?.length, 3);
            assert.ok(!prompt.includes('<slice>'));
          }
        }
      } finally {
        await input.cleanup();
      }
      await assert.rejects(stat(path), { code: 'ENOENT' });
    }
  },
);

void test(
  'Qwen grids match the official video processor for odd frames and the full clip budget',
  native,
  async (t) => {
    const host = new NativeHost();
    const directory = await mkdtemp(join(tmpdir(), 'tylo-media-'));
    t.after(async () => {
      await host.close();
      await rm(directory, { recursive: true, force: true });
    });
    await host.start(executable);
    const path = join(directory, 'mfq-multimodal-input.bin');
    const prepare = async (
      processor: string,
      width: number,
      height: number,
      fps: number,
      indices: number[],
      cached_hash?: string,
      readPixels = true,
    ) => {
      await writeFile(path, '');
      const result = await host.request('model.prepare', {
        processor,
        directory,
        token: 'ab'.repeat(32),
        inputs: [
          {
            type: 'video_url',
            width,
            height,
            fps,
            indices,
            timestamps: indices.map((i) => i / fps),
            cached_hash,
          },
        ],
      });
      const media = result.media as {
        video_grid_thw: { data_offset: number };
        pixel_values: { data_offset: number; data_length: number };
      };
      const bytes = readPixels ? await readFile(path) : undefined;
      const gridBytes = bytes?.subarray(media.video_grid_thw.data_offset) ?? Buffer.alloc(12);
      if (!bytes) {
        const file = await open(path, 'r');
        try {
          await file.read(gridBytes, 0, gridBytes.length, media.video_grid_thw.data_offset);
        } finally {
          await file.close();
        }
      }
      const { data_offset, data_length } = media.pixel_values;
      return {
        grid: [0, 4, 8].map((i) => gridBytes.readInt32LE(i)),
        pixels: bytes ? bytes.subarray(data_offset, data_offset + data_length) : Buffer.alloc(0),
        prompt: itemAt(result.placeholders as string[], 0),
        videoHashes: result.video_hashes,
      };
    };
    const raw = Buffer.alloc(178 * 92 * 3 * 5).map((_, i) => (i * i * 13 + i * 67) % 245);
    await writeFile(join(directory, '0.raw'), raw);
    const odd = await prepare('qwen_grid', 178, 92, 10, [0, 6, 12, 18, 24]);
    assert.deepEqual(odd.grid, [3, 6, 12]);
    assert.deepEqual(odd.prompt.match(/<[\d.]+ seconds>/g), [
      '<0.3 seconds>',
      '<1.5 seconds>',
      '<2.4 seconds>',
    ]);
    // CPU Qwen3VLVideoProcessor with the checkpoint configuration, RGB24 input and sampling disabled.
    assert.equal(
      createHash('sha256').update(odd.pixels).digest('hex'),
      '9435fa7f5a9b5b3e44426dfd979168a8df122d1e2edf0eba33ef9d1a36cc5f49',
    );
    for (const [processor, marker] of [
      ['d3', '<|video_pad|>'],
      ['d1', '<|video|>'],
    ] as const) {
      const prepared = await prepare(processor, 178, 92, 10, [0, 6, 12, 18, 24]);
      assert.deepEqual(prepared.grid, [3, 6, 12], processor);
      assert.deepEqual(
        prepared.prompt.match(/<[\d.]+ seconds>/g),
        ['<0.3 seconds>', '<1.5 seconds>', '<2.4 seconds>'],
        processor,
      );
      assert.equal(prepared.prompt.split(marker).length - 1, 3 * 18, processor);
      assert.equal(prepared.videoHashes, undefined, processor);
    }
    // Five frames are the first odd count where Qwen budgets six temporal frames but D1 rounds to four.
    // Cache Qwen's side and use a sparse RGB file for D1 so this boundary check does not store 50 MiB on disk.
    await truncate(join(directory, '0.raw'), 2080 * 2048 * 3 * 5);
    const edgeQwen = await prepare(
      'qwen_grid',
      2080,
      2048,
      10,
      [0, 1, 2, 3, 4],
      'a'.repeat(64),
      false,
    );
    const edgeD1 = await prepare('d1', 2080, 2048, 10, [0, 1, 2, 3, 4], undefined, false);
    assert.deepEqual(edgeQwen.grid, [3, 126, 128]);
    assert.deepEqual(edgeD1.grid, [3, 128, 130]);
    await assert.rejects(prepare('qwen_grid', 178, 92, 10, [0]), /frame count/);
    await assert.rejects(prepare('d1', 178, 92, 10, [0]), /frame count/);
    await rm(join(directory, '0.raw'));
    const long = await prepare(
      'qwen_grid',
      1280,
      720,
      30,
      Array.from({ length: 64 }, (_, i) => Math.round((i * 967) / 63)),
      'a'.repeat(64),
    );
    assert.deepEqual(long.grid, [32, 28, 52]);
    assert.equal(long.pixels.length, 0);
    assert.equal(long.prompt.split('<|video_pad|>').length - 1, 11648);
  },
);

void test(
  'native media planning limits frames and rejects unsupported video inputs',
  native,
  async (t) => {
    const host = new NativeHost();
    t.after(() => host.close());
    await host.start(executable);
    const plan = (processor: string, count: number, role = 'user') =>
      host.request('model.plan_media', {
        processor,
        inputs: [{ type: 'video_url', role }],
        texts: [],
        fps: 10,
        times: Array.from({ length: count }, (_, i) => i / 10),
      });
    assert.deepEqual((await plan('qwen_grid', 30)).indices, [0, 6, 12, 17, 23, 29]);
    for (const processor of ['d3', 'd1']) {
      assert.deepEqual((await plan(processor, 30)).indices, [0, 6, 12, 17, 23, 29]);
    }
    for (const [processor, count] of [
      ['d3', 32],
      ['d1', 768],
    ] as const) {
      const { indices } = await plan(processor, 4000);
      assert.ok(Array.isArray(indices));
      assert.equal(indices.length, count);
    }
    assert.deepEqual((await plan('qwen_grid', 1)).indices, [0]);
    assert.deepEqual((await plan('qwen_grid', 5)).indices, [0, 1, 3, 4]);
    assert.deepEqual((await plan('qwen_grid', 3)).indices, [0, 1, 2]);
    assert.deepEqual((await plan('minicpm', 30)).indices, [0, 10, 20]);
    const long = (await plan('qwen_grid', 4000)).indices as number[];
    assert.equal(long.length, 768);
    assert.equal(long.at(-1), 3999);
    assert.equal(((await plan('minicpm', 4000)).indices as number[]).at(-1), 630);
    await assert.rejects(plan('minicpm', 30, 'assistant'), /user message/);
    for (const model of ['qwen_image', 'glm_grid', 'radio'])
      await assert.rejects(plan(model, 30), /Unsupported media/);

    const inputs = [
      { type: 'image_url', role: 'user' },
      { type: 'video_url', role: 'user' },
      { type: 'video_url', role: 'user' },
    ];
    const request = (video_index?: number) =>
      host.request('model.plan_media', {
        processor: 'qwen_grid',
        inputs,
        texts: [],
        fps: 10,
        times: Array.from({ length: 30 }, (_, i) => i / 10),
        ...(video_index === undefined ? {} : { video_index }),
      });
    assert.deepEqual((await request(1)).indices, [0, 6, 12, 17, 23, 29]);
    for (const index of [-1, 1.5, 3, 2 ** 32 + 1])
      await assert.rejects(request(index), /Invalid video index/);
    await assert.rejects(request(), /Multiple videos require video_index/);
    await assert.rejects(request(0), /video_index must point to a video/);
    await assert.rejects(
      host.request('model.plan_media', {
        processor: 'minicpm',
        inputs,
        texts: [],
        video_index: 1,
        fps: 10,
        times: Array.from({ length: 30 }, (_, i) => i / 10),
      }),
      /Unsupported media/,
    );
  },
);
