import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { prepareMedia } from '../../shared/inference/media/prepare.ts';
import { openAudio } from '../../shared/inference/realtime-audio.ts';
import { NativeHost } from '../../shared/inference/native-host.ts';
import { executable, native } from './fixtures/native-host.ts';

const shapes = {
  qwen3_5: [308, 1536],
  qwen4_exp: [308, 1536],
  glm5_next: [96, 1176],
  deepseek_v4: [1, 792, 588],
  deepseek_v41: [1, 1581, 588],
  nemotron_h: [1092, 768],
  minicpmo: [1, 3, 14, 14350],
};

test('native image tensors preserve patch geometry and file framing', native, async (t) => {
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
  for (const [architecture, shape] of Object.entries(shapes)) {
    await writeFile(path, '', { mode: 0o600 });
    const prepared = await host.request('model.prepare', { architecture, directory, inputs, token });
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
    assert.deepEqual(media.pixel_values.shape, shape, architecture);
    assert.equal(media.pixel_values.data_offset, 64);
    assert.equal(media.pixel_values.data_length, 4 * shape.reduce((a, b) => a * b));
    assert.equal(media.pixel_values.dtype, 'float32');
    assert.equal((prepared.placeholders as string[]).length, 1);
    if (architecture.startsWith('deepseek'))
      assert.deepEqual(prepared.placeholders, ['<｜deepseek_image｜>']);
  }
  await assert.rejects(
    host.request('model.prepare', { architecture: 'qwen4_exp', directory: tmpdir(), inputs, token }),
  );
  await writeFile(path, '', { mode: 0o600 });
  await writeFile(join(directory, '0.raw'), raw.subarray(0, 3));
  await assert.rejects(
    host.request('model.prepare', { architecture: 'qwen4_exp', directory, inputs, token }),
  );
});

test('media is local, validated and removed after generation', native, async (t) => {
  const host = new NativeHost();
  t.after(() => host.close());
  await host.start(executable);
  const prepare = (url: string, text = 'describe') =>
    prepareMedia(host, 'qwen3_5',
      [
        {
          role: 'user',
          content: [
            { type: 'text', text },
            { type: 'image_url', image_url: { url } },
          ],
        },
      ],
    );
  await assert.rejects(prepare('file:///etc/hosts'), /base64/);
  await assert.rejects(prepare('https://example.invalid/image.png'), /base64/);
  const png = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';
  await assert.rejects(prepare(png, '<|vision_start|>'), /placeholder/);
  if (['ffmpeg', 'ffprobe'].some((name) => spawnSync(name, ['-version']).status !== 0)) return;
  const input = await prepare(png);
  const path = (input.media!.binary_file as { path: string }).path;
  try {
    assert.match(String(input.messages[0]!.content), /^describe<\|vision_start\|>/);
    if (process.platform !== 'win32') assert.equal((await stat(path)).mode & 0o777, 0o600);
  } finally {
    await input.cleanup();
  }
  await assert.rejects(stat(path), { code: 'ENOENT' });
});

test(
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
    } as Parameters<typeof openAudio>[2]);
    t.after(() => rt.close());
    const [init] = await rt.input({ type: 'session.init', payload: {} });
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
    assert.equal(out.sample_rate, 24000);
    const pcm = Buffer.from(out.audio as string, 'base64');
    assert.ok(pcm.length > 0);
    for (let i = 0; i < pcm.length; i += 4) assert.ok(Number.isFinite(pcm.readFloatLE(i)));
  },
);

test('Qwen4 and MiniCPM prepare the same video with their own frame and token layouts', native, async t => {
  if (['ffmpeg', 'ffprobe'].some(name => spawnSync(name, ['-version']).status !== 0))
    return t.skip('requires ffmpeg and ffprobe');
  const host = new NativeHost();
  const directory = await mkdtemp(join(tmpdir(), 'tylo-video-'));
  t.after(async () => {
    await host.close();
    await rm(directory, { recursive: true, force: true });
  });
  await host.start(executable);
  const file = join(directory, 'clip.mp4');
  const ffmpeg = spawnSync('ffmpeg', [
    '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=512x256:rate=10:duration=3',
    '-f', 'lavfi', '-i', 'sine=duration=3', '-c:v', 'mpeg4', '-c:a', 'aac', file,
  ]);
  assert.equal(ffmpeg.status, 0, ffmpeg.stderr.toString());
  const url = 'data:video/mp4;base64,' + (await readFile(file)).toString('base64');
  for (const architecture of ['qwen4_moe', 'minicpmo']) {
    const input = await prepareMedia(host, architecture,
      [{ role: 'user', content: [
        { type: 'text', text: 'before' },
        { type: 'video_url', video_url: { url } },
        { type: 'text', text: 'after' },
      ] }],
    );
    const media = input.media!;
    const path = (media.binary_file as { path: string }).path;
    try {
      const prompt = String(input.messages[0]!.content);
      assert.ok(prompt.startsWith('before') && prompt.endsWith('after'));
      assert.equal(media.audio_features, undefined);
      const shape = (media.pixel_values as { shape: number[] }).shape;
      if (architecture === 'qwen4_moe') {
        assert.deepEqual(shape, [3 * 16 * 32, 1536]);
        const bytes = await readFile(path);
        const offset = (media.video_grid_thw as { data_offset: number }).data_offset;
        assert.deepEqual([0, 4, 8].map(i => bytes.readInt32LE(offset + i)), [3, 16, 32]);
        assert.deepEqual(prompt.match(/<[\d.]+ seconds>/g), ['<0.3 seconds>', '<1.4 seconds>', '<2.6 seconds>']);
        assert.equal(prompt.split('<|video_pad|>'.repeat(128)).length, 4);
      } else {
        assert.equal(shape[0], 3);
        assert.equal(prompt.match(/<image>/g)?.length, 3);
        assert.ok(!prompt.includes('<slice>'));
      }
    } finally {
      await input.cleanup();
    }
    await assert.rejects(stat(path), { code: 'ENOENT' });
  }
});

test('native media planning limits frames and rejects unsupported video inputs', native, async t => {
  const host = new NativeHost();
  t.after(() => host.close());
  await host.start(executable);
  const plan = (architecture: string, count: number, role = 'user') => host.request('model.plan_media', {
    architecture, inputs: [{ type: 'video_url', role }], texts: [],
    fps: 10, times: Array.from({ length: count }, (_, i) => i / 10),
  });
  assert.deepEqual((await plan('qwen4', 30)).indices, [0, 6, 12, 17, 23, 29]);
  assert.deepEqual((await plan('qwen4_moe', 3)).indices, [0, 2]);
  assert.deepEqual((await plan('minicpmo', 30)).indices, [0, 10, 20]);
  const long = (await plan('qwen4_exp', 4000)).indices as number[];
  assert.equal(long.length, 768);
  assert.equal(long.at(-1), 3999);
  assert.equal(((await plan('minicpmo', 4000)).indices as number[]).at(-1), 630);
  await assert.rejects(plan('qwen4', 1), /two video frames/);
  await assert.rejects(plan('minicpmo', 30, 'assistant'), /user message/);
  for (const model of ['qwen3_5', 'glm5_next', 'nemotron_h'])
    await assert.rejects(plan(model, 30), /Unsupported media/);

  const inputs = [
    { type: 'image_url', role: 'user' },
    { type: 'video_url', role: 'user' },
    { type: 'video_url', role: 'user' },
  ];
  const request = (video_index?: number) => host.request('model.plan_media', {
    architecture: 'qwen4', inputs, texts: [], fps: 10,
    times: Array.from({ length: 30 }, (_, i) => i / 10),
    ...(video_index === undefined ? {} : { video_index }),
  });
  assert.deepEqual((await request(1)).indices, [0, 6, 12, 17, 23, 29]);
  for (const index of [-1, 1.5, 3, 2 ** 32 + 1]) await assert.rejects(request(index), /Invalid video index/);
  await assert.rejects(request(), /Multiple videos require video_index/);
  await assert.rejects(request(0), /video_index must point to a video/);
  await assert.rejects(host.request('model.plan_media', {
    architecture: 'minicpmo', inputs, texts: [], video_index: 1,
    fps: 10, times: Array.from({ length: 30 }, (_, i) => i / 10),
  }), /Unsupported media/);
});
