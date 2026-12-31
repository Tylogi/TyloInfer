import { itemAt } from './itemAt.ts';
import test from 'node:test';
import assert from 'node:assert/strict';
import { realtimeAudio } from '../../shared/inference/realtime-audio.ts';
import type { RealtimeRenderer } from '../../shared/inference/realtime-audio.ts';

const RATE = 16_000;
const CHANNELS = 80;

/** Flat row-major Mel features whose every value names its own frame and channel. */
function fakeMel(samples: Float32Array): Float32Array {
  const frames = Math.max(0, Math.floor(samples.length / 160));
  const features = new Float32Array(frames * CHANNELS);
  for (let channel = 0; channel < CHANNELS; channel += 1)
    for (let frame = 0; frame < frames; frame += 1)
      features[channel * frames + frame] = frame + channel / 1000;
  return features;
}

function recorder() {
  const calls: { mel: number[]; prepare: unknown[]; push: unknown[][] } = {
    mel: [],
    prepare: [],
    push: [],
  };
  const renderer: RealtimeRenderer = {
    prepare(reference) {
      calls.prepare.push(reference);
      return Promise.resolve(reference ?? new Float32Array(RATE).fill(0.5));
    },
    mel(samples) {
      calls.mel.push(samples.length);
      return Promise.resolve(fakeMel(samples));
    },
    push(tokens, end, flush, steps) {
      calls.push.push([tokens, end, flush, steps]);
      return Promise.resolve(new Float32Array(24_000).fill(0.25));
    },
    async close() {},
  };
  return { renderer, calls };
}

function audio(samples: number, value = 0.1): string {
  return Buffer.from(new Float32Array(samples).fill(value).buffer).toString('base64');
}

async function initialize(
  status: Parameters<typeof realtimeAudio>[0] = {},
  renderer: RealtimeRenderer,
) {
  const channel = realtimeAudio(status, renderer);
  const [frame] = await channel.input({ type: 'session.init', payload: {} });
  return { channel, frame };
}

void test('session.init reports the merged duplex config and the reference Mel features', async () => {
  const { renderer, calls } = recorder();
  const channel = realtimeAudio({ duplex_sampling_defaults: { temperature: 0.3 } }, renderer);
  const [frame] = await channel.input({
    type: 'session.init',
    payload: {
      config: { top_k: 40, decode_mode: 'greedy' },
      voice: { ref_audio_base64: audio(1600) },
    },
  });
  assert.equal(calls.prepare.length, 1);
  assert.deepEqual(
    calls.prepare[0],
    new Float32Array(1600).fill(0.1),
    'the custom reference waveform is decoded and handed to the renderer',
  );
  assert.equal(calls.mel[0], 1600);
  assert.ok(frame);
  const payload = frame.payload as Record<string, unknown>;
  assert.equal(frame.type, 'session.init');
  assert.deepEqual(Object.keys(frame).sort(), ['payload', 'type']);
  assert.equal(payload.mode, 'full_duplex');
  assert.equal(payload.system_prompt, 'Streaming Omni Conversation.');
  assert.deepEqual(payload.config, {
    system_prompt: 'Streaming Omni Conversation.',
    decode_mode: 'greedy',
    temperature: 0.3,
    top_k: 40,
    top_p: 0.8,
    text_repetition_penalty: 1.05,
    text_repetition_window_size: 512,
    length_penalty: 1.0,
    listen_prob_scale: 1.0,
    force_listen_count: 0,
  });
  assert.equal(payload.reference_audio_frames, 10);
  assert.ok(payload.reference_audio_features instanceof Uint8Array);
  assert.equal(payload.reference_audio_features.byteLength / 4, 10 * CHANNELS);
});

void test('session.init rejects unknown fields, malformed config and a second session', async () => {
  const { renderer } = recorder();
  const channel = realtimeAudio({}, renderer);
  await assert.rejects(
    channel.input({ type: 'session.init', payload: { extra: 1 } }),
    /Unsupported realtime fields/,
  );
  await assert.rejects(
    channel.input({ type: 'session.init', payload: { config: { top_k: '40' } } }),
    /top_k must be finite/,
  );
  await assert.rejects(
    channel.input({ type: 'session.init', payload: { system_prompt: 7 } }),
    /system_prompt must be a string/,
  );
  await assert.rejects(
    channel.input({
      type: 'session.init',
      payload: { voice: { ref_audio_base64: Buffer.from([1, 2, 3]).toString('base64') } },
    }),
    /float32 PCM/,
  );
  await channel.input({ type: 'session.init', payload: {} });
  await assert.rejects(channel.input({ type: 'session.init', payload: {} }), /already initialized/);
  await channel.close();
});

void test('input.append requires an initialized session, text or audio', async () => {
  const { renderer } = recorder();
  const channel = realtimeAudio({}, renderer);
  await assert.rejects(
    channel.input({ type: 'input.append', input: { text: 'hi' } }),
    /Initialize the session before appending input/,
  );
  await channel.input({ type: 'session.init', payload: {} });
  await assert.rejects(
    channel.input({ type: 'input.append', input: {} }),
    /requires text or audio/,
  );
  await assert.rejects(
    channel.input({ type: 'input.append', input: { text: '  ' } }),
    /between 1 and 65536 characters/,
  );
  await assert.rejects(
    channel.input({ type: 'input.append', input: { text: 'hi', max_new_speak_tokens: 300 } }),
    /max_new_speak_tokens must be between 1 and 256/,
  );
  await assert.rejects(
    channel.input({ type: 'input.append', input: { text: 'hi', force_speak: 1 } }),
    /force_speak must be boolean/,
  );
  await assert.rejects(
    channel.input({ type: 'input.close', input: {} }),
    /Unsupported realtime fields|Initialize the session/,
  );
  const [text] = await channel.input({
    type: 'input.append',
    input: { text: 'hello', max_new_speak_tokens: 5 },
  });
  assert.deepEqual(text, {
    type: 'input.append',
    input: { text: 'hello', force_speak: true, max_new_speak_tokens: 5 },
  });
  const [closed] = await channel.input({ type: 'session.close', reason: 'bye' });
  assert.deepEqual(closed, { type: 'session.close', reason: 'bye' });
  await channel.close();
});

void test('audio appends emit exact streaming Mel frames with bounded history', async () => {
  const { renderer, calls } = recorder();
  const { channel } = await initialize(
    { duplex_sampling_defaults: { force_listen_count: 1 } },
    renderer,
  );
  calls.mel.length = 0;
  const first = itemAt(
    await channel.input({ type: 'input.append', input: { audio: audio(RATE) } }),
    0,
  ).input as Record<string, unknown>;
  assert.equal(calls.mel.at(-1), 16_480, 'the first chunk consumes 16480 samples after padding');
  assert.equal(first.audio_frames, 102);
  assert.equal(first.audio_prefix_extra_frames, 0);
  assert.equal(first.audio_suffix_extra_frames, 2);
  assert.equal(first.force_listen, true);
  assert.equal(first.force_speak, false);
  assert.equal(first.max_new_speak_tokens, 20);
  assert.ok(first.audio_features instanceof Uint8Array);
  assert.equal(first.audio_features.byteLength / 4, 102 * CHANNELS);
  assert.equal(first.audio_prefix_extra_frames, 0);
  assert.equal(first.audio_suffix_extra_frames, 2);

  const second = itemAt(
    await channel.input({
      type: 'input.append',
      input: { audio: audio(RATE), force_listen: true, max_new_speak_tokens: 8 },
    }),
    0,
  ).input as Record<string, unknown>;
  assert.equal(calls.mel.at(-1), 17_280, 'only eight overlapping frames are retained');
  assert.equal(second.audio_frames, 104, 'two frames overlap the previous chunk');
  assert.equal(second.audio_prefix_extra_frames, 2);
  assert.equal(second.audio_suffix_extra_frames, 2);
  assert.equal(second.force_listen, true, 'the caller explicitly requested listening');
  assert.equal(second.force_speak, false);
  assert.equal(second.max_new_speak_tokens, 8);

  assert.ok(second.audio_features instanceof Uint8Array);
  const value = new Float32Array(
    second.audio_features.buffer,
    second.audio_features.byteOffset,
    second.audio_features.byteLength / Float32Array.BYTES_PER_ELEMENT,
  )[0];
  assert.ok(value !== undefined && Math.abs(value - 3) < 1e-6, `unexpected frame value ${value}`);

  assert.deepEqual(
    await channel.input({ type: 'input.append', input: { audio: audio(160) } }),
    [],
    'a short append only buffers',
  );
  await channel.close();
});

void test('non-finite audio samples are rejected', async () => {
  const { renderer } = recorder();
  const { channel } = await initialize({}, renderer);
  const samples = new Float32Array(16);
  samples[3] = Number.NaN;
  await assert.rejects(
    channel.input({
      type: 'input.append',
      input: { audio: Buffer.from(samples.buffer).toString('base64') },
    }),
    /non-finite sample/,
  );
  await channel.close();
});

void test('output events carry the session config and rendered audio', async () => {
  const { renderer, calls } = recorder();
  const { channel } = await initialize({ tts_sampling_defaults: { token2wav_steps: 4 } }, renderer);
  const created = itemAt(await channel.output({ type: 'session.created' }), 0);
  assert.equal(created.token2wav_steps, 4);
  assert.equal((created.config as Record<string, unknown>).force_listen_count, 0);

  assert.deepEqual(await channel.output({ kind: 'text', text: 'hello' }), [
    { kind: 'text', text: 'hello' },
  ]);

  const [spoken] = await channel.output({
    kind: 'audio_tokens',
    audio_tokens: [7, 8],
    end_of_turn: true,
    force_flush: true,
    metrics: { prefill_ms: 12 },
  });
  assert.deepEqual(calls.push.at(-1), [[7, 8], true, true, 4]);
  assert.ok(spoken);
  assert.equal(spoken.kind, 'audio');
  assert.equal(spoken.sample_rate, 24_000);
  assert.ok(typeof spoken.audio === 'string');
  assert.equal(Buffer.from(spoken.audio, 'base64').length / 4, 24_000);
  assert.equal('audio_tokens' in spoken, false);
  assert.ok(
    spoken.metrics && typeof spoken.metrics === 'object' && 'token2wav_ms' in spoken.metrics,
  );
  assert.partialDeepStrictEqual(spoken.metrics, { prefill_ms: 12 });
  assert.equal(typeof spoken.metrics.token2wav_ms, 'number');

  renderer.push = () => Promise.resolve(new Float32Array(0));
  assert.deepEqual(await channel.output({ kind: 'audio_tokens', audio_tokens: [] }), []);
  await channel.close();
});

void test('invalid Token2Wav step counts are rejected before the channel opens', () => {
  const { renderer } = recorder();
  for (const steps of [0, 51, 2.5, '10'])
    assert.throws(
      () => realtimeAudio({ tts_sampling_defaults: { token2wav_steps: steps } }, renderer),
      /Invalid Token2Wav step count/,
    );
  assert.doesNotThrow(() => realtimeAudio({}, renderer));
});
