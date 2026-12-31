import { ServerError } from './errors.ts';
import type { RealtimeAdapter } from './models/models.ts';
import type { HostRpcClient } from './rpc/client.ts';
import type { NativeRuntimeStatus } from '../contracts/api/native.ts';

export const SAMPLE_RATE_IN = 16_000;
const SAMPLE_RATE_OUT = 24_000;
const MEL_CHANNELS = 80;
// First chunk carries 35 ms of leading silence so its Mel history matches the reference extractor.
const FIRST_CHUNK_SAMPLES = 16_480;
const FIRST_CHUNK_PADDING = (1035 * SAMPLE_RATE_IN) / 1000 - SAMPLE_RATE_IN;
const STABLE_FRAMES = 100;
const OVERLAP = 2;
const HISTORY_LIMIT = 30 * 60 * SAMPLE_RATE_IN;

const DEFAULT_DUPLEX_SYSTEM_PROMPT = 'Streaming Omni Conversation.';
const DEFAULT_DUPLEX_CONFIG: Record<string, unknown> = {
  system_prompt: DEFAULT_DUPLEX_SYSTEM_PROMPT,
  decode_mode: 'sampling',
  temperature: 0.7,
  top_k: 100,
  top_p: 0.8,
  text_repetition_penalty: 1.05,
  text_repetition_window_size: 512,
  length_penalty: 1.0,
  listen_prob_scale: 1.0,
  force_listen_count: 0,
};

/** Numerical audio transforms behind the realtime protocol; provided by the native voice runtime. */
export interface RealtimeRenderer {
  /** Prepare Token2Wav from the default or supplied 16 kHz waveform and return that reference waveform. */
  prepare(reference?: Float32Array): Promise<Float32Array>;
  /** Flat row-major Mel features: MEL_CHANNELS channels, one contiguous block per channel. */
  mel(samples: Float32Array, fixed: boolean): Promise<Float32Array>;
  push(tokens: number[], end: boolean, flush: boolean, steps: number): Promise<Float32Array>;
  close(): Promise<void>;
}

interface MelChunk {
  features: Float32Array;
  frames: number;
  prefix: number;
  suffix: number;
}

function invalid(message: string): ServerError {
  return new ServerError(422, 'realtime_protocol', message);
}

function fields<T extends object>(value: unknown, allowed: readonly string[]): T {
  if (
    !value ||
    typeof value !== 'object' ||
    Array.isArray(value) ||
    Object.keys(value).some((key) => !allowed.includes(key))
  )
    throw invalid('Unsupported realtime fields');
  return value as T;
}

function encodeFloat32(values: Float32Array): string {
  return Buffer.from(values.buffer, values.byteOffset, values.byteLength).toString('base64');
}

function decodeFloat32(value: unknown, maximumSamples: number): Float32Array {
  if (typeof value !== 'string' || value.length % 4 !== 0 || !/^[A-Za-z0-9+/]*={0,2}$/.test(value))
    throw invalid('audio must be valid base64 float32 PCM');
  const raw = Buffer.from(value, 'base64');
  if (!raw.length || raw.length % 4 !== 0) throw invalid('audio must contain float32 PCM samples');
  if (raw.length / 4 > maximumSamples) throw invalid('audio payload is too large');
  const samples = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
  for (const sample of samples)
    if (!Number.isFinite(sample)) throw invalid('audio contains a non-finite sample');
  return samples;
}

function channelCount(value: Float32Array): number {
  if (value.length % MEL_CHANNELS !== 0)
    throw new ServerError(502, 'realtime_protocol', 'Invalid Mel feature layout');
  return value.length / MEL_CHANNELS;
}

/** One-second blocks with two frames of overlap on either side. */
class StreamingMel {
  readonly #renderer: RealtimeRenderer;
  #history: Float32Array = new Float32Array(0);
  #pending: Float32Array = new Float32Array(0);
  #first = true;
  #padded = false;
  #samples = 0;
  #peak = -Infinity;

  constructor(renderer: RealtimeRenderer) {
    this.#renderer = renderer;
  }

  get bufferedSamples(): number {
    return this.#samples + this.#pending.length;
  }

  async append(audio: Float32Array): Promise<MelChunk[]> {
    this.#pending = concat(this.#pending, audio);
    const chunks: MelChunk[] = [];
    if (this.#first && !this.#padded && this.#pending.length >= SAMPLE_RATE_IN) {
      this.#pending = concat(new Float32Array(FIRST_CHUNK_PADDING), this.#pending);
      this.#padded = true;
    }
    for (;;) {
      const required = this.#first ? FIRST_CHUNK_SAMPLES : SAMPLE_RATE_IN;
      if (this.#pending.length < required) break;
      const chunk = this.#pending.subarray(0, required);
      this.#pending = this.#pending.subarray(required);
      this.#history = concat(this.#history, chunk);
      this.#samples += chunk.length;
      const features = await this.#renderer.mel(this.#history, true);
      const frames = channelCount(features);
      // The final window uses reflected samples and will change on the next append.
      let peak = this.#peak;
      for (let i = 0; i < features.length; ++i) {
        peak = Math.max(peak, features[i]!);
        if ((i + 1) % frames) this.#peak = Math.max(this.#peak, features[i]!);
      }
      if (this.#samples >= 5 * SAMPLE_RATE_IN)
        for (let i = 0; i < features.length; ++i) features[i] = Math.max(features[i]!, peak - 2);
      const prefix = this.#first ? 0 : OVERLAP;
      const start = this.#first ? 0 : 5 - prefix;
      const end = Math.min(frames, start + prefix + STABLE_FRAMES + OVERLAP);
      if (end <= start)
        throw new ServerError(
          502,
          'realtime_protocol',
          'Streaming Mel extractor emitted no stable frames',
        );
      chunks.push({
        features: sliceChannels(features, frames, start, end),
        frames: end - start,
        prefix,
        suffix: OVERLAP,
      });
      // Five frames before the next boundary plus the three frames already buffered.
      this.#history = this.#history.slice(-8 * 160);
      this.#first = false;
    }
    return chunks;
  }
}

function concat(left: Float32Array, right: Float32Array): Float32Array {
  const merged = new Float32Array(left.length + right.length);
  merged.set(left);
  merged.set(right, left.length);
  return merged;
}

function sliceChannels(
  features: Float32Array,
  frames: number,
  start: number,
  end: number,
): Float32Array {
  const width = end - start;
  const result = new Float32Array(width * MEL_CHANNELS);
  for (let channel = 0; channel < MEL_CHANNELS; channel += 1)
    result.set(
      features.subarray(channel * frames + start, channel * frames + end),
      channel * width,
    );
  return result;
}

export function realtimeAudio(
  status: NativeRuntimeStatus,
  renderer: RealtimeRenderer,
): RealtimeAdapter {
  const defaults = status.duplex_sampling_defaults ?? {};
  const steps = status.tts_sampling_defaults?.token2wav_steps ?? 10;
  if (typeof steps !== 'number' || !Number.isInteger(steps) || steps < 1 || steps > 50)
    throw invalid('Invalid Token2Wav step count');
  const mel = new StreamingMel(renderer);
  let config: Record<string, unknown> | undefined;
  let forcedListenChunks = 0;
  let chunks = 0;

  return {
    async input(frame) {
      const kind = frame?.type;
      if (kind === 'session.init') {
        fields(frame, ['type', 'payload']);
        if (config) throw invalid('Realtime session is already initialized');
        const payload = fields<Record<string, unknown>>(frame.payload ?? {}, [
          'system_prompt',
          'config',
          'voice',
        ]);
        const supplied = fields<Record<string, unknown>>(
          payload.config ?? {},
          Object.keys(DEFAULT_DUPLEX_CONFIG),
        );
        for (const [key, value] of Object.entries(supplied)) {
          if (key === 'system_prompt' || key === 'decode_mode') {
            if (typeof value !== 'string') throw invalid(`${key} must be a string`);
          } else if (
            typeof value === 'boolean' ||
            typeof value !== 'number' ||
            !Number.isFinite(value)
          )
            throw invalid(`${key} must be finite`);
        }
        const effective = { ...DEFAULT_DUPLEX_CONFIG, ...defaults, ...supplied };
        const force = effective.force_listen_count;
        if (typeof force !== 'number' || !Number.isInteger(force) || force < 0 || force > 60)
          throw invalid('force_listen_count must be an integer between 0 and 60');
        const voice = fields<Record<string, unknown>>(payload.voice ?? {}, ['ref_audio_base64']);
        const systemPrompt =
          'system_prompt' in payload ? payload.system_prompt : effective.system_prompt;
        if (typeof systemPrompt !== 'string') throw invalid('system_prompt must be a string');
        const reference = await renderer.prepare(
          voice.ref_audio_base64
            ? decodeFloat32(voice.ref_audio_base64, 10 * 60 * SAMPLE_RATE_IN)
            : undefined,
        );
        const features = await renderer.mel(reference, false);
        forcedListenChunks = force;
        config = effective;
        return [
          {
            type: kind,
            payload: {
              mode: 'full_duplex',
              system_prompt: systemPrompt,
              config: effective,
              reference_audio_features: new Uint8Array(
                features.buffer,
                features.byteOffset,
                features.byteLength,
              ),
              reference_audio_frames: channelCount(features),
            },
          },
        ];
      }
      if (kind === 'session.close') {
        fields(frame, ['type', 'reason']);
        return [frame];
      }
      fields(frame, ['type', 'input']);
      if (kind !== 'input.append' || !config)
        throw invalid('Initialize the session before appending input');
      const source = fields<Record<string, unknown>>(frame.input ?? {}, [
        'text',
        'audio',
        'force_listen',
        'force_speak',
        'max_new_speak_tokens',
      ]);
      const maximum = source.max_new_speak_tokens ?? 20;
      if (typeof maximum !== 'number' || !Number.isInteger(maximum) || maximum < 1 || maximum > 256)
        throw invalid('max_new_speak_tokens must be between 1 and 256');
      for (const key of ['force_listen', 'force_speak'] as const)
        if (key in source && typeof source[key] !== 'boolean')
          throw invalid(`${key} must be boolean`);
      const result: Record<string, unknown>[] = [];
      if ('text' in source) {
        const text = source.text;
        if (typeof text !== 'string' || !text.trim() || text.length > 65536)
          throw invalid('text must contain between 1 and 65536 characters');
        result.push({
          type: kind,
          input: { text, force_speak: true, max_new_speak_tokens: maximum },
        });
      }
      if ('audio' in source) {
        const audio = decodeFloat32(source.audio, 10 * SAMPLE_RATE_IN);
        if (mel.bufferedSamples + audio.length > HISTORY_LIMIT)
          throw invalid('Reconnect after 30 minutes of audio');
        for (const chunk of await mel.append(audio)) {
          const forceSpeak = source.force_speak === true;
          const forceListen =
            (source.force_listen === true || chunks < forcedListenChunks) && !forceSpeak;
          chunks += 1;
          result.push({
            type: kind,
            input: {
              audio_features: new Uint8Array(
                chunk.features.buffer,
                chunk.features.byteOffset,
                chunk.features.byteLength,
              ),
              audio_frames: chunk.frames,
              audio_prefix_extra_frames: chunk.prefix,
              audio_suffix_extra_frames: chunk.suffix,
              force_listen: forceListen,
              force_speak: forceSpeak,
              max_new_speak_tokens: maximum,
            },
          });
        }
      }
      if (!('text' in source) && !('audio' in source))
        throw invalid('input.append requires text or audio');
      return result;
    },

    async output(event) {
      if (event?.type === 'session.created') return [{ ...event, config, token2wav_steps: steps }];
      if (event?.kind !== 'audio_tokens') return [event];
      const started = performance.now();
      const tokens = Array.isArray(event.audio_tokens) ? (event.audio_tokens as number[]) : [];
      const audio = await renderer.push(
        tokens,
        event.end_of_turn === true,
        event.force_flush === true,
        steps,
      );
      if (!audio.length) return [];
      const { audio_tokens: _tokens, ...rest } = event;
      return [
        {
          ...rest,
          kind: 'audio',
          audio: encodeFloat32(audio),
          sample_rate: SAMPLE_RATE_OUT,
          metrics: {
            ...(event.metrics as Record<string, unknown> | undefined),
            token2wav_ms: performance.now() - started,
          },
        },
      ];
    },

    close() {
      return renderer.close();
    },
  };
}

export async function openAudio(
  rpc: HostRpcClient | undefined,
  instanceId: string,
  assets: () => string,
  status: NativeRuntimeStatus,
) {
  if (!rpc)
    throw new ServerError(503, 'voice_unavailable', 'Realtime audio requires the native host');
  const { Token2Wav } = await import('./token2wav.ts');
  return realtimeAudio(status, new Token2Wav(rpc, instanceId, assets()));
}
