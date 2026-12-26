import { randomBytes, randomUUID } from 'node:crypto';
import { copyFile, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { InferenceSession, Tensor } from 'onnxruntime-node';
import { decodeMedia } from './media/prepare.ts';
import type { NativeHost } from './native-host.ts';
import { ServerError } from './errors.ts';

const f32 = (data: Float32Array, ...shape: number[]) => new Tensor('float32', data, shape);
const zeros = (...shape: number[]) =>
  f32(new Float32Array(shape.reduce((n, m) => n * m)), ...shape);
const scalar = (x: number) => f32(Float32Array.of(x), 1);
const floats = (t: Tensor) => t.data as Float32Array;
const empty = new Float32Array();
const silence = 4218;
const overlap = 8 * 480;
interface Cache {
  cnn: Tensor;
  att: Tensor;
}
interface State {
  encoder: Cache;
  diffusion: Cache[];
}

function concat(a: Float32Array, b: Float32Array) {
  const result = new Float32Array(a.length + b.length);
  result.set(a);
  result.set(b, a.length);
  return result;
}

function rows(data: Float32Array, channels: number, start: number, count: number) {
  const stride = data.length / channels;
  const result = new Float32Array(channels * count);
  for (let i = 0; i < channels; ++i)
    result.set(data.subarray(i * stride + start, i * stride + start + count), i * count);
  return result;
}

// Keep the reference and the most recent two seconds of attention.
function cache(output: InferenceSession.ReturnType, reference: number): Cache {
  const cnn = output.next_cnn!;
  const att = output.next_att!;
  const [layers, batch, heads, length, width] = att.dims as [
    number,
    number,
    number,
    number,
    number,
  ];
  if (length <= reference + 100) return { cnn, att };
  const size = reference + 100;
  const data = floats(att);
  const result = new Float32Array(layers * batch * heads * size * width);
  for (let i = 0; i < layers * batch * heads; ++i) {
    const from = i * length * width,
      to = i * size * width;
    result.set(data.subarray(from, from + reference * width), to);
    result.set(
      data.subarray(from + (length - 100) * width, from + length * width),
      to + reference * width,
    );
  }
  return { cnn, att: f32(result, layers, batch, heads, size, width) };
}

export class Token2Wav {
  readonly #host: NativeHost;
  readonly #assets: string;
  readonly #sessions = new Map<string, InferenceSession>();
  #speaker!: Tensor;
  #tokens!: Int32Array;
  #prompt!: Tensor;
  #base?: State;
  #state?: State;
  #pending = [silence, silence, silence];
  #mel = empty;
  #source = empty;
  #speech = empty;

  constructor(host: NativeHost, root: string) {
    this.#host = host;
    this.#assets = join(root, 'assets');
  }

  async #load(name: string, graph = false) {
    const path = join(this.#assets, 'token2wav', name + '.onnx');
    // ONNX resolves external tensor offsets relative to the graph file.
    const local = graph ? path + '.' + randomUUID() + '.onnx' : path;
    try {
      if (graph) await copyFile(new URL('./voice/' + name + '.onnx', import.meta.url), local);
      const session = await InferenceSession.create(local, {
        intraOpNumThreads: 4,
        enableCpuMemArena: false,
      });
      this.#sessions.set(name, session);
      return session;
    } finally {
      if (graph) await rm(local, { force: true });
    }
  }

  async mel(samples: Float32Array, fixed: boolean) {
    const directory = await mkdtemp(join(tmpdir(), 'tylo-media-'));
    try {
      await writeFile(join(directory, '0.raw'), samples, { mode: 0o600 });
      const file = join(directory, 'mfq-multimodal-input.bin');
      await writeFile(file, '', { mode: 0o600, flag: 'wx' });
      await this.#host.request(
        'model.prepare',
        {
          directory,
          token: randomBytes(32).toString('hex'),
          inputs: [{ type: 'input_audio', fixed_floor: fixed }],
          processor: 'minicpm_mel',
        },
        120000,
      );
      const data = await readFile(file);
      return new Float32Array(data.buffer, data.byteOffset + 64, (data.length - 64) / 4);
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  }

  async prepare(ref?: Float32Array) {
    if (!ref) {
      const directory = await mkdtemp(join(tmpdir(), 'tylo-media-'));
      try {
        const wav = await readFile(join(this.#assets, 'system_ref_audio.wav'));
        await decodeMedia(directory, 0, 'input_audio', wav, 16000 * 600 * 4);
        const data = await readFile(join(directory, '0.raw'));
        ref = new Float32Array(data.buffer, data.byteOffset, data.length / 4);
      } finally {
        await rm(directory, { recursive: true, force: true });
      }
    }
    if (ref.length < 1600 || ref.length > 16000 * 30)
      throw new ServerError(
        422,
        'voice_reference',
        'Reference audio must be between 0.1 and 30 seconds',
      );
    const reference = await this.#load('reference', true);
    const features = await reference.run({ wave: f32(ref, 1, ref.length) });
    const frames = features.logmel!.dims[2]!;
    const tokenizer = await this.#load('speech_tokenizer_v2_25hz');
    const tokens = await tokenizer.run({
      feats: features.logmel!,
      feats_length: new Tensor('int32', Int32Array.of(frames), [1]),
    });
    const speaker = await this.#load('campplus');
    this.#speaker = (await speaker.run({ input: features.fbank! })).output!;
    this.#tokens = tokens.indices!.data as Int32Array;
    const count = this.#tokens.length * 2;
    const raw = floats(features.prompt!),
      n = raw.length / 80;
    const mel = new Float32Array(count * 80);
    for (let i = 0; i < 80; ++i)
      for (let j = 0; j < count; ++j) mel[i * count + j] = raw[i * n + Math.min(j, n - 1)]!;
    this.#prompt = f32(mel, 1, 80, count);
    await this.close();
    for (const name of ['encoder', 'estimator', 'hift']) await this.#load(name, true);
    return ref;
  }

  async #flow(tokens: number[], last: boolean, steps: number, state?: State) {
    const encoded = await this.#sessions.get('encoder')!.run({
      tokens: new Tensor('int32', Int32Array.from(tokens), [1, tokens.length]),
      speaker: this.#speaker,
      cnn: state?.encoder.cnn ?? zeros(1, 512, 6),
      att: state?.encoder.att ?? zeros(10, 1, 8, 0, 128),
      last: new Tensor('int64', BigInt64Array.of(last ? 3n : 0n), [1]),
    });
    const mu = encoded.mu!,
      frames = mu.dims[2]!;
    const cond = state ? zeros(1, 80, frames) : this.#prompt;
    const noise = new Float32Array(80 * frames);
    for (let i = 0; i < noise.length; i += 2) {
      const r = Math.sqrt(-2 * Math.log(1 - Math.random())),
        angle = 2 * Math.PI * Math.random();
      noise[i] = r * Math.cos(angle);
      noise[i + 1] = r * Math.sin(angle);
    }
    let x: Tensor = f32(noise, 1, 80, frames);
    const reference = this.#tokens.length * 2;
    const diffusion: Cache[] = [];
    let time = 0;
    for (let i = 0; i < steps; ++i) {
      const next = 1 - Math.cos(((i + 1) * Math.PI) / (2 * steps));
      const past = state?.diffusion[i];
      const output = await this.#sessions.get('estimator')!.run({
        x,
        mu,
        t: scalar(time),
        dt: scalar(next - time),
        spks: encoded.spks!,
        cond,
        cnn: past?.cnn ?? zeros(16, 2, 1024, 2),
        att: past?.att ?? zeros(16, 2, 8, 0, 128),
      });
      diffusion.push(cache(output, reference));
      x = output.result!;
      time = next;
    }
    this.#state = { encoder: cache(encoded, reference), diffusion };
    return floats(x);
  }

  async #stream(tokens: number[], last: boolean, steps: number) {
    if (!this.#base) {
      await this.#flow([...this.#tokens, silence, silence, silence], false, steps);
      this.#base = this.#state;
    }
    const chunk = await this.#flow(tokens, last, steps, this.#state);
    const length = chunk.length / 80,
      prefix = this.#mel.length / 80;
    const mel = new Float32Array(chunk.length + this.#mel.length);
    for (let i = 0; i < 80; ++i) {
      mel.set(this.#mel.subarray(i * prefix, (i + 1) * prefix), i * (prefix + length));
      mel.set(chunk.subarray(i * length, (i + 1) * length), i * (prefix + length) + prefix);
    }
    const output = await this.#sessions.get('hift')!.run({
      mel: f32(mel, 1, 80, length + prefix),
      source: f32(this.#source, 1, 1, this.#source.length),
    });
    const speech = floats(output.speech!);
    const window = (i: number) => 0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (2 * overlap - 1));
    for (let i = 0; i < this.#speech.length; ++i)
      speech[i] = speech[i]! * window(i) + this.#speech[i]! * window(i + overlap);
    this.#state = last ? this.#base : this.#state;
    this.#mel = last ? empty : rows(mel, 80, length + prefix - 8, 8);
    this.#source = last ? empty : floats(output.harmonics!).slice(-overlap);
    this.#speech = last ? empty : speech.slice(-overlap);
    return last ? speech : speech.slice(0, -overlap);
  }

  async push(tokens: number[], end: boolean, flush: boolean, steps: number) {
    for (const token of tokens)
      if (Number.isInteger(token) && token >= 0 && token < 6561) this.#pending.push(token);
    let audio: Float32Array = empty;
    while (this.#pending.length >= (flush ? 8 : 28)) {
      const chunk = this.#pending.slice(0, 28);
      audio = concat(audio, await this.#stream(chunk, false, steps));
      this.#pending.splice(0, chunk.length - 3);
    }
    if (end) {
      audio = concat(audio, await this.#stream(this.#pending, true, steps));
      this.#pending = [silence, silence, silence];
    }
    if (!end && audio.length && audio.length < 24000)
      audio = concat(new Float32Array(24000 - audio.length), audio);
    return audio;
  }

  async close() {
    for (const session of this.#sessions.values()) await session.release();
    this.#sessions.clear();
    this.#base = this.#state = undefined;
  }
}
