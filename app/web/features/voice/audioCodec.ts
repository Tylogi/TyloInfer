export function float32ToBase64(values: Float32Array): string {
  const bytes = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
  let binary = '';
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 0x8000));
  }
  return btoa(binary);
}

export function base64ToFloat32(value: string): Float32Array {
  const binary = atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return new Float32Array(bytes.buffer);
}

export class StreamingLinearResampler {
  private buffer = new Float32Array(0);

  private position = 0;

  private readonly sourceRate: number;
  private readonly targetRate: number;

  constructor(sourceRate: number, targetRate: number) {
    this.sourceRate = sourceRate;
    this.targetRate = targetRate;
  }

  push(input: Float32Array): Float32Array {
    if (!input.length) return new Float32Array(0);
    if (this.sourceRate === this.targetRate) return new Float32Array(input);

    const joined = new Float32Array(this.buffer.length + input.length);
    joined.set(this.buffer);
    joined.set(input, this.buffer.length);
    this.buffer = joined;

    let count = 0;
    for (
      let cursor = this.position;
      Math.floor(cursor / this.targetRate) + 1 < joined.length;
      cursor += this.sourceRate
    ) {
      count += 1;
    }
    const output = new Float32Array(count);
    for (let index = 0; index < count; index += 1) {
      const left = Math.floor(this.position / this.targetRate);
      const mix = (this.position % this.targetRate) / this.targetRate;
      const a = joined[left],
        b = joined[left + 1];
      if (a === undefined || b === undefined)
        throw new RangeError('Missing resampler input sample');
      output[index] = a * (1 - mix) + b * mix;
      this.position += this.sourceRate;
    }

    const discard = Math.min(joined.length, Math.floor(this.position / this.targetRate));
    if (discard > 0) {
      this.buffer = joined.slice(discard);
      this.position -= discard * this.targetRate;
    }
    return output;
  }
}

export function wavBlob(chunks: Float32Array[], sampleRate: number): Blob {
  const sampleCount = chunks.reduce((total, chunk) => total + chunk.length, 0);
  const buffer = new ArrayBuffer(44 + sampleCount * 2);
  const view = new DataView(buffer);
  const writeText = (offset: number, value: string) => {
    for (let index = 0; index < value.length; index += 1) {
      view.setUint8(offset + index, value.charCodeAt(index));
    }
  };
  writeText(0, 'RIFF');
  view.setUint32(4, 36 + sampleCount * 2, true);
  writeText(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeText(36, 'data');
  view.setUint32(40, sampleCount * 2, true);
  let offset = 44;
  for (const chunk of chunks) {
    for (const raw of chunk) {
      const sample = Math.max(-1, Math.min(1, raw));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      offset += 2;
    }
  }
  return new Blob([buffer], { type: 'audio/wav' });
}
