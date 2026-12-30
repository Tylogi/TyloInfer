import assert from 'node:assert/strict';
import { ReadableStream } from 'node:stream/web';
import { test } from 'node:test';
import { setImmediate } from 'node:timers/promises';
import type { RealtimeServerEvent } from '../../contracts/generated/inference.ts';
import { ModelRealtime } from '../models/model.ts';

const adapter = {
  input: (event: Record<string, unknown>) => Promise.resolve([event]),
  output: (event: Record<string, unknown>) => Promise.resolve([event]),
  close: () => Promise.resolve(),
};
const append = {
  type: 'input.append',
  input: {
    audio_features: new Uint8Array(4 * 80 * 8),
    audio_frames: 8,
    audio_prefix_extra_frames: 2,
    audio_suffix_extra_frames: 3,
    max_new_speak_tokens: 20,
  },
};

void test('ModelRealtime emits text, audio tokens, listen and step completion events', async () => {
  const channel = new ModelRealtime(
    {
      async *realtime(input): AsyncGenerator<RealtimeServerEvent> {
        const step = await input[Symbol.asyncIterator]().next();
        assert.ok(!step.done && step.value.event?.$case === 'step');
        assert.equal(step.value.event.value.audioPrefixExtraFrames, 2);
        assert.equal(step.value.event.value.audioSuffixExtraFrames, 3);
        yield { event: { $case: 'ready', value: true } };
        yield {
          event: {
            $case: 'step',
            value: {
              mode: 'speak',
              textDelta: 'hello',
              audioTokens: [1n, 2n],
              chunkEos: true,
              turnEos: true,
            },
          },
        };
        yield {
          event: {
            $case: 'step',
            value: {
              mode: 'listen',
              textDelta: '',
              audioTokens: [],
              chunkEos: false,
              turnEos: false,
            },
          },
        };
        yield {
          event: {
            $case: 'step',
            value: {
              mode: 'speak',
              textDelta: '',
              audioTokens: [],
              chunkEos: false,
              turnEos: true,
            },
          },
        };
      },
    },
    new AbortController().signal,
    adapter,
  );
  await channel.send(append);
  const events = channel.events();
  assert.deepEqual((await events.next()).value, { type: 'session.queue_done' });
  assert.deepEqual((await events.next()).value, { type: 'session.created' });
  assert.deepEqual((await events.next()).value, {
    type: 'response.output.delta',
    kind: 'text',
    text: 'hello',
  });
  assert.deepEqual((await events.next()).value, {
    type: 'response.output.delta',
    kind: 'audio_tokens',
    audio_tokens: [1, 2],
    end_of_turn: true,
    force_flush: true,
  });
  assert.deepEqual((await events.next()).value, {
    type: 'response.step.done',
    end_of_turn: true,
  });
  assert.deepEqual((await events.next()).value, {
    type: 'response.output.delta',
    kind: 'listen',
  });
  assert.deepEqual((await events.next()).value, {
    type: 'response.step.done',
    end_of_turn: false,
  });
  assert.deepEqual((await events.next()).value, {
    type: 'response.output.delta',
    kind: 'audio_tokens',
    audio_tokens: [],
    end_of_turn: true,
    force_flush: false,
  });
  assert.deepEqual((await events.next()).value, { type: 'response.step.done', end_of_turn: true });
  assert.equal((await events.next()).done, true);
  await channel.finished;
});

void test('closing realtime unblocks a queued write without an event consumer', async () => {
  const channel = new ModelRealtime(
    { realtime: () => new ReadableStream<RealtimeServerEvent>() },
    new AbortController().signal,
    adapter,
  );
  await channel.send(append);
  const blocked = assert.rejects(channel.send(append));
  await setImmediate();
  await channel.close();
  await blocked;
  await channel.finished;
});
