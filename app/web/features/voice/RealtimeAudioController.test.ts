import { expect, it, vi } from 'vitest';
import { AudioDevices } from './AudioDevices';
import { RealtimeAudioController } from './RealtimeAudioController';

vi.mock('../../api/client', () => ({
  runtimeRealtimeUrl: () => 'ws://localhost',
  runtimeRealtimeProtocols: () => [],
}));
vi.mock('../../api/nativeState', () => ({ selectModel: () => Promise.resolve({ id: 'voice' }) }));

it('initializes the model prompt, drains a partial reply and publishes it on the original session', async ({
  onTestFinished,
}) => {
  let capturing = false;
  vi.spyOn(AudioDevices.prototype, 'capturing', 'get').mockImplementation(() => capturing);
  vi.spyOn(AudioDevices.prototype, 'convert').mockImplementation((samples) => samples);
  vi.spyOn(AudioDevices.prototype, 'startCapture').mockImplementation((onSamples) => {
    capturing = true;
    onSamples(new Float32Array(4000).fill(0.2));
    return Promise.resolve();
  });
  vi.spyOn(AudioDevices.prototype, 'stopCapture').mockImplementation(() => {
    capturing = false;
    return Promise.resolve();
  });
  const frames: unknown[] = [];
  class Socket {
    static OPEN = 1;
    static current: Socket;
    constructor() {
      Socket.current = this;
    }
    readyState = 1;
    onmessage?: (event: MessageEvent<string>) => void;
    send(data: string) {
      frames.push(JSON.parse(data));
    }
    close() {}
    receive(data: object) {
      this.onmessage?.(new MessageEvent('message', { data: JSON.stringify(data) }));
    }
  }
  vi.stubGlobal('WebSocket', Socket);
  const callbacks = {
    onState: vi.fn(),
    onText: vi.fn(),
    onInputStart: vi.fn(),
    onInputEnd: vi.fn(),
    onTurn: vi.fn(),
    onLevel: vi.fn(),
    onError: vi.fn(),
  };
  const controller = new RealtimeAudioController(callbacks, false, false);
  onTestFinished(() => controller.stop());
  const config = {
    sessionId: 'chat-1',
    systemPrompt: 'Speak',
    temperature: 0.5,
    topK: 10,
    topP: 0.9,
    repetitionPenalty: 1.2,
  };
  await controller.start(config);
  const socket = Socket.current;
  expect(frames).toHaveLength(0);
  socket.receive({ type: 'session.queue_done' });
  expect(frames).toEqual([
    {
      type: 'session.init',
      payload: {
        system_prompt: 'Speak',
        config: { temperature: 0.5, top_p: 0.9, top_k: 10, text_repetition_penalty: 1.2 },
      },
    },
  ]);
  socket.receive({ type: 'session.created' });
  await controller.toggleCapture(config);
  expect(controller.capturing).toBe(false);
  expect(frames[1]).toMatchObject({ type: 'input.append', input: { force_speak: true } });
  socket.receive({ kind: 'text', text: 'Good' });
  expect(callbacks.onText).toHaveBeenCalledWith('chat-1', 'Good');
  socket.receive({ type: 'response.step.done', end_of_turn: false });
  expect(frames[2]).toHaveProperty('input.audio', expect.any(String));
  expect(callbacks.onTurn).not.toHaveBeenCalled();
  socket.receive({ kind: 'text', text: ' day' });
  socket.receive({ type: 'response.step.done', end_of_turn: true });
  expect(frames).toHaveLength(3);
  expect(callbacks.onTurn).toHaveBeenCalledWith(
    expect.objectContaining({ sessionId: 'chat-1', text: 'Good day' }),
  );
  expect(callbacks.onState).toHaveBeenLastCalledWith('idle');
  await controller.submitText(' Hello ', config);
  expect(frames[3]).toMatchObject({ type: 'input.append', input: { text: 'Hello' } });
  expect(callbacks.onError).not.toHaveBeenCalled();
});
