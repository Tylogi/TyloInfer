import { expect, it } from 'vitest';
import { ApiError } from './types/ApiError';
import { errorMessage } from './formatters';

const apiError = (code: string, message = 'Server rejected the request') => new ApiError(409, { error: { code, message } });

it.each(['server_changed', 'unauthorized', 'session_busy', 'revision_conflict', 'model_busy', 'model_capacity', 'model_not_found', 'alias_conflict'])('localizes the server error %s', code => {
  for (const tr of [(zh: string, _en: string) => zh, (_zh: string, en: string) => en]) {
    const message = errorMessage(apiError(code), tr);
    expect(message).not.toContain(code);
    expect(message.length).toBeGreaterThan(10);
  }
});

it('preserves diagnostic codes for unexpected failures', () => {
  expect(errorMessage(apiError('unexpected_kernel_error', 'allocation failed'), (_zh, en) => en)).toBe('unexpected_kernel_error: allocation failed');
  expect(errorMessage(new Error('unexpected problem'))).toBe('unexpected problem');
});

it('preserves native desktop string and message-object rejections', () => {
  const message = 'The server port 8090 is already in use.';
  expect(errorMessage(message)).toBe(message);
  expect(errorMessage({ message })).toBe(message);
  for (const value of [null, undefined, '', '  ', {}, { message: 1 }]) {
    expect(errorMessage(value)).toBe('Unknown error');
  }
});
