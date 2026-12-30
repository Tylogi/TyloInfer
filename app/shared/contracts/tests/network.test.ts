import { describe, expect, it } from 'vitest';
import {
  clientOriginForListener,
  DEFAULT_AGENT_PORT,
  DEFAULT_SERVER_PORT,
  DEFAULT_STUDIO_PORT,
  isHttpUrl,
  isNodeUrl,
  isLoopbackHost,
  isLoopbackService,
  normalizeHost,
  normalizedHttpUrl,
} from '../rules/network.ts';

describe('network rules', () => {
  it('keeps the product defaults in one contract', () => {
    expect([DEFAULT_STUDIO_PORT, DEFAULT_AGENT_PORT, DEFAULT_SERVER_PORT]).toEqual([
      8090, 8092, 11435,
    ]);
  });

  it('normalizes listener hosts without a platform URL parser', () => {
    expect(normalizeHost(' [::0001] ')).toBe('::1');
    expect(clientOriginForListener('::', DEFAULT_STUDIO_PORT)).toBe('http://[::1]:8090');
    expect(isLoopbackHost('127.8.9.10')).toBe(true);
    expect(isLoopbackHost('127.000.0.1')).toBe(false);
    expect(isLoopbackHost('fe80::1%en0')).toBe(false);
    expect(normalizeHost('::ffff:192.0.2.128')).toBe('::ffff:c000:280');
    expect(isLoopbackHost('::1:')).toBe(false);
    expect(isLoopbackHost(':0::1')).toBe(false);
  });

  it('recognizes only mapped addresses in 127.0.0.0/8 as IPv4 loopback', () => {
    for (const address of ['::ffff:127.0.0.1', '::ffff:7f00:1', '0:0:0:0:0:FFFF:7FFF:FFFF']) {
      expect(isLoopbackHost(address)).toBe(true);
      expect(isLoopbackService(`http://[${address}]:8090`)).toBe(true);
    }
    for (const address of ['::ffff:128.0.0.1', '::ffff:7f0:1', '::7f00:1', '::ffff:7f00:1:2'])
      expect(isLoopbackHost(address)).toBe(false);
  });

  it('accepts only credential-free HTTP service URLs', () => {
    expect(normalizedHttpUrl(' https://example.com:8443/base// ', 'remote_url')).toBe(
      'https://example.com:8443/base',
    );
    expect(isHttpUrl('http://127.0.0.1:8090')).toBe(true);
    expect(isNodeUrl('https://[::1]:8090/path')).toBe(true);
    expect(isNodeUrl('https://example.com?token=secret')).toBe(false);
    expect(isNodeUrl('https://example.com/#token')).toBe(false);
    expect(isNodeUrl(' https://example.com')).toBe(false);
    expect(isNodeUrl('https://example.com/\n')).toBe(false);
    for (const value of [
      'ftp://example.com',
      'https://user:pass@example.com',
      'https://',
      'http://[::1',
      'https://[abcd]',
      'http://999.1.2.3',
      'http://127.01.0.1',
      'http://[::1:]/',
      'https://example.com\\@private',
      'http://::1',
      'http://example.com:0',
      'http://example.com:65536',
      'not a url',
    ]) {
      expect(isHttpUrl(value)).toBe(false);
      expect(() => normalizedHttpUrl(value, 'remote_url')).toThrow();
    }
  });
});
