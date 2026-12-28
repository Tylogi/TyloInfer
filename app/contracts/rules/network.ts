export const DEFAULT_STUDIO_PORT = 8090;
export const DEFAULT_AGENT_PORT = 8092;
export const DEFAULT_SERVER_PORT = 11435;
export const LOOPBACK_HOST = '127.0.0.1';
export const LISTENER_HOSTS = [LOOPBACK_HOST, '0.0.0.0'] as const;
export type ListenerHost = (typeof LISTENER_HOSTS)[number];

function ipv4Parts(value: string): number[] | undefined {
  const parts = value.split('.');
  if (
    parts.length === 4 &&
    parts.every((part) => /^(0|[1-9]\d{0,2})$/.test(part) && Number(part) <= 255)
  )
    return parts.map(Number);
}

function canonicalIpv6(value: string): string | undefined {
  // IPv4-mapped addresses contribute two 16-bit groups.
  if (value.includes('.')) {
    const colon = value.lastIndexOf(':');
    const octets = ipv4Parts(value.slice(colon + 1));
    if (!octets || colon < 0) return;
    const word = (i: number) => (octets[i]! * 256 + octets[i + 1]!).toString(16);
    value = value.slice(0, colon + 1) + word(0) + ':' + word(2);
  }
  const [prefix, suffix, extra] = value.split('::');
  if (extra !== undefined) return;
  const left = prefix ? prefix.split(':') : [];
  const right = suffix ? suffix.split(':') : [];
  const missing = 8 - left.length - right.length;
  if (suffix === undefined ? missing !== 0 : missing < 1) return;
  const groups = [...left, ...Array<string>(missing).fill('0'), ...right];
  if (groups.some((group) => !/^[0-9a-f]{1,4}$/i.test(group))) return;
  const normalized = groups.map((group) => Number.parseInt(group, 16).toString(16));
  let bestStart = -1;
  let bestLength = 1;
  for (let index = 0; index < normalized.length; index += 1) {
    if (normalized[index] !== '0') continue;
    let end = index;
    while (end < normalized.length && normalized[end] === '0') end += 1;
    if (end - index > bestLength) {
      bestStart = index;
      bestLength = end - index;
    }
    index = end - 1;
  }
  if (bestStart < 0) return normalized.join(':');
  return `${normalized.slice(0, bestStart).join(':')}::${normalized.slice(bestStart + bestLength).join(':')}`;
}

export function normalizeHost(host: string): string {
  const value = host.trim().toLowerCase();
  if (!value.includes(':')) return value;
  const address = value.startsWith('[') && value.endsWith(']') ? value.slice(1, -1) : value;
  const normalized = canonicalIpv6(address);
  if (!normalized) throw new TypeError('Invalid IPv6 listener address');
  return normalized;
}

export function isLoopbackHost(host: string): boolean {
  let value: string;
  try {
    value = normalizeHost(host);
  } catch {
    return false;
  }
  if (value === 'localhost' || value === '::1') return true;
  // normalizeHost maps both dotted and hexadecimal IPv4-mapped addresses to hex.
  if (/^::ffff:7f[\da-f]{2}:[\da-f]{1,4}$/.test(value)) return true;
  return ipv4Parts(value)?.[0] === 127;
}

export function clientOriginForListener(host: string, port: number): string {
  const value = normalizeHost(host);
  const target = value === '0.0.0.0' ? LOOPBACK_HOST : value === '::' ? '::1' : value;
  return `http://${target.includes(':') ? `[${target}]` : target}:${port}`;
}

function httpHost(value: string): string | undefined {
  if (/[\s\\]|[\p{ASCII}&&\p{Cc}]/v.test(value)) return;
  const match = /^https?:\/\/(\[[\da-f:.]+\]|[\p{L}\p{N}._-]+)(?::(\d+))?(?:[/?#]|$)/iu.exec(value);
  if (!match) return;
  const [, host, port] = match;
  if (!host || (port && (Number(port) < 1 || Number(port) > 65535))) return;
  if (host.startsWith('[')) return canonicalIpv6(host.slice(1, -1));
  if (/^[\d.]+$/.test(host) && !ipv4Parts(host)) return;
  return host;
}

export function isHttpUrl(value: unknown): value is string {
  return typeof value === 'string' && !!httpHost(value.trim());
}

export function isNodeUrl(value: unknown): value is string {
  return typeof value === 'string' && !!httpHost(value) && !/[?#]/.test(value);
}

export function isHubRevision(value: unknown): value is string {
  return (
    typeof value === 'string' &&
    value.length > 0 &&
    value.length <= 256 &&
    !/[?#\s]|\.\.|[\p{ASCII}&&\p{Cc}]/v.test(value)
  );
}

export function isLoopbackService(value: string): boolean {
  const host = httpHost(value.trim());
  return !!host && isLoopbackHost(host);
}

export function normalizedHttpUrl(value: unknown, field: string): string {
  if (!isHttpUrl(value)) throw new Error(`${field} must be an HTTP or HTTPS URL`);
  return value.trim().replace(/\/+$/, '');
}

export function isNodeId(value: unknown): value is string {
  return typeof value === 'string' && /^[A-Za-z0-9_-]{1,128}$/.test(value);
}
export function isNodeName(value: unknown): value is string {
  return typeof value === 'string' && value.length <= 128 && !!value.trim();
}
export function isApiKey(value: unknown): value is string {
  return typeof value === 'string' && /^[\x21-\x7e]{1,512}$/.test(value);
}
