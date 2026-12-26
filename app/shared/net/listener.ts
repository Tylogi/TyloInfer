export function normalizeHost(host: string): string {
  const value = host.trim().toLowerCase();
  if (!value.includes(':')) return value;
  const address = value.startsWith('[') && value.endsWith(']') ? value.slice(1, -1) : value;
  const parsed = /^[a-f0-9:.]+$/.test(address) && URL.parse(`http://[${address}]`);
  if (!parsed) throw new TypeError('Invalid IPv6 listener address');
  return parsed.hostname.slice(1, -1);
}

export function isLoopbackHost(host: string): boolean {
  let value: string;
  try {
    value = normalizeHost(host);
  } catch {
    return false;
  }
  if (value === 'localhost' || value === '::1') return true;
  const parts = value.split('.');
  return (
    parts.length === 4 &&
    parts[0] === '127' &&
    parts.every((part) => /^(0|[1-9]\d{0,2})$/.test(part) && Number(part) <= 255)
  );
}

export function clientOriginForListener(host: string, port: number): string {
  const value = normalizeHost(host);
  const target = value === '0.0.0.0' ? '127.0.0.1' : value === '::' ? '::1' : value;
  return `http://${target.includes(':') ? `[${target}]` : target}:${port}`;
}
