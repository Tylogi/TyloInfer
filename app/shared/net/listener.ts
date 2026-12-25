export function normalizeHost(host: string): string {
  const value = host.trim().toLowerCase();
  return value.startsWith('[') && value.endsWith(']') && value.includes(':') ? value.slice(1, -1) : value;
}

export function isLoopbackHost(host: string): boolean {
  const value = normalizeHost(host);
  if (value === 'localhost' || value === '::1') return true;
  const parts = value.split('.');
  return parts.length === 4 && parts[0] === '127' &&
    parts.every(part => /^(0|[1-9]\d{0,2})$/.test(part) && Number(part) <= 255);
}

export function clientOriginForListener(host: string, port: number): string {
  const value = normalizeHost(host);
  const target = value === '0.0.0.0' ? '127.0.0.1' : value === '::' ? '::1' : value;
  return `http://${target.includes(':') ? `[${target}]` : target}:${port}`;
}
