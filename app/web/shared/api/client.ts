import type { ApiErrorBody } from '@shared/types/api';
import { ApiError } from '@shared/types/ApiError';
export { ApiError } from '@shared/types/ApiError';

let apiBaseUrl = '';
let apiToken = '';
let apiServerInstance = '';
let connectionRevision = 0;
export function apiConnectionRevision(): number {
  return connectionRevision;
}

export function assertApiConnection(revision: number, signal?: AbortSignal) {
  signal?.throwIfAborted();
  if (revision !== connectionRevision) throw new DOMException('Connection changed', 'AbortError');
}

const authenticationListeners = new Set<() => void>();
const instanceChangeListeners = new Set<() => void>();
const BROWSER_SERVICE_KEY = 'tyloinfer.studio.service-url';
let browserUrlOverride: string | undefined;

export function onAuthenticationRequired(listener: () => void): () => void {
  authenticationListeners.add(listener);
  return () => {
    authenticationListeners.delete(listener);
  };
}

export function onServerInstanceChanged(listener: () => void): () => void {
  instanceChangeListeners.add(listener);
  return () => {
    instanceChangeListeners.delete(listener);
  };
}

export function setApiServerInstance(value: string): void {
  if (apiServerInstance !== value) connectionRevision++;
  apiServerInstance = value;
}

export async function verifyApiToken(token: string, signal?: AbortSignal): Promise<void> {
  const headers = new Headers({ Authorization: `Bearer ${token.trim()}` });
  if (apiServerInstance) headers.set('X-TyloInfer-Server', apiServerInstance);
  const response = await fetch(apiUrl('/api/models'), {
    headers,
    cache: 'no-store',
    signal,
  });
  if (!response.ok) throw await errorFromResponse(response);
}

export function browserServiceUrl(): string {
  if (browserUrlOverride !== undefined) return browserUrlOverride;
  try {
    const value = localStorage.getItem(BROWSER_SERVICE_KEY) ?? '';
    if (!value) return '';
    const url = new URL(value);
    return ['http:', 'https:'].includes(url.protocol) && !url.username && !url.password
      ? value
      : '';
  } catch {
    return '';
  }
}

export function setBrowserServiceUrl(value: string): void {
  try {
    if (value) localStorage.setItem(BROWSER_SERVICE_KEY, value);
    else localStorage.removeItem(BROWSER_SERVICE_KEY);
    browserUrlOverride = undefined;
  } catch {
    browserUrlOverride = value;
  }
}

export function getApiToken(): string {
  return apiToken;
}

export function setApiBaseUrl(value: string): void {
  const base = value.trim().replace(/\/+$/, '');
  if (apiBaseUrl !== base) connectionRevision++;
  apiBaseUrl = base;
}

export function setApiToken(value: string): void {
  const token = value.trim();
  if (apiToken !== token) connectionRevision++;
  apiToken = token;
}

export function getApiBaseUrl(): string {
  return apiBaseUrl;
}

export function apiUrl(path: string): string {
  return `${apiBaseUrl}${path}`;
}

export function runtimeRealtimeUrl(modelId: string): string {
  const base = apiBaseUrl || window.location.origin;
  const url = new URL(`/api/models/${encodeURIComponent(modelId)}/realtime`, base);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  return url.toString();
}

export function runtimeRealtimeProtocols(): string[] {
  if (!apiToken) return ['tyloinfer'];
  const encoded = btoa(String.fromCharCode(...new TextEncoder().encode(apiToken)))
    .replace(/\+/g, '-')
    .replace(/\//g, '_')
    .replace(/=+$/, '');
  return ['tyloinfer', `auth.${encoded}`];
}

export async function errorFromResponse(response: Response): Promise<ApiError> {
  try {
    return new ApiError(response.status, (await response.json()) as ApiErrorBody);
  } catch {
    return new ApiError(response.status, {
      error: {
        code: `http_${response.status}`,
        message: response.statusText || 'Request failed',
        retryable: false,
        details: {},
      },
    });
  }
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const revision = connectionRevision;
  const result = (await (await requestResponse(path, init)).json()) as T;
  // A completed read must not advance a multi-step operation on a new server.
  assertApiConnection(revision);
  return result;
}

export async function requestResponse(path: string, init?: RequestInit): Promise<Response> {
  const revision = connectionRevision;
  const headers = authorizedHeaders(init?.headers);
  if (!headers.has('Content-Type')) headers.set('Content-Type', 'application/json');
  const response = await fetch(apiUrl(path), {
    ...init,
    headers,
  });
  if (!response.ok) {
    const error = await errorFromResponse(response);
    if (revision === connectionRevision && !init?.signal?.aborted) {
      if (error.code === 'server_instance_changed' || error.code === 'server_changed')
        instanceChangeListeners.forEach((listener) => listener());
      else if (error.status === 401) authenticationListeners.forEach((listener) => listener());
    }
    throw error;
  }
  return response;
}

export function authorizedHeaders(headers?: HeadersInit): Headers {
  const result = new Headers(headers);
  if (apiToken) result.set('Authorization', `Bearer ${apiToken}`);
  if (apiServerInstance) result.set('X-TyloInfer-Server', apiServerInstance);
  return result;
}
