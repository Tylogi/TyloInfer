import { isApiKey } from '../../shared/contracts/rules/network.ts';
import { createHash, randomBytes, randomUUID, timingSafeEqual } from 'node:crypto';
import type { FastifyRequest } from 'fastify';
import type { Database } from '../../shared/inference/db/database.ts';
import { ServerError } from '../../shared/inference/errors.ts';

export const SCOPES = [
  'models:read',
  'models:write',
  'generate',
  'sessions',
  'media',
  'downloads',
  'admin',
] as const;
export type Scope = (typeof SCOPES)[number];
export interface Principal {
  id: string;
  scopes: string[];
}
const hash = (value: string) => createHash('sha256').update(value).digest();

function readScopes(raw: string): string[] {
  const scopes: unknown = JSON.parse(raw);
  if (!Array.isArray(scopes) || !scopes.every((scope: unknown) => typeof scope === 'string'))
    throw new ServerError(500, 'invalid_scopes', 'Stored access scopes are invalid');
  return scopes;
}

export class Auth {
  readonly #database: Database;
  #rootHash?: Buffer;
  readonly #environment: boolean;

  constructor(database: Database, rootKey?: string) {
    this.#database = database;
    this.#environment = !!rootKey;
    const saved = database.getSetting<string | null>('authentication.rootHash', null);
    this.#rootHash = rootKey ? hash(rootKey) : saved ? Buffer.from(saved, 'hex') : undefined;
    database.connection.exec(
      'CREATE TABLE IF NOT EXISTS access_keys (id TEXT PRIMARY KEY, name TEXT NOT NULL, hash BLOB NOT NULL, scopes TEXT NOT NULL, expires_at TEXT, created_at TEXT NOT NULL)',
    );
  }

  get enabled() {
    return this.#rootHash !== undefined;
  }
  get environment() {
    return this.#environment;
  }

  configure(enabled: boolean, apiKey?: unknown): { enabled: boolean; token?: string } {
    if (this.#environment)
      throw new ServerError(
        409,
        'auth_environment',
        'The root token is managed by the Server environment',
      );
    if (apiKey !== undefined && (!enabled || !isApiKey(apiKey)))
      throw new ServerError(
        400,
        'invalid_authentication_policy',
        'Use 1–512 printable ASCII characters without spaces when setting an API key',
      );
    if (enabled === this.enabled && apiKey === undefined) return { enabled };
    const token = enabled ? (apiKey ?? randomBytes(32).toString('base64url')) : undefined;
    const digest = token ? hash(token) : undefined;
    this.#database.setSetting('authentication.rootHash', digest?.toString('hex') ?? null);
    this.#rootHash = digest;
    return { enabled, ...(token && apiKey === undefined ? { token } : {}) };
  }

  authorize(scope: Scope) {
    return (request: FastifyRequest) => {
      const { scopes } = this.authenticate(request);
      if (!scopes.includes('admin') && !scopes.includes(scope))
        throw new ServerError(403, 'forbidden', `Required scope: ${scope}`);
      return Promise.resolve();
    };
  }

  private authenticate(request: FastifyRequest): Principal {
    if (!this.#rootHash) return { id: 'local', scopes: ['admin'] };
    const apiKey = request.url.startsWith('/v1/') && request.headers['x-api-key'];
    const authorization =
      request.headers.authorization ??
      (typeof apiKey === 'string' ? `Bearer ${apiKey}` : undefined);
    if (!authorization?.startsWith('Bearer '))
      throw new ServerError(401, 'unauthorized', 'A bearer token is required');
    const supplied = hash(authorization.slice(7));
    if (timingSafeEqual(supplied, this.#rootHash)) return { id: 'root', scopes: ['admin'] };
    const row = this.#database.connection
      .prepare('SELECT id,hash,scopes,expires_at FROM access_keys WHERE hash=?')
      .get(supplied) as
      | {
          id: string;
          hash: Uint8Array;
          scopes: string;
          expires_at: string | null;
        }
      | undefined;
    if (
      !row ||
      !timingSafeEqual(supplied, row.hash) ||
      (row.expires_at && row.expires_at <= new Date().toISOString())
    )
      throw new ServerError(401, 'unauthorized', 'Invalid or expired bearer token');
    return { id: row.id, scopes: readScopes(row.scopes) };
  }

  list(): unknown[] {
    return this.#database.connection
      .prepare(
        'SELECT id,name,scopes,expires_at AS expiresAt,created_at AS createdAt FROM access_keys ORDER BY created_at DESC',
      )
      .all()
      .map((row) => ({ ...row, scopes: readScopes(String(row.scopes)) }));
  }

  create(name: string, scopes: string[], expiresAt?: string): { id: string; token: string } {
    if (!this.enabled)
      throw new ServerError(
        409,
        'auth_disabled',
        'Configure a root token before issuing access keys',
      );
    if (
      !name.trim() ||
      name.length > 128 ||
      !scopes.length ||
      scopes.some((scope) => !SCOPES.includes(scope as Scope))
    )
      throw new ServerError(400, 'invalid_key', 'A name and valid access scopes are required');
    if (
      expiresAt &&
      (!Number.isFinite(Date.parse(expiresAt)) || Date.parse(expiresAt) <= Date.now())
    )
      throw new ServerError(400, 'invalid_expiry', 'Expiry must be in the future');
    const id = randomUUID();
    const token = randomBytes(32).toString('base64url');
    this.#database.connection
      .prepare('INSERT INTO access_keys VALUES(?,?,?,?,?,?)')
      .run(
        id,
        name,
        hash(token),
        JSON.stringify(scopes),
        expiresAt ? new Date(expiresAt).toISOString() : null,
        new Date().toISOString(),
      );
    return { id, token };
  }

  revoke(id: string) {
    if (!this.#database.connection.prepare('DELETE FROM access_keys WHERE id=?').run(id).changes)
      throw new ServerError(404, 'key_not_found', 'Access key not found');
  }

  rotate(id: string): { id: string; token: string } {
    const token = randomBytes(32).toString('base64url');
    if (
      !this.#database.connection
        .prepare('UPDATE access_keys SET hash=? WHERE id=?')
        .run(hash(token), id).changes
    )
      throw new ServerError(404, 'key_not_found', 'Access key not found');
    return { id, token };
  }
}
