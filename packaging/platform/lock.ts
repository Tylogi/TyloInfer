import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

export class BuildLockedError extends Error {
  readonly code = 'build_locked';

  constructor() {
    super('Another TyloInfer package build is running in this checkout.');
    this.name = 'BuildLockedError';
  }
}

export class BuildLock {
  readonly #connection: DatabaseSync;
  #released = false;

  constructor(directory: string) {
    mkdirSync(directory, { recursive: true, mode: 0o700 });
    this.#connection = new DatabaseSync(join(directory, '.build-lock.sqlite'));
    try {
      this.#connection.exec('PRAGMA busy_timeout=0; BEGIN EXCLUSIVE');
    } catch (error) {
      this.#connection.close();
      if ((error as { errcode?: number }).errcode === 5) throw new BuildLockedError();
      throw error;
    }
  }

  release(): void {
    if (this.#released) return;
    this.#released = true;
    this.#connection.close();
  }
}
