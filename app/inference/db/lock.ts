import { mkdirSync } from 'node:fs';
import { join, toNamespacedPath } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { ServerError } from '../errors.ts';

export class DirectoryLock {
  readonly #connection: DatabaseSync;
  #released = false;

  constructor(directory: string) {
    mkdirSync(directory, { recursive: true, mode: 0o700 });
    this.#connection = new DatabaseSync(toNamespacedPath(join(directory, 'owner.sqlite')));
    try {
      // SQLite releases this OS lock on process exit, including crashes.
      this.#connection.exec('PRAGMA busy_timeout=0; BEGIN EXCLUSIVE');
    } catch (error) {
      this.#connection.close();
      if ((error as { errcode?: number }).errcode === 5)
        throw new ServerError(
          409,
          'data_directory_locked',
          'Another TyloInfer process owns this data directory; close it before opening the local runtime',
        );
      throw error;
    }
  }

  release(): void {
    if (this.#released) return;
    this.#released = true;
    this.#connection.close();
  }
}
