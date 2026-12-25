import { mkdirSync } from "node:fs";
import { dirname, toNamespacedPath } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { ServerError } from "../errors.ts";

const APPLICATION_ID = 0x54594c4f;

export class Database {
  readonly connection: DatabaseSync;
  #transactionId = 0;

  constructor(path: string) {
    if (path !== ":memory:")
      mkdirSync(dirname(path), { recursive: true, mode: 0o700 });
    this.connection = new DatabaseSync(path === ":memory:" ? path : toNamespacedPath(path));
    try {
      this.initialize();
    } catch (error) {
      this.connection.close();
      throw error;
    }
  }

  private initialize(): void {
    this.connection.exec("PRAGMA busy_timeout=5000");
    const application = this.connection
      .prepare("PRAGMA application_id")
      .get() as { application_id: number };
    const tables = this.connection
      .prepare(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'",
      )
      .all();
    if (
      application.application_id !== APPLICATION_ID &&
      (tables.length || application.application_id !== 0)
    ) {
      throw new ServerError(
        409,
        "foreign_database",
        "Use a new TS Server data directory. Existing databases are not migrated.",
      );
    }
    this.connection
      .exec(`PRAGMA application_id=${APPLICATION_ID}; PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;
      CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);`);
  }

  transaction<T>(body: () => T): T {
    const savepoint = this.connection.isTransaction
      ? `transaction_${++this.#transactionId}`
      : undefined;
    this.connection.exec(
      savepoint ? `SAVEPOINT ${savepoint}` : "BEGIN IMMEDIATE",
    );
    try {
      const result = body();
      if (result instanceof Promise)
        throw new Error("SQLite transactions must not await external work");
      this.connection.exec(savepoint ? `RELEASE ${savepoint}` : "COMMIT");
      return result;
    } catch (error) {
      // SQLite can already have rolled back the entire transaction on a write failure.
      if (this.connection.isTransaction)
        this.connection.exec(
          savepoint
            ? `ROLLBACK TO ${savepoint}; RELEASE ${savepoint}`
            : "ROLLBACK",
        );
      throw error;
    }
  }

  getSetting<T>(key: string, fallback: T): T {
    const row = this.connection
      .prepare("SELECT value FROM settings WHERE key=?")
      .get(key) as { value: string } | undefined;
    return row ? (JSON.parse(row.value) as T) : fallback;
  }

  setSetting(key: string, value: unknown): void {
    const encoded = JSON.stringify(value);
    if (encoded === undefined)
      throw new TypeError("Settings must be JSON values");
    this.connection
      .prepare(
        "INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
      )
      .run(key, encoded);
  }

  close(): void {
    this.connection.close();
  }
}
