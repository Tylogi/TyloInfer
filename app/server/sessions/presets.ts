import { randomUUID } from 'node:crypto';
import type { Database } from '../../shared/inference/db/database.ts';
import { ServerError } from '../../shared/inference/errors.ts';
import type { Preset } from '../../shared/contracts/api/sessions.ts';
import { json, object, text } from './validation.ts';

type PresetInput = Pick<Preset, 'name'> &
  Partial<Pick<Preset, 'model' | 'systemPrompt' | 'options' | 'metadata'>>;
interface PresetRow {
  id: string;
  value: string;
  created_at: string;
  updated_at: string;
}

export class Presets {
  private readonly database: Database;

  constructor(database: Database) {
    this.database = database;
    database.connection.exec(
      'CREATE TABLE IF NOT EXISTS presets(id TEXT PRIMARY KEY,value TEXT NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL)',
    );
  }

  create(input: PresetInput): Preset {
    const value = json(this.value(input));
    const id = randomUUID();
    const now = new Date().toISOString();
    this.database.connection
      .prepare('INSERT INTO presets(id,value,created_at,updated_at) VALUES(?,?,?,?)')
      .run(id, value, now, now);
    return this.get(id);
  }

  list(): Preset[] {
    const rows = this.database.connection
      .prepare('SELECT * FROM presets ORDER BY created_at,id')
      .all() as unknown as PresetRow[];
    return rows.map((row) => this.resource(row));
  }

  get(id: string): Preset {
    const row = this.database.connection
      .prepare('SELECT * FROM presets WHERE id=?')
      .get(id) as unknown as PresetRow | undefined;
    if (!row) throw new ServerError(404, 'preset_not_found', 'Preset does not exist.');
    return this.resource(row);
  }

  update(id: string, input: PresetInput): Preset {
    this.get(id);
    this.database.connection
      .prepare('UPDATE presets SET value=?,updated_at=? WHERE id=?')
      .run(json(this.value(input)), new Date().toISOString(), id);
    return this.get(id);
  }

  delete(id: string) {
    this.get(id);
    this.database.connection.prepare('DELETE FROM presets WHERE id=?').run(id);
  }

  private value(input: unknown) {
    object(input, 'Preset');
    text(input.name, 'Preset name', 256);
    if (input.model !== undefined) text(input.model, 'Preset model', 512);
    if (input.systemPrompt !== undefined && typeof input.systemPrompt !== 'string')
      throw new ServerError(400, 'invalid_preset', 'systemPrompt must be text.');
    const options = input.options ?? {};
    object(options, 'Preset options');
    const metadata = input.metadata ?? {};
    object(metadata, 'Preset metadata');
    return {
      name: input.name,
      model: input.model,
      systemPrompt: input.systemPrompt,
      options,
      metadata,
    };
  }

  private resource(row: PresetRow): Preset {
    return {
      ...this.value(JSON.parse(row.value)),
      id: row.id,
      createdAt: row.created_at,
      updatedAt: row.updated_at,
    };
  }
}
