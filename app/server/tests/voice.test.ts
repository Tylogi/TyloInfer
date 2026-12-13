import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Database } from "../../shared/inference/db/database.ts";
import { Downloads } from "../../shared/inference/models/downloads/index.ts";
import { Voice } from "../../shared/inference/voice.ts";

test("voice installation validates pinned files and repairs missing assets", async () => {
  const directory = await mkdtemp(join(tmpdir(), "tylo-voice-"));
  const db = new Database(join(directory, "server.sqlite"));
  const downloads = new Downloads(db, join(directory, "files"));
  try {
    const voice = new Voice(db, downloads);
    assert.equal(voice.status().state, "missing");
    assert.throws(() => voice.assets(), /Install the voice/);
    const [first, duplicate] = await Promise.all([
      voice.download(),
      voice.download(),
    ]);
    assert.equal(first.id, duplicate.id);
    assert.equal(first.files.length, 5);
    assert.ok(first.files.every((file) => file.sha256?.length === 64));
    assert.equal(
      first.source!.revision,
      "503e754207c94da6bb26850b4469f367c9ea3582",
    );
    await downloads.get(first.id).cancel();
    assert.equal(new Voice(db, downloads).status().state, "missing");
    assert.equal((await voice.download()).id, first.id);
    const record = downloads.record(first.id);
    record.status = "completed";
    downloads.save(record, "completed");
    const reopened = new Voice(db, downloads);
    assert.equal(reopened.status().state, "missing");
    assert.throws(() => reopened.assets(), /Install the voice/);
    assert.notEqual((await reopened.download()).id, first.id);
  } finally {
    await downloads.close();
    db.close();
    await rm(directory, { recursive: true, force: true });
  }
});
