import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { main } from '../../main.ts';

const dir = mkdtempSync(join(tmpdir(), 'tylo-studio-http-'));
process.once('exit', () => rmSync(dir, { recursive: true, force: true }));
await main([
  '--data-dir',
  dir,
  '--host',
  '127.0.0.1',
  '--port',
  '5188',
  '--web',
  'app/web/dist',
  '--token-env',
  'TYLOINFER_SMOKE_TOKEN',
]);
