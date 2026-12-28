// Encode the tokenizer's compatibility decomposition, accent stripping and
// lowercase mapping using Node's Unicode database. The host needs no ICU DLL.
import { writeFileSync } from 'node:fs';

const entries = [];
for (let code = 0; code <= 0x10ffff; code++) {
  const original = String.fromCodePoint(code);
  const folded = original
    .normalize('NFKD')
    .replace(/\p{Mn}/gu, '')
    .toLowerCase();
  if (folded === original) continue;
  const bytes = Buffer.from(folded).toString('hex').replace(/../g, '\\x$&');
  entries.push(`{${code}, "${bytes}"},`);
}
writeFileSync(process.argv[2], entries.join('\n') + '\n');
