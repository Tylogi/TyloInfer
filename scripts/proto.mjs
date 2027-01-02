import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { format, resolveConfig } from 'prettier';

const check = process.argv.includes('--check');
const output = check ? mkdtempSync(join(tmpdir(), 'tyloinfer-proto-')) : '.';
const contracts = 'app/shared/contracts/generated';
const rpc = 'app/shared/inference/rpc/generated';
const config = await resolveConfig('package.json');

// ts-proto emits lint overrides, TS namespaces and untyped enum reads even in binary-only mode.
function normalize(source, typesOnly) {
  const code = source
    .replace(/^\/\* eslint-disable \*\/\n/m, '')
    .replace(/^export namespace \w+ \{\n(?: {2}export type .*\n)+\}\n/gm, '');
  if (typesOnly) return code;
  return code
    .replace(/^(import \{ [^}\n]*, )QsaMode(?= \} from "\.\/spec\.ts";$)/m, '$1type QsaMode')
    .replace(/^( +type ChannelCredentials,\n) +Client,$/m, '$1  type Client,')
    .replace(
      /^( +for \(const v of message\.\w+\) \{\n +(?:writer\.uint32\(\d+\)\.string|\w+\.encode)\()v!(?=[,)])/gm,
      '$1v',
    )
    .replace(/^( +\w+\.encode\(\{ )key: key as any, value(?= \}, writer\.)/gm, '$1key, value')
    .replace(/^( +message\.(\w+) = reader\.int32\(\)) as any;$/gm, '$1 as typeof message.$2;');
}

function emit(path, code) {
  if (!check) writeFileSync(path, code);
  else if (readFileSync(path, 'utf8') !== code)
    throw new Error('Run pnpm proto:gen to update ' + path);
}

try {
  const buf = fileURLToPath(import.meta.resolve('@bufbuild/buf/bin/buf'));
  execFileSync(
    process.execPath,
    [buf, 'generate', 'protocol', '--template', 'protocol/buf.gen.yaml', '--output', output],
    {
      env: {
        ...process.env,
        PATH: [resolve('node_modules/.bin'), process.env.PATH].join(delimiter),
      },
      stdio: 'inherit',
    },
  );
  const transport = JSON.parse(readFileSync('protocol/transport.json', 'utf8'));
  const banner = '// Generated from protocol/transport.json by scripts/proto.mjs. Do not edit.\n';
  let header = banner + '#pragma once\n\nnamespace tyloi::rpc {\n';
  let constants = banner;
  for (const [key, value] of Object.entries(transport)) {
    if (typeof value !== 'string' && !Number.isInteger(value))
      throw new TypeError(`Expected a string or integer for ${key} in protocol/transport.json`);
    const name = key.replace(/_([a-z])/g, (_, letter) => letter.toUpperCase());
    const literal = JSON.stringify(value);
    const declaration = typeof value === 'string' ? `char ${key}[]` : `int ${key}`;
    header += `inline constexpr ${declaration} = ${literal};\n`;
    constants += `export const ${name} = ${literal};\n`;
  }
  emit('csrc/transport/rpc/config.h', header + '} // namespace tyloi::rpc\n');
  writeFileSync(
    join(output, rpc, 'config.ts'),
    constants +
      `
    export const channelOptions = {
      'grpc.use_local_subchannel_pool': useLocalSubchannelPool,
      'grpc.initial_reconnect_backoff_ms': initialReconnectBackoffMs,
      'grpc.max_reconnect_backoff_ms': maxReconnectBackoffMs,
      'grpc.max_receive_message_length': messageLimitBytes,
      'grpc.max_send_message_length': messageLimitBytes,
      'grpc.keepalive_time_ms': keepaliveTimeMs,
      'grpc.keepalive_timeout_ms': keepaliveTimeoutMs,
      'grpc.keepalive_permit_without_calls': clientKeepalivePermitWithoutCalls,
      'grpc.http2.max_pings_without_data': http2MaxPingsWithoutData,
    } as const;
  `,
  );
  for (const root of [contracts, rpc]) {
    const generated = join(output, root);
    const files = readdirSync(generated).sort();
    if (check) assert.deepEqual(readdirSync(root).sort(), files, 'Stale files in ' + root);
    for (const name of files) {
      const path = join(root, name);
      const source = readFileSync(join(generated, name), 'utf8');
      const code = await format(normalize(source, root === contracts), {
        ...config,
        filepath: path,
      });
      emit(path, code);
    }
  }
} finally {
  if (check) rmSync(output, { recursive: true, force: true });
}
