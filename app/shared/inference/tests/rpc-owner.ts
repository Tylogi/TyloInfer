import assert from 'node:assert/strict';
import { HostRpcClient } from '../rpc/client.ts';
import { tinySpec } from './rpc-gguf.ts';

const [, , executable, model] = process.argv;
assert.ok(executable && model);
if (!process.send) throw new Error('Owner fixture requires IPC');
const client = new HostRpcClient();
await client.start(executable);
const events = await Array.fromAsync(client.loadInstance(tinySpec(model)));
assert.equal(events.at(-1)?.event?.$case, 'ready');
process.send(client.pid);
