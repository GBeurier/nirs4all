import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { openWorkspace } from '../src/workspace.js';

// The native import runs the same cases: native_workspace/snapshot.rs.
const fixtures = new URL('../../rust/nirs4all/tests/parity/fixtures/workspace_snapshot_v1/', import.meta.url);
const { archive, cases } = JSON.parse(readFileSync(new URL('cases.json', fixtures)));
const digest = (bytes) => createHash('sha256').update(bytes).digest('hex');

/** Read a ZIP whose members are stored without compression. */
function stored(bytes) {
  const members = new Map();
  let at = bytes.readUInt32LE(bytes.length - 6);
  for (let left = bytes.readUInt16LE(bytes.length - 12); left > 0; left--) {
    const size = bytes.readUInt32LE(at + 24), name = bytes.readUInt16LE(at + 28), local = bytes.readUInt32LE(at + 42);
    assert.equal(bytes.readUInt16LE(at + 10), 0, 'stored member');
    const start = local + 30 + bytes.readUInt16LE(local + 26) + bytes.readUInt16LE(local + 28);
    members.set(bytes.toString('utf8', at + 46, at + 46 + name), bytes.subarray(start, start + size));
    at += 46 + name + bytes.readUInt16LE(at + 30) + bytes.readUInt16LE(at + 32);
  }
  return members;
}

function parent(index, pointer) {
  const keys = pointer.split('/').slice(1).map((key) => key.replaceAll('~1', '/').replaceAll('~0', '~')), last = keys.pop();
  return [keys.reduce((value, key) => value[key], index), last];
}

function apply(original, change) {
  let members = new Map(original), text = members.get('workspace.json').toString();
  members.delete('workspace.json');
  if (change.rewrite) {
    const [path, from, to] = change.rewrite, before = members.get(path).toString();
    assert.ok(before.includes(from), path);
    const bytes = Buffer.from(before.replaceAll(from, to)), sha256 = digest(bytes);
    members.delete(path); members.set(`objects/${sha256}`, bytes);
    text = text.replaceAll(path.slice('objects/'.length), sha256);
  }
  const index = JSON.parse(text);
  for (const [pointer, value] of Object.entries(change.set ?? {})) { const [target, key] = parent(index, pointer); target[key] = value; }
  for (const pointer of change.unset ?? []) { const [target, key] = parent(index, pointer); assert.ok(key in target, pointer); delete target[key]; }
  if (change.repeat) { const [target, key] = parent(index, change.repeat); target[key].push(target[key][0]); }
  if (change.append) members.set(change.append, Buffer.concat([members.get(change.append), Buffer.from(' ')]));
  for (const path of change.remove ?? []) assert.ok(members.delete(path), path);
  for (const [path, value] of Object.entries(change.add ?? {})) members.set(path, Buffer.from(value));
  for (const [from, to] of Object.entries(change.rename ?? {})) { members.set(to, members.get(from)); members.delete(from); }
  if (change.reverse) members = new Map([...members].reverse());
  return [Buffer.from(JSON.stringify(index)), Object.fromEntries(members)];
}

/** Open a snapshot and read everything that it lists. */
async function readAll(indexBytes, members) {
  const workspace = await openWorkspace(indexBytes, members);
  for (const { runId } of workspace.runs()) { workspace.predictions(runId); workspace.compare(runId); }
  for (const { profile } of workspace.catalog.records ?? []) workspace.records(profile);
}

test('the shared snapshot cases are accepted or refused like the native import', async (t) => {
  const original = stored(readFileSync(new URL(archive, fixtures)));
  for (const { name, accept, change, needs } of cases) await t.test(name, async () => {
    const read = readAll(...apply(original, change));
    // This reader does not open the SQLite catalog, so it cannot see these changes.
    if (accept || needs === 'catalog') await read;
    else await assert.rejects(read);
  });
});
