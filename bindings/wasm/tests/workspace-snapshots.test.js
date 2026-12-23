import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { openWorkspace } from '../src/workspace.js';
import { FIXTURES as fixtures, digest, stored } from './native-results.mjs';

// The native import runs the same cases: native_workspace/snapshot.rs.
const { archive, cases } = JSON.parse(readFileSync(new URL('cases.json', fixtures)));

function parent(index, pointer) {
  const keys = pointer.split('/').slice(1).map((key) => key.replaceAll('~1', '/').replaceAll('~0', '~')), last = keys.pop();
  return [keys.reduce((value, key) => value[key], index), last];
}

function apply(original, change) {
  let members = new Map(original), text = members.get('workspace.json').toString();
  members.delete('workspace.json');
  if (change.rewrite) {
    // One character for each byte, since a member may be a Parquet file.
    const [path, from, to] = change.rewrite, before = members.get(path).toString('latin1');
    assert.ok(before.includes(from), path);
    const bytes = Buffer.from(before.replaceAll(from, to), 'latin1'), sha256 = digest(bytes);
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

test('runs of another version are named and the other runs stay readable', async (t) => {
  const { mock } = t, warn = mock.method(console, 'warn', () => {});
  const later = (index, run) => { index.catalog.runs.push({ ...run, run_id: 'run:later', profile: 'nirs4all.experiment.v3' }); };
  const member = (index, run) => { index.catalog.runs.push({ ...run, run_id: 'run:later', members: { ...run.members, 'charts.json': { sha256: 'x' } } }); };
  for (const [change, name] of [[later, 'nirs4all.experiment.v3'], [member, 'charts.json']]) {
    const members = stored(readFileSync(new URL(archive, fixtures)));
    const index = JSON.parse(members.get('workspace.json'));
    members.delete('workspace.json');
    change(index, index.catalog.runs[0]);
    const workspace = await openWorkspace(Buffer.from(JSON.stringify(index)), Object.fromEntries(members));
    assert.deepEqual(workspace.runs().map((run) => run.runId), ['run:snapshot']);
    assert.ok(workspace.predictions('run:snapshot').length);
    assert.throws(() => workspace.resolve('run:later'), new RegExp(name));
    assert.match(warn.mock.calls.at(-1).arguments[0], new RegExp(`another version.*run:later \\(${name}\\)`));
  }
});
