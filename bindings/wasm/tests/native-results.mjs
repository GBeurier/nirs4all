import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { loadArchiveV2Native } from '../src/archive-v2.js';

export const FIXTURES = new URL('../../rust/nirs4all/tests/parity/fixtures/workspace_snapshot_v2/', import.meta.url);
export const RESULTS = ['results/manifest.json', 'results/score_set.json', 'results/predictions.parquet'];
export const digest = (bytes) => createHash('sha256').update(bytes).digest('hex');

/** Read a ZIP whose members are stored without compression. */
export function stored(bytes) {
  const members = new Map();
  let at = bytes.readUInt32LE(bytes.length - 6);
  for (let left = bytes.readUInt16LE(bytes.length - 12); left > 0; left--) {
    const size = bytes.readUInt32LE(at + 24), name = bytes.readUInt16LE(at + 28), local = bytes.readUInt32LE(at + 42);
    if (bytes.readUInt16LE(at + 10) !== 0) throw new Error('stored member expected');
    const start = local + 30 + bytes.readUInt16LE(local + 26) + bytes.readUInt16LE(local + 28);
    members.set(bytes.toString('utf8', at + 46, at + 46 + name), bytes.subarray(start, start + size));
    at += 46 + name + bytes.readUInt16LE(at + 30) + bytes.readUInt16LE(at + 32);
  }
  return members;
}

/** The members of the experiment in the shared snapshot, by experiment path. */
export function sharedExperiment() {
  const members = stored(readFileSync(new URL('project.n4w', FIXTURES)));
  const [run] = JSON.parse(members.get('workspace.json')).catalog.runs;
  return Object.fromEntries(Object.entries(run.members)
    .map(([name, { sha256 }]) => [name, new Uint8Array(members.get(`objects/${sha256}`))]));
}

/** What the DAG-ML reader gives for the three result files. */
export async function nativeResults(members) {
  const native = await loadArchiveV2Native();
  return JSON.parse(native.read_native_results_json(...RESULTS.map((name) => new Uint8Array(members[name]))));
}

/** Replace stored Parquet values by others of the same length, at their first place. */
export function rewriteParquet(bytes, from, to) {
  const plain = (values) => Buffer.concat(values.map((value) => {
    if (typeof value === 'string') {
      const text = Buffer.from(value), size = Buffer.alloc(4);
      size.writeUInt32LE(text.length);
      return Buffer.concat([size, text]);
    }
    const number = Buffer.alloc(8);
    if (typeof value === 'bigint') number.writeBigInt64LE(value); else number.writeDoubleLE(value);
    return number;
  }));
  const [before, after, changed] = [plain(from), plain(to), Buffer.from(bytes)], at = changed.indexOf(before);
  if (at < 0 || before.length !== after.length) throw new Error(`no stored value ${from}`);
  after.copy(changed, at);
  return new Uint8Array(changed);
}
