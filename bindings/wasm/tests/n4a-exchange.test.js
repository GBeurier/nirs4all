// One battery case per node family crosses the hosts as a .n4a file, in both directions.
//
// Set NIRS4ALL_NODE_BATTERY, NIRS4ALL_CORE_CLI and N4M_LIBRARY_PATH to run it. The native CLI
// and this package must come from the same Core sources and Methods version.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { predictN4aNative, produceN4aNative } from '../src/index.js';
import { invoke } from '../src/native-cli.js';
import { byId, pack, pipelineCase, read, record } from './node-battery-cases.mjs';
import { batteryRuntime } from './node-battery-runtime.mjs';

const library = process.env.N4M_LIBRARY_PATH;
const skip = !(pack && library && process.env.NIRS4ALL_CORE_CLI) && 'the battery, the native CLI and the Methods library are required';
// The limits of tests/n4a_wasm_exchange.rs: one saved state read by two hosts, and two fits.
const REPLAY = 1e-12, REFIT = 1e-9;

/** The first case of each family that a .n4a archive can hold: one record, one output per target. */
function familyCases() {
  const { nodes, downstream } = read('nodes.v0.json'), families = new Map();
  for (const node of nodes) {
    const family = node.id.split('.').slice(0, -1).slice(0, 2).join('.');
    for (const item of node.cases) {
      if (families.has(family) || item.direct.outcome === 'refused') continue;
      const { recipe, options } = pipelineCase(node, item, downstream.regression);
      if (Object.keys(options).length === 0) families.set(family, { item, recipe });
    }
  }
  return [...families];
}

function largestDifference(left, right) {
  assert.deepEqual(Object.keys(left).sort(), Object.keys(right).sort());
  return Math.max(...Object.keys(left).flatMap((id) => {
    assert.equal(left[id].length, right[id].length, id);
    return left[id].map((value, j) => Math.abs(value - right[id][j]) / Math.max(1, Math.abs(right[id][j])));
  }));
}

test('Node and the native host read the archives of each other', { skip }, async (t) => {
  const runtime = await batteryRuntime(), directory = await mkdtemp(join(tmpdir(), 'n4a-exchange-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
  const native = { methods_library: library, methods_library_sha256: sha256(await readFile(library)), source_id: 'spectra' };
  const nodePredict = async (bytes, query) => {
    const { replay } = await predictN4aNative(bytes, { ...runtime, record: query, entrypoint: 'predict-external', sourceId: 'spectra' });
    const [block] = replay.outputs[0].predictions;
    return byId(block.sample_ids, block.values);
  };
  const nativePredict = async (path, query) => {
    const { sample_ids: ids, values } = JSON.parse(await invoke('n4a-predict', query, {}, { ...native, archive: path,
      expected_archive_sha256: sha256(await readFile(path)), entrypoint: 'predict-external', partition: 'predict',
      request_id: 'req:exchange', run_id: 'run:exchange' }));
    return byId(ids, values);
  };
  const largest = { replay: 0, refit: 0 };
  for (const [family, { item, recipe }] of familyCases()) {
    await t.test(`${family}: ${item.id}`, async () => {
      const name = join(directory, family), train = JSON.stringify(record(item, 'train')), query = JSON.stringify(record(item, 'test'));
      const queryBytes = new TextEncoder().encode(query);
      const { archiveBytes } = await produceN4aNative(new TextEncoder().encode(train), { ...runtime, recipe, sourceId: 'spectra' });
      await writeFile(`${name}.node.n4a`, archiveBytes);
      await writeFile(`${name}.recipe.json`, JSON.stringify(recipe));
      await invoke('n4a-produce', train, {}, { ...native, recipe: `${name}.recipe.json`, run_id: 'run:exchange:produce',
        container_id: 'exchange', archive: `${name}.native.n4a`, embed_training_record: true });
      const nativeBytes = new Uint8Array(await readFile(`${name}.native.n4a`));
      const answers = { node: [await nodePredict(archiveBytes, queryBytes), await nativePredict(`${name}.node.n4a`, query)],
        native: [await nativePredict(`${name}.native.n4a`, query), await nodePredict(nativeBytes, queryBytes)] };
      for (const [writer, [own, other]] of Object.entries(answers)) {
        const difference = largestDifference(own, other);
        largest.replay = Math.max(largest.replay, difference);
        assert.ok(difference <= REPLAY, `the archive written by ${writer} differs by ${difference} in the other host`);
      }
      const difference = largestDifference(answers.node[0], answers.native[0]);
      largest.refit = Math.max(largest.refit, difference);
      assert.ok(difference <= REFIT, `the two fits differ by ${difference}`);
    });
  }
  t.diagnostic(JSON.stringify(largest));
});
