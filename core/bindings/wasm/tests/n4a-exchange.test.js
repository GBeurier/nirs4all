// One battery case per node family crosses the hosts as a .n4a file, in both directions.
//
// Set NIRS4ALL_NODE_BATTERY, NIRS4ALL_CORE_CLI and N4M_LIBRARY_PATH to run it. The program of Core
// and this package must come from the same Core sources and Methods version.
import assert from 'node:assert/strict';
import test from 'node:test';
import * as n4a from '../src/index.js';
import { byId, pack, pipelineCase, read, record } from './node-battery-cases.mjs';
import { batteryRuntime } from './node-battery-runtime.mjs';

const skip = !(pack && process.env.N4M_LIBRARY_PATH && process.env.NIRS4ALL_CORE_CLI) && 'the battery, the program of Core and the Methods library are required';
// One saved state read by two hosts, and two fits.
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

test('a page and the program of Core read the files of each other', { skip }, async (t) => {
  const { methods } = await batteryRuntime(), hosts = { page: { methods }, program: false }, largest = { replay: 0, refit: 0 };
  t.after(() => n4a.use_wasm(false));
  for (const [family, { item, recipe }] of familyCases()) {
    await t.test(`${family}: ${item.id}`, async () => {
      const files = {}, answers = { page: {}, program: {} };
      for (const [writer, settings] of Object.entries(hosts)) {
        n4a.use_wasm(settings);
        files[writer] = await n4a.export(await n4a.run(recipe, await n4a.dataset(record(item, 'train')), { save_artifacts: false }));
      }
      for (const [reader, settings] of Object.entries(hosts)) {
        n4a.use_wasm(settings);
        for (const writer of Object.keys(hosts)) {
          const [{ sample_ids, values }] = (await n4a.predict(files[writer], record(item, 'test'))).outputs[0].predictions;
          answers[writer][reader] = byId(sample_ids, values);
        }
      }
      for (const [writer, { page, program }] of Object.entries(answers)) {
        const difference = largestDifference(page, program);
        largest.replay = Math.max(largest.replay, difference);
        assert.ok(difference <= REPLAY, `the file written by the ${writer} differs by ${difference} in the other host`);
      }
      const difference = largestDifference(answers.page.page, answers.program.program);
      largest.refit = Math.max(largest.refit, difference);
      assert.ok(difference <= REFIT, `the two fits differ by ${difference}`);
    });
  }
  t.diagnostic(JSON.stringify(largest));
});
