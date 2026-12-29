import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import * as n4a from '../src/index.js';

const file = new URL('../../../conformance/functions/choices.json', import.meta.url);
const skip = !process.env.NIRS4ALL_CORE_CLI && 'needs NIRS4ALL_CORE_CLI';

test('AOM chooses the first derivative for the slope', { skip }, async () => {
  const { X, y, model, operator_names, operator_scores, selected_operator_index } = JSON.parse(readFileSync(file));
  const run = await n4a.run([{ model }], { X, y }, { save_artifacts: false });
  const rows = await n4a.results(run, 'choices');
  assert.equal(rows.length, 1);
  const { entries } = rows[0];
  assert.deepEqual(entries.operator_names, operator_names);
  assert.equal(entries.selected_operator_index, selected_operator_index);
  operator_scores.forEach(([score], i) => assert.ok(Math.abs(entries.operator_scores[i][0] - score) < 1e-10));
});
