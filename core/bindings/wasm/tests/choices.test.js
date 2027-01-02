import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import * as n4a from '../src/index.js';

const file = new URL('../../../conformance/functions/choices.json', import.meta.url);
const skip = !process.env.NIRS4ALL_CORE_CLI && 'needs NIRS4ALL_CORE_CLI';

test('AOM chooses the first derivative for the slope', { skip }, async () => {
  const { X, y, model, operator_names, operator_scores, selected_operator_index } = JSON.parse(readFileSync(file));
  const run = await n4a.run([{ model }], { X, y }, { save_artifacts: false });
  const choices = [...await run.choices], entry = (name) => choices.filter((row) => row.entry === name).map(({ value }) => value);
  assert.equal(new Set(choices.map(({ method }) => method)).size, 1);
  assert.equal(entry('operator_names')[0], `[${operator_names.join(', ')}]`);
  assert.equal(Number(entry('selected_operator_index')[0]), selected_operator_index);
  const scores = JSON.parse(entry('operator_scores')[0]).flat();
  operator_scores.forEach(([score], i) => assert.ok(Math.abs(scores[i] - score) < 1e-10));
});
