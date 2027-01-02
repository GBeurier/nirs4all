import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import * as n4a from '../src/index.js';

const shared = (name) => fileURLToPath(new URL(`../../../conformance/functions/${name}`, import.meta.url));
const { X, y, new: rows, expected } = JSON.parse(readFileSync(shared('trained.json')));
const split = { split: { class: 'kfold', params: { n_splits: 3 } } };
const quiet = { save_artifacts: false, random_state: 1 };
const close = async (found, values) => {
  const predicted = await (await found).predicted;
  values.forEach((value, i) => assert.ok(Math.abs(predicted[i] - value) < 1e-9));
};

/** The file predicts, and takes the place of a model in a recipe, without a new fit. */
async function used(file, values, place) {
  await close(n4a.predict(file, rows), values);
  const run = await n4a.run([split, { model: file }], { X, y }, quiet);
  await close(n4a.predict(run, rows), values);
  // The exported file holds the model.
  await close(n4a.predict(await n4a.export(run, join(place, 'whole.n4a')), rows), values);
}

const needs = (name) => !process.env[name] && `needs ${name}`;

test('a recipe uses the model of a .n4a file as it is', { skip: needs('NIRS4ALL_CORE_CLI') }, async (t) => {
  const place = mkdtempSync(join(tmpdir(), 'trained-'));
  t.after(() => rmSync(place, { recursive: true }));
  const first = await n4a.run([{ model: n4a.operator('n4m:models.regularized.ridge', { alpha: 0.1 }) }], { X, y: y.map((value) => -value) }, quiet);
  const values = Array.from(await (await first.predict(rows)).predicted);
  await used(await n4a.export(first, join(place, 'first.n4a')), values, place);
});

test('a recipe uses an ONNX model as it is', { skip: needs('NIRS4ALL_CORE_CLI') || needs('ORT_DYLIB_PATH') }, async (t) => {
  const place = mkdtempSync(join(tmpdir(), 'trained-'));
  t.after(() => rmSync(place, { recursive: true }));
  await used(shared('trained.onnx'), expected, place);
});
