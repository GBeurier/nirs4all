// Direct call, pipeline and saved model agree for every Methods node.
//
// The nodes, cases, fixtures and declared refusals are data: the shared pack named by
// NIRS4ALL_NODE_BATTERY (its README defines the rule). Every comparison is exact unless
// hosts/node.json gives a tolerance and its cause. NIRS4ALL_NODE_BATTERY_CASES selects cases
// by regular expression; NIRS4ALL_NODE_BATTERY_REPORT writes the outcome of each case.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test, { after, before } from 'node:test';
import { fileURLToPath } from 'node:url';
import * as n4a from '../src/index.js';
import { batteryRuntime } from './node-battery-runtime.mjs';
import { differences, directCalls, fixture, pack, pipelineCase, read, record, reported } from './node-battery-cases.mjs';

const skip = !pack && 'NIRS4ALL_NODE_BATTERY is unset; no node ran';
const declaration = pack && read('nodes.v0.json'), host = pack && read('hosts', 'node.json');
const downstream = declaration?.downstream.regression;
const selected = new RegExp(process.env.NIRS4ALL_NODE_BATTERY_CASES ?? '.');
const cases = (declaration?.nodes ?? []).flatMap((node) => node.cases.map((item) => ({ node, item })))
  .filter(({ item }) => selected.test(item.id));
const toleranceOf = (item) => host.tolerances[item.id] ?? host.tolerances[`role:${item.role}`];
const outcomes = new Map();
let runtime, direct, directory;
const trained = async (record, recipe, { operands, prediction_names } = {}) => n4a.run(recipe, await n4a.dataset(record, undefined, { operands }), { prediction_names });

before(async () => {
  if (skip) return;
  runtime = await batteryRuntime();
  n4a.use_wasm({ methods: runtime.methods });
  direct = directCalls(runtime.methods, downstream);
  directory = mkdtempSync(join(tmpdir(), 'node-battery-'));
});
after(() => {
  if (skip) return;
  rmSync(directory, { recursive: true, force: true });
  if (process.env.NIRS4ALL_NODE_BATTERY_REPORT) {
    writeFileSync(process.env.NIRS4ALL_NODE_BATTERY_REPORT, JSON.stringify(Object.fromEntries(outcomes), null, 1));
  }
});

const message = (error) => String(error?.message ?? error);
const compare = (stage, actual, expected, tolerance) => {
  const found = differences(actual, expected, tolerance);
  return found.length === 0 ? null : { stage, message: `${found.length} rows differ: ${found[0]}` };
};

/** Run one case directly and in a pipeline, and save its model. Returns the first disagreement. */
async function runCase({ node, item }, prefix) {
  const refused = item.direct.outcome === 'refused', tolerance = toleranceOf(item);
  let expected;
  try {
    expected = direct(node, item);
  } catch (error) {
    if (!refused || !message(error).includes(item.direct.detail)) return { stage: 'direct', message: message(error) };
  }
  if (refused && expected) return { stage: 'direct', message: 'Methods accepted a declared refusal' };
  const { recipe, options } = pipelineCase(node, item, downstream), training = record(item, 'train');
  let model;
  try {
    model = await trained(training, recipe, options);
  } catch (error) {
    const same = refused && message(error).includes(item.direct.detail);
    return same ? { refused: true } : { stage: 'pipeline', message: message(error) };
  }
  if (refused) return { stage: 'pipeline', message: 'the pipeline accepted what Methods refuses' };
  const { oof, folds } = reported(model);
  if (folds) {
    try { assert.deepEqual(folds, expected.folds); } catch { return { stage: 'pipeline', message: 'the folds differ from the direct folds' }; }
  }
  const failure = compare('pipeline', oof, expected.oof, tolerance);
  writeFileSync(`${prefix}.test.json`, JSON.stringify(record(item, 'test')));
  if (model.blocks) writeFileSync(`${prefix}.fitted.json`, JSON.stringify(model.blocks.at(-1).fitted));
  else writeFileSync(`${prefix}.pipeline.json`, n4a.native_json(model));
  let archive;
  try {
    const { archive_bytes } = await n4a.produce_n4a_native(new TextEncoder().encode(JSON.stringify(training)),
      { ...runtime, recipe, source_id: 'spectra', prediction_names: options.prediction_names });
    writeFileSync(`${prefix}.n4a`, archive_bytes);
  } catch (error) { archive = message(error); }
  return { ...failure, expected, prefix, archive };
}

function comparesSaved({ expected, prefix, ...outcome }, tolerance) {
  if (!expected || !prefix || !existsSync(`${prefix}.replayed.json`)) return outcome;
  const { pipeline, archive } = JSON.parse(readFileSync(`${prefix}.replayed.json`, 'utf8'));
  const failures = [pipeline, archive].filter(Boolean).map(({ values, error }) =>
    (error ? { stage: 'replay', message: error } : compare('replay', values, expected.test, tolerance)));
  return { ...failures.find(Boolean), ...outcome, replayedArchive: archive !== undefined && !failures.at(-1) };
}

test('each node gives the same predictions directly, in a pipeline and from its saved model', { skip }, async (t) => {
  let index = 0;
  for (const entry of cases) outcomes.set(entry.item.id, await runCase(entry, join(directory, `case${index++}`)));
  const child = spawnSync(process.execPath, [fileURLToPath(new URL('node-battery-replay.mjs', import.meta.url)), directory], { encoding: 'utf8' });
  assert.equal(child.status, 0, child.stderr);

  const counts = { exact: 0, tolerance: 0, 'refused by Methods': 0, scope: 0, defect: 0, 'saved as .n4a': 0 }, problems = [];
  const refusedArchives = new Map();
  for (const { item } of cases) {
    const outcome = comparesSaved(outcomes.get(item.id), toleranceOf(item)), entry = host.refusals[item.id];
    outcomes.set(item.id, outcome);
    if (entry) {
      if (outcome.stage === entry.stage && outcome.message.includes(entry.message)) counts[entry.kind] += 1;
      else problems.push(`${item.id}: the declared refusal was not observed (${outcome.stage ?? 'passes'}: ${outcome.message ?? ''})`);
    } else if (outcome.stage) problems.push(`${item.id}: ${outcome.stage}: ${outcome.message}`);
    else counts[outcome.refused ? 'refused by Methods' : toleranceOf(item) ? 'tolerance' : 'exact'] += 1;
    if (outcome.replayedArchive) counts['saved as .n4a'] += 1;
    else if (typeof outcome.archive === 'string') {
      const reason = host.archive_refusals.find((refusal) => outcome.archive.includes(refusal.message));
      if (reason) refusedArchives.set(reason, (refusedArchives.get(reason) ?? 0) + 1);
      else problems.push(`${item.id}: export: ${outcome.archive}`);
    }
  }
  if (cases.length === declaration.counts.cases) {
    for (const refusal of host.archive_refusals) {
      const found = refusedArchives.get(refusal) ?? 0;
      if (found !== refusal.cases) problems.push(`${found} archives refused with "${refusal.message}", ${refusal.cases} declared`);
    }
  }
  t.diagnostic(JSON.stringify(counts));
  assert.equal(problems.length, 0, `${problems.length} of ${cases.length} cases:\n${problems.join('\n')}`);
});

test('Methods names the missing input or parameter of each node', { skip }, () => {
  const problems = [];
  for (const node of declaration.nodes) {
    const item = node.cases.find(({ id }) => selected.test(id));
    if (!item) continue;
    for (const refusal of node.refusals) {
      const inputs = { ...item.inputs }, parameters = { ...item.parameters };
      delete inputs[refusal.without_input]; delete parameters[refusal.without_parameter];
      let text = 'accepted';
      try { direct(node, { ...item, inputs, parameters }); } catch (error) { text = message(error); }
      if (!text.includes(refusal.detail)) problems.push(`${node.id}: expected "${refusal.detail}", got "${text}"`);
    }
  }
  assert.equal(problems.length, 0, problems.join('\n'));
});

test('the comparison detects a leak, shuffled rows, another parameter and another state', { skip }, async () => {
  const node = declaration.nodes.find(({ id }) => id === 'models.pls.pls_regression'), [item] = node.cases;
  const expected = direct(node, item), { recipe } = pipelineCase(node, item, downstream);
  const model = await trained(record(item, 'train'), recipe);
  const { oof } = reported(model), all = fixture(item.fixture).train.length;
  assert.deepEqual(differences(oof, expected.oof), []);
  assert.equal(differences(oof, direct(node, item, { leak: true }).oof).length, all);
  const values = Object.values(oof), shifted = Object.keys(oof).map((id, i) => [id, values[(i + 1) % all]]);
  assert.equal(differences(Object.fromEntries(shifted), expected.oof).length, all);
  const other = direct(node, item, { change: { n_components: 1 } });
  assert.equal(differences(oof, other.oof).length, all);
  const [block] = (await n4a.predict(model, record(item, 'test'))).outputs[0].predictions;
  const replay = Object.fromEntries(block.sample_ids.map((id, i) => [id, block.values[i]]));
  assert.deepEqual(differences(replay, expected.test), []);
  assert.equal(differences(replay, other.test).length, Object.keys(replay).length);
});
