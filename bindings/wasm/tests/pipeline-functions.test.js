// The functions on the result of a run, against the answers of the Python binding of Core on the
// same files: `conformance/functions`, whose `derive.py` writes them.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';
import * as core from 'nirs4all';
import { batteryRuntime } from './node-battery-runtime.mjs';

const read = async (name) => JSON.parse(await readFile(new URL(`../../../conformance/functions/${name}.json`, import.meta.url), 'utf8'));
const [cases, train, calibration, fresh, wide] = await Promise.all(['cases', 'train', 'calibration', 'new', 'wide'].map(read));
const wanted = cases.expected;
const X = fresh.dataset.sources[0].array.values, sampleIds = fresh.dataset.sample_ids;
const values = (prediction) => prediction.outputs[0].predictions[0].values.flat();
const rmse = (item) => item.metrics[0].metrics.rmse;
const close = (found, expected) => {
  const [a, b] = [[found].flat(Infinity), [expected].flat(Infinity)];
  assert.equal(a.length, b.length);
  a.forEach((value, i) => assert.ok(Math.abs(value - b[i]) <= 1e-9 * Math.max(1, Math.abs(b[i])), `${value} is not ${b[i]}`));
};
// The recipe has one step, which divides by the spread of each column of the training rows.
const scaled = () => {
  const partitions = train.dataset.partitions?.values;
  const rows = train.dataset.sources[0].array.values.filter((_, i) => !partitions || partitions[i] === 'train');
  const mean = (cells) => cells.reduce((sum, cell) => sum + cell, 0) / cells.length;
  return X.map((row) => row.map((cell, col) => {
    const column = rows.map((own) => own[col]), center = mean(column);
    return (cell - center) / Math.sqrt(mean(column.map((own) => (own - center) ** 2)));
  }));
};
const native = { skip: !process.env.NIRS4ALL_CORE_CLI || !process.env.N4M_LIBRARY_PATH };
const quiet = (t) => t.mock.method(console, 'warn', () => {}).mock;
let trained;
const runs = () => trained ??= core.runPipelines([{ dataset: train }], [cases.recipes.search, cases.recipes.failing]);
const bestModel = async () => core.pipelineModel(await runs(), (await core.pipelineResults(await runs()))[0]);
async function inFolder(body) {
  const folder = await mkdtemp(path.join(tmpdir(), 'nirs4all-functions-'));
  try { await body((name) => path.join(folder, name)); } finally { await rm(folder, { recursive: true, force: true }); }
}

test('the results of several recipes have their failures, parameters and notices', native, async (t) => {
  quiet(t);
  const all = await runs();
  const short = (failed) => failed.map(({ pipeline, dataset, error }) => ({ pipeline, dataset, error }));
  assert.deepEqual(short(all.failed), wanted.failed);
  assert.deepEqual(all.warnings, wanted.warnings);
  const notes = await core.pipelineResults(all, 'notes');
  assert.deepEqual([notes.warnings, notes.notices, short(notes.failed)], [wanted.warnings, wanted.notices, wanted.failed]);
  const rows = await core.pipelineResults(all);
  rows.forEach((row, i) => {
    for (const [name, value] of Object.entries(wanted.top[i])) if (name !== 'rank_score') assert.deepEqual(row[name], value);
    close(row.rank_score, wanted.top[i].rank_score);
    assert.equal(row.y_pred.length, row.sample_ids.length);
  });
  assert.equal((await core.pipelineResults(all, 'best')).final.variant_id, wanted.best_variant);
  const [picked] = await core.pipelineResults(all, 'query', { filters: { partition: 'val', fold_id: 'avg' }, arrays: false });
  assert.equal(picked.partition, 'val');
  assert.equal((await core.pipelineModel(all)).run.random_state.seed, wanted.seed);
  assert.equal((await core.pipelineModel(all, all.runIds[0])).outcome.selected_variant_id, wanted.best_variant);
});

test('a run gives the classes of its final model', native, async (t) => {
  quiet(t);
  assert.deepEqual(await core.pipelineResults(await runs(), 'classes'), []);
  const data = JSON.parse(await readFile(new URL('../../../conformance/scenarios/data/native_spectra_text_classes.json', import.meta.url), 'utf8'));
  const model = { class: 'n4m:models.classification.pls_logistic', params: { n_components: 1 } };
  const run = await core.pipelineModel(await core.runPipelines([{ dataset: data }], [{ schema: 'dag-ml.pipeline-dsl.v1', dsl: { id: 'classes', pipeline: [{ model }] } }]));
  const names = [...new Set(data.dataset.y.values)];
  assert.deepEqual((await core.pipelineResults(run, 'classes')).sort(), names.sort());
});

test('each final model predicts, and its record and its archive predict the same', native, async (t) => {
  quiet(t);
  const best = await bestModel(), second = await core.pipelineModel(await runs(), (await core.pipelineResults(await runs()))[1]);
  close(values(await best.predict(X, { sampleIds })), wanted.predict.best);
  close(values(await second.predict(fresh)), wanted.predict.second);
  await inFolder(async (file) => {
    const record = await core.NativePipeline.load(await readFile(await best.export(file('model.json')), 'utf8'));
    close(values(await record.predict(fresh)), wanted.predict.best);
    const archive = await best.export(file('model.n4a'));
    for (const given of [archive, new Uint8Array(await readFile(archive))]) {
      const loaded = await core.loadModel(given);
      assert.ok(loaded instanceof core.NativePipeline);
      close(values(await loaded.predict(fresh)), wanted.predict.best);
    }
    for (const model of [best, archive]) {
      const explained = await core.pipelineExplain(model, X, { sampleIds, explain: { method: 'linear' } });
      close(explained.attributions, wanted.explain);
    }
    await core.pipelineSave(best, file('saved'));
    assert.ok((await stat(file('saved/experiment.json'))).isFile());
  });
});

test('new rows go through the fitted steps', native, async (t) => {
  quiet(t);
  const best = await bestModel(), moved = await core.transfer(best, calibration);
  const [step] = await core.pipelineResults(best, 'steps');
  assert.deepEqual([step.name, step.kind], ['standard_scale', 'transform']);
  for (const [model, asked] of [[best], [best, 'standard_scale'], [best, step.node], [moved]]) {
    const { tables: [table] } = await core.pipelineTransform(model, X, { sampleIds, step: asked });
    close(table.values, scaled());
    assert.deepEqual(table.sample_ids, sampleIds);
  }
  await assert.rejects(core.pipelineTransform(best, X, { sampleIds, step: 'snv' }), /no step `snv`/);
});

test('a transfer keeps the fitted steps, and a model of one fit is read from its file', native, async (t) => {
  quiet(t);
  const best = await bestModel(), moved = await core.transfer(best, calibration);
  close(values(await moved.predict(fresh)), wanted.transfer);
  close(values(await (await moved.retrain(train)).predict(fresh)), wanted.retrain_fit);
  await inFolder(async (file) => {
    const other = await core.transfer(await best.export(file('model.n4a')), calibration, { newModel: cases.new_model });
    const stored = await core.loadModel(await other.export(file('fit.n4a')));
    assert.ok(stored instanceof core.FittedModel);
    close(values(await stored.predict(X, { sampleIds })), wanted.transfer_new_model);
    await writeFile(file('other.n4a'), 'another file');
    assert.equal(await core.loadModel(file('other.n4a')), null);
  });
  assert.equal(await core.trainedOn(best, train), true);
  assert.equal(await core.trainedOn(best, calibration), false);
  for (const known of [best, train]) assert.deepEqual(await core.trainingColumns(wide, known), wanted.columns_from_zero);
});

test('intervals and robustness have the numbers of Core', native, async (t) => {
  quiet(t);
  const best = await bestModel(), options = { coverages: wanted.calibrate.options.coverages, groupBy: wanted.calibrate.options.group_by };
  const made = await core.calibratePipeline(best, calibration, options);
  for (const [site, radius] of Object.entries(wanted.calibrate.radii)) close(made.calibrators[0][site].radii[0].value, radius);
  const bounds = ({ cells }) => cells.map(([{ lower, upper }]) => [lower, upper]);
  close(bounds((await core.predictIntervals(best, fresh, made)).results[0]), bounds(wanted.intervals));
  await inFolder(async (file) => {
    await core.calibratePipeline(await best.export(file('model.n4a')), calibration, { ...options, archive: file('calibrated.n4a') });
    close(bounds((await core.predictIntervals(file('calibrated.n4a'), fresh)).results[0]), bounds(wanted.intervals));
    await assert.rejects(core.calibratePipeline(best, calibration, { archive: file('calibrated.n4a') }), /with export/);
  });
  const { mode, slice_by: sliceBy } = wanted.robustness.options;
  const report = await core.pipelineRobustness(best, fresh, cases.scenarios, { mode, sliceBy });
  close(rmse(report.reference), wanted.robustness.reference);
  close(report.scenarios.map(rmse), wanted.robustness.scenarios);
  close(rmse(report.scenarios[0].slices[0]), wanted.robustness.slice);
  // The calibration is made on the way, and its options have the usual values.
  const covered = await core.pipelineRobustness(best, fresh, cases.scenarios, { calibration: { dataset: calibration, coverages: 0.8 } });
  assert.equal(covered.scenarios.length, 2);
  const changed = await core.changeSpectra([fresh, calibration], cases.scenarios[1]);
  close(changed.map(({ dataset }) => dataset.sources[0].array.values), wanted.changed);
  const alone = await core.robustnessReport(fresh, cases.outside, [{ ...cases.outside, scenario: cases.scenarios[0] }]);
  close(rmse(alone.reference), wanted.report.reference);
});

test('every digit of a matrix goes to Core and comes back', native, async () => {
  const digits = [1 / 3, 1 + 2 ** -52, 2 ** -60, Math.PI * 1e-300], given = structuredClone(fresh);
  given.dataset.sources[0].array.values = sampleIds.map(() => digits);
  const [back] = await core.changeSpectra([given], { kind: 'spectral_offset', severity: 0 });
  assert.deepEqual(back.dataset.sources[0].array.values, given.dataset.sources[0].array.values);
});

test('a run keeps its checkpoint and its workspace, whatever the number of workers', native, async (t) => {
  quiet(t);
  await inFolder(async (file) => {
    const options = { nJobs: 2, checkpoint: file('folds.jsonl'), workspace: file('ws') };
    await core.runPipeline(train, cases.recipes.search, options);
    const again = await core.runPipeline(train, cases.recipes.search, options);
    assert.match(again.run.notices.join(' '), /folds\.jsonl/);
    close((await core.pipelineResults(again))[0].rank_score, wanted.top[0].rank_score);
  });
});

test('a recipe gives its variants, and its language its words', native, async () => {
  assert.deepEqual((await core.expandRecipe(cases.expand)).variants.map(({ value }) => value), wanted.expanded);
  const told = await core.expandRecipe([{ model: 'ridge', alpha: { _or_: [1, 2] } }], { changes: true });
  assert.deepEqual([told.first, told.variants[1].changes], [['ridge(alpha=1)'], ['step 1 (ridge): alpha 2, was 1']]);
  const words = (await core.recipeKeywords()).map(({ name }) => name);
  for (const word of ['pipeline', '_or_', 'finetune_params']) assert.ok(words.includes(word));
});

test('the same functions run on a page, which refuses what needs a folder or a program', {
  skip: !(process.env.NIRS4ALL_METHODS_JS && process.env.NIRS4ALL_IO_JS) && 'the Methods and IO packages are required',
}, async (t) => {
  quiet(t);
  const page = await batteryRuntime();
  const all = await core.runPipelines([{ dataset: train }], [cases.recipes.search, cases.recipes.failing], page);
  assert.deepEqual(all.failed.map(({ pipeline, dataset }) => [pipeline, dataset]), [[1, 0]]);
  const rows = await core.pipelineResults(all);
  close(rows.map((row) => row.rank_score), wanted.top.map((row) => row.rank_score));
  assert.deepEqual(rows[0].params, wanted.top[0].params);
  assert.deepEqual((await core.pipelineResults(all, 'notes')).notices, wanted.notices);
  const best = await core.pipelineModel(all, rows[0]), archive = await best.toBytes();
  assert.ok(best instanceof core.BrowserNativePipeline);
  assert.equal(best.run.random_state.seed, wanted.seed);
  const loaded = await core.loadModel(archive, page);
  const other = structuredClone(fresh);
  other.dataset.partitions.values.fill('predict');
  other.dataset.y = null; other.dataset.target_names = [];
  if (other.dataset.target_mask) other.dataset.target_mask = null;
  for (const model of [best, loaded]) close(values(await model.predict(other, page)), wanted.predict.best);

  const moved = await core.transfer(best, calibration, page);
  close(values(await moved.predict(fresh)), wanted.transfer);
  const stored = await core.loadModel((await core.transfer(archive, calibration, { ...page, newModel: cases.new_model })).toBytes(), page);
  close(values(await stored.predict(X, { sampleIds })), wanted.transfer_new_model);
  close(values(await (await moved.retrain(train)).predict(fresh)), wanted.retrain_fit);
  assert.equal(await core.trainedOn(best, train), true);
  assert.deepEqual(await core.trainingColumns(wide, best), wanted.columns_from_zero);

  const made = await core.calibratePipeline(best, calibration, { ...page, coverages: 0.8, groupBy: 'site' });
  for (const [site, radius] of Object.entries(wanted.calibrate.radii)) close(made.calibrators[0][site].radii[0].value, radius);
  const level = (await core.predictIntervals(archive, fresh, made, page)).results[0];
  close(level.cells.map(([cell]) => cell.lower), wanted.intervals.cells.map(([cell]) => cell.lower));
  close((await core.pipelineTransform(best, X, { ...page, sampleIds })).tables[0].values, scaled());
  close((await core.pipelineTransform(archive, X, { ...page, sampleIds, step: 'standard_scale' })).tables[0].values, scaled());
  const { mode, slice_by: sliceBy } = wanted.robustness.options;
  const report = await core.pipelineRobustness(best, fresh, cases.scenarios, { ...page, mode, sliceBy });
  close(report.scenarios.map(rmse), wanted.robustness.scenarios);
  const changed = await core.changeSpectra([fresh, calibration], cases.scenarios[1], page);
  close(changed.map(({ dataset }) => dataset.sources[0].array.values), wanted.changed);
  assert.deepEqual((await core.expandRecipe(cases.expand, page)).variants.map(({ value }) => value), wanted.expanded);
  assert.ok((await core.recipeKeywords(page)).some(({ name }) => name === '_or_'));

  await assert.rejects(core.pipelineExplain(best, X, { ...page, sampleIds }), /a page does not explain the model of a recipe/);
  await assert.rejects(core.pipelineSave(best, 'saved'), /no folder/);
  await assert.rejects(core.loadModel('model.n4a', page), /from its bytes/);
  await assert.rejects(core.runPipelines([{ dataset: train }], [cases.recipes.search], { ...page, nJobs: 2 }), /nJobs/);
});
