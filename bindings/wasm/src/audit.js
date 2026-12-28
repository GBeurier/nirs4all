// How far a model can be trusted: intervals, class sets and robustness. Core calculates them.
import { ask, call, fullPath, onPage, warned } from './core.js';
import { asDataset, datasetText, matrix, namesOf, check_options, predictedRows } from './dataset.js';
import { answered, exactJson, list, object, optional, textOf, tokens } from './json.js';
import { isModelFile, source } from './model.js';
import { saveRecord, loadRecord } from './workspace.js';

const some = (values) => (values === undefined || values === null ? undefined : list(values));

const calibrationOptions = ({ coverages = 0.9, multi_target_policy = 'marginal', small_sample_policy = 'error', unit, group_by = [], training_unit_ids, training_ids, classes }) => object({
  coverages: list(coverages), multi_target_policy: optional(multi_target_policy), small_sample_policy: optional(small_sample_policy), unit: optional(unit),
  group_by: list(group_by), training_unit_ids: some(training_unit_ids), training_ids: some(training_ids), classes: some(classes),
});

// `made` asks for a copy of the file of the model with its calibration: a path, or true for its bytes.
async function onFile(command, request, archive, made) {
  if (made === true) {
    const { text, made: bytes } = await ask(command, request, { archive, makes: true });
    warned(answered(text));
    return bytes;
  }
  if (made !== undefined && onPage()) throw new TypeError('A page writes no file: `archive: true` answers the bytes of the new .n4a file');
  return warned(await call(command, request, { archive, flags: { destination: await fullPath(made) } }));
}

// Ask about the model of a run on a dataset with targets. A calibrated file is a copy of the file of the model.
async function onDataset(command, value, data, partition, request, archive) {
  if (archive !== undefined && !isModelFile(value)) throw new TypeError('Write the model to a .n4a file with export, and give this file as the model');
  const members = { dataset: await datasetText(data), partition: optional(partition), ...request };
  if (typeof value === 'function' || typeof value?.predict === 'function')
    return onPredictor(typeof value === 'function' ? value : value.predict.bind(value), members);
  if (isModelFile(value) && (archive !== undefined || command === 'robustness')) return onFile(command, members, value, archive);
  const { kind, model, archive: file } = await source(value);
  if (kind === 'fit') return onFile(command, members, file);
  if (kind !== 'run') throw new TypeError('This needs the model of a run');
  return warned(await call(command, { model, ...members }));
}

/** Intervals or class sets for the predictions of a model, from rows with targets that it never saw. For the
 * model of a `.n4a` file, `archive` is the path of a new file with the calibration, or true to answer its bytes. */
export async function calibrate(model, data, options) {
  const { partition, archive, ...how } = check_options(options, ['coverages', 'unit', 'group_by', 'multi_target_policy', 'small_sample_policy', 'training_unit_ids', 'training_ids', 'partition', 'archive']);
  const rows = await asDataset(data);
  return onDataset('calibrate', model, rows, partition, { options: calibrationOptions(how), repetition: rows.beside.repetition }, archive);
}

/** The same from predictions that you made yourself. `model` and `archive` copy the `.n4a` file of the model with its
 * calibration, as in `calibrate`. */
export async function calibrate_predictions(y_true, y_pred, sample_ids, options) {
  const o = check_options(options, ['coverages', 'multi_target_policy', 'small_sample_policy', 'unit', 'unit_ids', 'group_by', 'groups', 'classes', 'origin_ids', 'augmented',
    'training_ids', 'training_unit_ids', 'model', 'archive']);
  if (o.model === undefined ? o.archive !== undefined : !isModelFile(o.model)) throw new TypeError('`model` is the .n4a file of the model, its path or its bytes, and `archive` needs it');
  return onFile('calibrate_predictions', {
    rows: predictedRows(y_pred, sample_ids, y_true, Boolean(o.classes), o), options: calibrationOptions({ ...o, group_by: o.group_by ?? Object.keys(o.groups ?? {}) }),
  }, o.model, o.archive);
}

/** Apply a calibration, or the one of a `.n4a` file, to new predictions. With `y_true`, its coverage. `row_identity` is the
 * `row_identity` of the prediction: it tells rows without names from the calibration rows.
 * `given_ids` are names supplied after the prediction. */
export async function apply_calibration(calibration, y_pred, sample_ids, options) {
  const o = check_options(options, ['y_true', 'unit_ids', 'groups', 'origin_ids', 'row_identity', 'given_ids']), stored = isModelFile(calibration);
  const classes = stored ? Array.from(o.y_true ?? []).some((value) => typeof value === 'string') : Boolean(calibration.options?.classes?.length);
  if (!sample_ids && !o.given_ids) throw new TypeError('Give sample_ids, the names of the new samples');
  const given_ids = sample_ids && o.given_ids && list(namesOf(o.given_ids, 'sample_ids'));
  return call('apply_calibration', { given_ids, rows: predictedRows(y_pred, sample_ids ?? o.given_ids, o.y_true, classes, o), calibration: stored ? undefined : textOf(calibration) },
    { archive: stored ? calibration : undefined });
}

/** Predictions, of `predict` or of your own, with their `intervals`: one item for each coverage and target. */
export async function predict_calibrated(calibration, prediction, options) {
  const { sample_ids, unit_ids, groups } = check_options(options, ['sample_ids', 'unit_ids', 'groups']);
  const found = Array.isArray(prediction) || ArrayBuffer.isView(prediction) ? { y_pred: prediction } : { ...prediction };
  const applied = await apply_calibration(calibration, found.y_pred, found.sample_ids, { given_ids: sample_ids, unit_ids, groups, row_identity: found.row_identity });
  if (applied.classes?.length) throw new TypeError('This calibration gives sets of classes: use apply_calibration');
  // A bound that Core leaves out is infinite.
  found.intervals = applied.results.flatMap(({ coverage, columns: places, cells }) => places.map((target, at) => ({
    coverage, target, lower: cells.map((row) => row[at].lower ?? -Infinity), upper: cells.map((row) => row[at].upper ?? Infinity) })));
  return Object.assign(found, { calibration, sample_ids: applied.sample_ids, row_identity: applied.row_identity, unnamed_matrix: applied.unnamed_matrix });
}

/** Coverage and width of the intervals of `predict_calibrated`, against the targets `y_true`. */
export async function conformal_metrics(prediction, y_true, options) {
  const { sample_ids, unit_ids, groups } = check_options(options, ['sample_ids', 'unit_ids', 'groups']);
  if (!prediction.calibration) throw new TypeError('This prediction has no calibration: use the result of predict_calibrated');
  const applied = await apply_calibration(prediction.calibration, prediction.y_pred, prediction.sample_ids, { given_ids: sample_ids, y_true, unit_ids, groups, row_identity: prediction.row_identity });
  return applied.results.map(({ cells, ...result }) => result);
}

// `calibration` is a result of `calibrate`, or its arguments: `{ data, ...options }`.
async function audited({ mode = 'clean_frozen', partition, slice_by = [], training_ids, calibration }) {
  const { data, partition: part, ...how } = calibration?.data === undefined ? {} : calibration;
  const rows = data && await asDataset(data);
  return {
    mode: optional(mode), partition: optional(partition), slice_by: list(slice_by), training_ids: some(training_ids),
    calibration: rows && object({ dataset: rows.record, repetition: rows.beside.repetition, partition: optional(part), options: calibrationOptions(how) }),
    calibrated: calibration && !data ? textOf(calibration) : undefined,
  };
}

const AUDIT = ['mode', 'partition', 'slice_by', 'training_ids', 'calibration'];
const scenarioList = (scenarios) => (typeof scenarios === 'string' ? scenarios : exactJson([scenarios].flat(), true));

/** The errors of a model on `data`, as it is and after each change of its spectra. `mode` is `clean_frozen`, or
 * one that fits the model again on `training`. */
export async function robustness(model, data, scenarios = [], options) {
  const { training, sources, operands, partition, ...how } = check_options(options, [...AUDIT, 'training', 'sources', 'operands']);
  return onDataset('robustness', model, data, partition, {
    ...await audited(how), partition: optional(partition), scenarios: scenarioList(scenarios), sources: some(sources), operands: optional(operands),
    training: training && await datasetText(training),
  });
}

// The function stays in the caller, including on a page. Core prepares each batch in row order.
async function onPredictor(predict, { dataset, partition, options, repetition, scenarios, sources, training, operands, ...audit }) {
  if (training || operands || audit.mode === '"structural_refit"') throw new TypeError('structural_refit needs a model of a run');
  const held = audit.calibration && tokens(audit.calibration);
  async function one(scenario) {
    const both = held && (!scenario || audit.mode === '"matched_recalibration"');
    const datasets = both ? `[${dataset},${exactJson(held.dataset)}]` : `[${dataset}]`;
    const parts = [partition ?? 'null'];
    if (both) parts.push(exactJson(held.partition) ?? 'null');
    const rows = await call('change_spectra', { datasets, partitions: `[${parts}]`, scenario, sources });
    const results = [];
    for (const { x, sample_ids, groups, metadata, numbered_rows } of rows.datasets) {
      const answer = await predict(x, { sample_ids, groups, metadata: metadata ?? {}, numbered_rows });
      const result = Array.isArray(answer) || ArrayBuffer.isView(answer) || answer.data ? { values: answer } : answer;
      results.push(points({ ...result, sample_ids }));
    }
    return options ? results[0] : object({ scenario, points: results[0], calibration: results[1] });
  }
  const reference = await one();
  if (options) return warned(await call('calibrate', { dataset, options, repetition, points: reference }));
  const cases = [];
  for (const scenario of tokens(scenarios)) cases.push(await one(exactJson(scenario)));
  return warned(await call('robustness_report', { dataset, ...audit, reference, scenarios: `[${cases}]` }));
}

const points = ({ sample_ids: ids, values, classes, labels }) => {
  const rows = matrix(Array.isArray(values[0]) || ArrayBuffer.isView(values[0]) || values.data ? values : Array.from(values, (value) => [value]), 'values');
  return object({ sample_ids: list(namesOf(ids, 'sample_ids')), values: exactJson(rows), classes: some(classes), labels: some(labels) });
};
const caseText = ({ scenario, points: made, calibration }) => object({ scenario: optional(scenario), points: made && points(made), calibration: calibration && points(calibration) });

/** The same from predictions that you made yourself, before and after the changes of `change_spectra`. A case has
 * `points` and, with a calibration, `calibration`, both with `sample_ids`, `values` and the `classes` of
 * probabilities. Each scenario also has its `scenario`. */
export async function robustness_report(data, reference, scenarios, options) {
  return warned(await call('robustness_report', {
    dataset: await datasetText(data), reference: caseText(reference), scenarios: `[${scenarios.map(caseText)}]`, ...await audited(check_options(options, AUDIT)) }));
}

/** The rows of a report: one for each scenario and part. */
export const robustness_rows = async (report) => (await call('robustness_rows', textOf(report), { flags: { format: 'json' } })).rows;

/** The records of datasets after one change of their spectra. Give together those of one scenario: each row has its own draw. */
export async function change_spectra(datasets, scenario, options) {
  const { sources } = check_options(options, ['sources']), texts = await Promise.all([datasets].flat().map(datasetText));
  const { text } = await ask('change_spectra', { datasets: `[${texts}]`, scenario: optional(scenario), sources: some(sources) });
  return Promise.all(tokens(text).datasets.map((record) => exactJson(record)));
}

/** Keep a calibration or a report in a workspace, and read it again, in every language. */
export const save_workspace_calibrated_result = (workspace_path, calibration, { name, conformal_id, metadata } = {}) =>
  saveRecord(workspace_path, 'conformal', calibration, { name, id: conformal_id, metadata });
export const load_workspace_calibrated_result = (workspace_path, conformal_id) => loadRecord(workspace_path, 'conformal', conformal_id);
export const save_workspace_robustness_report = (workspace_path, report, { name, robustness_id, metadata } = {}) =>
  saveRecord(workspace_path, 'robustness', report, { name, id: robustness_id, metadata });
export const load_workspace_robustness_report = (workspace_path, robustness_id) => loadRecord(workspace_path, 'robustness', robustness_id);
