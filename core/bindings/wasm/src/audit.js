// How far a model can be trusted: intervals, class sets and robustness. Core calculates them.
import { ask, call, fullPath, onPage, warned } from './core.js';
import { asDataset, datasetText, matrix, targetRows, namesOf, check_options, predictedRows } from './dataset.js';
import { answered, exactJson, list, object, optional, textOf, tokens } from './json.js';
import { isModelFile, source } from './model.js';
import { saveRecord, loadRecord } from './workspace.js';

const some = (values) => (values === undefined || values === null ? undefined : list(values));

const calibrationOptions = ({ coverages, multi_target_policy, small_sample_policy, unit, group_by, training_unit_ids, training_ids, classes }) => object({
  coverages: some(coverages), multi_target_policy: optional(multi_target_policy), small_sample_policy: optional(small_sample_policy), unit: optional(unit),
  group_by: some(group_by), training_unit_ids: some(training_unit_ids), training_ids: some(training_ids), classes: some(classes),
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
async function onDataset(command, value, data, request, archive) {
  if (archive !== undefined && !isModelFile(value)) throw new TypeError('Write the model to a .n4a file with export, and give this file as the model');
  const members = { dataset: await datasetText(data), ...request };
  if (typeof value === 'function' || typeof value?.predict === 'function')
    return onPredictor(command, typeof value === 'function' ? value : value.predict.bind(value), members);
  if (isModelFile(value) && (archive !== undefined || command === 'robustness')) return onFile(command, members, value, archive);
  const { kind, model, archive: file } = await source(value);
  if (kind === 'fit') return onFile(command, members, file);
  if (kind !== 'run' && kind !== 'runs') throw new TypeError('This needs the model of a run');
  return warned(await call(command, { model, ...members }));
}

/** Intervals or class sets for the predictions of a model, from rows with targets that it never saw. For the
 * model of a `.n4a` file, `archive` is the path of a new file with the calibration, or true to answer its bytes. */
export async function calibrate(model, data, options) {
  const { selector, archive, ...how } = check_options(options, ['coverages', 'unit', 'group_by', 'multi_target_policy', 'small_sample_policy', 'training_unit_ids', 'training_ids', 'selector', 'archive']);
  const rows = await asDataset(data);
  return onDataset('calibrate', model, rows, { selector: optional(selector), options: calibrationOptions(how), repetition: rows.beside.repetition }, archive);
}

/** The same from predictions that you made yourself. `model` and `archive` copy the `.n4a` file of the model with its
 * calibration, as in `calibrate`. */
export async function calibrate_predictions(y_true, y_pred, sample_ids, options) {
  const o = check_options(options, ['coverages', 'multi_target_policy', 'small_sample_policy', 'unit', 'unit_ids', 'group_by', 'groups', 'classes', 'origin_ids', 'augmented',
    'training_ids', 'training_unit_ids', 'row_identity', 'model', 'archive']);
  if (o.model === undefined ? o.archive !== undefined : !isModelFile(o.model)) throw new TypeError('`model` is the .n4a file of the model, its path or its bytes, and `archive` needs it');
  return onFile('calibrate_predictions', {
    rows: predictedRows(y_pred, sample_ids, y_true, o), options: calibrationOptions(o),
  }, o.model, o.archive);
}

/** Apply a calibration, or the one of a `.n4a` file, to new predictions. With `y_true`, its coverage. `row_identity` is the
 * `row_identity` of the prediction: it tells rows without names from the calibration rows.
 * `given_ids` are names supplied after the prediction. */
export async function apply_calibration(calibration, y_pred, sample_ids, options) {
  return apply(calibration, y_pred, sample_ids, check_options(options, ['y_true', 'unit_ids', 'groups', 'origin_ids', 'row_identity', 'given_ids']));
}

async function apply(calibration, values, ids, options, view, calibration_columns) {
  const stored = isModelFile(calibration);
  const given_ids = options.given_ids && list(namesOf(options.given_ids, 'sample_ids'));
  return warned(await call('apply_calibration', { view: optional(view), given_ids, rows: predictedRows(values, ids, options.y_true, options),
    calibration_columns: optional(calibration_columns), calibration: stored ? undefined : textOf(calibration) }, { archive: stored ? calibration : undefined }));
}

/** Predictions, of `predict` or of your own, with their `intervals`: one item for each coverage and target. */
export async function predict_calibrated(calibration, prediction, options) {
  const { sample_ids, unit_ids, groups } = check_options(options, ['sample_ids', 'unit_ids', 'groups']);
  const found = prediction.y_pred === undefined ? { y_pred: prediction } : prediction;
  const { intervals, calibration_json, ...fields } = await apply(calibration, found.y_pred, found.sample_ids,
    { given_ids: sample_ids, unit_ids, groups, target_names: found.unnamed_targets ? undefined : found.target_names, row_identity: found.row_identity }, 'intervals');
  return { ...found, ...fields, calibration: answered(calibration_json),
    intervals: intervals.map(band => ({ ...band, lower: band.lower.map(Number), upper: band.upper.map(Number) })) };
}

/** Coverage and width of the intervals of `predict_calibrated`, against the targets `y_true`. */
export async function conformal_metrics(prediction, y_true, options) {
  const { sample_ids, unit_ids, groups } = check_options(options, ['sample_ids', 'unit_ids', 'groups']);
  if (!prediction.calibration) throw new TypeError('This prediction has no calibration: use the result of predict_calibrated');
  const applied = await apply(prediction.calibration, prediction.y_pred, prediction.sample_ids,
    { given_ids: sample_ids, y_true, unit_ids, groups, target_names: prediction.unnamed_targets ? undefined : prediction.target_names, row_identity: prediction.row_identity }, 'metrics', prediction.calibration_columns);
  return applied.results;
}

// `calibration` is a result of `calibrate`, or its arguments: `{ data, ...options }`.
async function audited({ mode = 'clean_frozen', selector, slice_by = [], training_ids, calibration }) {
  const { data, selector: part, ...how } = calibration?.data === undefined ? {} : calibration;
  const rows = data && await asDataset(data);
  return {
    mode: optional(mode), selector: optional(selector), slice_by: list(slice_by), training_ids: some(training_ids),
    calibration: rows && object({ dataset: rows.record, repetition: rows.beside.repetition, selector: optional(part), options: calibrationOptions(how) }),
    calibrated: calibration && !data ? textOf(calibration) : undefined,
  };
}

const AUDIT = ['mode', 'selector', 'slice_by', 'training_ids', 'calibration'];
const scenarioList = (scenarios) => (typeof scenarios === 'string' ? scenarios : exactJson([scenarios].flat(), true));

/** The errors of a model on `data`, as it is and after each change of its spectra. `mode` is `clean_frozen`, or
 * one that fits the model again on `training`. */
export async function robustness(model, data, scenarios = [], options) {
  const { training, sources, operands, random_state = 0, ...how } = check_options(options, [...AUDIT, 'training', 'sources', 'operands', 'random_state']);
  return onDataset('robustness', model, data, {
    ...await audited(how), random_state: optional(random_state), scenarios: scenarioList(scenarios), sources: some(sources), operands: optional(operands),
    training: training && await datasetText(training),
  });
}

// The function stays in the caller, including on a page. Core prepares each batch in row order.
async function onPredictor(command, predict, members) {
  const answers = [];
  let callback = '0';
  for (;;) {
    const reply = await call(command, { ...members, callback });
    if (!reply.predict) return warned(reply);
    for (const { x, sample_ids, groups, metadata, numbered_rows } of reply.predict) {
      const answer = await predict(x, { sample_ids, groups, metadata: metadata ?? {}, numbered_rows });
      const result = Array.isArray(answer) || ArrayBuffer.isView(answer) || answer.data || answer.values === undefined ? { values: answer } : answer;
      answers.push(points({ sample_ids, ...result }));
    }
    callback = reply.next === undefined ? `[${answers}]` : exactJson(reply.next);
  }
}

const points = ({ sample_ids: ids, values, classes, labels }) => {
  const { rows, columns } = targetRows(values, 'values');
  return object({ sample_ids: list(namesOf(ids, 'sample_ids')), values: exactJson(matrix(rows, 'values')), prediction_names: optional(columns), classes: some(classes), labels: some(labels) });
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
