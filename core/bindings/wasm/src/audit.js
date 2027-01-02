// How far a model can be trusted: intervals, class sets and robustness. Core calculates them.
import { ask, call, fullPath, onPage, warned } from './core.js';
import { asDataset, datasetText, matrix, targetRows, namesOf, check_options, predictedRows } from './dataset.js';
import { answered, exactJson, list, object, optional, textOf, tokens } from './json.js';
import { fittedOf, isModel, isModelFile } from './model.js';
import { of, Predictions } from './predictions.js';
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

// Ask about a model on a dataset with targets. A function of the user answers in this process.
async function onDataset(command, value, data, request, archive) {
  const members = { dataset: await datasetText(data), ...request }, isFunction = typeof value === 'function';
  if (isFunction || !isModel(value) && typeof value?.predict === 'function') {
    if (archive !== undefined) throw new TypeError('`archive` needs a model of nirs4all, and not a function');
    return onPredictor(command, isFunction ? value : value.predict.bind(value), members);
  }
  const fitted = await fittedOf(value);
  if (command !== 'calibrate') return warned(answered(await fitted.call(command, { request: members })));
  const { text, made } = await fitted.calibrate({ request: members }, archive === true ? { makes: true } : { path: archive });
  const answer = warned(answered(text));
  return made ?? answer;
}

/** Intervals or class sets for the predictions of a model, from rows with targets that it never saw. `archive` is the
 * path of a new `.n4a` file with the model and its calibration, or true to answer its bytes. */
export async function calibrate(model, data, options) {
  const { selector, archive, ...how } = check_options(options, ['coverages', 'unit', 'group_by', 'multi_target_policy', 'small_sample_policy', 'training_unit_ids', 'training_ids', 'selector', 'archive']);
  const rows = await asDataset(data);
  return onDataset('calibrate', model, rows, { selector: optional(selector), options: calibrationOptions(how), repetition: rows.beside.repetition }, archive);
}

// The columns of `Predictions`. Those that the user gives go before them.
async function columnsOf(y_pred, sample_ids, y_true, options) {
  if (!(y_pred instanceof Predictions)) return [y_pred, sample_ids, y_true, options];
  const [values, ids, measured, metadata] = await Promise.all([y_pred.probabilities.then((found) => found ?? y_pred.predicted), y_pred.sample_ids, y_pred.measured, y_pred.metadata]);
  return [values, sample_ids ?? ids, y_true ?? measured, { ...options, unit_ids: options.unit_ids ?? metadata[options.unit], groups: options.groups ?? metadata }];
}

/** The same from predictions that you made yourself: `Predictions`, or arrays with their `sample_ids`. `model` and
 * `archive` copy the `.n4a` file of the model with its calibration, as in `calibrate`. */
export async function calibrate_predictions(y_true, y_pred, sample_ids, options) {
  const o = check_options(options, ['coverages', 'multi_target_policy', 'small_sample_policy', 'unit', 'unit_ids', 'group_by', 'groups', 'classes', 'origin_ids', 'augmented',
    'training_ids', 'training_unit_ids', 'row_identity', 'model', 'archive']);
  if (o.model === undefined ? o.archive !== undefined : !isModelFile(o.model)) throw new TypeError('`model` is the .n4a file of the model, its path or its bytes, and `archive` needs it');
  const [values, ids, measured, columns] = await columnsOf(y_pred, sample_ids, y_true, o);
  // Without `group_by`, Core takes the names of `groups`, and the metadata of predictions are no choice of the user.
  if (!o.groups && !o.group_by) delete columns.groups;
  return onFile('calibrate_predictions', { rows: predictedRows(values, ids, measured, columns), options: calibrationOptions(o) }, o.model, o.archive);
}

/** Apply a calibration, or the one of a `.n4a` file, to new predictions: `Predictions`, or arrays with their `sample_ids`.
 * With `y_true`, its coverage. `row_identity` tells rows without names from the calibration rows. `given_ids` are names
 * supplied after the prediction. */
export async function apply_calibration(calibration, y_pred, sample_ids, options) {
  const o = check_options(options, ['y_true', 'unit_ids', 'groups', 'origin_ids', 'row_identity', 'given_ids']);
  const unit = isModelFile(calibration) ? undefined : calibration.options?.unit;
  const [values, ids, measured, columns] = await columnsOf(y_pred, sample_ids, o.y_true, { ...o, unit });
  return apply(calibration, values, ids, { ...columns, y_true: measured });
}

async function apply(calibration, values, ids, options, view) {
  const stored = isModelFile(calibration);
  const given_ids = options.given_ids && list(namesOf(options.given_ids, 'sample_ids'));
  return warned(await call('apply_calibration', { view: optional(view), given_ids, rows: predictedRows(values, ids, options.y_true, options),
    calibration: stored ? undefined : textOf(calibration) }, { archive: stored ? calibration : undefined }));
}

/** The calibrations of the predictions that `predict_calibrated` gave. */
const applied = new WeakMap();

/** The same `Predictions` with their `intervals` or their `class_sets`. A `unit` and the columns of `group_by` are those
 * of their metadata. */
export async function predict_calibrated(calibration, prediction) {
  const given = await prediction.alone();
  const made = of(await given.calibrated(isModelFile(calibration) ? { file: calibration } : { text: textOf(calibration) }));
  applied.set(made, calibration);
  return made;
}

/** Coverage and width of the intervals of `predict_calibrated`, on the measured values of the predictions unless
 * others are given. */
export async function conformal_metrics(prediction, measured) {
  const calibration = applied.get(prediction);
  if (!calibration) throw new TypeError('These predictions have no calibration: use the result of predict_calibrated');
  const [values, ids, known, columns] = await columnsOf(prediction, undefined, measured, { unit: calibration.options?.unit });
  return (await apply(calibration, values, ids, { ...columns, y_true: known }, 'metrics')).results;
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
