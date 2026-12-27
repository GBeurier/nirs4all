// How far a model can be trusted: intervals, class sets and robustness. Core calculates them.
import { ask, call, fullPath, onPage, warned } from './core.js';
import { asDataset, datasetText, matrix, namesOf, options, predictedRows } from './dataset.js';
import { answered, exactJson, list, object, optional, textOf, tokens } from './json.js';
import { isModelFile, source } from './model.js';
import { saveRecord, loadRecord } from './workspace.js';

const some = (values) => (values === undefined || values === null ? undefined : list(values));

const calibrationOptions = ({ coverages = 0.9, multiTargetPolicy = 'marginal', smallSamplePolicy = 'error', unit, groupBy = [], trainingUnitIds, trainingIds, classes }) => object({
  coverages: list(coverages), multi_target_policy: optional(multiTargetPolicy), small_sample_policy: optional(smallSamplePolicy), unit: optional(unit),
  group_by: list(groupBy), training_unit_ids: some(trainingUnitIds), training_ids: some(trainingIds), classes: some(classes),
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
  if (isModelFile(value) && (archive !== undefined || command === 'robustness-pipeline')) return onFile(command, members, value, archive);
  const { kind, model, archive: file } = await source(value);
  if (kind === 'fit') return onFile(command, members, file);
  if (kind !== 'run') throw new TypeError('This needs the model of a run');
  return warned(await call(command, { model, ...members }));
}

/** Intervals or class sets for the predictions of a model, from rows with targets that it never saw. For the
 * model of a `.n4a` file, `archive` is the path of a new file with the calibration, or true to answer its bytes. */
export async function calibrate(value, data, given) {
  const { partition, archive, ...how } = options(given, ['coverages', 'unit', 'groupBy', 'multiTargetPolicy', 'smallSamplePolicy', 'trainingUnitIds', 'trainingIds', 'partition', 'archive']);
  const rows = await asDataset(data);
  return onDataset('conformal-pipeline', value, rows, partition, { options: calibrationOptions(how), repetition: rows.beside.repetition }, archive);
}

/** The same from predictions that you made yourself. `model` and `archive` copy the `.n4a` file of the model with its
 * calibration, as in `calibrate`. */
export async function calibratePredictions(yTrue, yPred, sampleIds, given) {
  const o = options(given, ['coverages', 'multiTargetPolicy', 'smallSamplePolicy', 'unit', 'unitIds', 'groupBy', 'groups', 'classes', 'originIds', 'augmented',
    'trainingIds', 'trainingUnitIds', 'model', 'archive']);
  if (o.model === undefined ? o.archive !== undefined : !isModelFile(o.model)) throw new TypeError('`model` is the .n4a file of the model, its path or its bytes, and `archive` needs it');
  return onFile('conformal-predictions', {
    rows: predictedRows(yPred, sampleIds, yTrue, Boolean(o.classes), o), options: calibrationOptions({ ...o, groupBy: o.groupBy ?? Object.keys(o.groups ?? {}) }),
  }, o.model, o.archive);
}

/** Apply a calibration, or the one of a `.n4a` file, to new predictions. With `yTrue`, its coverage. `rowIdentity` is the
 * `row_identity` of the prediction: it tells rows without names from the calibration rows.
 * `givenIds` are names supplied after the prediction. */
export async function applyCalibration(calibration, yPred, sampleIds, given) {
  const o = options(given, ['yTrue', 'unitIds', 'groups', 'originIds', 'rowIdentity', 'givenIds']), stored = isModelFile(calibration);
  const classes = stored ? Array.from(o.yTrue ?? []).some((value) => typeof value === 'string') : Boolean(calibration.options?.classes?.length);
  if (!sampleIds && !o.givenIds) throw new TypeError('Give sampleIds, the names of the new samples');
  const given_ids = sampleIds && o.givenIds && list(namesOf(o.givenIds, 'sampleIds'));
  return call('conformal-predictions', { given_ids, rows: predictedRows(yPred, sampleIds ?? o.givenIds, o.yTrue, classes, o), calibration: stored ? undefined : textOf(calibration) },
    { archive: stored ? calibration : undefined });
}

/** Predictions, of `predict` or of your own, with their `intervals`: one item for each coverage and target. */
export async function predictCalibrated(calibration, prediction, given) {
  const { sampleIds, unitIds, groups } = options(given, ['sampleIds', 'unitIds', 'groups']);
  const found = Array.isArray(prediction) || ArrayBuffer.isView(prediction) ? { y_pred: prediction } : { ...prediction };
  const applied = await applyCalibration(calibration, found.y_pred, found.sample_ids, { givenIds: sampleIds, unitIds, groups, rowIdentity: found.row_identity });
  if (applied.classes?.length) throw new TypeError('This calibration gives sets of classes: use applyCalibration');
  // A bound that Core leaves out is infinite.
  found.intervals = applied.results.flatMap(({ coverage, columns: places, cells }) => places.map((target, at) => ({
    coverage, target, lower: cells.map((row) => row[at].lower ?? -Infinity), upper: cells.map((row) => row[at].upper ?? Infinity) })));
  return Object.assign(found, { calibration, sample_ids: applied.sample_ids, row_identity: applied.row_identity, unnamed_matrix: applied.unnamed_matrix });
}

/** Coverage and width of the intervals of `predictCalibrated`, against the targets `yTrue`. */
export async function conformalMetrics(prediction, yTrue, given) {
  const { sampleIds, unitIds, groups } = options(given, ['sampleIds', 'unitIds', 'groups']);
  if (!prediction.calibration) throw new TypeError('This prediction has no calibration: use the result of predictCalibrated');
  const applied = await applyCalibration(prediction.calibration, prediction.y_pred, prediction.sample_ids, { givenIds: sampleIds, yTrue, unitIds, groups, rowIdentity: prediction.row_identity });
  return applied.results.map(({ cells, ...result }) => result);
}

// `calibration` is a result of `calibrate`, or its arguments: `{ data, ...options }`.
async function audited({ mode = 'clean_frozen', partition, sliceBy = [], trainingIds, calibration }) {
  const { data, partition: part, ...how } = calibration?.data === undefined ? {} : calibration;
  const rows = data && await asDataset(data);
  return {
    mode: optional(mode), partition: optional(partition), slice_by: list(sliceBy), training_ids: some(trainingIds),
    calibration: rows && object({ dataset: rows.record, repetition: rows.beside.repetition, partition: optional(part), options: calibrationOptions(how) }),
    calibrated: calibration && !data ? textOf(calibration) : undefined,
  };
}

const AUDIT = ['mode', 'partition', 'sliceBy', 'trainingIds', 'calibration'];
const scenarioList = (scenarios) => (typeof scenarios === 'string' ? scenarios : exactJson([scenarios].flat(), true));

/** The errors of a model on `data`, as it is and after each change of its spectra. `mode` is `clean_frozen`, or
 * one that fits the model again on `training`. */
export async function robustness(value, data, scenarios, given) {
  const { training, sources, operands, partition, ...how } = options(given, [...AUDIT, 'training', 'sources', 'operands']);
  return onDataset('robustness-pipeline', value, data, partition, {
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
    const rows = await call('robustness-datasets', { datasets, partitions: `[${parts}]`, scenario, sources });
    const results = [];
    for (const { x, sample_ids: sampleIds, groups, metadata, numbered_rows: numberedRows } of rows.datasets) {
      const answer = await predict(x, { sampleIds, groups, metadata: metadata ?? {}, numberedRows });
      const result = Array.isArray(answer) || ArrayBuffer.isView(answer) || answer.data ? { values: answer } : answer;
      results.push(points({ ...result, sample_ids: sampleIds }));
    }
    return options ? results[0] : object({ scenario, points: results[0], calibration: results[1] });
  }
  const reference = await one();
  if (options) return warned(await call('conformal-pipeline', { dataset, options, repetition, points: reference }));
  const cases = [];
  for (const scenario of tokens(scenarios)) cases.push(await one(exactJson(scenario)));
  return warned(await call('robustness-predictions', { dataset, ...audit, reference, scenarios: `[${cases}]` }));
}

const points = ({ sample_ids: ids, values, classes, labels }) => {
  const rows = matrix(Array.isArray(values[0]) || ArrayBuffer.isView(values[0]) || values.data ? values : Array.from(values, (value) => [value]), 'values');
  return object({ sample_ids: list(namesOf(ids, 'sample_ids')), values: exactJson(rows), classes: some(classes), labels: some(labels) });
};
const caseText = ({ scenario, points: made, calibration }) => object({ scenario: optional(scenario), points: made && points(made), calibration: calibration && points(calibration) });

/** The same from predictions that you made yourself, before and after the changes of `changeSpectra`. A case has
 * `points` and, with a calibration, `calibration`, both with `sample_ids`, `values` and the `classes` of
 * probabilities. Each scenario also has its `scenario`. */
export async function robustnessReport(data, reference, scenarios, given) {
  return warned(await call('robustness-predictions', {
    dataset: await datasetText(data), reference: caseText(reference), scenarios: `[${scenarios.map(caseText)}]`, ...await audited(options(given, AUDIT)) }));
}

/** The rows of a report: one for each scenario and part. */
export const robustnessRows = async (report) => (await call('robustness-report', textOf(report), { flags: { format: 'json' } })).rows;

/** The records of datasets after one change of their spectra. Give together those of one scenario: each row has its own draw. */
export async function changeSpectra(datasets, scenario, given) {
  const { sources } = options(given, ['sources']), texts = await Promise.all([datasets].flat().map(datasetText));
  const { text } = await ask('robustness-datasets', { datasets: `[${texts}]`, scenario: optional(scenario), sources: some(sources) });
  return Promise.all(tokens(text).datasets.map((record) => exactJson(record)));
}

/** Keep a calibration or a report in a workspace, and read it again, in every language. */
export const saveWorkspaceCalibratedResult = (workspace, calibration, given) => saveRecord(workspace, 'nirs4all.python.conformal-result.v1', calibration, given);
export const loadWorkspaceCalibratedResult = (workspace, id) => loadRecord(workspace, 'nirs4all.python.conformal-result.v1', id);
export const saveWorkspaceRobustnessReport = (workspace, report, given) => saveRecord(workspace, 'nirs4all.python.robustness-result.v1', report, given);
export const loadWorkspaceRobustnessReport = (workspace, id) => loadRecord(workspace, 'nirs4all.python.robustness-result.v1', id);
