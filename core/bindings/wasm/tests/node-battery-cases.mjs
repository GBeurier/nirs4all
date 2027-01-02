// One case of the shared node battery: the reference composed from direct Methods
// calls, and the same case as a browser pipeline. The pack README defines both.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { foldsOf } from './folds.mjs';

export const pack = process.env.NIRS4ALL_NODE_BATTERY;
export const read = (...path) => JSON.parse(readFileSync(join(pack, ...path), 'utf8'));

const pick = (values, rows) => rows.map((row) => values[row]);
const matrix = (rows) => ({ data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length });
const rowsOf = ({ data, rows, cols }) => Array.from({ length: rows }, (_, i) => Array.from(data.subarray(i * cols, (i + 1) * cols)));
const codes = (values) => { const classes = [...new Set(values)].sort(); return values.map((value) => classes.indexOf(value)); };
const targets = (rows) => matrix(rows.map((value) => [value].flat()));

const fixtures = new Map();
export function fixture(name) {
  if (!fixtures.has(name)) {
    const raw = read('fixtures', `${name}.json`);
    const rows = raw.partition.map((_, i) => i);
    // The pipeline takes integer classes: text labels are numbered in sorted order.
    const labels = typeof raw.labels?.[0] === 'string' ? codes(raw.labels) : raw.labels;
    fixtures.set(name, { ...raw, labels, y: labels ?? raw.y,
      train: rows.filter((i) => raw.partition[i] === 'train'), test: rows.filter((i) => raw.partition[i] === 'test'),
      columns: raw.x[0].map((_, j) => `f${j}`), featureGroups: raw.blocks?.flatMap((width, k) => Array(width).fill(k)) });
  }
  return fixtures.get(name);
}

/** Every declared default that is active, given explicitly, plus the values of the case. */
export function explicitParameters(node, given) {
  const values = { ...Object.fromEntries(node.parameters.filter((p) => p.default !== null).map((p) => [p.name, p.default])), ...given };
  return Object.fromEntries(Object.entries(values).filter(([name]) => {
    const rule = node.parameters.find((p) => p.name === name).active_when;
    return name in given || !rule || rule.values.includes(values[rule.parameter]);
  }));
}

function fitInputs(item, data, rows) {
  const read = {
    axis: () => ({ axis: data.axis.values }),
    groups: () => ({ groups: pick(codes(data.groups), rows) }),
    sample_weight: () => ({ sampleWeight: pick(data.sample_weight, rows) }),
    blocks: () => ({ blocks: data.blocks }),
    feature_groups: () => ({ featureGroups: data.featureGroups }),
    target_domain: () => ({ XTarget: matrix(pick(data.x_target, rows)) }),
  };
  return Object.assign({}, ...Object.keys(item.inputs).map((name) => read[name]?.() ?? {}));
}

const SEED = 91;
/** The options of the run of a case. The model of a survival answers a risk, which is none of its targets. */
export const runOptions = (item) => ({ random_state: SEED, ...fixture(item.fixture).y_columns && { prediction_names: ['risk'] } });

/** The seed of the first copy of the row `original` by the first augmenter of the first step: the rule of the scenarios of
 * Core. Without a name, one call makes all the copies. */
function copySeed(seed, original = '') {
  const start = Buffer.alloc(8);
  start.writeBigUInt64LE(BigInt(seed));
  const text = Buffer.from(`\0sample_augmentation\x000\x000`), digest = createHash('sha256').update(start).update(text).update(Buffer.of(255)).update(`${original}\x000`).digest();
  return Number(digest.readBigUInt64LE() >> 11n);
}

export function directCalls(methods, downstream) {
  const make = (id, params) => new (methods.methodClass(id))(params);
  const ridge = (x, y, query) => {
    const model = make(downstream.method_id, downstream.parameters);
    try { return rowsOf(model.fit(matrix(x), targets(y)).predict(matrix(query))); } finally { model.dispose(); }
  };

  function fitPredict(node, item, params, data, fit, query) {
    const x = pick(data.x, fit), y = pick(data.y, fit), probe = pick(data.x, query), inputs = fitInputs(item, data, fit);
    if (item.role === 'splitter') return ridge(x, y, probe);
    if (item.role === 'augmenter') {
      const takesTarget = 'y' in item.inputs, scope = item.scope && node.parameters.some(({ name }) => name === 'variation_scope') && { variation_scope: item.scope };
      const copies = (rows, original) => Object.fromEntries(make(node.id, { ...params, ...scope, seed: copySeed(item.parameters.seed ?? SEED, original) })
        .runTyped(matrix(rows), takesTarget ? targets(y) : undefined, inputs).map(({ name, value }) => [name, rowsOf(value)]));
      // Each copy is a call with its own seed, unless the method reads the other rows.
      const apart = !takesTarget && item.scope !== 'batch' && !node.capabilities.includes('batch_dependent');
      const made = apart ? { X: x.flatMap((row, i) => copies([row], data.sample_ids[fit[i]]).X) } : copies(x);
      return ridge([...x, ...made.X], [...y, ...(takesTarget ? made.Y : y)], probe);
    }
    if (item.role === 'classifier') {
      const model = methods.RolePipeline.fromSteps([{ class: node.id, params }]);
      try { model.fit(matrix(x), 'labels' in item.inputs ? y : undefined, inputs); return model.predictLabels(matrix(probe)).map((label) => [label]); } finally { model.dispose(); }
    }
    const model = make(node.id, params);
    try {
      model.fit(matrix(x), 'y' in item.inputs ? targets(y) : undefined, inputs);
      if (item.role === 'filter') {
        const mask = model.getMask(matrix(x), 'y' in item.inputs ? y : undefined);
        return ridge(x.filter((_, i) => mask[i]), y.filter((_, i) => mask[i]), probe);
      }
      if (!item.compare.includes('transform')) return rowsOf(model.predict(matrix(probe)));
      return ridge(rowsOf(model.transform(matrix(x))), y, rowsOf(model.transform(matrix(probe))));
    } finally { model.dispose(); }
  }

  /** Predictions by sample ID: out of fold (averaged over repeats), and of the test rows after a refit. */
  return function direct(node, item, { change = {}, leak = false } = {}) {
    const data = fixture(item.fixture), params = { ...explicitParameters(node, item.parameters), ...change };
    let folds = [0, 1, 2, 3].map((k) => [data.train.filter((i) => data.fold[i] !== k), data.train.filter((i) => data.fold[i] === k)]);
    if (item.role === 'splitter') {
      const x = matrix(pick(data.x, data.train)), y = 'y' in item.inputs ? targets(pick(data.y, data.train)) : undefined;
      folds = make(node.id, params).split(x, y, fitInputs(item, data, data.train).groups)
        .map(({ train, test }) => [pick(data.train, Array.from(train)), pick(data.train, Array.from(test))]);
    }
    const seen = new Map();
    for (const [fit, held] of folds) {
      fitPredict(node, item, params, data, leak ? data.train : fit, held)
        .forEach((row, i) => seen.set(held[i], [...(seen.get(held[i]) ?? []), row]));
    }
    const average = (rows) => (rows.length === 1 ? rows[0] : rows[0].map((_, j) => rows.reduce((sum, row) => sum + row[j], 0) / rows.length));
    return {
      folds: folds.map((parts) => parts.map((rows) => pick(data.sample_ids, rows).sort())),
      oof: Object.fromEntries([...seen].map(([row, values]) => [data.sample_ids[row], average(values)])),
      test: Object.fromEntries(fitPredict(node, item, params, data, data.train, data.test).map((row, i) => [data.sample_ids[data.test[i]], row])),
    };
  };
}

/** The fixture rows as an IO dataset record. */
export function record(item, partition) {
  const data = fixture(item.fixture), rows = data[partition], ids = pick(data.sample_ids, rows), n = rows.length;
  const training = partition === 'train', column = (dtype, values) => ({ dtype, shape: [n], values });
  const y = pick(data.y, rows), width = Array.isArray(y[0]) ? y[0].length : 1;
  const source = (name, values) => ({ name, sample_ids: ids, representation_id: 'signal_1d', axes: ['sample', 'wavelength'],
    feature_names: data.columns, axis_units: { wavelength: 'nm' }, axis_coordinates: { wavelength: data.axis.values },
    array: { dtype: 'float64', shape: [n, data.columns.length], values: pick(values, rows) } });
  const metadata = Object.fromEntries(['groups', 'sample_weight'].filter((name) => name in item.inputs).map((name) => [name, pick(data[name], rows)]));
  const names = data.y_columns ? ['time', 'event'] : width > 1 ? y[0].map((_, j) => `y${j}`) : ['response'];
  return { schema: 'nirs4all.dataset.v4', schema_version: 4, origin_ids: ids,
    fold_ids: rows.map((row) => (training && item.role !== 'splitter' ? `fold.${data.fold[row]}` : null)),
    dataset: { name: 'battery', sample_ids: ids,
      task_type: data.labels ? 'classification' : 'regression',
      // New rows need only the instrument that the model reads.
      sources: [source('spectra', data.x), ...'target_domain' in item.inputs && training ? [source('reference', data.x_target)] : []],
      metadata,
      target_names: names, y: training ? { dtype: data.labels ? 'int64' : 'float64', shape: width > 1 ? [n, width] : [n], values: y } : null,
      groups: training && item.inputs.groups ? column('int64', pick(data.groups, rows)) : null,
      partitions: column('<U7', rows.map(() => (training ? 'train' : 'predict'))) } };
}

/** The case as a recipe: only its own parameters, no default. */
export function pipelineCase(node, item, downstream) {
  const data = fixture(item.fixture), named = (id, params) => ({ class: `n4m:${id}`, params }), uses = (name) => name in item.inputs;
  const step = named(node.id, item.parameters), model = { model: named(downstream.method_id, downstream.parameters) }, bound = {}, beside = {};
  for (const name of ['groups', 'sample_weight']) if (uses(name)) bound[name] = name;
  if (uses('blocks')) bound.blocks = data.blocks;
  if (uses('feature_groups')) bound.feature_groups = data.featureGroups;
  if (uses('target_domain')) bound.target_source = 1;
  if (item.role !== 'splitter' && Object.keys(bound).length > 0) beside.fit_inputs = bound;
  if (node.capabilities.includes('retains_training_rows')) beside.allow_training_rows_in_artifact = true;
  if (item.role === 'splitter') return [{ split: step, ...uses('groups') && { group_by: 'groups' } }, model];
  if (item.role === 'filter') return [{ exclude: step }, model];
  if (item.role === 'augmenter') return [{ sample_augmentation: { transformers: [step], count: 1, ...item.scope && { variation_scope: item.scope } } }, model];
  return item.compare.includes('transform') ? [{ preprocessing: step, ...beside }, model] : [{ model: step, ...beside }];
}

const byId = (ids, values) => Object.fromEntries(ids.map((id, i) => [id, values[i]]));

/** The predictions by sample ID, a row of numbers for each one. Classes come back as their names, which are numbers here. */
export async function rowsById(predictions) {
  const [ids, predicted] = await Promise.all([predictions.sample_ids, predictions.predicted]);
  const columns = ArrayBuffer.isView(predicted) || Array.isArray(predicted) ? [predicted] : Object.values(predicted);
  return byId(ids, ids.map((_, row) => columns.map((cells) => Number(cells[row]))));
}

/** What the pipeline reports: out-of-fold predictions and folds, by sample ID. */
export async function reported(model) {
  return { oof: await rowsById(model.best.predictions(['cv', 'validation'], 'average')),
    folds: (await foldsOf(model)).map(([learned, predicted]) => [learned.sort(), predicted.sort()]) };
}

/** Sample IDs that are missing, extra or not equal in every bit (or within the declared tolerance). */
export function differences(actual, expected, tolerance) {
  const close = (a, b) => Object.is(a, b) || a === b
    || (tolerance !== undefined && Math.abs(a - b) <= tolerance.atol + tolerance.rtol * Math.abs(b));
  return [...new Set([...Object.keys(expected), ...Object.keys(actual)])].filter((id) => {
    const [a, b] = [actual[id], expected[id]];
    return !a || !b || a.length !== b.length || a.some((value, j) => !close(value, b[j]));
  }).map((id) => `${id}: ${JSON.stringify(actual[id])} != ${JSON.stringify(expected[id])}`);
}
