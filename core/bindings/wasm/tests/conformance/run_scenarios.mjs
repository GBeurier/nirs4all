// Run the shared nirs4all scenarios through the public functions of the npm package.
//
//   node run_scenarios.mjs <output-dir> <id>...
//
// Reads each <output-dir>/<id>/plan.json and writes the observation next to it, in the forms of
// core/conformance/README.md. A complete recipe is the exact JSON text of the plan. Nothing is judged here:
// the verifier of the pack does that. Start it with run.sh. NODE_CLIENT is the folder whose node_modules
// holds nirs4all and @nirs4all/methods. The program of Core and the library of Methods come from their
// usual environment variables; the route `browser` uses neither.
import { existsSync, readFileSync, readdirSync, renameSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const host = process.env.NIRS4ALL_JS_ROUTE === 'browser' ? 'browser' : 'node';
if (!process.env.NODE_CLIENT) throw new Error('NODE_CLIENT must name the folder whose node_modules holds nirs4all');
const modules = join(resolve(process.env.NODE_CLIENT), 'node_modules');
const n4a = await import(pathToFileURL(join(modules, 'nirs4all', 'src', 'index.js')).href);
const version = JSON.parse(readFileSync(join(modules, 'nirs4all', 'package.json'), 'utf8')).version;
if (host === 'browser') {
  const methods = join(modules, '@nirs4all', 'methods', 'dist', 'index.js');
  n4a.use_wasm({ methods: existsSync(methods) ? await import(pathToFileURL(methods).href) : undefined });
}

// The numbers of a recipe keep their text: 4.0 stays 4.0.
const exact = (text) => JSON.parse(text, (_, value, context) => (typeof value === 'number' ? JSON.rawJSON(context.source) : value));
const encode = (value) => JSON.stringify(value, (_, v) => (typeof v === 'bigint' ? JSON.rawJSON(v.toString()) : v));
const read = (path) => readFileSync(path, 'utf8');
const json = (path) => JSON.parse(read(path));
const owner = (answer) => exact(n4a.native_json(answer));
const quiet = { save_artifacts: false, save_charts: false };

// A configuration and its neighbours reach a page as the files selected by the user.
function fromFiles(path, options) {
  if (host === 'node') return n4a.dataset(path, null, options);
  const folder = dirname(path);
  const files = readdirSync(folder).map(name => ({ name, bytes: readFileSync(join(folder, name)) }));
  return n4a.dataset(basename(path), null, { ...options, files });
}

// The forms of an answer.

const columnsOf = ({ columns }) => Object.fromEntries(Object.entries(columns).map(([name, cells]) => [name, Array.from(cells)]));
const predictionsOf = async (predictions) => ({ table: columnsOf(await predictions.table()), classes: await predictions.classes ?? null });

/** The answers of results, each one from one public call. A call that refuses gives null. */
async function resultsOf(results, columns) {
  const { models } = results, scans = models.score_on({ unit: 'scan' });
  const facts = async () => {
    const found = [];
    for await (const { id, steps, params, classes, targets } of models) found.push({ id, steps, params, classes, targets: targets.map(({ name }) => name) });
    return found;
  };
  const answers = {
    runs: () => results.runs, models: () => models.table({ columns }), ranking: () => models.sort().table({ columns: ['id', 'rank'] }), facts,
    scores: () => models.scores({ each: ['target', 'fold'] }), folds: () => models.folds(),
    predictions: () => scans.predictions({ partition: ['cv', 'validation', 'test', 'train'] }).table(),
    average: () => scans.predictions({ partition: ['cv', 'validation', 'test', 'train'], predictor: 'average' }).table(),
    fold_samples: () => results.fold_samples, searches: () => results.searches, failures: () => results.failures,
    provenance: () => models.provenance(), transformed: () => results.transformed, warnings: () => results.warnings,
  };
  const found = Object.entries(answers).map(async ([name, answer]) => {
    try {
      const value = await answer();
      return [name, value instanceof n4a.Table ? columnsOf(value) : value];
    } catch { return [name, null]; }
  });
  return Object.fromEntries(await Promise.all(found));
}

/** The model of a file that `export` wrote: a page has its bytes. */
const placeOf = (work, name) => (host === 'node' ? join(work, `${host}.${name}`) : undefined);
const reloaded = async (source, work, name = 'n4a') => n4a.load_model(await source.export(placeOf(work, name)));

/** The rows of a file: numbers with names, or the record of a dataset. */
function queryOf(path) {
  const { x: X, sample_ids, metadata } = json(path);
  return X ? { X, sample_ids, metadata } : read(path);
}

/** A file that another host wrote: each operation answers or refuses. */
async function savedFile({ kind, file, query, operations, columns }) {
  const calls = {
    open: async () => {
      if (kind === 'host') return owner(await n4a.inspect_n4a(file));
      return kind === 'workspace' ? stored(file, columns) : resultsOf(await n4a.open_results(file), columns);
    },
    predict: async () => predictionsOf(await n4a.predict(await n4a.load_model(file), queryOf(query))),
  };
  const fit = {};
  for (const name of operations) {
    try { fit[name] = { status: 'ok', value: await calls[name]() }; } catch (error) { fit[name] = { status: 'refused', message: String(error?.message ?? error) }; }
  }
  return { fit };
}

/** The rows of a document `{ x, y, sample_ids }`, with the partition of each one. */
function rowsOf(path) {
  const { x: X, y, sample_ids: sample_ids, metadata, aggregate, train_rows: trained } = json(path);
  return { X, y, sample_ids, metadata, aggregate, partition: trained === undefined ? undefined : sample_ids.map((_, row) => (row < trained ? 'train' : 'test')) };
}

/** A page keeps nothing on a disk, and has no option for it. */
const quietly = () => (host === 'node' ? quiet : {});

/** A recipe of the user: `{ pipeline: [...], run: options, retrain: options }`, where a list of options is for
 * several retrains in a row; or one model on declared folds. */
async function userRun(plan, recipe, work) {
  const { folds } = json(plan.folds), steps = recipe.method_id ? [{ model: { class: `n4m:${recipe.method_id}`, params: recipe.params } }] : recipe.pipeline;
  let data = { ...rowsOf(plan.data), folds: steps.some((step) => step?.split) ? undefined : folds };
  if (plan.recipe.dataset_view) {
    const { column, value, samples, bands } = plan.recipe.dataset_view;
    const { X, y, sample_ids } = data;
    let table = await n4a.dataset(X.slice(0, -2), y.slice(0, -2), { sample_ids: sample_ids.slice(0, -2), wavelengths: bands });
    table = await n4a.add_samples(table, X.slice(-2).map((row) => row.toReversed()), { sample: sample_ids.slice(-2) }, { wavelengths: bands.toReversed() });
    table = await n4a.add_targets(table, y.slice(-2));
    if (JSON.stringify(await n4a.x(table)) !== JSON.stringify(X) || JSON.stringify((await n4a.y(table)).flat()) !== JSON.stringify(y)) throw new Error('Different rows');
    if (JSON.stringify(await n4a.bands(table, 'nm')) !== JSON.stringify(bands)) throw new Error('Different bands');
    data = await n4a.declare(await n4a.add_metadata(table, data.metadata), { repetition: column });
    const selected = await n4a.rows(data, { [column]: value });
    if (JSON.stringify(selected.sample) !== JSON.stringify(samples)) throw new Error('Different sample ids');
  }
  const made = await n4a.run(steps, data, { ...quietly(), ...recipe.run });
  const answer = { fit: await resultsOf(made, plan.columns) }, does = (name) => plan.operations.includes(name);
  let model = does('export') ? await reloaded(made, work) : made;
  if (does('retrain')) {
    for (const [turn, options] of [recipe.retrain ?? []].flat().entries()) {
      const again = await n4a.retrain(model, rowsOf(plan.retrain_data), options);
      // A transfer gives a model alone.
      if (again instanceof n4a.Results) answer.retrain = await resultsOf(again, plan.columns);
      model = await reloaded(again, work, `retrained.${turn}.n4a`);
    }
  }
  if (does('predict')) answer.replay = await predictionsOf(await model.predict(queryOf(plan.query)));
  return answer;
}

/** Call a function or a method with named arguments. Those of its signature go in their places, and the others in the
 * last record. */
function called(target, name, { options, ...given }) {
  const [, signature] = target[name].toString().match(/\(([^)]*)\)/);
  const places = signature.replace(/(\.\.\.|\{).*$/s, '').split(',').map((word) => word.replace(/=.*/s, '').trim()).filter((word) => word && word !== 'options');
  const rest = Object.fromEntries(Object.entries({ ...given, ...options }).filter(([word]) => !places.includes(word)));
  return target[name](...places.map((word) => given[word]), ...Object.keys(rest).length ? [rest] : []);
}

/** Calls of functions, and of members of the objects that they give. */
async function calls(plan, recipe, work) {
  const data = await n4a.dataset(read(plan.data), undefined, { folds: plan.folds && json(plan.folds).folds }), { steps, datasets, run } = plan.recipe;
  const kept = { results: await n4a.run(recipe.pipeline, datasets ? Array(datasets).fill(data) : data, { ...quietly(), ...run }) };
  const files = {}, fit = {}; // The bytes of each file that a page made.
  const argument = (value) => {
    if (Array.isArray(value)) return value.map(argument);
    if (value === null || typeof value !== 'object') return value;
    if (value.kept) return kept[value.kept];
    if (value.file) return host === 'node' ? join(work, `${host}.${value.file}`) : files[value.file];
    if (value.input) return queryOf(plan[value.input]);
    return Object.fromEntries(Object.entries(value).map(([name, one]) => [name, argument(one)]));
  };
  const follow = async (target, name, args) => {
    const made = await called(target, name, argument(args));
    if (args.path?.file && made instanceof Uint8Array) files[args.path.file] = made;
    return made;
  };
  const answerOf = async (step) => {
    if (step.call) return follow(n4a, step.call, step.args);
    let value = kept[step.from];
    for (const { name, args } of step.chain) value = args ? await follow(value, name, args) : await value[name];
    return value;
  };
  for (const step of plan.recipe.steps) {
    const value = step.refusal ? await answerOf(step).then(() => 'accepted', (error) => error.message) : await answerOf(step);
    if (step.keep) kept[step.keep] = value;
    if (!step.answer) continue;
    fit[step.answer] = value instanceof n4a.Predictions ? await predictionsOf(value) : value instanceof n4a.Results ? await resultsOf(value, plan.columns)
      : value instanceof n4a.Table ? columnsOf(value) : ArrayBuffer.isView(value) ? Array.from(value) : value;
  }
  return { fit };
}

async function datasetCalls({ dataset: { X, y, ...options }, steps, pipeline }) {
  let data = await n4a.dataset(X, y, options);
  const fit = {};
  for (const { call: name, first, args, result, fields, answer } of steps) {
    let inputs = Object.values(args);
    if (name === 'chart') inputs.push({ dataset: data });
    if (first === 'raw') {
      const { raw, preprocessed, ...options } = args;
      inputs = [raw, preprocessed, options];
    }
    if (first === 'data') inputs.unshift(data);
    if (first === 'datasets') inputs.unshift([data]);
    let value = await n4a[name](...inputs);
    if (!answer) { data = value; continue; }
    if (result === 'Datasets') value = value[0].toJSON().dataset.sources[0].array.values;
    if (result === 'Variants') value = value.map(({ choices }) => Object.fromEntries(Object.entries(choices).map(([key, choice]) => [key, choice.value])));
    if (value instanceof n4a.Table) value = columnsOf(value);
    fit[answer] = fields ? Object.fromEntries(fields.map(key => [key, value[key]])) : value;
  }
  return { fit, replay: await (await n4a.run(pipeline, data, quietly())).best.score('cv.rmse') };
}

async function observe(plan, recipe, work) {
  const asks = (name) => plan.operations.includes(name), { route } = plan;
  if (route === 'archive') return savedFile(plan);
  if (route === 'host' || route === 'fold-cv') return userRun(plan, recipe, work);
  if (route === 'calls') return calls(plan, recipe, work);
  if (route === 'importance') {
    const { x, y, sample_ids, pipeline, methods } = plan.recipe, fit = {};
    const data = await n4a.dataset(x, y, { sample_ids });
    const model = await n4a.run(pipeline, data, quietly());
    for (const method of methods) fit[method] = (await n4a.explain(model, data, { method })).values;
    return { fit };
  }
  if (route === 'workspace-rows') {
    const { x, targets, pipeline, query, refit } = plan.recipe, fit = {};
    const train = await Promise.all(Object.entries(targets).map(([name, y]) => n4a.dataset(x, y, { name, sample_ids: plan.recipe.sample_ids })));
    const data = await n4a.dataset(query.x, query.y, { sample_ids: query.sample_ids });
    const path = join(work, `${host}.workspace`);
    await n4a.run(pipeline, train, { refit, workspace_path: path, save_charts: false });
    const space = await n4a.open_workspace(path);
    for await (const model of (await space.results()).models) {
      const key = model.dataset + model.params.alpha, file = await model.export(join(work, `${host}.${key}.n4a`));
      const first = async (source) => (await (await n4a.predict(source, data)).predicted)[0];
      const why = await n4a.explain(model, data, { method: 'exact' });
      const cal = await n4a.calibrate(model, data, { coverages: .5 });
      const report = await n4a.robustness(model, data);
      const again = await n4a.retrain(model, data, { mode: 'transfer' });
      fit[key] = [await first(model), await first(await n4a.load_model(file)), why.prediction[0][0],
        cal.calibrators[0]['[]'].radii[0].value, report.reference.metrics[0].metrics.rmse, await first(again)];
    }
    return { fit };
  }
  if (route === 'workspace-record') {
    const path = join(work, `${host}.workspace`), saved = exact(read(plan.data));
    const id = await n4a.save_workspace_calibrated_result(path, saved, recipe);
    return { fit: owner(await n4a.load_workspace_calibrated_result(path, id)) };
  }
  if (route === 'columns') return { fit: owner(await n4a.pipeline_columns(recipe.pipeline, JSON.parse(encode(recipe.columns)))) };
  if (route === 'dataset-calls') return datasetCalls(plan.recipe);
  if (route === 'dataset-records') {
    const fit = {}, replay = {}, { x, y, cases, append, train, pipeline, tuning } = plan.recipe;
    for (const [name, entry] of Object.entries(cases)) {
      const options = entry.options ?? {};
      if (entry.integer64) options.sample_ids = BigInt64Array.from(options.sample_ids, BigInt);
      if (entry.object_rows_refusal) {
        const objects = x.map(row => Object.fromEntries(entry.columns.map((key, i) => [key, row[i]])));
        const reason = await n4a.dataset(objects, y).then(() => null, error => error.message);
        if (reason !== entry.object_rows_refusal) throw new Error(`Unexpected result for rows of objects: ${reason}`);
      }
      let table = x, targets = entry.targets ?? y;
      if (entry.columns) table = { data: Float64Array.from(x.flat()), rows: x.length, cols: entry.columns.length, columns: entry.columns };
      if (entry.typed) {
        table = x.map(row => Int32Array.from(row));
        targets = entry.targets ? { amount: Float64Array.from(targets.amount) } : y.map(row => Float64Array.from(row));
      }
      let data;
      try { data = entry.files ? await fromFiles(plan.query) : await n4a.dataset(table, targets, options); }
      catch (error) { fit[name] = { refusal: error.message }; continue; }
      if (entry.metadata) data = await n4a.add_metadata(data, entry.metadata);
      if (entry.declare) data = await n4a.declare(data, entry.declare);
      if (entry.append) {
        data = await n4a.add_samples(data, append.x, { partition: 'test' }, { feature_names: append.feature_names });
        data = await n4a.add_targets(data, { b: append.b, a: append.a });
      }
      fit[name] = exact(data.record);
      if (asks('run')) {
        const rows = entry.train_file ? await fromFiles(plan.data) : await n4a.dataset(train.x, train.y);
        const run = await n4a.run(pipeline, rows, { ...quietly(), test_data: data });
        const search = await n4a.run(pipeline.slice(1), rows, { ...quietly(), tuning: { ...tuning, score_data: data } });
        const cal = await n4a.calibrate(run, data, { coverages: .5 });
        const report = await n4a.robustness(run, data);
        replay[name] = [await run.best.score('test.rmse'), (await search.searches).columns.score[0],
          cal.calibrators[0]['[]'].radii[0].value, report.reference.metrics[0].metrics.rmse];
      }
    }
    return { fit, replay: asks('run') ? replay : null };
  }
  if (route === 'dataset') { // A file of a user: the recipe holds the options.
    const warnings = [], say = console.warn;
    console.warn = (message) => warnings.push(message);
    const input = host === 'node' ? plan.data : new File([readFileSync(plan.data)], basename(plan.data));
    try { return { fit: { dataset: exact((await n4a.dataset(input, undefined, plan.recipe)).record), warnings } }; } finally { console.warn = say; }
  }
  if (route === 'native-robustness') {
    let calls = 0;
    const model = asks('callback') ? (x, { sample_ids }) => {
      const values = Array(x.length).fill(++calls);
      return asks('reversed') ? { values, sample_ids: sample_ids.reverse() } : values;
    } : await n4a.run(recipe.pipeline, read(plan.data), quietly());
    const calibration = plan.calibration ? { data: read(plan.calibration), coverages: recipe.coverages } : undefined;
    return { fit: owner(await n4a.robustness(model, read(plan.query_record), encode(recipe.scenarios),
      { mode: recipe.mode, slice_by: recipe.slice_by, calibration, random_state: recipe.random_state })) };
  }
  if (route === 'conformal-rows') {
    const { calibration: rows, query } = json(plan.data), names = ({ unit_ids: unit_ids, origin_ids: origin_ids, groups }) => ({ unit_ids, origin_ids, groups });
    const calibration = await n4a.calibrate_predictions(rows.truth, rows.predictions, rows.sample_ids, { ...names(rows), augmented: rows.augmented, ...JSON.parse(encode(recipe)) });
    if (asks('conformal_metrics')) {
      const metadata = { ...query.groups, ...plan.recipe.unit && { [plan.recipe.unit]: query.unit_ids } };
      const found = await n4a.predict_calibrated(calibration, await n4a.predictions(query.predictions, { sample_ids: query.sample_ids, metadata }));
      const metrics = await n4a.conformal_metrics(found, query.truth);
      const open = [...await found.intervals].filter(({ lower, upper }) => lower === -Infinity && upper === Infinity);
      return { fit: owner(calibration), replay: { unit_coverage: metrics.map(m => m.unit_coverage), unbounded: open.length } };
    }
    return { fit: owner(calibration), replay: owner(await n4a.apply_calibration(calibration, query.predictions, query.sample_ids, { ...names(query), y_true: query.truth })) };
  }
  if (route === 'native-conformal') return conformal(plan, recipe, work, asks);
  const operands = plan.operands && json(plan.operands), folder = join(work, `${host}.workspace`);
  if (asks('stale')) {
    const first = await n4a.create_workspace(folder), second = await n4a.open_workspace(folder);
    await first.save_recipe('a', recipe);
    await second.remove_recipe('a');
  }
  if (plan.recipe?.datasets) {
    const items = Array(plan.recipe.datasets).fill(await n4a.dataset(read(plan.data)));
    let results = await n4a.run(recipe.pipeline, items, { ...quietly(), ...plan.recipe.run });
    if (asks('export_results')) results = await n4a.open_results(await results.export(placeOf(work, 'results.n4a'), 'results'));
    return { fit: await resultsOf(results, plan.columns),
      replay: asks('diagram') ? await results.models.filter({ dataset: plan.recipe.chart_dataset }).chart('pipeline_diagram') : null };
  }
  if (route !== 'native') throw new Error(`unknown route ${route}`);
  const options = { operands, folds: plan.folds && json(plan.folds).folds };
  const data = plan.dataset_files ? await fromFiles(plan.dataset_files, options) : await n4a.dataset(read(plan.data), undefined, options);
  const answer = {};
  if (asks('preview')) answer.replay = await n4a.chart('folds', { dataset: data, pipeline: recipe });
  const results = await n4a.run(plan.recipe_file ?? recipe, data, asks('workspace') ? { save_charts: false, workspace_path: folder } : quietly());
  Object.assign(answer, { fit: await resultsOf(results, plan.columns), ...plan.dataset_files && { dataset: exact(data.record) } });
  let model = results;
  if (asks('second_names')) await results.transform(data, { sample_ids: ['extra'] });
  if (asks('replacement')) await results.retrain(data, { mode: 'full', new_model: recipe.dsl[0] });
  if (asks('extra_field')) await results.retrain(data, { extra: true });
  if (asks('export')) model = await reloaded(results, work);
  if (asks('renamed')) {
    let file = await results.export(placeOf(work, 'model.n4a'));
    if (host === 'node') { renameSync(file, join(work, 'model.json')); file = join(work, 'model.json'); }
    model = await n4a.load_model(file);
  }
  if (asks('save') || asks('changed_model')) {
    let saved = await results.save(placeOf(work, 'results'));
    if (asks('changed_model')) {
      const changed = new TextEncoder().encode('changed');
      if (host === 'node') {
        const models = join(saved, 'models');
        for (const name of readdirSync(models)) writeFileSync(join(models, name), changed);
      } else saved = Object.fromEntries(Object.entries(saved).map(([name, bytes]) => [name, name.startsWith('models/') ? changed : bytes]));
      await (await n4a.open_results(saved)).best.predict(data);
    }
    model = await n4a.open_results(saved);
  }
  if (asks('workspace')) {
    await (await n4a.open_workspace(folder)).save_recipe('shared', recipe);
    const found = readdirSync(work).filter((name) => name.endsWith('.workspace'));
    answer.replay = Object.fromEntries(await Promise.all(found.map(async (name) => [name.slice(0, -'.workspace'.length), await stored(join(work, name), plan.columns)])));
  }
  if (asks('retrain')) {
    const again = await n4a.dataset(read(plan.retrain_data), undefined, options);
    answer.retrain = await resultsOf(await model.retrain(again, recipe.retrain ?? {}), plan.columns);
  }
  if (asks('predict')) answer.replay = await predictionsOf(await model.predict(queryOf(plan.query_record ?? plan.query)));
  return answer;
}

async function conformal(plan, { pipeline, coverages, small_sample_policy }, work, asks) {
  const model = await n4a.run(pipeline, await n4a.dataset(read(plan.data)), quietly());
  const calibration = await model.calibrate(read(plan.calibration), { coverages: JSON.parse(encode(coverages)), small_sample_policy });
  const fit = { calibration: owner(calibration) };
  if (!asks('predict')) return { fit };
  const prediction = await n4a.predict_calibrated(calibration, await model.predict(read(plan.query_record)));
  fit.prediction = columnsOf(await prediction.table());
  if (asks('metrics')) {
    const { sample_ids, y } = json(plan.query);
    fit.metrics = await n4a.conformal_metrics(prediction, y);
    const reversed = n4a.apply_calibration(calibration, await prediction.predicted, await prediction.sample_ids, { given_ids: sample_ids.toReversed(), y_true: y });
    fit.reversed_truth_refusal = await reversed.then(() => 'accepted', (error) => error.message);
  }
  return { fit };
}

/** What a workspace holds, whichever language wrote it. */
async function stored(folder, columns) {
  const workspace = await n4a.open_workspace(folder);
  return { results: await resultsOf(await workspace.results(), columns), recipe: owner(await workspace.recipe('shared')) };
}

const output = resolve(process.argv[2]);
for (const id of process.argv.slice(3)) {
  const work = join(output, id);
  const text = read(join(work, 'plan.json')), plan = JSON.parse(text);
  let status = 'ok', message = '', seen = {};
  try {
    seen = await observe(plan, exact(text).recipe, work);
  } catch (error) { // A refusal of a public function is an observation.
    status = 'refused'; message = String(error?.message ?? error);
  }
  writeFileSync(join(work, `${host}.observation.json`), encode({ schema: 'nirs4all.test-observation.v1', scenario: plan.id, host,
    versions: { nirs4all: version, node: process.version }, status, message, fit: seen.fit ?? null, replay: seen.replay ?? null, retrain: seen.retrain ?? null, dataset: seen.dataset }));
}
