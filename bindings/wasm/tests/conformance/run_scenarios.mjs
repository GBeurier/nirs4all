// Run the shared nirs4all scenarios through the public functions of the npm package.
//
//   node run_scenarios.mjs <output-dir>
//
// Reads each <output-dir>/<id>/plan.json and writes the observation next to it. The JSON of Core goes into the
// observation unchanged, and a complete recipe is the exact JSON text of the plan. Nothing is judged here:
// the verifier of the pack does that. Start it with run.sh. NODE_CLIENT is the folder whose node_modules
// holds nirs4all and @nirs4all/methods. The program of Core and the library of Methods come from their
// usual environment variables; the route `browser` uses neither.
import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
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
const library = () => ({ methods_library: process.env.N4M_LIBRARY_PATH });

// A configuration and its neighbours reach a page as the files selected by the user.
function fromFiles(path, options) {
  if (host === 'node') return n4a.dataset(path, null, options);
  const folder = dirname(path);
  const files = readdirSync(folder).map(name => ({ name, bytes: readFileSync(join(folder, name)) }));
  return n4a.dataset(basename(path), null, { ...options, files });
}

/** A file of an earlier release: each operation answers or refuses. */
async function savedFile(plan, work) {
  const fit = {};
  for (const name of plan.operations) {
    try {
      fit[name] = { status: 'ok', value: await savedOperation(name, plan, work) };
    } catch (error) {
      fit[name] = { status: 'refused', message: String(error?.message ?? error) };
    }
  }
  return { fit };
}

async function savedOperation(name, { kind, file, data, query, run_id, sha256 }, work) {
  const path = (suffix) => join(work, `${host}.${suffix}`);
  if (['recipe', 'canonical'].includes(kind)) {
    if (name === 'open') return owner(await n4a.inspect_n4a(file));
    if (kind === 'recipe') {
      await n4a.command('n4a-read', { archive: file, directory: path('members'), artifact: 'recipe' });
      const [member] = readdirSync(path('members')).filter((one) => one.startsWith('member'));
      return portable(exact(read(join(path('members'), member))), exact(read(data)));
    }
    const native = { ...library(), expected_archive_sha256: sha256, methods_library_sha256: process.env.N4M_EXPECTED_LIBRARY_SHA256 };
    let archive = file, model = null;
    if (name === 'retrain') {
      archive = path('retrained.n4a');
      model = owner(await n4a.command('n4a-retrain', { ...native, archive: file, input: data, destination: archive, run_id: 'run:retrain', container_id: 'retrain' }));
      native.expected_archive_sha256 = model.archive_sha256;
    }
    return { model, prediction: owner(await n4a.command('n4a-predict', { ...native, archive, entrypoint: 'predict-external', input: query,
      source_id: 'spectra', partition: 'test', request_id: 'request', run_id: 'run:predict' })) };
  }
  if (kind === 'roles') {
    let fitted = exact(read(file));
    if (name === 'open') return { envelope: fitted, loaded: owner(await n4a.command('role-apply', library(), { fitted })) };
    const { x, sample_ids } = exact(read(query)), rows = name === 'retrain' && exact(read(data));
    if (rows) fitted = owner(await n4a.command('role-fit', library(), { recipe: fitted.recipe, sample_ids: rows.sample_ids, x: rows.x, labels: rows.y }));
    return { model: null, prediction: { sample_ids, values: owner(await n4a.command('role-apply', library(), { fitted, x })).values } };
  }
  if (name === 'open') {
    if (kind === 'host') return owner(await n4a.inspect_n4a(file));
    if (kind === 'experiment') return owner(await n4a.open_experiment(file));
    if (kind === 'workspace') return stored(file);
  }
  let model = kind === 'workspace' ? await n4a.model(await n4a.open_workspace(file), run_id) : await n4a.load_model(file);
  if (name === 'open') return owner(model);
  if (name === 'retrain') model = await n4a.retrain(model, read(data));
  const { x, sample_ids } = json(query);
  return { model: owner(model), prediction: owner(await n4a.predict(model, x ? { X: x, sample_ids } : read(query))) };
}

/** A holdout recipe goes to its own command of Core, as in the other languages. */
async function portable(definition, dataset) {
  const { profile } = await n4a.command('portable-pipeline-plan', {}, { schema_version: 1, definition });
  return owner(await n4a.command('portable-pipeline-run', host === 'browser' ? {} : library(), { schema_version: 1, definition, profile, dataset }));
}

/** The rows of a document `{ x, y, sample_ids }`, with the partition of each one. */
function rowsOf(path) {
  const { x: X, y, sample_ids: sample_ids, metadata, aggregate, train_rows: trained } = json(path);
  return { X, y, sample_ids, metadata, aggregate, partition: trained === undefined ? undefined : sample_ids.map((_, row) => (row < trained ? 'train' : 'test')) };
}

const block = ({ sample_ids, y_pred }) => ({ sample_ids, values: y_pred });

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
  const made = await n4a.run(steps, data, { ...host === 'node' && { save_artifacts: false }, ...recipe.run });
  const { cv } = await n4a.results(made, 'best');
  const found = await n4a.results(made, 'query', { filters: { partition: 'val', variant_id: cv.variant_id, model_name: cv.model_name } });
  const of = (name) => found.find(({ fold_id: fold }) => fold === name), average = of('avg');
  const fit = { folds: folds.map(({ fold_id }) => ({ fold_id, ...block(of(fold_id)) })), average: block(average), rmse: average.val_score };
  if (!plan.operations.includes('predict')) return { fit };
  let file = await n4a.export(made, join(work, `${host}.n4a`));
  for (const [turn, options] of [recipe.retrain ?? []].flat().entries())
    file = await n4a.export(await n4a.retrain(file, rowsOf(plan.retrain_data), options), join(work, `${host}.retrained.${turn}.n4a`));
  const { x, sample_ids: sample_ids } = json(plan.query);
  return { fit, replay: block(await n4a.predict(file, x, { sample_ids })) };
}

async function datasetCalls({ dataset: { X, y, ...options }, steps, pipeline }) {
  let data = await n4a.dataset(X, y, options), replay;
  const fit = {};
  for (const { call: name, first, args, result, fields, answer } of steps) {
    if (first === 'prediction') {
      const run = await n4a.run(pipeline, data, { save_artifacts: false, save_charts: false });
      replay = (await n4a.results(run, 'best')).cv.rank_score;
      args.prediction = await n4a.predict(run, args.prediction);
    }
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
    if (result === 'Datasets') value = JSON.parse(value[0]).dataset.sources[0].array.values;
    if (result === 'Variants') value = value.map(({ choices }) => Object.fromEntries(Object.entries(choices).map(([key, choice]) => [key, choice.value])));
    fit[answer] = fields ? Object.fromEntries(fields.map(key => [key, value[key]])) : value;
  }
  return { fit, replay };
}

async function observe(plan, recipe, work) {
  const asks = (name) => plan.operations.includes(name), { route } = plan;
  if (route === 'archive') return savedFile(plan, work);
  if (route === 'host' || route === 'fold-cv') return userRun(plan, recipe, work);
  if (route === 'importance') {
    const { x, y, sample_ids, pipeline, methods } = plan.recipe, fit = {};
    const data = await n4a.dataset(x, y, { sample_ids });
    const model = await n4a.run(pipeline, data, { save_artifacts: false, save_charts: false });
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
    for (const row of await n4a.results(space, 'top', { group_by: ['dataset'] })) {
      const model = await n4a.model(space, row), key = row.dataset + row.params.alpha;
      const file = await n4a.export(model, join(work, `${host}.${key}.n4a`));
      const first = async (m) => (await n4a.predict(m, data)).y_pred[0];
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
  if (route === 'portable') {
    const given = plan.recipe_file ? owner(await n4a.command('recipe-read', { input: plan.recipe_file })) : recipe;
    return { fit: await portable(given, exact(read(plan.data))) };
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
        const rows = entry.train_file ? await fromFiles(plan.data) : await n4a.dataset(train.x, train.y), quiet = { save_artifacts: false, save_charts: false };
        const run = await n4a.run(pipeline, rows, { ...quiet, test_data: data });
        const search = await n4a.run(pipeline.slice(1), rows, { ...quiet, tuning: { ...tuning, score_data: data } });
        const cal = await n4a.calibrate(run, data, { coverages: .5 });
        const report = await n4a.robustness(run, data);
        replay[name] = [(await n4a.results(run, 'best')).final.test_score, search.run.searches[0].trials[0].score,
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
    } : await n4a.run(recipe.pipeline, read(plan.data), { save_artifacts: false, save_charts: false });
    const calibration = plan.calibration ? { data: read(plan.calibration), coverages: recipe.coverages } : undefined;
    return { fit: owner(await n4a.robustness(model, read(plan.query_record), encode(recipe.scenarios),
      { mode: recipe.mode, slice_by: recipe.slice_by, calibration, random_state: recipe.random_state })) };
  }
  if (route === 'conformal-rows') {
    const { calibration: rows, query } = json(plan.data), names = ({ unit_ids: unit_ids, origin_ids: origin_ids, groups }) => ({ unit_ids, origin_ids, groups });
    const calibration = await n4a.calibrate_predictions(rows.truth, rows.predictions, rows.sample_ids, { ...names(rows), augmented: rows.augmented, ...JSON.parse(encode(recipe)) });
    if (asks('conformal_metrics')) {
      const { unit_ids, groups, sample_ids } = query;
      const found = await n4a.predict_calibrated(calibration, query.predictions, { sample_ids, unit_ids, groups });
      const metrics = await n4a.conformal_metrics(found, query.truth);
      const open = found.intervals.flatMap(({ lower, upper }) => lower.filter((v, i) => v === -Infinity && upper[i] === Infinity));
      return { fit: owner(calibration), replay: { unit_coverage: metrics.map(m => m.unit_coverage), unbounded: open.length } };
    }
    return { fit: owner(calibration), replay: owner(await n4a.apply_calibration(calibration, query.predictions, query.sample_ids, { ...names(query), y_true: query.truth })) };
  }
  if (route === 'native-conformal') return conformal(plan, recipe, work, asks);
  const operands = plan.operands && json(plan.operands), folder = join(work, `${host}.workspace`);
  if (asks('stale')) {
    const opened = await n4a.create_workspace(folder);
    await n4a.workspace(folder, 'save_recipe', { recipe_id: 'a', pipeline: recipe });
    await n4a.workspace(opened, 'remove_recipe', { recipe_id: 'a' });
  }
  if (plan.recipe?.datasets) {
    const items = Array(plan.recipe.datasets).fill(await n4a.dataset(read(plan.data)));
    const runs = await n4a.run(recipe.pipeline, items, { save_artifacts: false, ...plan.recipe.run });
    if (asks('models')) {
      const best = await n4a.results(runs, 'best'), models = await n4a.results(runs, 'models');
      const diagram = await n4a.chart('pipeline_diagram', { result: runs, dataset: recipe.chart_dataset });
      return { fit: owner(runs), replay: { keys: models.map(row => row.model_key), test_missing: best.final.test_score == null,
        cv: best.cv.rank_score, diagram } };
    }
    if (asks('winner')) {
      const saved = host === 'browser' ? await n4a.model(runs) : await n4a.load_model(await n4a.export(runs, join(work, 'node.winner.json')));
      return { fit: { runs: [owner(saved)] } };
    }
    return { fit: owner(runs) };
  }
  let model, data;
  if (route === 'native-multimodal') model = await n4a.run_multimodal(read(plan.data), recipe.pipeline, recipe.source_policies);
  else if (route === 'native' || route === 'native-stack') {
    const options = { operands, folds: plan.folds && json(plan.folds).folds };
    data = plan.dataset_files ? await fromFiles(plan.dataset_files, options) : await n4a.dataset(read(plan.data), undefined, options);
    if (asks('preview')) {
      const replay = await n4a.chart('folds', { dataset: data, pipeline: recipe });
      return { fit: owner(await n4a.run(recipe, data, { save_artifacts: false })), replay };
    }
    model = await n4a.run(plan.recipe_file ?? recipe, data, host === 'browser' && !asks('workspace') ? {} : { save_charts: false, ...asks('workspace') ? { workspace_path: folder } : { save_artifacts: false } });
  } else throw new Error(`unknown route ${route}`);
  const answer = { fit: owner(model), ...plan.dataset_files && { dataset: exact(data.record) } };
  if (asks('second_names')) await n4a.transform(model, data, undefined, { sample_ids: ['extra'] });
  if (asks('replacement')) await n4a.retrain(model, data, { new_model: recipe.dsl[0] });
  if (asks('experiment')) model = await n4a.load_model((await n4a.save_experiment(model, join(work, host + '.experiment'))).path);
  if (asks('renamed')) {
    const bytes = await n4a.export(model), file = join(work, host + '.model.json');
    writeFileSync(file, bytes);
    model = await n4a.load_model(host === 'browser' ? bytes : file);
  }
  if (asks('extra_field')) await n4a.command('retrain', {}, { model: owner(model), dataset: exact(data.record), extra: true });
  if (asks('changed_model')) {
    const saved = await n4a.save_experiment(model, join(work, `${host}.experiment`));
    const files = ['experiment.json', 'results/manifest.json', 'results/score_set.json', 'results/predictions.parquet'];
    const bytes = Object.fromEntries(files.map((name) => [name, readFileSync(join(saved.path, name))]));
    await n4a.open_experiment({ ...bytes, 'model.n4a': new TextEncoder().encode('changed') });
  }
  if (asks('workspace')) {
    await n4a.workspace(folder, 'save_recipe', { recipe_id: 'shared', pipeline: recipe });
    const found = readdirSync(work).filter((name) => name.endsWith('.workspace'));
    answer.replay = Object.fromEntries(await Promise.all(found.map(async (name) => [name.slice(0, -'.workspace'.length), await stored(join(work, name))])));
    return answer;
  }
  if (asks('write')) await n4a.export(model, join(work, host + '.n4a'));
  if (asks('export')) model = await n4a.load_model(host === 'browser' ? n4a.native_json(model) : await n4a.export(model, join(work, `${host}.model.json`)));
  if (asks('retrain')) answer.retrain = owner(await n4a.retrain(model, await n4a.dataset(read(plan.retrain_data), undefined, { operands, folds: plan.folds && json(plan.folds).folds }), recipe.retrain ?? {}));
  if (asks('predict')) {
    const { x: X, sample_ids: sample_ids, metadata } = plan.query_record ? {} : json(plan.query);
    answer.replay = owner(await n4a.predict(model, plan.query_record ? read(plan.query_record) : { X, sample_ids, metadata }));
  }
  return answer;
}

async function conformal(plan, { pipeline, coverages, small_sample_policy: small_sample_policy }, work, asks) {
  const model = await n4a.run(pipeline, await n4a.dataset(read(plan.data)), { save_artifacts: false, save_charts: false });
  const file = await n4a.export(model, join(work, `${host}.n4a`)), archive = join(work, `${host}.calibrated.n4a`);
  const receipt = await n4a.calibrate(file, read(plan.calibration), { coverages: JSON.parse(encode(coverages)), small_sample_policy, archive });
  const fit = { calibration: owner(receipt) };
  if (!asks('predict')) return { fit };
  const prediction = await n4a.command('calibrate', { ...library(), archive, run_id: 'run:predict' }, { dataset: exact(read(plan.query_record)) });
  fit.prediction = owner(prediction);
  if (asks('metrics')) {
    const { sample_ids, y } = json(plan.query);
    const measure = (given_ids) => n4a.apply_calibration(archive, prediction.predictions, prediction.sample_ids, { given_ids, y_true: y });
    fit.metrics = owner(await measure(sample_ids));
    fit.reversed_truth_refusal = await measure([...sample_ids].reverse()).then(() => 'accepted', (error) => error.message);
  }
  return { fit };
}

/** What a workspace holds, whichever language wrote it: its catalog, its run and its recipe. */
async function stored(folder) {
  const ask = (operation, fields) => n4a.workspace(folder, operation, { ...fields, read_only: true }), catalog = await ask('list');
  return { catalog: owner(catalog), results: owner(await ask('query', { run_id: catalog.runs[0].run_id })), recipe: owner(await ask('read_recipe', { recipe_id: 'shared' })) };
}

const output = resolve(process.argv[2]);
for (const work of readdirSync(output).sort().map((id) => join(output, id))) {
  if (!existsSync(join(work, 'plan.json'))) continue;
  const text = read(join(work, 'plan.json')), plan = JSON.parse(text);
  let status = 'ok', message = '', seen = {};
  try {
    seen = await observe(plan, exact(text).recipe, work);
  } catch (error) { // A refusal of a public function is an observation.
    status = 'refused'; message = String(error?.message ?? error);
  }
  writeFileSync(join(work, `${host}.observation.json`), encode({ schema: 'nirs4all.test-observation.v0', scenario: plan.id, host,
    versions: { nirs4all: version, node: process.version }, status, message, fit: seen.fit ?? null, replay: seen.replay ?? null, retrain: seen.retrain ?? null, dataset: seen.dataset }));
}
