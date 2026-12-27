// Run the shared nirs4all scenarios through the public API of the npm package.
//
//   node run_scenarios.mjs <output-dir>
//
// Reads each <output-dir>/<id>/plan.json and writes the observation next to it.
// The owner JSON goes into the observation unchanged whenever the API exposes
// it. Nothing is judged here: the verifier of the pack does that. Recipe
// numbers keep their plan tokens (4.0 stays 4.0) through JSON.rawJSON.
// Start it with run.sh. NODE_CLIENT is the folder whose node_modules holds
// nirs4all, @nirs4all/methods and dag-ml-wasm. The Core CLI and the Methods
// library come from their usual environment variables.
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const host = process.env.NIRS4ALL_JS_ROUTE === 'browser' ? 'browser' : 'node';
if (!process.env.NODE_CLIENT) throw new Error('NODE_CLIENT must name the folder whose node_modules holds nirs4all');
const modules = join(resolve(process.env.NODE_CLIENT), 'node_modules');
const entry = join(modules, 'nirs4all', 'src', 'index.js');
const core = await import(pathToFileURL(entry).href);
const methods = await import(pathToFileURL(join(modules, '@nirs4all', 'methods', 'dist', 'index.js')).href);
const version = JSON.parse(readFileSync(join(modules, 'nirs4all', 'package.json'), 'utf8')).version;

const exactTokens = text => JSON.parse(text, (_, value, context) =>
  typeof value === 'number' ? JSON.rawJSON(context.source) : value);
// JSON.stringify writes shortest round-trip doubles; BigInt keeps its digits.
const encode = value => JSON.stringify(value, (_, v) => (typeof v === 'bigint' ? JSON.rawJSON(v.toString()) : v));
const read = path => readFileSync(path, 'utf8');

/** Cross-validate on a given fold set and refit, with a Methods model as a JavaScript controller. */
async function foldCv(plan) {
  const dagMl = await import(pathToFileURL(join(modules, 'dag-ml-wasm', 'dag_ml_wasm.js')).href);
  dagMl.initSync({ module: readFileSync(join(modules, 'dag-ml-wasm', 'dag_ml_wasm_bg.wasm')) });
  await methods.loadModule();
  const { recipe } = plan;
  const { sample_ids: sampleIds, x: X, y } = JSON.parse(read(plan.data));
  const foldSet = JSON.parse(read(plan.folds));
  const matrix = rows => ({ data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length });
  const controller = core.createJsEstimatorController({
    dagMl, controllerId: 'controller:conformance', foldSet, dataset: { sampleIds, X, y },
    createEstimator() {
      const model = new (methods.methodClass(recipe.method_id))(recipe.params);
      return {
        fit(rows, targets) { model.fit(matrix(rows), matrix(targets.map(value => [value]))); },
        predict(rows) { return [...model.predict(matrix(rows)).data]; },
      };
    },
  });
  // The model is the controller; the graph only needs one model node and its split.
  const artifact = JSON.parse(dagMl.compile_pipeline_dsl_artifact_json(JSON.stringify({
    id: 'conformance',
    pipeline: [{ sources: ['x'] }, { split: { type: 'KFold', n_splits: 3 } },
      { model: 'PLSRegression', params: { n_components: recipe.params.n_components } }],
    root_seed: 0,
  })));
  artifact.campaign_template.split_invocation.fold_set = foldSet;
  const manifest = JSON.stringify([controller.manifest]);
  const graph = dagMl.build_execution_plan_json('plan:conformance', JSON.stringify(artifact.graph),
    JSON.stringify(artifact.campaign_template), manifest);
  const execute = phase => JSON.parse(dagMl.execute_execution_plan_phase_json(graph, manifest,
    'run:conformance', 0, phase, controller.invoke));
  const block = ({ sample_ids, values }) => ({ sample_ids, values: values.flat() });
  const folds = execute('FIT_CV').map(result => ({ fold_id: result.lineage.fold_id, ...block(result.predictions[0]) }));
  let replay = null;
  if (plan.operations.includes('predict')) {
    const query = JSON.parse(read(plan.query));
    execute('REFIT');
    controller.setPredictionDataset({ sampleIds: query.sample_ids, X: query.x });
    replay = block(execute('PREDICT')[0].predictions[0]);
  }
  // This route returns no average over the visits and no score.
  return { fit: encode({ folds, average: null, rmse: null }), replay: encode(replay) };
}

/** The dataset record of `{ sample_ids, x, y }` as bytes; `folds` validates each row once. */
function recordBytes({ sample_ids: ids, x, y }, partition, folds = []) {
  const fold = id => folds.find(({ validation_sample_ids: held }) => held.includes(id))?.fold_id ?? null;
  return new TextEncoder().encode(encode({
    schema: 'nirs4all.dataset.v1', schema_version: 1, origin_ids: ids, fold_ids: ids.map(fold),
    dataset: {
      schema: 'nirs4all.multimodal-dataset', schema_version: 1, name: 'scenario', sample_ids: ids, groups: null,
      sources: [{ name: 'spectra', sample_ids: ids, representation_id: 'tabular_numeric', axes: ['sample', 'feature'],
        feature_names: null, axis_units: {}, axis_coordinates: {},
        array: { dtype: 'float64', shape: [ids.length, x[0].length], values: x } }],
      target_names: y ? ['y'] : [], y: y ? { dtype: 'float64', shape: [ids.length], values: y } : null,
      partitions: { dtype: '<U5', shape: [ids.length], values: ids.map(() => partition) },
    },
  }));
}

/**
 * A saved model that is retrained: `{ pipeline: [...], retrain: options }`, with a list of
 * options for several retrains in a row.
 */
async function retrained(plan, recipe) {
  const refusal = 'the JavaScript SDK has no public function for this recipe';
  const step = (role, token) => {
    if (!token.class?.startsWith('n4m:')) throw new Error(refusal);
    return { method_id: token.class.slice(4), role, params: token.params ?? {} };
  };
  if (!recipe.retrain) throw new Error(refusal);
  const steps = recipe.pipeline.map(token => (token.model ? step('regressor', token.model) : step('transformer', token)));
  const { folds } = JSON.parse(read(plan.folds));
  const options = { methods, embedTrainingRecord: false };
  const first = await core.produceN4aNative(recordBytes(JSON.parse(read(plan.data)), 'train', folds),
    { ...options, sourceId: 'spectra', recipe: encode({ steps, candidates: [{}] }) });
  const { oof_averages: [{ predictions }], execution_bundle: bundle } = first.view.training.outcome;
  // Each row is validated once, so its average is the value of its fold.
  const block = held => {
    const rows = predictions.unit_ids.map(({ id }, row) => [id, predictions.values[row][0]]).filter(([id]) => held?.includes(id) ?? true);
    return { sample_ids: rows.map(([id]) => id), values: rows.map(([, value]) => value) };
  };
  const fit = { average: block(), rmse: bundle.selections['selection:rmse'].selected_score,
    folds: folds.map(fold => ({ fold_id: fold.fold_id, ...block(fold.validation_sample_ids) })) };

  const data = recordBytes(JSON.parse(read(plan.retrain_data)), 'train');
  let archive = first.archiveBytes;
  for (const { mode, new_model: model } of [recipe.retrain].flat()) {
    const newModel = model && encode(step('regressor', model));
    archive = (await core.retrainN4aNative(archive, data, { ...options, mode, newModel })).archiveBytes;
  }
  const { replay, sampleIds: ids } = await core.predictN4aNative(archive, { methods, entrypoint: 'predict-external',
    sourceId: 'spectra', partition: 'test', record: recordBytes(JSON.parse(read(plan.query)), 'test') });
  const { prediction, predictions: blocks } = replay.outputs[0];
  const { sample_ids: rows, values } = prediction ?? blocks[0];
  return { fit: encode(fit), replay: encode({ sample_ids: ids, values: ids.map(id => values[rows.indexOf(id)][0]) }) };
}

/** Open, predict and retrain a file of an earlier release; each operation answers or refuses. */
async function savedFile(plan, work) {
  const fit = {};
  for (const name of plan.operations) {
    try {
      fit[name] = { status: 'ok', value: await savedOperation(name, plan, work) };
    } catch (error) { // A public API refusal is an observation.
      fit[name] = { status: 'refused', message: String(error?.message ?? error) };
    }
  }
  return { fit: encode(fit), replay: 'null' };
}

async function savedOperation(name, plan, work) {
  const { kind, file } = plan;
  const json = path => JSON.parse(read(path));
  const bytes = path => new Uint8Array(readFileSync(path));
  if (['recipe', 'canonical', 'host'].includes(kind)) {
    if (name === 'open' || kind === 'recipe') {
      const container = await core.openN4aContainer(bytes(file));
      try {
        if (name === 'open') return container.view();
        const recipe = new TextDecoder().decode(container.member('recipe.json'));
        return await core.runBrowserPortablePipeline(recipe, json(plan.data), { methods });
      } finally {
        container.close();
      }
    }
    let archive = bytes(file), model = null;
    if (name === 'retrain') {
      const fresh = await core.retrainN4aNative(archive, bytes(plan.data), { methods, embedTrainingRecord: false });
      archive = fresh.archiveBytes;
      model = fresh.view;
    }
    const prediction = await core.predictN4aNative(archive, {
      methods, record: bytes(plan.query), entrypoint: 'predict-external', sourceId: 'spectra', partition: 'test',
    });
    return { model, prediction };
  }
  if (kind === 'pipeline' || kind === 'multimodal') {
    let model = await (kind === 'pipeline' ? core.NativePipeline : core.NativeMultimodal).load(read(file));
    if (name === 'retrain') model = await model.retrain(json(plan.data));
    const record = JSON.parse(model.toNativeJSON());
    if (name === 'open') return record;
    const query = json(plan.query);
    const prediction = kind === 'pipeline' ? model.predict(query.x, { sampleIds: query.sample_ids }) : model.predict(query);
    return { model: record, prediction: await prediction };
  }
  if (kind === 'roles') {
    const rows = document => ({ X: document.x, rows: document.x.length, cols: document.x[0].length });
    let model = await core.N4mRolePipeline.fromJSON(read(file), { methods });
    if (name === 'open') return model.toJSON();
    if (name === 'retrain') {
      const data = json(plan.data);
      model = await model.retrain({ ...rows(data), y: data.y }, { methods });
    }
    const query = json(plan.query);
    return { sample_ids: query.sample_ids, values: model.predict(rows(query)).labels };
  }
  if (kind === 'experiment') {
    const members = Object.fromEntries(['manifest.json', 'score_set.json', 'predictions.parquet']
      .map(member => [`results/${member}`, bytes(join(file, 'results', member))]));
    const experiment = await core.openExperiment(bytes(join(file, 'experiment.json')), members);
    return { scores: experiment.compare(), predictions: experiment.predictions() };
  }
  if (name === 'retrain') throw new Error('the JavaScript SDK has no function that retrains a model of a workspace');
  if (name === 'predict') {
    const { x, sample_ids } = json(plan.query);
    return core.nativeWorkspace(file, { name: 'predict_matrix', run_id: plan.run_id, x, sample_ids },
      { methodsLibrary: process.env.N4M_LIBRARY_PATH });
  }
  const group = { name: 'read_record', profile: 'nirs4all.python.run-group.v1', record_id: plan.interrupted_run_id };
  return {
    runs: (await core.nativeWorkspace(file, { name: 'list' })).result.runs,
    run: (await core.nativeWorkspace(file, { name: 'query', run_id: plan.run_id })).result,
    interrupted: (await core.nativeWorkspace(file, group)).result,
  };
}

/** The record that the command `dataset-read` makes of the files of a scenario. */
function recordOfFiles(plan, work) {
  const request = join(work, `${host}.request.json`);
  writeFileSync(request, JSON.stringify({ input: plan.dataset_files }));
  return JSON.parse(execFileSync(process.env.NIRS4ALL_CORE_CLI, ['dataset-read', '--input', request], { encoding: 'utf8' })).dataset;
}

async function observe(plan, recipe, work) {
  if (plan.route === 'archive') return savedFile(plan, work);
  if (plan.route === 'fold-cv') return foldCv(plan);
  if (plan.route === 'host') return retrained(plan, recipe);
  const operands = plan.operands ? JSON.parse(read(plan.operands)) : undefined;
  const query = plan.query ? JSON.parse(read(plan.query)) : undefined;
  if (plan.route === 'portable') {
    // The Node portable route runs in process on Methods WASM and returns a
    // decoded result; it carries no owner JSON text.
    const source = plan.recipe_file ? read(plan.recipe_file) : encode(recipe);
    const result = await core.runBrowserPortablePipeline(source, JSON.parse(read(plan.data)), { methods });
    return { fit: encode(result), replay: 'null' };
  }
  if (plan.route === 'conformal-rows') {
    const { calibration: rows, query: newRows } = JSON.parse(read(plan.data));
    const calibration = await core.calibratePredictions(rows, JSON.parse(encode(recipe)));
    return { fit: encode(calibration), replay: encode(await core.applyCalibration(calibration, newRows)) };
  }
  if (plan.route === 'native-conformal') {
    const { components, preprocessing, coverages, small_sample_policy: smallSamplePolicy } = JSON.parse(encode(recipe));
    const workflow = await core.run(JSON.parse(read(plan.data)), { methods, components, preprocessing });
    let model = await core.calibrate(workflow, JSON.parse(read(plan.calibration)), { methods, coverages, smallSamplePolicy });
    const fit = { calibration: model.calibration };
    if (plan.operations.includes('predict')) {
      model = await core.loadCalibrated(core.exportCalibrated(model));
      // The calibrated prediction takes an IO record, not a matrix and IDs.
      fit.prediction = await core.predictCalibrated(model, JSON.parse(read(plan.query_record)), { methods });
    }
    if (plan.operations.includes('metrics')) {
      // The truth follows the rows of the prediction, by sample ID (src/conformal.d.ts).
      const { sample_ids } = fit.prediction, labels = new Map(query.sample_ids.map((id, i) => [id, query.y[i]]));
      const truth = { sample_ids, values: sample_ids.map(id => [labels.get(id)]) };
      fit.metrics = await core.conformalMetrics(model, fit.prediction, truth);
      fit.reversed_truth_refusal = await core.conformalMetrics(model, fit.prediction,
        { ...truth, sample_ids: [...truth.sample_ids].reverse() }).then(() => 'accepted', error => String(error?.message ?? error));
    }
    return { fit: encode(fit), replay: 'null' };
  }
  if (plan.route === 'native-tune') {
    const { trials, seed, metric } = JSON.parse(encode(recipe));
    const model = await core.tune(JSON.parse(read(plan.data)), {
      trials, seed, metric, methodsLibrary: process.env.N4M_LIBRARY_PATH, archive: join(work, `${host}.n4a`),
    });
    let replay = 'null';
    if (plan.operations.includes('predict')) {
      replay = encode(await model.predict(query.x, { sampleIds: query.sample_ids }));
    }
    return { fit: encode(model.outcome), replay };
  }
  if (plan.route === 'native-multimodal') {
    // The pipeline is passed as text so that the client keeps its number tokens.
    let model = await core.runMultimodal(JSON.parse(read(plan.data)), encode(recipe.pipeline), recipe.source_policies);
    const fit = model.toNativeJSON();
    if (plan.operations.includes('export')) {
      const archive = join(work, `${host}.model.json`);
      await model.export(archive);
      model = await core.NativeMultimodal.load(read(archive));
    }
    let retrain = 'null';
    if (plan.operations.includes('retrain')) {
      retrain = (await model.retrain(JSON.parse(read(plan.retrain_data)))).toNativeJSON();
    }
    let replay = 'null';
    if (plan.operations.includes('predict')) replay = encode(await model.predict(JSON.parse(read(plan.query_record))));
    return { fit, replay, retrain };
  }
  if (plan.route !== 'native' && plan.route !== 'native-stack') throw new Error(`unknown route ${plan.route}`);
  const request = plan.route === 'native-stack' ? { stack: recipe } : recipe;
  const options = operands ? { operands } : {};
  if (plan.folds) options.folds = JSON.parse(read(plan.folds)).folds;
  const shared = plan.operations.includes('workspace');
  if (host === 'browser') {
    if (plan.dataset_files) throw new Error('a web page has no files');
    if (shared) throw new Error('a web page has no workspace folder');
    return browserPipeline(plan, request, options, query);
  }
  if (shared) options.workspace = join(work, `${host}.workspace`);
  const dataset = plan.dataset_files ? recordOfFiles(plan, work) : undefined;
  let model = await core.runPipeline(dataset ?? JSON.parse(read(plan.data)), request, options);
  const fit = model.toNativeJSON();
  if (shared) {
    await core.nativeWorkspace(options.workspace, { name: 'save_recipe', recipe_id: 'shared', pipeline: recipe }, { readOnly: false });
    const found = readdirSync(work).filter(name => name.endsWith('.workspace'));
    const read = await Promise.all(found.map(async name => [name.slice(0, -10), await readWorkspace(join(work, name))]));
    return { fit, replay: encode(Object.fromEntries(read)) };
  }
  if (plan.operations.includes('export')) {
    const archive = join(work, `${host}.model.json`);
    await model.export(archive);
    model = await core.NativePipeline.load(read(archive));
  }
  let retrain = 'null';
  if (plan.operations.includes('retrain')) {
    const retrained = await model.retrain(JSON.parse(read(plan.retrain_data)), operands ? { operands } : {});
    retrain = retrained.toNativeJSON();
  }
  let replay = 'null';
  if (plan.operations.includes('predict')) {
    replay = encode(await (plan.query_record ? model.predict(JSON.parse(read(plan.query_record)))
      : model.predict(query.x, { sampleIds: query.sample_ids, metadata: query.metadata })));
  }
  return { fit, replay, retrain, dataset: dataset && encode(dataset) };
}

/** What a workspace holds, whichever language wrote it: its catalog, its run and its recipe. */
async function readWorkspace(folder) {
  const ask = async operation => (await core.nativeWorkspace(folder, operation)).result;
  const catalog = await ask({ name: 'list' });
  return {
    catalog, results: await ask({ name: 'query', run_id: catalog.runs[0].run_id }),
    recipe: await ask({ name: 'read_recipe', recipe_id: 'shared' }),
  };
}

/** The native recipes on the engine compiled to WebAssembly, which a web page uses. */
async function browserPipeline(plan, request, options, query) {
  const { parseExact } = await import(pathToFileURL(join(modules, 'nirs4all', 'src', 'methods', 'browser-operations.mjs')).href);
  const recipe = parseExact(encode(request)), record = file => JSON.parse(read(file));
  let model = await core.runBrowserPipeline(record(plan.data), {
    methods, ...options, ...(plan.route === 'native-stack' ? recipe : { pipeline: recipe }),
  });
  const fit = model.toNativeJSON();
  if (plan.operations.includes('export')) model = await core.loadBrowserPipeline(model.export());
  let retrain = 'null';
  if (plan.operations.includes('retrain')) {
    const { operands } = options;
    retrain = (await model.retrain(record(plan.retrain_data), { methods, ...(operands ? { operands } : {}) })).export();
  }
  let replay = 'null';
  if (plan.operations.includes('predict')) {
    const rows = plan.query_record ? record(plan.query_record) : queryRecord(record(plan.data), query);
    replay = encode(await model.predict(rows, { methods }));
  }
  return { fit, replay, retrain };
}

/** `predictBrowserPipeline` takes an IO record: the training record with the rows of the query and no labels. */
function queryRecord(data, { sample_ids: ids, x, metadata }) {
  const repeat = value => ids.map(() => value), { dataset } = data, [source] = dataset.sources;
  for (const key of ['independent_unit_ids', 'repetition_ids', 'metadata', 'target_mask']) delete dataset[key];
  Object.assign(source, { sample_ids: ids, array: { ...source.array, shape: [ids.length, x[0].length], values: x } });
  if (source.presence_mask) Object.assign(source.presence_mask, { shape: [ids.length], values: repeat(true) });
  Object.assign(dataset, { sample_ids: ids, y: null, groups: null,
    partitions: { dtype: '<U7', shape: [ids.length], values: repeat('predict') } }, metadata && { metadata });
  return Object.assign(data, { origin_ids: ids, fold_ids: repeat(null) });
}

const output = resolve(process.argv[2]);
for (const work of readdirSync(output).sort().map(id => join(output, id))) {
  if (!existsSync(join(work, 'plan.json'))) continue;
  const planText = read(join(work, 'plan.json'));
  const plan = JSON.parse(planText);
  let result;
  try {
    result = { status: 'ok', message: '', ...(await observe(plan, exactTokens(planText).recipe, work)) };
  } catch (error) { // A public API refusal is an observation.
    result = { status: 'refused', message: String(error?.message ?? error), fit: 'null', replay: 'null', retrain: 'null' };
  }
  const observation = `{"schema":"nirs4all.test-observation.v0","scenario":${JSON.stringify(plan.id)}`
    + `,"host":${JSON.stringify(host)},"versions":${JSON.stringify({ nirs4all: version, node: process.version })}`
    + `,"status":${JSON.stringify(result.status)},"message":${JSON.stringify(result.message)}`
    + `,"fit":${result.fit},"replay":${result.replay},"retrain":${result.retrain ?? 'null'}${result.dataset ? `,"dataset":${result.dataset}` : ''}}`;
  writeFileSync(join(work, `${host}.observation.json`), observation);
}
