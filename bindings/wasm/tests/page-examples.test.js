// Runs the JavaScript examples that a user can copy: README.md of this package and the pages of docs/.
// It needs the Core CLI and the peers of the package (Methods, IO, DAG-ML and ml-random-forest).
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';

const root = new URL('../../../', import.meta.url), read = (file) => fs.readFileSync(new URL(file, root), 'utf8');
const pages = ['bindings/wasm/README.md', 'docs/WORKSPACE_BROWSER_TRANSPORT.md', 'docs/browser-native-pipeline.md', 'docs/native_workspace.md'];
const { NIRS4ALL_CORE_CLI: cli, N4M_LIBRARY_PATH: library } = process.env;
const found = await Promise.all(['@nirs4all/methods', '@nirs4all/io-wasm', 'dag-ml-wasm', 'ml-random-forest'].map((name) =>
  import(name).then(() => null, () => name)));
const missing = [!cli && 'NIRS4ALL_CORE_CLI', !library && 'N4M_LIBRARY_PATH', ...found].filter(Boolean);

const X = Array.from({ length: 12 }, (_, i) => Array.from({ length: 7 }, (_, j) => Math.sin(i + j * 0.4) + i * 0.3 + j * 0.2));
const y = X.map((row) => row[0] * 2 - row[2] + 0.7), ids = X.map((_, i) => `s${i}`);
const encode = (value) => new TextEncoder().encode(typeof value === 'string' ? value : JSON.stringify(value));

async function record(options = {}, rows = X, sampleIds = ids) {
  const { Dataset } = await import('@nirs4all/io-wasm/public-dataset');
  return Dataset.fromSources({ spectra: rows }, { sampleIds, ...options }).toJSON();
}
const training = () => record({ y, targetNames: ['protein'] });
const newIds = ['new.2', 'new.1'];
const prediction = () => record({ targetNames: ['protein'], partitions: ['predict', 'predict'] }, X.slice(0, 2), newIds);

/** The project `fruit` with a closed experiment `batch.1`, and its snapshot. */
async function fruit() {
  const { nativeWorkspace } = await import('nirs4all');
  fs.writeFileSync('train.json', read('bindings/matlab/tests/fixtures/workflow_dense.json'));
  execFileSync(cli, ['workflow-run', '--input', 'train.json', '--output', 'run.json', '--source-id', 'spectra', '--components', '[1,2]',
    '--preprocessing', 'snv_savgol', '--methods-library', library, '--archive', 'model.n4a', '--run-id', 'batch.1', '--results-directory', 'results']);
  execFileSync(cli, ['experiment-save', '--input', 'results', '--destination', 'experiment', '--archive', 'model.n4a', '--output', 'saved.json']);
  await nativeWorkspace('fruit', { name: 'create', project_id: 'fruit' }, { readOnly: false });
  await nativeWorkspace('fruit', { name: 'import_experiment', artifact: 'experiment' }, { readOnly: false });
  await nativeWorkspace('fruit', { name: 'pack', destination: 'fruit.n4w' });
  return snapshot(fs.readFileSync('fruit.n4w'));
}

/** The members of a stored ZIP, as docs/WORKSPACE_BROWSER_TRANSPORT.md describes them. */
function snapshot(zip) {
  const members = {};
  for (let at = zip.readUInt32LE(zip.length - 6); zip.readUInt32LE(at) === 0x02014b50;) {
    const [name, extra, comment] = [28, 30, 32].map((offset) => zip.readUInt16LE(at + offset)), local = zip.readUInt32LE(at + 42);
    const start = local + 30 + zip.readUInt16LE(local + 26) + zip.readUInt16LE(local + 28);
    members[zip.toString('utf8', at + 46, at + 46 + name)] = zip.subarray(start, start + zip.readUInt32LE(at + 24));
    at += 46 + name + extra + comment;
  }
  const { 'workspace.json': indexBytes, ...others } = members;
  return { indexBytes, members: others };
}

async function hostContainer() {
  const hostModelBytes = Uint8Array.of(0, 255, 13, 10), members = ['payloads/model.bin', 'payloads/small.json'];
  const artifact = (id, member, bytes) => ({ id, kind: 'model', owner: 'host.example', content_type: { id: 'host.example.model', version: 1 },
    identity: { owner: 'host.example', schema: 'host.example.model', schema_version: 1, fingerprint_profile: 'sha256.raw.v1',
      fingerprint: createHash('sha256').update(bytes).digest('hex') },
    storage: { kind: 'embedded', root_member: member, member_paths: [member] }, requirements: null });
  const manifest = (count) => JSON.stringify({ schema: 'nirs4all.n4a.container.v1', schema_version: 1, minimum_reader_version: 1,
    container_id: 'container:example', required_features: [], physical_profile: 'zip-stored.v1',
    members: members.slice(0, count).map((member) => ({ path: member, byte_length: 0, sha256: '0'.repeat(64) })),
    artifacts: [artifact('artifact:model', members[0], hostModelBytes), artifact('artifact:small', members[1], encode('{}'))].slice(0, count),
    links: [], entrypoints: [] });
  const { writeN4aContainer } = await import('nirs4all');
  const { archiveBytes } = await writeN4aContainer(manifest(2), [{ path: members[0], bytes: hostModelBytes }, { path: members[1], bytes: encode('{}') }]);
  const chunks = [];
  return { manifestJson: manifest(1), hostModelBytes, file: new Blob([archiveBytes]), modelFile: new Blob([hostModelBytes]), consume: (chunk) => chunks.push(...chunk), sink: { write() {} }, chunks };
}

async function chart() {
  const item = JSON.parse(read('bindings/rust/nirs4all/tests/fixtures/procedure_charts_v1/cases.json')).cases
    .find(({ id }) => id === 'utilities.finite_column_quantiles/finite_column_quantiles-finite-and-missing');
  const controller = JSON.stringify(JSON.parse(item.dsl_text).steps[0].metadata.controller_id), bytes = Buffer.from(item.x_f64le_hex, 'hex');
  return { dslText: item.dsl_text.replace(controller, '"controller:methods.wasm.diagnostic-chart"'), envelopeText: item.envelope_text,
    trainingSampleIds: item.sample_ids, sampleIds: item.sample_ids, cols: item.x_shape[1],
    X: Float64Array.from({ length: bytes.length / 8 }, (_, i) => bytes.readDoubleLE(i * 8)),
    identity: item.dataset_identity };
}

async function roles() {
  const { N4mRolePipeline } = await import('nirs4all'), rows = X.length, cols = X[0].length;
  const fit = (step, target) => N4mRolePipeline.fit({ pipeline: ['n4m:preprocessing.scatter.snv', step] }, { X, rows, cols, y: target });
  const recipe = { pipeline: ['n4m:preprocessing.scatter.snv', { class: 'n4m:models.pls.pls_regression', params: { n_components: 2 } }] };
  const featureNames = X[0].map((_, j) => `w${j}`);
  const trained = await N4mRolePipeline.fit(recipe, { X, rows, cols, y, featureNames });
  return { recipe, X, y, rows, cols, featureNames, envelopeText: JSON.stringify(trained.toJSON()),
    classifier: await fit({ class: 'n4m:models.classification.pls_lda', params: { n_components: 1 } }, y.map((_, i) => Number(i > 5))) };
}

async function forest() {
  const dagMl = await import('dag-ml-wasm');
  dagMl.initSync({ module: fs.readFileSync(new URL(import.meta.resolve('dag-ml-wasm/dag_ml_wasm_bg.wasm'))) });
  const foldSet = JSON.parse(dagMl.kfold_split_json(JSON.stringify({ n_splits: 3, shuffle: true, seed: 42 }), JSON.stringify(ids), 'outer'));
  const artifact = JSON.parse(dagMl.compile_pipeline_dsl_artifact_json(JSON.stringify({ id: 'example', root_seed: 42,
    pipeline: [{ sources: ['x'] }, { split: { type: 'KFold', n_splits: 3 } }, { model: 'RandomForest', params: { n_estimators: 5 } }] })));
  artifact.campaign_template.split_invocation.fold_set = foldSet;
  const { createRandomForestController } = await import('nirs4all');
  const { manifest } = await createRandomForestController({ dagMl, foldSet, dataset: { sampleIds: ids, X, y } });
  return { foldSet, sampleIds: ids, X, y, planJson: dagMl.build_execution_plan_json('plan:example', JSON.stringify(artifact.graph),
    JSON.stringify(artifact.campaign_template), JSON.stringify([manifest])) };
}

const predicted = (replay) => replay.outputs[0].predictions[0].sample_ids;
// `has` is a text of the block, `inputs` what the page takes as known, and `check` what the page says about the result.
const examples = [
  { has: 'decodeAssembledFull(', async inputs() {
    const io = await (await import('nirs4all')).loadIo(), files = [{ name: 'data.csv', bytes: encode('id;1100;1110;y\na;1;2;3\nb;2;3;4\n') }];
    const expected = io.assembleDataset(files, [], JSON.stringify(io.inferFiles(files, null).resolved_spec));
    // The native text holds the same record without the decoded arrays.
    return { expected, nativeRecordText: JSON.stringify(expected, (key, value) => ArrayBuffer.isView(value) ? undefined : value) };
  }, check: ({ dataset }, { expected }) => assert.deepEqual(dataset.blocks.train.x, expected.blocks.train.x) },
  { has: 'experiment.compare()', check: ({ reports, blocks }) => assert.ok(reports.length && blocks.length) },
  { has: 'evidence = workspace.resolve(' }, { has: "experiment.read('results/score_set.json')" },
  { has: 'receipt.toNativeJSON()', check: ({ exact }) => assert.equal(JSON.parse(exact).result.manifest.run_id, 'batch.1') },
  { has: 'produceN4aNative(', async inputs() {
    return { trainingRecordBytes: encode(await training()), newTrainingRecordBytes: encode(await training()), predictionRecordBytes: encode(await prediction()) };
  }, check: ({ prediction, retrained }) => { assert.deepEqual(prediction.sampleIds, newIds); assert.ok(retrained.archiveBytes.length); } },
  { has: 'writeN4aStream(', inputs: hostContainer, check: (_, { chunks, hostModelBytes }) => assert.deepEqual(chunks, [...hostModelBytes]) },
  { has: 'weightsBySampleId', inputs: async () => ({ training: await training(), targetFreePredictRows: await prediction(),
    weightsBySampleId: Object.fromEntries(ids.map((id, i) => [id, 1 + i % 3])) }), check: ({ result }) => assert.deepEqual(predicted(result), newIds) },
  { has: 'runBrowserPortablePipeline(', inputs: () => ({ X, y, recipeText: read('tests/parity/fixtures/portable_kennard_stone_snv_pls.yaml') }),
    check: ({ selected }) => assert.ok(selected.rmse > 0) },
  { has: 'N4mRolePipeline.fromJSON(', inputs: roles, check: ({ data, labels }) => assert.deepEqual([data.length, labels.length], [12, 12]) },
  { has: 'reproduceProcedureChartResults(', inputs: chart },
  { has: 'createRandomForestController(', inputs: forest, check: ({ resultsJson }) => assert.ok(JSON.parse(resultsJson)) },
  { has: 'loadBrowserPipeline(exportedText)', inputs: async () => ({ trainingDataset: await training(), targetFreePredictionDataset: await prediction() }),
    check: ({ prediction }) => assert.deepEqual(predicted(prediction), newIds) },
  { has: 'onTrainingAugmentation', async inputs() {
    const receipts = [];
    return { trainingDataset: await training(), runBrowserPipeline: (await import('nirs4all')).runBrowserPipeline,
      recordCalibration: (receipt) => receipts.push(receipt), receipts };
  }, check: (_, { receipts }) => assert.ok(receipts.length) },
];

function blocks(page) {
  return [...read(page).matchAll(/^```(?:js|javascript)\n([\s\S]*?)^```/gm)].map(({ 1: code, index }) => ({
    place: `${page}:${read(page).slice(0, index).split('\n').length}`, code }));
}

/** Run a block as the body of an async function: `load` replaces its imports, and its top-level constants are returned. */
async function runBlock(code, inputs) {
  const body = code.replace(/^import \{([^}]*)\} from ('[^']+');/gm, 'const {$1} = await load($2);')
    .replace(/^import \* as (\w+) from ('[^']+');/gm, 'const $1 = await load($2);');
  const names = [...body.matchAll(/^const (?:(\w+)|\{([^}]*)\}) =/gm)].flatMap(([, name, list]) => name ?? list.split(',').map((item) => item.trim()))
    .filter(Boolean);
  const AsyncFunction = (async () => {}).constructor;
  return new AsyncFunction('load', ...Object.keys(inputs), `${body}\nreturn { ${names.join(', ')} };`)((name) => import(name), ...Object.values(inputs));
}

test('the JavaScript examples of the pages run', { skip: missing.length > 0 && `not available: ${missing.join(', ')}` }, async (t) => {
  const directory = fs.mkdtempSync(path.join(tmpdir(), 'page examples ')), previous = process.cwd();
  process.chdir(directory);
  t.after(() => { process.chdir(previous); fs.rmSync(directory, { recursive: true }); });
  t.mock.method(console, 'log', () => {});
  const project = await fruit(), unused = new Set(examples);
  for (const { place, code } of pages.flatMap(blocks)) {
    await t.test(place, async () => {
      const example = examples.find(({ has }) => code.includes(has));
      unused.delete(example);
      const inputs = await example?.inputs?.() ?? (code.includes('openWorkspace(') ? project : {});
      const results = await runBlock(code, inputs);
      example?.check?.(results, inputs);
    });
  }
  assert.deepEqual([...unused].map(({ has }) => has), [], 'every entry has its block');
});
