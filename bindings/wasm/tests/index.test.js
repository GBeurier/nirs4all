import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import test from 'node:test';
import { parse as parseYaml } from 'yaml';

import * as nirs4all from '../src/index.js';
import {
  dagMl,
  dagMlData,
  capabilityManifest,
  datasets,
  executionProfiles,
  formats,
  importUpstream,
  io,
  loadDagMl,
  loadDagMlData,
  loadDagMlDataWasm,
  loadDagMlWasm,
  loadDataIoWasm,
  loadDatasets,
  loadDatasetsWasm,
  loadFormats,
  loadIo,
  loadIoAssembledWire,
  localImplementationRegistry,
  loadMethods,
  loadMethodsWasm,
  loadPipelineDefinition,
  loadPortableStack,
  loadArchiveV2Native,
  methods,
  methodsWasm,
  portableClassNames,
  replayMethodsArchiveV2,
  runtimeSurfaces,
  upstream,
  upstreams,
} from '../src/index.js';

const roleRecipe = {
  name: 'role-loader',
  pipeline: [
    'n4m:preprocessing.scatter.snv',
    { class: 'n4m:models.pls.cppls', params: { n_components: 2 } },
  ],
};
const roleMethods = {
  methodClass(id) {
    if (!['preprocessing.scatter.snv', 'models.pls.cppls'].includes(id)) {
      throw new Error(`Unknown method ${id}`);
    }
    return class {};
  },
};

test('public V1 WASM surface exports expected names', () => {
  assert.deepEqual(
    Object.keys(nirs4all).sort(),
    [
      'BrowserNativePipeline',
      'NativeMultimodal',
      'NativePipeline',
      'loadBrowserPipeline',
      'predictBrowserPipeline',
      'runBrowserNumericalProcedure',
      'runBrowserPipeline',
      'runBrowserPortablePipeline',
      'runMultimodal',
      'runPipeline',
      'openWorkspace',
      'openWorkspaceExperiment',
      'nativeWorkspace',
      'nativeWorkspaceCapabilities',
      'openProcedureChartResults',
      'replayProcedureCharts',
      'reproduceProcedureChartResults',
      'runProcedureCharts',
      'sealProcedureChartResults',
      'validateProcedureChartRecord',
      'runStagedSelectionPipeline',
      'BrowserTuningResult',
      'CalibratedWorkflow',
      'MultimodalPredictor',
      'N4aContainer',
      'N4aInspectionSession',
      'NativeTuningResult',
      'Workflow',
      'calibrate',
      'conformalMetrics',
      'dataset',
      'exportCalibrated',
      'exportWorkflow',
      'generate',
      'load',
      'loadBrowserTuning',
      'loadCalibrated',
      'loadTuning',
      'openExperiment',
      'predict',
      'predictCalibrated',
      'predictMultimodalArchive',
      'retrain',
      'robustness',
      'run',
      'tune',
      'tuneBrowser',
      'dagMl',
      'dagMlData',
      'capabilityManifest',
      'executionProfiles',
      'createAsyncJsEstimatorController',
      'createDagMlNodeResult',
      'createDagMlModelManifest',
      'createJsEstimatorController',
      'createN4mModelController',
      'createRandomForestController',
      'datasets',
      'formats',
      'importUpstream',
      'inspectMethodsArchiveV2Predictors',
      'inspectN4aBytes',
      'inspectN4aContainer',
      'inspectOnnxLinear',
      'io',
      'loadDagMl',
      'loadArchiveV2Native',
      'loadDagMlData',
      'loadDagMlDataWasm',
      'loadDagMlWasm',
      'loadDataIoWasm',
      'loadDatasets',
      'loadDatasetsWasm',
      'loadFormats',
      'loadIo',
      'loadIoAssembledWire',
      'localImplementationRegistry',
      'loadMethods',
      'loadMethodsWasm',
      'loadPipelineDefinition',
      'loadPortableStack',
      'methods',
      'methodsWasm',
      'N4M_ROLE_PREFIX',
      'N4M_TRAINED_PIPELINE_SCHEMA',
      'N4mRolePipeline',
      'n4mRoleCapabilities',
      'openN4aContainer',
      'portableClassNames',
      'predictN4aNative',
      'predictOnnxLinear',
      'produceN4aNative',
      'readPortableArchiveV2',
      'replayMethodsArchiveV2',
      'retrainN4aNative',
      'runtimeSurfaces',
      'upstream',
      'upstreams',
      'writeN4aContainer',
      'writeN4aStream',
      'writeOnnxLinear',
      'calibrateNativePackage',
      'writeNativePredictorPackage',
      'writeNativeRefitPackage',
    ].sort(),
  );
  assert.equal(nirs4all.loadPipelineDefinition, loadPipelineDefinition);
  assert.equal(nirs4all.loadArchiveV2Native, loadArchiveV2Native);
  assert.equal(nirs4all.replayMethodsArchiveV2, replayMethodsArchiveV2);
  assert.equal(nirs4all.runtimeSurfaces, runtimeSurfaces);
  assert.equal(nirs4all.capabilityManifest, capabilityManifest);
  assert.equal(nirs4all.methodsWasm, methodsWasm);
});

test('staged selection pipelines delegate to the DAG-ML coordinator', async () => {
  const calls = [];
  const dagMl = {
    execute_staged_selection_json(recipe, invoke) {
      calls.push(recipe);
      return invoke('{"task":"plan"}');
    },
  };
  const invoke = (taskJson) => `handled ${taskJson}`;
  await assert.rejects(nirs4all.runStagedSelectionPipeline('{"schema_version":1}', invoke, { dagMl }));
  await assert.rejects(nirs4all.runStagedSelectionPipeline('{"id":"\ud800"}', invoke, { dagMl }), /valid UTF-16/);
  assert.deepEqual(calls, []);
  const recipe = {
    schema_version: 1, method_id: 'aom_pop.aom_chain_screen_refit',
    fold_set: { id: 'folds:test', sample_ids: ['s1', 's2'], sample_groups: {}, folds: [
      { fold_id: 'fold:0', train_sample_ids: ['s1'], validation_sample_ids: ['s2'], metadata: {} },
      { fold_id: 'fold:1', train_sample_ids: ['s2'], validation_sample_ids: ['s1'], metadata: {} },
    ] },
    chains: { raw: [[0, []]] },
    stages: [{ id: 'screen', chain_ids: ['raw'], pls_components: [1], batch_size: 1, top_k: 1 }],
    fit: { center_x: true, center_y: true, scale_x: false, scale_y: false },
    refit_top_k: 1, exact_batch_size: 1,
  };
  assert.equal(await nirs4all.runStagedSelectionPipeline(JSON.stringify(recipe), invoke, { dagMl }),
    'handled {"task":"plan"}');
  const lowered = JSON.parse(calls[0]);
  assert.equal(lowered.bank.length, 1);
  assert.deepEqual(lowered.bank[0].params.chain, recipe.chains.raw);
  assert.equal(lowered.screens[0].candidates[0], lowered.bank[0].id);
  await nirs4all.runStagedSelectionPipeline(calls[0], invoke, { dagMl });
  assert.deepEqual(JSON.parse(calls[1]), lowered);
  await assert.rejects(nirs4all.runStagedSelectionPipeline({}, invoke, { dagMl }), /JSON recipe text/);
  await assert.rejects(nirs4all.runStagedSelectionPipeline('{}', invoke, { dagMl: {} }), /lacks staged selection/);
});

test('expected upstreams are registered', () => {
  assert.deepEqual(
    upstreams.map((item) => item.key),
    ['dag_ml', 'dag_ml_data', 'formats', 'io', 'datasets', 'methods'],
  );
});

test('native assembled-record decoding loads the IO owner without a local adapter', async () => {
  const module = await loadIoAssembledWire();
  const owner = await import('@nirs4all/io-wasm/assembled-wire');
  assert.equal(module.decodeAssembledFull, owner.decodeAssembledFull);
  assert.throws(() => module.decodeAssembledFull({ assembled_schema_version: 2 }), TypeError);
});

test('upstream lookup returns metadata', () => {
  assert.equal(upstream('methods').role, 'Portable C ABI PLS/NIRS numerical engine');
  assert.deepEqual(upstream('methods').candidates, ['@nirs4all/methods']);
  assert.deepEqual(upstream('formats').candidates, ['@nirs4all/formats-wasm']);
  assert.deepEqual(upstream('io').candidates, ['@nirs4all/io-wasm']);
  assert.deepEqual(upstream('datasets').candidates, ['@nirs4all/datasets-wasm']);
  assert.equal(upstream('missing'), null);
});

test('domain proxies expose keys', () => {
  assert.equal(formats.key, 'formats');
  assert.equal(io.key, 'io');
  assert.equal(datasets.key, 'datasets');
  assert.equal(methods.key, 'methods');
  assert.equal(dagMl.key, 'dag_ml');
  assert.equal(dagMlData.key, 'dag_ml_data');
});

test('public upstream loaders map to the declared V1 upstreams', () => {
  assert.equal(typeof loadFormats, 'function');
  assert.equal(typeof loadIo, 'function');
  assert.equal(typeof loadDatasets, 'function');
  assert.equal(typeof loadMethods, 'function');
  assert.equal(typeof loadDagMl, 'function');
  assert.equal(typeof loadDagMlData, 'function');
  assert.equal(typeof loadMethodsWasm, 'function');
  assert.equal(typeof loadDagMlWasm, 'function');
  assert.equal(typeof loadDagMlDataWasm, 'function');
  assert.equal(typeof loadDatasetsWasm, 'function');
  assert.equal(typeof loadDataIoWasm, 'function');
});

test('local implementation registry delegates to the DAG-ML constructor', async () => {
  class Registry {
    register_loss() {}
    register_metric() {}
    bind_training_loss() {}
  }
  const registry = await localImplementationRegistry({ LocalImplementationRegistry: Registry });
  assert.ok(registry instanceof Registry);
  assert.equal(typeof registry.register_loss, 'function');
  assert.equal(typeof registry.register_metric, 'function');
  assert.equal(typeof registry.bind_training_loss, 'function');
});

test('local implementation registry rejects an old DAG-ML module', async () => {
  await assert.rejects(
    () => localImplementationRegistry({}),
    /does not expose LocalImplementationRegistry.*upgrade dag-ml-wasm/s,
  );
});

test('local implementation registry rejects an old registry surface', async () => {
  class Registry {}
  await assert.rejects(
    () => localImplementationRegistry({ LocalImplementationRegistry: Registry }),
    /does not expose register_loss, register_metric, bind_training_loss.*upgrade dag-ml-wasm/s,
  );
});

test('public upstream loaders return installed owners and report missing peers', async () => {
  // The development install includes DAG-ML, IO and the locked DAG-ML Data peer.
  await assert.rejects(loadFormats, /upstream 'formats'.*@nirs4all\/formats-wasm/s);
  assert.equal(typeof (await loadIo()).inferFiles, 'function');
  await assert.rejects(loadDatasets, /upstream 'datasets'.*@nirs4all\/datasets-wasm/s);
  assert.equal(typeof (await loadDagMl()).derive_controller_manifest_json, 'function');
  assert.equal(await loadDagMlData(), await import('dag-ml-data-wasm'));
});

test('the optional Methods peer is shared by loaders or explicitly unavailable', async () => {
  await assert.rejects(() => importUpstream('missing'), /Unknown nirs4all upstream/);
  try {
    import.meta.resolve('@nirs4all/methods');
  } catch (error) {
    assert.equal(error.code, 'ERR_MODULE_NOT_FOUND');
    await assert.rejects(loadMethods, /upstream 'methods'.*@nirs4all\/methods/s);
    await assert.rejects(() => methods.import(), /nirs4all upstream 'methods' is not installed/);
    await assert.rejects(() => loadPortableStack(['methods']), /nirs4all upstream 'methods' is not installed/);
    return;
  }
  const peer = await import('@nirs4all/methods');
  assert.equal(await loadMethods(), peer);
  assert.equal(await methods.import(), peer);
  assert.equal((await loadPortableStack(['methods'])).methods, peer);
});

test('manifest-resolved role recipes normalize from JSON and YAML', () => {
  const jsonPipeline = loadPipelineDefinition(JSON.stringify(roleRecipe), { methods: roleMethods });
  const yamlPipeline = loadPipelineDefinition(`name: role-loader
pipeline:
  - n4m:preprocessing.scatter.snv
  - class: n4m:models.pls.cppls
    params:
      n_components: 2
`, { methods: roleMethods });
  assert.deepEqual(jsonPipeline, yamlPipeline);
  assert.deepEqual(portableClassNames(jsonPipeline), [
    'n4m:preprocessing.scatter.snv', 'n4m:models.pls.cppls',
  ]);
  assert.equal(jsonPipeline.pipeline[1].params.n_components, 2);
});

test('legacy runner aliases are refused; class-name inspection is not admission', () => {
  for (const name of [
    'nirs4all.operators.transforms.StandardNormalVariate',
    'sklearn.cross_decomposition.PLSRegression',
    'n4m.KennardStone', 'n4m.SNV', 'n4m.PLSRegression',
  ]) {
    const source = { pipeline: [{ class: name }] };
    assert.deepEqual(portableClassNames(source), [name]);
    assert.throws(() => loadPipelineDefinition(source, { methods: roleMethods }),
      /outside the current nirs4all-core portable subset/);
  }
  assert.throws(() => loadPipelineDefinition({ pipeline: ['n4m:not.a.method'] },
    { methods: roleMethods }), /outside the current.*n4m:not\.a\.method$/);
  assert.throws(() => loadPipelineDefinition(roleRecipe), /resolve through the Methods manifest/);
});

test('R-shaped train augmentation normalizes from JSON and YAML with role recipes', () => {
  const augmentation = { train_augmentation: {
    class: 'n4m.NativeXAugmentation',
    params: { kind: 'gaussian_noise', values: [0.03], seed: 42 },
  } };
  const source = { pipeline: [augmentation, roleRecipe.pipeline[1]] };
  assert.deepEqual(loadPipelineDefinition(JSON.stringify(source), { methods: roleMethods }),
    loadPipelineDefinition(`pipeline:
  - train_augmentation:
      class: n4m.NativeXAugmentation
      params:
        kind: gaussian_noise
        values: [0.03]
        seed: 42
  - class: n4m:models.pls.cppls
    params:
      n_components: 2
`, { methods: roleMethods }));
  assert.throws(() => loadPipelineDefinition({ pipeline: [
    { class: 'n4m.NativeXAugmentation' }, roleRecipe.pipeline[1],
  ] }, { methods: roleMethods }), /outside the current/);
  assert.throws(() => loadPipelineDefinition({ pipeline: [
    augmentation, augmentation, roleRecipe.pipeline[1],
  ] }, { methods: roleMethods }), /outside the current/);
});

test('YAML scalars with two readings are refused, exact texts are kept', () => {
  const load = (value) => loadPipelineDefinition(`value: ${value}\npipeline: []`);
  for (const text of ['010', '-010', '+07', '08', '1_000', '1_0.5', '1.0_5', '1:30', '1:30:45', '1:30.5', 'yes', 'No', 'ON', 'off']) {
    for (const value of [text, `[1, ${text}]`, `{${text}: 1}`]) {
      assert.throws(() => load(value), (error) => error.message.startsWith(`ambiguous YAML value '${text}'`), value);
    }
    for (const value of [`'${text}'`, `"${text}"`, `!!str ${text}`]) assert.doesNotThrow(() => load(value), value);
  }
  for (const text of ['2026-12-24', '10:75', '1.2.3_4', 'y', '10', '0', '0.5', 'true']) assert.doesNotThrow(() => load(text), text);
  assert.throws(() => load('[1'), /flow/i);
});

test('historical shared parity fixtures keep JSON and YAML in lockstep', () => {
  const fixtureDir = new URL('../../../tests/parity/fixtures/', import.meta.url);
  const names = readdirSync(fixtureDir)
    .filter((name) => name.startsWith('portable_') && name.endsWith('.json'))
    .map((name) => name.slice(0, -'.json'.length))
    .sort();

  assert.ok(names.length >= 4);
  for (const name of names) {
    const jsonPipeline = JSON.parse(readFileSync(new URL(`${name}.json`, fixtureDir), 'utf8'));
    const yamlPipeline = parseYaml(readFileSync(new URL(`${name}.yaml`, fixtureDir), 'utf8'));
    assert.deepEqual(jsonPipeline, yamlPipeline);
    assert.ok(portableClassNames(jsonPipeline).length > 0);
  }
});

test('role-loader envelopes, direct arrays and comments preserve recipe data', () => {
  const options = { methods: roleMethods };
  const definition = loadPipelineDefinition(roleRecipe, options);
  assert.deepEqual(loadPipelineDefinition({ steps: definition.pipeline }, options).pipeline, definition.pipeline);
  assert.deepEqual(loadPipelineDefinition(definition.pipeline, options).pipeline, definition.pipeline);
  const commented = loadPipelineDefinition({
    ...roleRecipe, description: 'Role recipe', random_state: 42,
    pipeline: [{ _comment: 'Ignored step' }, roleRecipe.pipeline[0],
      { ...roleRecipe.pipeline[1], _comment: 'Ignored annotation' }],
  }, options);
  assert.deepEqual(commented.pipeline, definition.pipeline);
  assert.equal(commented.description, 'Role recipe');
  assert.equal(commented.random_state, 42);
  assert.throws(() => loadPipelineDefinition({ pipeline: {} }, options), /array of steps/);
});

const profilesFixtureUrl = new URL('../../../tests/parity/expected/capability_profiles.json', import.meta.url);
const READ_PROFILES = () => JSON.parse(readFileSync(profilesFixtureUrl, 'utf8'));
const CANONICAL = 'native-n4a-canonical';
const CONTAINER = 'n4a-container';
const NATIVE_PACKAGE = 'native-methods-package';
const ONNX_LINEAR = 'onnx-linear-regression';
const R_PROFILE_IDS = ['native-workflow', 'native-conformal', NATIVE_PACKAGE, CANONICAL, CONTAINER];
const PROFILE_IDS = [...R_PROFILE_IDS, ONNX_LINEAR];
const SURFACES = ['python', 'javascript_wasm', 'rust', 'matlab_octave'];
// The native package and ONNX profiles declare no MATLAB/Octave entrypoints.
const PROFILE_SURFACES = {
  [NATIVE_PACKAGE]: ['python', 'javascript_wasm', 'rust'],
  [ONNX_LINEAR]: ['python', 'javascript_wasm', 'rust'],
};
const surfacesOf = (id) => PROFILE_SURFACES[id] ?? SURFACES;
const OPERATIONS = ['compile', 'fit', 'predict', 'import', 'export', 'produce', 'inspect', 'calibrate', 'retrain', 'read', 'write', 'update'];
const S = 'supported';
const U = 'unsupported';
// Exact operation declaration, statuses in SURFACES order.
// The canonical V1 actions are explicit unsupported cells in the older profiles; the canonical
// profile declares compile/fit/import/export unsupported (no aliases) and calibration on Rust only.
// Arbitrary-container read/write/update and owner-neutral inspection belong to n4a-container.
const NO_CANONICAL = { produce: [U, U, U, U], inspect: [U, U, U, U], calibrate: [U, U, U, U], retrain: [U, U, U, U] };
const NO_STORAGE = { read: [U, U, U, U], write: [U, U, U, U], update: [U, U, U, U] };
const EXPECTED_STATUS = {
  'native-workflow': { compile: [U, U, S, U], fit: [S, S, S, S], predict: [S, S, S, S], import: [S, S, U, S], export: [S, S, U, S], ...NO_CANONICAL, ...NO_STORAGE },
  'native-conformal': { compile: [U, U, U, U], fit: [S, S, S, S], predict: [S, S, S, S], import: [S, S, U, S], export: [S, S, U, S], ...NO_CANONICAL, ...NO_STORAGE },
  [NATIVE_PACKAGE]: {
    compile: [U, U, U, U], fit: [U, U, U, U], predict: [S, S, S, U], import: [S, S, S, U], export: [S, S, S, U], ...NO_CANONICAL, ...NO_STORAGE,
  },
  [CANONICAL]: {
    compile: [U, U, U, U], fit: [U, U, U, U], predict: [S, S, S, S], import: [U, U, U, U], export: [U, U, U, U],
    produce: [S, S, S, S], inspect: [S, S, S, S], calibrate: [U, U, S, U], retrain: [S, S, S, S], ...NO_STORAGE,
  },
  [CONTAINER]: {
    compile: [U, U, U, U], fit: [U, U, U, U], predict: [U, U, U, U], import: [U, U, U, U], export: [U, U, U, U],
    produce: [U, U, U, U], inspect: [S, S, S, S], calibrate: [U, U, U, U], retrain: [U, U, U, U],
    read: [S, S, S, S], write: [S, S, S, S], update: [S, S, S, S],
  },
  [ONNX_LINEAR]: {
    compile: [U, U, U, U], fit: [U, U, U, U], predict: [S, S, U, U], import: [U, U, U, U], export: [U, U, U, U],
    ...NO_CANONICAL, ...NO_STORAGE, inspect: [S, S, S, U], write: [S, S, S, U],
  },
};
const EXPECTED_WASM_SYMBOLS = {
  'native-workflow': {
    fit: ['runBrowserPipeline'],
    predict: ['BrowserNativePipeline.predict', 'predictBrowserPipeline'],
    import: ['loadBrowserPipeline'],
    export: ['BrowserNativePipeline.export'],
  },
  'native-conformal': { fit: ['calibrate'], predict: ['predictCalibrated'], import: ['loadCalibrated'], export: ['exportCalibrated'] },
  [NATIVE_PACKAGE]: { predict: ['replayMethodsArchiveV2'], import: ['readPortableArchiveV2'], export: ['writeNativePredictorPackage', 'writeNativeRefitPackage'] },
  [CANONICAL]: { predict: ['predictN4aNative'], produce: ['produceN4aNative'], inspect: ['inspectN4aBytes'], retrain: ['retrainN4aNative'] },
  [CONTAINER]: { inspect: ['openN4aContainer'], read: ['openN4aContainer'], write: ['writeN4aContainer'], update: ['writeN4aContainer'] },
  [ONNX_LINEAR]: { predict: ['predictOnnxLinear'], inspect: ['inspectOnnxLinear'], write: ['writeOnnxLinear'] },
};
const profileById = (profiles, id) => profiles.profiles.find((item) => item.id === id);

test('execution profiles equal the generated TOML-owner fixture and the manifest copy', () => {
  const profiles = executionProfiles();
  assert.deepEqual(profiles, READ_PROFILES());
  assert.equal(profiles.schema, 'nirs4all-core.execution-profiles.v1');
  assert.equal(profiles.version, 1);
  assert.deepEqual(profiles.runtime_surfaces, SURFACES);
  assert.deepEqual(profiles.operations, OPERATIONS);
  assert.deepEqual(runtimeSurfaces, SURFACES);
  const manifest = capabilityManifest();
  assert.deepEqual(Object.keys(manifest).sort(), ['aggregate', 'executionProfiles', 'runtimeSurfaces', 'schema']);
  assert.equal(manifest.schema, 'nirs4all-core.capabilities.v1');
  assert.deepEqual(manifest.runtimeSurfaces, SURFACES);
  assert.deepEqual(manifest.executionProfiles, profiles);
});

test('exactly the native profiles are supported, with version 1 and their content types', () => {
  const profiles = executionProfiles();
  assert.deepEqual(profiles.profiles.map((item) => item.id), PROFILE_IDS);
  assert.deepEqual(profiles.profiles.map((item) => item.version), [1, 1, 1, 1, 1, 1]);
  assert.deepEqual(profileById(profiles, 'native-workflow').content_types, [
    { schema: 'nirs4all.native-pipeline.v1', owner: 'nirs4all-core', carried_in: 'native pipeline JSON envelope' },
  ]);
  assert.deepEqual(profileById(profiles, 'native-conformal').content_types, [
    { schema: 'nirs4all.calibrated.v1', owner: 'nirs4all-core', carried_in: 'Core calibration wrapper JSON, only on the content_routes that name this schema: the Rust calibrate_archive return value, the CLI fit/load responses and the MATLAB struct. The JS/WASM host object and the Python host object carry no schema id; import/export transfer the native DAG Package V2 (scientific package schema2) carried in the owner-neutral Core V1 container (physical schema1) via native-methods-package@1' },
  ]);
  assert.ok(profileById(profiles, 'native-conformal').dependencies.includes('dag_ml'));
  // No retired scope can be reached through the public surface.
  const text = JSON.stringify(capabilityManifest());
  for (const term of ['legacy', 'nirs4all-lite', 'portable_pipeline', 'runtime_contract', 'parity-validated', 'conformal_store']) {
    assert.equal(text.includes(term), false, term);
  }
});

test('operation declarations are exact and unsupported entries carry reasons', () => {
  const profiles = executionProfiles();
  for (const [id, table] of Object.entries(EXPECTED_STATUS)) {
    const profile = profileById(profiles, id);
    assert.deepEqual(profile.surfaces, surfacesOf(id));
    assert.deepEqual(Object.keys(profile.operations), OPERATIONS);
    for (const operation of OPERATIONS) {
      const cells = profile.operations[operation];
      assert.deepEqual(Object.keys(cells), SURFACES);
      assert.deepEqual(SURFACES.map((surface) => cells[surface].status), table[operation], `${id}.${operation}`);
      for (const surface of SURFACES) {
        const cell = cells[surface];
        if (cell.status === U) {
          assert.ok(cell.reason.length > 0);
          assert.equal(cell.entrypoints, undefined);
        } else {
          assert.ok(cell.entrypoints.length > 0);
          assert.equal(cell.reason, undefined);
        }
      }
    }
  }
});

test('supported WASM entrypoints are real exports with the declared symbols', () => {
  const profiles = executionProfiles();
  let checked = 0;
  for (const profile of profiles.profiles) {
    for (const operation of OPERATIONS) {
      const cell = profile.operations[operation].javascript_wasm;
      if (cell.status !== S) continue;
      assert.deepEqual(cell.entrypoints.map((item) => item.symbol), EXPECTED_WASM_SYMBOLS[profile.id][operation]);
      for (const { symbol, source } of cell.entrypoints) {
        assert.ok(source.startsWith('bindings/wasm/src/'), source);
        const [owner, method] = symbol.split('.');
        if (method === undefined) {
          assert.equal(typeof nirs4all[owner], 'function', symbol);
        } else {
          assert.equal(typeof nirs4all[owner]?.prototype?.[method], 'function', symbol);
        }
        checked += 1;
      }
    }
  }
  assert.equal(checked, 24);
});

test('browser requirements name WASM builds only and every surface has its own requirements', () => {
  const profiles = executionProfiles();
  for (const profile of profiles.profiles) {
    assert.deepEqual(Object.keys(profile.runtime_requirements), surfacesOf(profile.id));
    const browser = profile.runtime_requirements.javascript_wasm.join(' ');
    assert.match(browser, /WASM builds/);
    assert.match(browser, /no native library path and no CLI/);
    assert.equal(profile.runtime_requirements.rust.some((row) => row.includes('CLI') && !row.includes('no CLI')), false);
    // The envelope/V2 profiles shell out to the CLI on Python and MATLAB/Octave; the canonical profile
    // uses the Python native extension (no CLI) and the CLI only on MATLAB/Octave; so does n4a-container.
    const cliSurfaces = [NATIVE_PACKAGE, ONNX_LINEAR].includes(profile.id) ? [] : [CANONICAL, CONTAINER].includes(profile.id) ? ['matlab_octave'] : ['python', 'matlab_octave'];
    for (const surface of cliSurfaces) {
      assert.ok(profile.runtime_requirements[surface].some((row) => row.includes('nirs4all-core-archive CLI')), surface);
    }
  }
});

test('current browser-native exports stay public next to the profile entrypoints', () => {
  for (const name of ['runBrowserPipeline', 'loadBrowserPipeline', 'predictBrowserPipeline']) {
    assert.equal(typeof nirs4all[name], 'function', name);
  }
  assert.equal(typeof nirs4all.BrowserNativePipeline, 'function');
  for (const method of ['predict', 'export', 'retrain', 'compare']) {
    assert.equal(typeof nirs4all.BrowserNativePipeline.prototype[method], 'function', method);
  }
});

test('the removed capability APIs are not exported and refuse access', () => {
  for (const name of ['runtimeContracts', 'artifactContracts', 'controllerCapabilities',
    'requiredKeywordRegistryEntries', 'portableOperatorClasses']) {
    assert.equal(name in nirs4all, false, name);
  }
});

test('execution profiles are returned as independent copies of frozen data', () => {
  const first = executionProfiles();
  first.profiles[0].operations.fit.javascript_wasm.status = U;
  first.profiles[1].content_types[0].schema = 'mutated';
  delete first.external_federation;
  const manifest = capabilityManifest();
  manifest.executionProfiles.profiles.length = 0;
  manifest.runtimeSurfaces.push('r');
  assert.deepEqual(executionProfiles(), READ_PROFILES());
  assert.deepEqual(capabilityManifest().executionProfiles, READ_PROFILES());
  assert.deepEqual(capabilityManifest().runtimeSurfaces, SURFACES);
  assert.equal(Object.isFrozen(nirs4all.runtimeSurfaces), true);
});

test('content is declared per route: JS/WASM never carries the wrapper schema id', () => {
  const profiles = executionProfiles();
  assert.deepEqual(profileById(profiles, 'native-workflow').content_routes, []);
  const routes = profileById(profiles, 'native-conformal').content_routes;
  assert.equal(routes.length, 21);
  const wasm = routes.filter((route) => route.surface === 'javascript_wasm');
  assert.deepEqual(wasm.map((route) => [route.operation, route.route, route.carries]), [
    ['fit', 'public_return', 'host_object'], ['fit', 'archive_transfer', 'native_archive_v2'],
    ['import', 'public_return', 'host_object'], ['import', 'archive_transfer', 'native_archive_v2'],
    ['export', 'archive_transfer', 'native_archive_v2'],
  ]);
  assert.ok(wasm.every((route) => route.schema === undefined));
  assert.deepEqual(wasm.find((route) => route.route === 'public_return').fields, ['archive', 'calibration']);
  for (const route of routes.filter((item) => item.route === 'archive_transfer')) {
    assert.equal(route.archive_schema_version, 2);
    assert.equal(route.calibration_in_archive, 'PortablePredictorPackage.conformal_calibration');
    assert.equal(route.schema, undefined);
  }
  assert.deepEqual([...new Set(routes.filter((route) => route.schema).map((route) => route.schema))], ['nirs4all.calibrated.v1']);
  // Every route names a supported public entrypoint of its operation and surface.
  for (const route of routes) {
    const cell = profileById(profiles, 'native-conformal').operations[route.operation][route.surface];
    assert.equal(cell.status, 'supported');
    assert.ok(cell.entrypoints.some((entry) => entry.symbol === route.entrypoint), JSON.stringify(route));
  }
});

test('R is externally federated, outside the Core runtime surfaces, and references only the native profiles', () => {
  const profiles = executionProfiles();
  assert.equal(profiles.runtime_surfaces.includes('r'), false);
  assert.equal(runtimeSurfaces.includes('r'), false);
  assert.equal(profiles.external_federation.length, 1);
  const [r] = profiles.external_federation;
  assert.equal(r.surface, 'r');
  assert.equal(r.core_runtime_surface, false);
  assert.equal(r.status, 'externally-federated');
  assert.equal(r.repository, 'nirs4all-r');
  assert.deepEqual(r.profiles, R_PROFILE_IDS);
  assert.ok(r.entrypoints.every((entry) => R_PROFILE_IDS.includes(entry.profile)));
});

test('ONNX linear prediction requires a caller runtime and rejects unsupported byte buffers', async () => {
  const profile = profileById(executionProfiles(), ONNX_LINEAR);
  assert.deepEqual(profile.content_types.map(({ schema, owner }) => [schema, owner]), [
    ['nirs4all.onnx-linear.v1', 'nirs4all-core'],
  ]);
  assert.match(profile.runtime_requirements.javascript_wasm.join(' '), /caller-supplied onnxruntime-web.*wasm execution provider/);
  const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
  assert.equal(pkg.dependencies?.['onnxruntime-web'], undefined);
  assert.ok(!pkg.peerDependencies?.['onnxruntime-web'] || pkg.peerDependenciesMeta?.['onnxruntime-web']?.optional === true);

  const bytes = new Uint8Array();
  const axes = { featureNames: ['x'], targetNames: ['y'], inputRepresentation: 'raw' };
  const input = { ...axes, values: new Float32Array([1]), shape: [1, 1], sampleIds: ['sample'] };
  await assert.rejects(() => nirs4all.predictOnnxLinear(bytes, input), /explicit onnxruntime-web/);
  await assert.rejects(() => nirs4all.writeOnnxLinear(new Uint8Array(new SharedArrayBuffer(1)), axes), /non-shared Uint8Array/);
  await assert.rejects(() => nirs4all.inspectOnnxLinear(new Float32Array(1)), /non-shared Uint8Array/);
});
