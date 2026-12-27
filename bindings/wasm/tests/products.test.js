// The parts of the package that the products read: loaders, the recipe reader, the table of capabilities and ONNX.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import * as nirs4all from '../src/index.js';
import {
  capabilityManifest, loadDagMlDataWasm, loadDagMlWasm, loadDataIoWasm, loadDatasetsWasm, loadMethodsWasm, loadPipelineDefinition, methodsWasm,
  portableClassNames, upstreams,
} from '../src/index.js';

const { inspectOnnxLinear, predictOnnxLinear, writeOnnxLinear } = nirs4all;
const ort = await import('onnxruntime-web').catch(() => null);
const executionProfiles = () => capabilityManifest().executionProfiles;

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

test('each loader gives the installed package of its owner, and one that is missing is named', async () => {
  assert.deepEqual(upstreams.map(({ key }) => key), ['dag_ml', 'dag_ml_data', 'formats', 'io', 'datasets', 'methods']);
  assert.equal(typeof (await loadDagMlWasm()).derive_controller_manifest_json, 'function');
  assert.equal(typeof loadDagMlDataWasm, 'function');
  const formats = await import('@nirs4all/formats-wasm').catch(() => null);
  // dag-ml-data, Formats and IO are builds for a page: Node.js cannot fetch their files.
  if (!formats) await assert.rejects(loadDataIoWasm(), /@nirs4all\/formats-wasm/);
  await assert.rejects(loadDatasetsWasm(), /@nirs4all\/datasets-wasm/);
  const methods = await import('@nirs4all/methods').catch(() => null);
  if (!methods) return assert.rejects(loadMethodsWasm(), /@nirs4all\/methods/);
  assert.throws(methodsWasm, /loadMethodsWasm/);
  assert.throws(() => loadPipelineDefinition(roleRecipe), /resolve through the Methods manifest/);
  assert.equal(await loadMethodsWasm(), methods);
  assert.equal(methodsWasm(), methods);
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
  'native-workflow': { fit: ['run'], predict: ['predict'], import: ['loadModel'], export: ['export'] },
  'native-conformal': { fit: ['calibrate'], predict: ['predictCalibrated'], import: ['applyCalibration'], export: ['calibrate'] },
  [NATIVE_PACKAGE]: { predict: ['replayMethodsArchiveV2'], import: ['readPortableArchiveV2'], export: ['export'] },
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
    { schema: 'nirs4all.calibrated.v1', owner: 'nirs4all-core', carried_in: 'Core calibration wrapper JSON, only on the content_routes that name this schema: the Rust calibrate_archive return value, and the CLI fit/load responses. The host objects of JavaScript, MATLAB/Octave and Python carry no schema id; import/export transfer the native DAG Package V2 (scientific package schema2) carried in the owner-neutral Core V1 container (physical schema1) via native-methods-package@1' },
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
  assert.equal(checked, 22);
});

test('browser requirements name WASM builds and every surface has its own requirements', () => {
  const profiles = executionProfiles();
  for (const profile of profiles.profiles) {
    assert.deepEqual(Object.keys(profile.runtime_requirements), surfacesOf(profile.id));
    const browser = profile.runtime_requirements.javascript_wasm.join(' ');
    assert.match(browser, /WASM builds/);
    assert.equal(profile.runtime_requirements.rust.some((row) => row.includes('CLI') && !row.includes('no CLI')), false);
    // The envelope/V2 profiles shell out to the CLI on Python and MATLAB/Octave; the canonical profile
    // uses the Python native extension (no CLI) and the CLI only on MATLAB/Octave; so does n4a-container.
    const cliSurfaces = [NATIVE_PACKAGE, ONNX_LINEAR].includes(profile.id) ? [] : [CANONICAL, CONTAINER].includes(profile.id) ? ['matlab_octave'] : ['python', 'matlab_octave'];
    for (const surface of cliSurfaces) {
      assert.ok(profile.runtime_requirements[surface].some((row) => row.includes('nirs4all-core-archive CLI')), surface);
    }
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
});

test('content is declared per route: JS/WASM never carries the wrapper schema id', () => {
  const profiles = executionProfiles();
  assert.deepEqual(profileById(profiles, 'native-workflow').content_routes, []);
  const routes = profileById(profiles, 'native-conformal').content_routes;
  assert.equal(routes.length, 17);
  const wasm = routes.filter((route) => route.surface === 'javascript_wasm');
  assert.deepEqual(wasm.map((route) => [route.operation, route.route, route.carries]), [
    ['fit', 'public_return', 'host_object'], ['fit', 'archive_transfer', 'native_archive_v2'],
    ['import', 'archive_transfer', 'native_archive_v2'], ['export', 'archive_transfer', 'native_archive_v2'],
  ]);
  assert.ok(wasm.every((route) => route.schema === undefined));
  assert.deepEqual(wasm.find((route) => route.route === 'public_return').fields, ['calibration', 'calibrators']);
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

test('a linear ONNX graph is written, inspected and predicted', { skip: !ort && 'onnxruntime-web is not installed' }, async () => {
  // y = x [[2, -1], [1, 3]] + (0.5, -1): the graph of the Rust test, made with scikit-learn.
  const rust = readFileSync(new URL('../../rust/nirs4all/tests/n4a_onnx_linear.rs', import.meta.url), 'utf8');
  const graph = Buffer.from(rust.split('concat!(')[1].split('))')[0].match(/"[^"]*"/g).map(text => text.slice(1, -1)).join(''), 'base64');
  const names = { featureNames: ['signal', 'reference'], inputRepresentation: 'dense-f32' };
  const archive = await writeOnnxLinear(new Uint8Array(graph),
    { ...names, targetNames: ['response', 'calibration'], outputRepresentation: 'raw' });
  const facts = await inspectOnnxLinear(archive);
  assert.deepEqual([facts.feature_names, facts.target_names], [names.featureNames, ['response', 'calibration']]);
  ort.env.wasm.numThreads = 1;
  const input = { ...names, values: Float32Array.of(1, 2, 3, -1), shape: [2, 2], sampleIds: ['s12', 's2'] };
  const prediction = await predictOnnxLinear(archive, input, { ort });
  assert.deepEqual(prediction.sample_ids, ['s12', 's2']);
  assert.deepEqual([...prediction.values], [4.5, 4, 5.5, -7]);
  await assert.rejects(predictOnnxLinear(archive, { ...input, featureNames: ['reference', 'signal'] }, { ort }), /invalid_feature_order/);
});
