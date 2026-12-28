// The parts of the package that the products read: loaders, the recipe reader, the table of capabilities and ONNX.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import * as nirs4all from '../src/index.js';
import {
  capability_manifest, load_dag_ml_data_wasm, load_dag_ml_wasm, load_data_io_wasm, load_datasets_wasm, load_methods_wasm, load_pipeline_definition, methods_wasm,
  portable_class_names, upstreams,
} from '../src/index.js';

const { inspect_onnx_linear, predict_onnx_linear, write_onnx_linear } = nirs4all;
const ort = await import('onnxruntime-web').catch(() => null);
const execution_profiles = () => capability_manifest().execution_profiles;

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
  assert.equal(typeof (await load_dag_ml_wasm()).derive_controller_manifest_json, 'function');
  assert.equal(typeof load_dag_ml_data_wasm, 'function');
  const formats = await import('@nirs4all/formats-wasm').catch(() => null);
  // dag-ml-data, Formats and IO are builds for a page: Node.js cannot fetch their files.
  if (!formats) await assert.rejects(load_data_io_wasm(), /@nirs4all\/formats-wasm/);
  await assert.rejects(load_datasets_wasm(), /@nirs4all\/datasets-wasm/);
  const methods = await import('@nirs4all/methods').catch(() => null);
  if (!methods) return assert.rejects(load_methods_wasm(), /@nirs4all\/methods/);
  assert.throws(methods_wasm, /load_methods_wasm/);
  await assert.rejects(load_pipeline_definition(roleRecipe), /load_methods_wasm/);
  assert.equal(await load_methods_wasm(), methods);
  assert.equal(methods_wasm(), methods);
});

test('manifest-resolved role recipes normalize from JSON and YAML', async () => {
  const jsonPipeline = await load_pipeline_definition(JSON.stringify(roleRecipe), { methods: roleMethods });
  const yamlPipeline = await load_pipeline_definition(`name: role-loader
pipeline:
  - n4m:preprocessing.scatter.snv
  - class: n4m:models.pls.cppls
    params:
      n_components: 2
`, { methods: roleMethods });
  assert.deepEqual(jsonPipeline, yamlPipeline);
  assert.deepEqual(await portable_class_names(jsonPipeline), [
    'n4m:preprocessing.scatter.snv', 'n4m:models.pls.cppls',
  ]);
  assert.equal(jsonPipeline.pipeline[1].params.n_components, 2);
});

test('class names pass through the Methods module supplied by the page', async () => {
  const definition = await load_pipeline_definition({ dsl: { steps: roleRecipe.pipeline } }, { methods: roleMethods });
  assert.deepEqual(definition.pipeline, roleRecipe.pipeline);
  await assert.rejects(load_pipeline_definition({ pipeline: ['n4m:not.a.method'] }, { methods: roleMethods }), /not.a.method/);
  assert.deepEqual(await portable_class_names([{ class: 'n4m.SNV' }]), ['n4m.SNV']);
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
  'native-workflow': { fit: ['run'], predict: ['predict'], import: ['load_model'], export: ['export'] },
  'native-conformal': { fit: ['calibrate'], predict: ['predict_calibrated'], import: ['apply_calibration'], export: ['calibrate'] },
  [NATIVE_PACKAGE]: { predict: ['replay_methods_archive_v2'], import: ['read_portable_archive_v2'], export: ['export'] },
  [CANONICAL]: { predict: ['predict_n4a_native'], produce: ['produce_n4a_native'], inspect: ['inspect_n4a_bytes'], retrain: ['retrain_n4a_native'] },
  [CONTAINER]: { inspect: ['open_n4a_container'], read: ['open_n4a_container'], write: ['write_n4a_container'], update: ['write_n4a_container'] },
  [ONNX_LINEAR]: { predict: ['predict_onnx_linear'], inspect: ['inspect_onnx_linear'], write: ['write_onnx_linear'] },
};
const profileById = (profiles, id) => profiles.profiles.find((item) => item.id === id);

test('execution profiles equal the generated TOML-owner fixture and the manifest copy', () => {
  const profiles = execution_profiles();
  assert.deepEqual(profiles, READ_PROFILES());
  assert.equal(profiles.schema, 'nirs4all-core.execution-profiles.v1');
  assert.equal(profiles.version, 1);
  assert.deepEqual(profiles.runtime_surfaces, SURFACES);
  assert.deepEqual(profiles.operations, OPERATIONS);
  const manifest = capability_manifest();
  assert.deepEqual(Object.keys(manifest).sort(), ['aggregate', 'execution_profiles', 'runtime_surfaces', 'schema']);
  assert.equal(manifest.schema, 'nirs4all-core.capabilities.v1');
  assert.deepEqual(manifest.runtime_surfaces, SURFACES);
  assert.deepEqual(manifest.execution_profiles, profiles);
});

test('exactly the native profiles are supported, with version 1 and their content types', () => {
  const profiles = execution_profiles();
  assert.deepEqual(profiles.profiles.map((item) => item.id), PROFILE_IDS);
  assert.deepEqual(profiles.profiles.map((item) => item.version), [1, 1, 1, 1, 1, 1]);
  assert.deepEqual(profileById(profiles, 'native-workflow').content_types, [
    { schema: 'nirs4all.native-pipeline.v1', owner: 'nirs4all-core', carried_in: 'native pipeline JSON envelope' },
  ]);
  assert.deepEqual(profileById(profiles, 'native-conformal').content_types, [
    { schema: 'nirs4all.conformal.v1', owner: 'nirs4all-core', carried_in: 'Recipe calibration JSON or conformal/calibration.json in a .n4a file' },
  ]);
  assert.ok(profileById(profiles, 'native-conformal').dependencies.includes('dag_ml'));
  // No retired scope can be reached through the public surface.
  const text = JSON.stringify(capability_manifest());
  for (const term of ['legacy', 'nirs4all-lite', 'portable_pipeline', 'runtime_contract', 'parity-validated', 'conformal_store']) {
    assert.equal(text.includes(term), false, term);
  }
});

test('operation declarations are exact and unsupported entries carry reasons', () => {
  const profiles = execution_profiles();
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
  const profiles = execution_profiles();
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
  const profiles = execution_profiles();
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
  const first = execution_profiles();
  first.profiles[0].operations.fit.javascript_wasm.status = U;
  first.profiles[1].content_types[0].schema = 'mutated';
  delete first.external_federation;
  const manifest = capability_manifest();
  manifest.execution_profiles.profiles.length = 0;
  manifest.runtime_surfaces.push('r');
  assert.deepEqual(execution_profiles(), READ_PROFILES());
  assert.deepEqual(capability_manifest().execution_profiles, READ_PROFILES());
  assert.deepEqual(capability_manifest().runtime_surfaces, SURFACES);
});

test('the recipe and calibration formats are shared across hosts', () => {
  const profiles = execution_profiles();
  for (const id of ['native-workflow', 'native-conformal']) {
    assert.deepEqual(profileById(profiles, id).content_routes, []);
  }
});

test('R is externally federated, outside the Core runtime surfaces, and references only the native profiles', () => {
  const profiles = execution_profiles();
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
  const profile = profileById(execution_profiles(), ONNX_LINEAR);
  assert.deepEqual(profile.content_types.map(({ schema, owner }) => [schema, owner]), [
    ['nirs4all.onnx-linear.v1', 'nirs4all-core'],
  ]);
  assert.match(profile.runtime_requirements.javascript_wasm.join(' '), /caller-supplied onnxruntime-web.*wasm execution provider/);
  const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
  assert.equal(pkg.dependencies?.['onnxruntime-web'], undefined);
  assert.ok(!pkg.peerDependencies?.['onnxruntime-web'] || pkg.peerDependenciesMeta?.['onnxruntime-web']?.optional === true);

  const bytes = new Uint8Array();
  const axes = { feature_names: ['x'], target_names: ['y'], input_representation: 'raw' };
  const input = { ...axes, values: new Float32Array([1]), shape: [1, 1], sample_ids: ['sample'] };
  await assert.rejects(() => nirs4all.predict_onnx_linear(bytes, input), /explicit onnxruntime-web/);
  await assert.rejects(() => nirs4all.write_onnx_linear(new Uint8Array(new SharedArrayBuffer(1)), axes), /non-shared Uint8Array/);
  await assert.rejects(() => nirs4all.inspect_onnx_linear(new Float32Array(1)), /non-shared Uint8Array/);
});

test('a linear ONNX graph is written, inspected and predicted', { skip: !ort && 'onnxruntime-web is not installed' }, async () => {
  // y = x [[2, -1], [1, 3]] + (0.5, -1): the graph of the Rust test, made with scikit-learn.
  const rust = readFileSync(new URL('../../rust/nirs4all/tests/n4a_onnx_linear.rs', import.meta.url), 'utf8');
  const graph = Buffer.from(rust.split('concat!(')[1].split('))')[0].match(/"[^"]*"/g).map(text => text.slice(1, -1)).join(''), 'base64');
  const names = { feature_names: ['signal', 'reference'], input_representation: 'dense-f32' };
  const archive = await write_onnx_linear(new Uint8Array(graph),
    { ...names, target_names: ['response', 'calibration'], output_representation: 'raw' });
  const facts = await inspect_onnx_linear(archive);
  assert.deepEqual([facts.feature_names, facts.target_names], [names.feature_names, ['response', 'calibration']]);
  ort.env.wasm.numThreads = 1;
  const input = { ...names, values: Float32Array.of(1, 2, 3, -1), shape: [2, 2], sample_ids: ['s12', 's2'] };
  const prediction = await predict_onnx_linear(archive, input, { ort });
  assert.deepEqual(prediction.sample_ids, ['s12', 's2']);
  assert.deepEqual([...prediction.values], [4.5, 4, 5.5, -7]);
  await assert.rejects(predict_onnx_linear(archive, { ...input, feature_names: ['reference', 'signal'] }, { ort }), /invalid_feature_order/);
});
