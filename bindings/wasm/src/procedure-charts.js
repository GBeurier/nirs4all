// Model-free Methods procedures on raw input: DAG-ML procedure-only charts in WASM.
//
// A recipe whose steps are all DAG-ML `chart` steps declaring terminal Methods
// procedures on their raw Data input `x` fits nothing (docs/contracts/initial-
// full-refit-v1.md in DAG-ML, "Model-free procedures on raw input"). DAG-ML
// compiles, admits and schedules it, builds the fit-free package and the
// results-only procedure record, and validates both. The Core Methods WASM
// chart host (`./methods/n4m_procedure_chart.mjs`) joins each task view to the
// caller's raw rows by sample ID and runs the procedures in Methods, which
// computes every number. This module only wires those owners together, keeps
// the owners' exact record and package texts, and stores the results-only
// record with its recipe in a Core `.n4a`, under the content types that DAG-ML
// declares (`dag-ml-wasm/procedure-results`). It parses no result, computes no
// scientific digest and has no other procedure route.
import { executeBrowserMethods } from './browser-native-pipeline.js';
import { exactJson } from './methods/browser-operations.mjs';
import { loadArchiveV2Native } from './archive-v2.js';
import { loadDagMlWasm, loadMethodsWasm } from './index.js';
import { openN4aContainer, writeN4aContainer } from './n4a.js';
import { owner } from './host-options.js';

const json = JSON.stringify;
const isObject = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const requireValue = (ok, message) => { if (!ok) throw new TypeError(message); };
const ordered = (value) => (Array.isArray(value) ? value.map(ordered) : isObject(value)
  ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, ordered(value[key])])) : value);

// The archive members, keyed by the DAG-ML member names of
// `dag-ml-wasm/procedure-results`. DAG-ML declares each member's content type,
// facet kind and identity profile; Core chooses the artifact IDs and paths.
const MEMBERS = Object.freeze({
  record: Object.freeze({ artifact: 'result', path: 'dagml/procedure_record.json', text: 'recordJson' }),
  dsl: Object.freeze({ artifact: 'dsl', path: 'recipe/dsl.json', text: 'dslJson' }),
  controller_manifests: Object.freeze({ artifact: 'controllers', path: 'recipe/controller_manifests.json',
    text: 'controllerManifestsJson' }),
  training_envelope: Object.freeze({ artifact: 'envelope', path: 'recipe/training_envelope.json',
    text: 'trainingEnvelopeJson' }),
  training_sample_ids: Object.freeze({ artifact: 'training_sample_ids', path: 'recipe/training_sample_ids.json',
    text: 'trainingSampleIdsJson' }),
});
const RECORD_PROFILE = 'dagml_tcv1';
const RAW_PROFILE = 'sha256.raw.v1';

// The DAG-ML declaration of the results-only archive content types. There is no
// Core copy to fall back on: without it, Core neither seals nor opens.
async function contentTypes(options) {
  let declared = options.procedureResults;
  if (declared === undefined) {
    try {
      declared = await import('dag-ml-wasm/procedure-results');
    } catch (error) {
      throw new Error('The loaded dag-ml-wasm declares no results-only procedure content types '
        + `(dag-ml-wasm/procedure-results): ${String(error?.message ?? error).split('\n')[0]}`);
    }
  }
  const types = declared?.PROCEDURE_RESULTS_CONTENT_TYPES;
  requireValue(isObject(types) && Object.keys(MEMBERS).every((member) => isObject(types[member])
    && typeof types[member].id === 'string' && Number.isSafeInteger(types[member].version) && types[member].version > 0
    && ['result', 'recipe'].includes(types[member].kind)
    && (types[member].kind === 'result' ? RECORD_PROFILE : RAW_PROFILE) === types[member].fingerprint_profile)
    && types.record.kind === 'result',
  'The loaded dag-ml-wasm declares no results-only procedure content types this Core reads.');
  return types;
}

async function dependencies(options) {
  requireValue(isObject(options), 'options must be an object.');
  const [dag, methods, adapter, native] = await Promise.all([
    options.dagMl ?? loadDagMlWasm(), options.methods ?? loadMethodsWasm(),
    options.chartAdapter ?? import('./methods/n4m_procedure_chart.mjs'), loadArchiveV2Native(),
  ]);
  if (typeof methods.loadModule === 'function') await methods.loadModule();
  const missing = ['build_explicit_phase_plan_json',
    'execute_initial_full_refit_json', 'replay_initial_full_refit_json', 'initial_full_refit_predict_envelope_json',
    'validate_initial_full_refit_procedure_record_json']
    .filter((name) => typeof dag?.[name] !== 'function');
  requireValue(missing.length === 0 && typeof adapter?.N4mWasmProcedureChartController === 'function',
    `The loaded DAG-ML WASM cohort lacks the procedure-chart contract (${missing.join(', ') || 'n4m-procedure-chart'}).`);
  requireValue(typeof native.n4m_terminal_procedure_refs_json === 'function',
    'The loaded Core WASM module lacks the procedure-chart contract (n4m_terminal_procedure_refs_json).');
  requireValue(typeof native.sha256_bytes === 'function', 'Native Core SHA-256 bridge is required.');
  // The controller version names the exact n4m.wasm bytes. Only the host knows
  // them: the caller states them, or Core hashes the module it resolved itself.
  let wasmSha256 = options.methodsWasmSha256;
  if (wasmSha256 === undefined && options.methods === undefined && typeof process !== 'undefined' && process.versions?.node) {
    const { readFile } = await import('node:fs/promises');
    wasmSha256 = native.sha256_bytes(new Uint8Array(await readFile(new URL('n4m.wasm', import.meta.resolve('@nirs4all/methods')))));
  }
  requireValue(typeof wasmSha256 === 'string' && /^[0-9a-f]{64}$/.test(wasmSha256),
    'methodsWasmSha256 (the SHA-256 of the loaded n4m.wasm) is required to sign the Methods runtime.');
  return { dag, methods, native, wasmSha256, digest: (bytes) => native.sha256_bytes(bytes),
    Controller: adapter.N4mWasmProcedureChartController };
}

// Every step is a chart; every data binding reads the one raw source.
function chartRecipe(source, named = false) {
  const dsl = typeof source === 'string' ? JSON.parse(source) : source;
  requireValue(isObject(dsl) && typeof dsl.id === 'string' && Array.isArray(dsl.steps) && dsl.steps.length > 0,
    'dsl must be a DAG-ML pipeline DSL object with steps.');
  requireValue(dsl.steps.every((step) => isObject(step) && step.kind === 'chart'),
    'A procedure-chart recipe holds chart steps only; models and fitted transforms use the fitted workflows.');
  const principalPorts = new Set(dsl.steps.flatMap((step) =>
    (step.terminal_procedures ?? []).map((procedure) => procedure.input_port)));
  const bindings = (dsl.data_bindings ?? []).filter((binding) => !named || principalPorts.has(binding.input_name));
  const sources = new Set(bindings.flatMap((binding) => binding.source_ids ?? []));
  requireValue(sources.size === 1, 'The chart data bindings must read exactly one raw source.');
  const controllers = new Set(dsl.steps.map((step) => step.metadata?.controller_id));
  requireValue(controllers.size === 1 && typeof [...controllers][0] === 'string',
    'Every chart step names the same Methods WASM chart controller in metadata.controller_id.');
  return { sourceId: [...sources][0], controllerId: [...controllers][0] };
}

// Dense raw rows by sample ID, with optional column coordinates.
function rawSource(source, sourceId) {
  requireValue(isObject(source) && Array.isArray(source.sampleIds) && Number.isSafeInteger(source.cols) && source.cols > 0,
    'source must be { sampleIds, X: Float64Array (row-major), cols }.');
  requireValue(source.X instanceof Float64Array && source.X.length === source.sampleIds.length * source.cols,
    'source.X must be a row-major Float64Array of sampleIds.length x cols values (any binary64, non-finite included).');
  return { sourceId, sampleIds: [...source.sampleIds], matrix: { data: source.X, rows: source.sampleIds.length, cols: source.cols },
    ...(source.axis === undefined ? {} : { axis: source.axis }) };
}

function textOf(value, name) {
  if (typeof value === 'string') return value;
  requireValue(isObject(value), `${name} must be an object or its exact JSON text.`);
  return json(value);
}

/**
 * Run a procedure-only chart recipe once (DAG-ML initial full refit, no
 * splitter) on raw rows. `recipe` is `{ dsl, trainingEnvelope, trainingSampleIds,
 * packageId }`; `source` is `{ sampleIds, X, cols, axis? }`. Returns the exact DAG-ML
 * `recordJson` and `packageJson` (both validated), the recipe texts, the signed
 * controller manifests, the loaded Methods runtime and the host invocations.
 */
export async function runProcedureCharts(recipe, source, options = {}) {
  requireValue(isObject(recipe), 'recipe must be an object.');
  if (recipe.operation) {
    requireValue(/^[0-9a-f]{64}$/.test(options.methodsWasmSha256), 'methodsWasmSha256 is required.');
    const text = await executeBrowserMethods('procedure', exactJson({source, operation:recipe.operation},true), options);
    const run = Object.fromEntries(Object.entries(JSON.parse(text)).map(([key,value]) =>
      [key.replace(/_([a-z])/g, (_,c)=>c.toUpperCase()),value]));
    run.runtime.wasm_sha256 = run.runtime.library_sha256;
    return {...run, record:JSON.parse(run.recordJson), package:JSON.parse(run.packageJson)};
  }
  const hasNamedInputs = source?.roles !== undefined || recipe.procedureReferences !== undefined;
  const { sourceId, controllerId } = chartRecipe(recipe.dsl, hasNamedInputs);
  const ids = recipe.trainingSampleIds;
  requireValue(Array.isArray(ids) && ids.length > 0 && ids.every((id) => typeof id === 'string'),
    'recipe.trainingSampleIds must list the sample IDs of the run.');
  requireValue(typeof recipe.packageId === 'string' && recipe.packageId.length > 0, 'recipe.packageId is required.');
  const deps = await dependencies(options);
  const { dag } = deps;
  let node;
  let referencesJson;
  if (hasNamedInputs) {
    requireValue(isObject(source?.roles), 'Named chart inputs require source.roles.');
    requireValue(typeof dag.compile_pipeline_dsl_artifact_json === 'function'
      && typeof dag.execute_initial_full_refit_with_procedure_references_json === 'function',
    'The loaded DAG-ML WASM cohort lacks named procedure chart execution.');
    const raw = textOf(recipe.dsl, 'recipe.dsl');
    const compiled = JSON.parse(owner(() => dag.compile_pipeline_dsl_artifact_json(raw)));
    const charts = JSON.parse(raw).steps;
    requireValue(charts.length === 1, 'A procedure recipe with named inputs requires one chart step.');
    node = compiled.graph.nodes.find((candidate) => candidate.id === charts[0].id);
    requireValue(Array.isArray(node?.ports?.inputs), 'The compiled chart has no input port definitions.');
    referencesJson = textOf(recipe.procedureReferences ?? {}, 'recipe.procedureReferences');
  }
  const { targets, paired, references, referenceProcedures } = source?.roles ?? {};
  const controller = new deps.Controller({ methods: deps.methods, coreNative: deps.native, wasmSha256: deps.wasmSha256, digest: deps.digest, controllerId,
    source: rawSource(source, sourceId), targets, paired, references, referenceProcedures });
  try {
    const manifestsJson = json([controller.manifest(dag, node?.ports.inputs)]);
    const dslJson = textOf(recipe.dsl, 'recipe.dsl');
    const envelopeJson = textOf(recipe.trainingEnvelope, 'recipe.trainingEnvelope');
    const idsJson = json(ids);
    // DAG-ML plans the exact DSL text (same plan id, training cohort and checks as its
    // Python in-process REFIT): the compiled graph never becomes JavaScript values,
    // so integer-valued doubles such as 0.0 keep their canonical identity.
    const planJson = owner(() => dag.build_explicit_phase_plan_json(dslJson, envelopeJson, manifestsJson, 'REFIT', idsJson));
    const plan = JSON.parse(planJson);
    const rootSeed = plan.campaign?.root_seed ?? 0;
    requireValue(Number.isSafeInteger(rootSeed) && rootSeed >= 0,
      'The chart recipe root_seed must be a safe non-negative integer for the JavaScript host.');
    const runId = `run:${JSON.parse(dslJson).id}:REFIT:in-process`;
    const outcome = JSON.parse(owner(() => hasNamedInputs
      ? dag.execute_initial_full_refit_with_procedure_references_json(planJson, manifestsJson, envelopeJson,
        idsJson, referencesJson, recipe.packageId, runId, String(rootSeed), controller.callback)
      : dag.execute_initial_full_refit_json(planJson, manifestsJson, envelopeJson,
        idsJson, recipe.packageId, runId, String(rootSeed), controller.callback)));
    const recordJson = outcome.procedure_record_json;
    const packageJson = outcome.initial_full_refit_package_json;
    requireValue(typeof recordJson === 'string' && typeof packageJson === 'string',
      'DAG-ML returned no exact procedure record text: the recipe binds no procedure, or dag-ml-wasm predates procedure_record_json.');
    owner(() => dag.validate_initial_full_refit_procedure_record_json(recordJson));
    owner(() => dag.validate_initial_full_refit_procedure_record_json(recordJson, packageJson));
    return {
      recordJson, packageJson, record: outcome.procedure_record, package: outcome.initial_full_refit_package,
      dslJson, controllerManifestsJson: manifestsJson, trainingEnvelopeJson: envelopeJson, trainingSampleIdsJson: idsJson,
      ...(hasNamedInputs ? { procedureReferencesJson: referencesJson } : {}),
      runtime: structuredClone(controller.runtime), calls: structuredClone(controller.calls),
    };
  } finally {
    controller.close();
  }
}

/**
 * Self-referenced PREDICT replay of a fit-free procedure-only package on a new
 * cohort: no hydration, the procedures re-estimate everything from the cohort
 * rows. `cohort` is DAG-ML's predict-cohort construction request; the replay
 * rows are its physical sample IDs in DAG-ML's canonical order.
 */
export async function replayProcedureCharts(packageJson, cohort, source, options = {}) {
  requireValue(typeof packageJson === 'string', 'packageJson must be the exact package text.');
  const pkg = JSON.parse(packageJson);
  const plan = pkg.effective_plan;
  const manifests = Object.values(plan?.controller_manifests ?? {});
  requireValue(manifests.length === 1 && manifests[0].operator_kind === 'chart' && (pkg.procedure_outputs ?? []).length > 0,
    'Only a procedure-only chart package replays here.');
  const sources = new Set(Object.values(plan.node_plans ?? {})
    .flatMap((node) => (node.data_bindings ?? []).flatMap((binding) => binding.source_ids ?? [])));
  requireValue(sources.size === 1, 'The chart data bindings must read exactly one raw source.');
  const [sourceId] = sources;
  const deps = await dependencies(options);
  const { dag } = deps;
  const controller = new deps.Controller({ methods: deps.methods, coreNative: deps.native, wasmSha256: deps.wasmSha256, digest: deps.digest,
    controllerId: manifests[0].controller_id, controllerVersion: manifests[0].controller_version,
    source: rawSource(source, sourceId) });
  try {
    controller.manifest(dag);
    const envelopeJson = owner(() => dag.initial_full_refit_predict_envelope_json(packageJson, textOf(cohort, 'cohort')));
    const outcome = JSON.parse(owner(() => dag.replay_initial_full_refit_json(packageJson, envelopeJson,
      json(pkg.procedure_outputs.map((output) => output.output_id)), '{}',
      options.runId ?? `run:${pkg.package_id}:PREDICT`, controller.callback)));
    return { replayOutcome: outcome.replay_outcome, calls: structuredClone(controller.calls) };
  } finally {
    controller.close();
  }
}

/** DAG-ML validation of a stored record alone, against its package, or against a reproduction. */
export async function validateProcedureChartRecord(recordJson, { packageJson = null, reproductionJson = null, dagMl } = {}) {
  requireValue(typeof recordJson === 'string', 'recordJson must be the exact stored record text.');
  const dag = dagMl ?? await loadDagMlWasm();
  owner(() => dag.validate_initial_full_refit_procedure_record_json(recordJson, packageJson, reproductionJson));
}

/**
 * Seal a results-only `.n4a`: the exact record and the recipe that reproduces
 * it (DSL, signed controller manifests, training envelope, training sample IDs),
 * plus a reference to every raw input by its owner identity. No package, state,
 * artifact or input value is stored. `inputs` is `[{ id, identity }]`, where
 * `identity` is the input's `sha256.raw.v1` owner identity; together they must
 * cover every `data_content_fingerprint` the record binds.
 */
export async function sealProcedureChartResults(run, { inputs } = {}, options = {}) {
  requireValue(isObject(run), 'run must be the result of runProcedureCharts.');
  const types = await contentTypes(options);
  const texts = Object.fromEntries(Object.entries(MEMBERS).map(([member, { text }]) => [member, run[text]]));
  for (const [member, value] of Object.entries(texts)) {
    requireValue(typeof value === 'string' && value.length > 0, `run.${MEMBERS[member].text} must be exact JSON text.`);
  }
  // The content version is the payload's own: the archive stores the V1 REFIT training envelope.
  const envelopeVersion = JSON.parse(texts.training_envelope).schema_version ?? 1;
  requireValue(envelopeVersion === types.training_envelope.version,
    `The training envelope declares schema_version ${envelopeVersion}; a results-only archive stores the `
    + `${types.training_envelope.id} version ${types.training_envelope.version} REFIT training envelope.`);
  const dag = options.dagMl ?? await loadDagMlWasm();
  owner(() => dag.validate_initial_full_refit_procedure_record_json(run.recordJson));
  const record = JSON.parse(run.recordJson);
  // As in the Rust seal: the archive would drop the role inputs, so the recipe could not be reproduced.
  requireValue((record.procedure_references ?? []).length === 0
    && (record.procedure_results ?? []).every((result) => Object.keys(result.role_inputs ?? {}).length === 0),
  'A chart with procedure role inputs has no results-only archive yet: DAG-ML declares no results-only content '
    + 'type for its role inputs (role envelopes, targets, row-paired values).');
  requireValue(Array.isArray(inputs) && inputs.length > 0 && inputs.every((input) => isObject(input)
    && /^[a-z][a-z0-9_.-]*$/i.test(input.id) && isObject(input.identity)
    && input.identity.fingerprint_profile === RAW_PROFILE && /^[0-9a-f]{64}$/.test(input.identity.fingerprint)),
  'inputs must be [{ id, identity }] with a sha256.raw.v1 owner identity.');
  const declared = new Set(inputs.map((input) => input.identity.fingerprint));
  const bound = (record.input_data_identities ?? []).map((identity) => identity.data_content_fingerprint);
  requireValue(bound.length > 0 && bound.every((fingerprint) => declared.has(fingerprint)),
    'The inputs must reference every raw input content the record binds.');
  const native = await loadArchiveV2Native();
  const sha = (bytes) => native.sha256_bytes(bytes);
  const encoder = new TextEncoder();
  const members = Object.entries(texts).map(([member, text]) => ({ member, ...MEMBERS[member], bytes: encoder.encode(text) }));
  const artifacts = members.map(({ member, artifact, path, bytes }) => {
    const type = types[member];
    return { id: artifact, kind: type.kind, owner: 'dag-ml', content_type: { id: type.id, version: type.version },
      identity: { owner: 'dag-ml', schema: type.id, schema_version: type.version, fingerprint_profile: type.fingerprint_profile,
        fingerprint: type.kind === 'result' ? record.record_fingerprint : sha(bytes) },
      storage: { kind: 'embedded', root_member: path, member_paths: [path] }, requirements: null };
  });
  const manifest = {
    schema: 'nirs4all.n4a.container.v1', schema_version: 1, minimum_reader_version: 1,
    container_id: `container:${record.package_id}.procedure-results`, required_features: [], physical_profile: 'zip-stored.v1',
    members: members.map(({ path, bytes }) => ({ path, byte_length: bytes.byteLength, sha256: sha(bytes) })),
    artifacts: [
      ...artifacts,
      ...inputs.map((input) => ({ id: `input.${input.id}`, kind: 'dataset', owner: input.identity.owner,
        content_type: { id: input.identity.schema, version: input.identity.schema_version }, identity: { ...input.identity },
        storage: { kind: 'reference', root_sha256: input.identity.fingerprint }, requirements: null })),
    ],
    links: [
      ...artifacts.filter((artifact) => artifact.kind === 'recipe').map((artifact) => ({ id: `link:${artifact.id}`,
        owner: 'dag-ml', relation: 'recipe_of', source_artifact: artifact.id, target_artifact: MEMBERS.record.artifact })),
      ...inputs.map((input) => ({ id: `link:input.${input.id}`, owner: 'dag-ml', relation: 'dataset_of',
        source_artifact: `input.${input.id}`, target_artifact: MEMBERS.record.artifact })),
    ],
    entrypoints: [],
  };
  return writeN4aContainer(manifest, members.map(({ path, bytes }) => ({ path, bytes })), options);
}

/**
 * Read a results-only `.n4a`. Each member is found by its DAG-ML content type,
 * never by path, and must carry the declared kind and identity; DAG-ML then
 * validates the record alone. Readable is not executable: only
 * `reproduceProcedureChartResults` establishes the recipe.
 */
export async function openProcedureChartResults(bytes, options = {}) {
  const types = await contentTypes(options);
  const container = await openN4aContainer(bytes, options);
  try {
    const decoder = new TextDecoder('utf-8', { fatal: true });
    const { artifacts } = JSON.parse(decoder.decode(container.manifestBytes()));
    const native = await loadArchiveV2Native();
    const text = {};
    for (const member of Object.keys(MEMBERS)) {
      const type = types[member];
      const found = artifacts.filter((artifact) => artifact.content_type?.id === type.id);
      requireValue(found.length === 1, found.length === 0 && member === 'record'
        ? 'This .n4a holds no DAG-ML procedure record.'
        : `This .n4a must hold exactly one ${type.id} artifact; it holds ${found.length}.`);
      const [artifact] = found;
      const { identity, storage } = artifact;
      requireValue(artifact.owner === 'dag-ml' && artifact.content_type.version === type.version,
        `Artifact \`${artifact.id}\` declares ${type.id} version ${artifact.content_type.version} of owner `
        + `${artifact.owner}; DAG-ML declares dag-ml version ${type.version}.`);
      requireValue(artifact.kind === type.kind,
        `Artifact \`${artifact.id}\` (${type.id}) is stored as ${artifact.kind}; DAG-ML declares it a ${type.kind}.`);
      requireValue(identity?.owner === 'dag-ml' && identity.schema === type.id && identity.schema_version === type.version
        && identity.fingerprint_profile === type.fingerprint_profile,
      `Artifact \`${artifact.id}\` does not carry the DAG-ML ${type.id} identity (${type.fingerprint_profile}).`);
      requireValue(storage?.kind === 'embedded' && storage.member_paths?.length === 1
        && storage.member_paths[0] === storage.root_member,
      `Artifact \`${artifact.id}\` (${type.id}) must embed exactly its root member.`);
      const memberBytes = container.member(storage.root_member);
      requireValue(type.fingerprint_profile !== RAW_PROFILE || native.sha256_bytes(memberBytes) === identity.fingerprint,
        `Artifact \`${artifact.id}\` bytes differ from its ${RAW_PROFILE} identity.`);
      text[member] = decoder.decode(memberBytes);
    }
    const dag = options.dagMl ?? await loadDagMlWasm();
    owner(() => dag.validate_initial_full_refit_procedure_record_json(text.record));
    const result = artifacts.find((artifact) => artifact.content_type?.id === types.record.id);
    requireValue(JSON.parse(text.record).record_fingerprint === result.identity.fingerprint,
      `Artifact \`${result.id}\` declares another record identity than its record_fingerprint.`);
    return {
      ...Object.fromEntries(Object.entries(MEMBERS).map(([member, { text: key }]) => [key, text[member]])),
      inputs: artifacts.filter((artifact) => artifact.kind === 'dataset' && artifact.storage?.kind === 'reference')
        .map((artifact) => ({ id: artifact.id.replace(/^input\./, ''), identity: { ...artifact.identity } })),
    };
  } finally {
    container.close();
  }
}

/**
 * Cold re-fit of a sealed results-only `.n4a` on its stored raw input: the
 * archived recipe runs again with a fresh chart host, which must sign the same
 * Methods runtime, and DAG-ML validates the archived record against the fresh
 * record as a reproduction. Returns the archived and fresh record texts.
 */
export async function reproduceProcedureChartResults(bytes, source, options = {}) {
  const archived = await openProcedureChartResults(bytes, options);
  const record = JSON.parse(archived.recordJson);
  const deps = await dependencies(options);
  const run = await runProcedureCharts({ dsl: archived.dslJson, trainingEnvelope: archived.trainingEnvelopeJson,
    trainingSampleIds: JSON.parse(archived.trainingSampleIdsJson), packageId: `${record.package_id}.reproduction` },
  source, { ...options, dagMl: deps.dag, methods: deps.methods, methodsWasmSha256: deps.wasmSha256 });
  requireValue(json(ordered(JSON.parse(run.controllerManifestsJson))) === json(ordered(JSON.parse(archived.controllerManifestsJson))),
    `This process signs another Methods runtime or admits other procedures (${run.runtime.controller_version}); `
    + 'its re-fit is another recipe, not a reproduction.');
  owner(() => deps.dag.validate_initial_full_refit_procedure_record_json(archived.recordJson, null, run.recordJson));
  return { archived, fresh: run };
}
