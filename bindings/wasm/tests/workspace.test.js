import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import test from 'node:test';
import { openWorkspace } from '../src/workspace.js';
import { nativeWorkspace } from '../src/native-workspace.js';
import { openExperiment } from '../src/result-view.js';
import { RESULTS, nativeResults, rewriteParquet } from './native-results.mjs';
const fixture = process.env.NIRS4ALL_WORKSPACE_FIXTURE;

function snapshotInputs(directory = fixture) {
  const indexBytes = fs.readFileSync(path.join(directory, 'workspace.json'));
  const index = JSON.parse(indexBytes);
  const members = Object.fromEntries(Object.keys(index.files).map(name => [name, fs.readFileSync(path.join(directory, name))]));
  return { indexBytes, index, members };
}

const objectPath = digest => `objects/${digest}`;
const recordResults = (record, members) => nativeResults(Object.fromEntries(
  RESULTS.map(name => [name, members[objectPath(record.members[name].sha256)]])));
const indexBytesFor = index => Buffer.from(JSON.stringify(index));

function retainObject(index, members, bytes) {
  const sha256 = createHash('sha256').update(bytes).digest('hex');
  members[objectPath(sha256)] = bytes;
  index.files[objectPath(sha256)] = sha256;
  return { sha256 };
}

test('native workspace snapshot queries native results and exports fit-free lifecycle', { skip: !fixture }, async () => {
  const { indexBytes, index, members } = snapshotInputs();
  const workspace = await openWorkspace(indexBytes, members);
  assert.equal(workspace.validationLevel, 'hashed_native_snapshot_and_native_experiments');
  assert.equal(workspace.workspaceId, index.workspace_id);
  assert.equal(workspace.projectId, index.project_id);
  assert.equal(workspace.revision, index.revision);
  assert.deepEqual(workspace.catalog, index.catalog);
  workspace.catalog.runs.length = 0;
  assert.deepEqual(workspace.catalog, index.catalog);
  assert.ok(!('sdkSchemaVersion' in workspace));
  const run = workspace.runs()[0].runId;
  const record = index.catalog.runs.find(item => item.run_id === run);
  const view = await recordResults(record, members);
  assert.deepEqual(workspace.predictions(run), view.predictions);
  assert.equal(workspace.compare(run).length, view.score_set.reports.length);
  if (process.env.NIRS4ALL_METHODS_JS && process.env.NIRS4ALL_WORKSPACE_PREDICT_DATA) {
    const methods = await import(pathToFileURL(process.env.NIRS4ALL_METHODS_JS));
    const data = JSON.parse(fs.readFileSync(process.env.NIRS4ALL_WORKSPACE_PREDICT_DATA));
    await methods.loadModule();
    const module = methods.getModule(), original = module.ccall;
    module.ccall = function(name, ...args) {
      if (/^n4m_(model|role_pipeline|estimator)_fit/.test(name)) throw Error('Workspace replay FIT forbidden');
      return original.call(this, name, ...args);
    };
    try {
      const result = await workspace.predictMethods(run, { X: data.x, rows: data.x.length,
        cols: data.x[0].length, sampleIds: data.sample_ids }, { methods });
      assert.deepEqual(result.sampleIds, data.sample_ids);
      assert.equal(result.rows, data.x.length);
      if (process.env.NIRS4ALL_WORKSPACE_PREDICT_ORACLE) {
        const expected = JSON.parse(fs.readFileSync(process.env.NIRS4ALL_WORKSPACE_PREDICT_ORACLE)).y_pred.flat();
        assert.equal(result.data.length, expected.length);
        result.data.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) <= 1e-8));
      }
    } finally { module.ccall = original; }
  }
  const snapshot = workspace.export();
  assert.deepEqual(snapshot.indexBytes, new Uint8Array(indexBytes));
  assert.deepEqual(Object.keys(snapshot.members).sort(), Object.keys(members).sort());
  members['catalog.sqlite'][0] ^= 1;
  await assert.rejects(openWorkspace(indexBytes, members), /integrity/);
  const pendingInput = workspace.export();
  const pending = openWorkspace(pendingInput.indexBytes, pendingInput.members);
  pendingInput.indexBytes.fill(0);
  pendingInput.members['catalog.sqlite'].fill(0);
  const loaded = await pending;
  assert.deepEqual(loaded.export(), snapshot);
  assert.deepEqual(loaded.predictions(run), workspace.predictions(run));
  workspace.close();
  assert.equal(workspace.closed, true);
  assert.throws(() => workspace.predictions(run), /closed/);
  assert.throws(() => workspace.export(), /closed/);
  const bad = JSON.parse(indexBytes);
  bad.files['../escape'] = bad.files['catalog.sqlite'];
  await assert.rejects(openWorkspace(indexBytesFor(bad), snapshot.members), /member path/);
});

test('a relocated native project exports the same closed experiment for WASM', {
  skip: !fixture || !process.env.NIRS4ALL_CORE_CLI,
}, async t => {
  const dir = fs.mkdtempSync(path.join(tmpdir(), 'experiment-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const source = path.join(dir, 'project'), backup = path.join(dir, 'backup'), output = path.join(dir, 'export');
  const { indexBytes, index, members: original } = snapshotInputs();
  const [record] = index.catalog.runs;
  const run = record.run_id;
  fs.mkdirSync(path.join(source, 'objects'), { recursive: true });
  for (const [member, bytes] of Object.entries(original)) fs.writeFileSync(path.join(source, member), bytes);
  const catalog = await nativeWorkspace(source, { name: 'list' });
  assert.equal(catalog.revision, index.revision);
  assert.deepEqual(catalog.result, index.catalog);
  const pinned = { expectedRevision: catalog.revision };
  await nativeWorkspace(source, { name: 'backup', destination: backup }, pinned);
  fs.rmSync(source, { recursive: true });
  const query = await nativeWorkspace(backup, { name: 'query', run_id: run }, pinned);
  assert.equal(query.workspace_id, index.workspace_id);
  const exported = await nativeWorkspace(backup, { name: 'export_run', run_id: run, destination: output }, pinned);
  const snapshot = await openWorkspace(indexBytes, original);
  const evidence = snapshot.resolve(run);
  assert.equal(evidence.runId, exported.result.run_id);
  assert.ok(!('sdkRunId' in evidence));
  assert.equal(evidence.winnerVariantId, exported.result.winner_variant_id);
  assert.equal(evidence.sha256, exported.result.sha256);
  assert.equal(evidence.modelRetained, exported.result.model_retained);
  assert.deepEqual(Object.keys(evidence.members).sort(), Object.keys(exported.result.members).sort());
  const members = {};
  for (const [name, { sha256 }] of Object.entries(record.members)) {
    members[name] = fs.readFileSync(path.join(output, name));
    assert.deepEqual(members[name], original[objectPath(sha256)]);
    assert.deepEqual(evidence.members[name], { sha256: exported.result.members[name].sha256, byteLength: members[name].length });
    assert.deepEqual(evidence.read(name), new Uint8Array(members[name]));
  }
  snapshot.close();
  const opened = await openExperiment(members['experiment.json'], members);
  assert.equal(opened.runId, run);
  assert.deepEqual(opened.predictions(), query.result.predictions);
  assert.deepEqual(opened.compare().map(({ isWinner, ...row }) => row), query.result.score_set.reports);
});

test('snapshot resolution is scoped to the retained experiment and lifetime', { skip: !fixture }, async () => {
  const { index, members } = snapshotInputs();
  const [record] = index.catalog.runs;
  const oldIndex = objectPath(record.sha256);
  const experiment = JSON.parse(members[oldIndex]);
  // The model object can be present without being claimed by this experiment.
  assert.ok(experiment.model_archive);
  experiment.model_archive = null;
  const bytes = indexBytesFor(experiment);
  const digest = createHash('sha256').update(bytes).digest('hex');
  const object = objectPath(digest);
  members[object] = bytes;
  index.files[object] = digest;
  record.sha256 = digest;
  record.members['experiment.json'].sha256 = digest;
  record.model_retained = false;
  delete record.members['model.n4a'];
  const snapshot = await openWorkspace(indexBytesFor(index), members);
  const evidence = snapshot.resolve(record.run_id);
  assert.equal(evidence.modelRetained, false);
  assert.equal(evidence.sha256, digest);
  assert.ok(!Object.hasOwn(evidence.members, 'model.n4a'));
  assert.throws(() => evidence.read('model.n4a'), /Model not retained/);
  assert.throws(() => snapshot.resolve('missing'), /Unknown run/);
  for (const name of ['catalog.sqlite', '../catalog.sqlite', '__proto__', 'constructor', object]) {
    assert.throws(() => evidence.read(name), /Unknown experiment member/);
  }
  const expected = new Uint8Array(bytes);
  members[object].fill(0);
  evidence.read('experiment.json').fill(0);
  assert.deepEqual(evidence.read('experiment.json'), expected);
  assert.throws(() => { evidence.members['experiment.json'].sha256 = ''; }, TypeError);
  assert.throws(() => { evidence.members['catalog.sqlite'] = {}; }, TypeError);
  snapshot.close();
  assert.throws(() => evidence.read('experiment.json'), /closed/);
  assert.throws(() => snapshot.resolve(record.run_id), /closed/);
});

test('workspace refuses inconsistent inventory and unsupported or ambiguous experiment choices', { skip: !fixture }, async () => {
  const { index, indexBytes, members } = snapshotInputs();
  await assert.rejects(openWorkspace(indexBytes, { ...members, 'catalog.sqlite-wal': Buffer.from('journal') }), /unlisted/);
  const [record] = index.catalog.runs;
  const object = objectPath(record.members['results/predictions.parquet'].sha256);
  const missing = { ...members };
  delete missing[object];
  await assert.rejects(openWorkspace(indexBytes, missing), /Missing workspace member bytes/);
  const bad = structuredClone(index);
  delete bad.files[object];
  await assert.rejects(openWorkspace(indexBytesFor(bad), missing), /experiment member reference/);
  bad.files[object] = record.sha256;
  await assert.rejects(openWorkspace(indexBytesFor(bad), members), /member digest/);

  const mismatch = structuredClone(index);
  mismatch.catalog.runs[0].winner_variant_id = 'wrong-winner';
  await assert.rejects(openWorkspace(indexBytesFor(mismatch), members), /catalog run differs/);
  mismatch.catalog.runs.push(mismatch.catalog.runs[0]);
  await assert.rejects(openWorkspace(indexBytesFor(mismatch), members), /Ambiguous workspace run/);

  const opaque = structuredClone(index);
  opaque.catalog.runs.push({ ...record, run_id: 'future', profile: 'future-experiment.v2' });
  const opened = await openWorkspace(indexBytesFor(opaque), members);
  assert.deepEqual(opened.runs().map(run => run.runId), [record.run_id]);
  assert.deepEqual(opened.catalog, opaque.catalog);
  assert.throws(() => opened.resolve('future'), /Unsupported workspace experiment profile/);
  opaque.catalog.runs.push({ ...record, run_id: 'host', host_refit: {} });
  await assert.rejects(openWorkspace(indexBytesFor(opaque), members), /Invalid workspace host experiment inventory/);
});

const hostFixture = process.env.NIRS4ALL_WORKSPACE_HOST_FIXTURE;
test('workspace exposes verified host results and refuses host execution', { skip: !hostFixture }, async () => {
  const { index, indexBytes, members } = snapshotInputs(hostFixture);
  const record = index.catalog.runs.find(run => run.host_refit);
  assert.ok(record);
  const run = record.run_id;
  const workspace = await openWorkspace(indexBytes, members);
  assert.ok(workspace.runs().some(item => item.runId === run));
  const evidence = workspace.resolve(run);
  assert.equal(evidence.modelRetained, true);
  assert.equal(evidence.portableModelRetained, false);
  const { sha256 } = record.host_refit;
  const state = evidence.read('host_state');
  assert.equal(createHash('sha256').update(state).digest('hex'), sha256);
  state[0] ^= 1;
  assert.deepEqual(evidence.read('host_state'), new Uint8Array(members[objectPath(sha256)]));
  assert.throws(() => evidence.read('model.n4a'), /Model not retained/);
  const view = await recordResults(record, members);
  const lineage = view.manifest.refit_lineage;
  assert.equal(record.validation_level, lineage
    ? 'native_results_and_unmeasured_host_refit'
    : 'native_results_and_opaque_host_bytes');
  if (lineage) {
    assert.equal(lineage.phase, 'REFIT');
    assert.equal(lineage.node_id, record.host_refit.requirement.node);
    assert.equal(lineage.variant_id, record.winner_variant_id);
    assert.equal(lineage.controller_id, record.host_refit.controller_id);
    assert.equal(lineage.controller_version, record.host_refit.controller_version);
    assert.equal(view.predictions.some(row => row.fold_id === 'final'
      && row.score_links?.[row.partition]?.report.producer_node === lineage.node_id), false);
  }
  assert.deepEqual(workspace.predictions(run), view.predictions);
  assert.ok(view.predictions.some(row => Object.keys(row.score_links ?? {}).length));
  assert.deepEqual(workspace.compare(run).map(({ isWinner, ...report }) => report), view.score_set.reports);
  await assert.rejects(workspace.predictMethods(run), /host_runtime_required/);
  for (const summary of index.catalog.records ?? []) {
    if (summary.references?.some(reference => reference.kind === 'run' && reference.run_id === run)) {
      const companion = workspace.record(summary.profile, summary.record_id);
      assert.deepEqual(companion.references, summary.references);
    }
  }
  const exported = workspace.export();
  const reopened = await openWorkspace(exported.indexBytes, exported.members);
  assert.deepEqual(reopened.predictions(run), view.predictions);
  workspace.close();
  assert.throws(() => evidence.read('host_state'), /closed/);

  const bad = structuredClone(index);
  const badRecord = bad.catalog.runs.find(item => item.run_id === run);
  badRecord.validation_level = lineage
    ? 'native_results_and_opaque_host_bytes'
    : 'native_results_and_unmeasured_host_refit';
  await assert.rejects(openWorkspace(indexBytesFor(bad), members), /host refit differs/);
  badRecord.validation_level = record.validation_level;
  badRecord.host_refit.requirement.node = 'other';
  await assert.rejects(openWorkspace(indexBytesFor(bad), members), /host refit differs/);
  badRecord.host_refit.requirement.node = record.host_refit.requirement.node;
  badRecord.members.host_state = record.members['results/manifest.json'];
  await assert.rejects(openWorkspace(indexBytesFor(bad), members), /host refit differs/);
  if (lineage) {
    const changed = structuredClone(index);
    const changedMembers = { ...members };
    const entry = changed.catalog.runs.find(item => item.run_id === run);
    const experiment = JSON.parse(members[objectPath(entry.sha256)]);
    view.manifest.refit_lineage.controller_version += '-different';
    const manifest = retainObject(changed, changedMembers, indexBytesFor(view.manifest));
    entry.members['results/manifest.json'] = manifest;
    experiment.results['manifest.json'] = manifest.sha256;
    entry.members['experiment.json'] = retainObject(changed, changedMembers, indexBytesFor(experiment));
    entry.sha256 = entry.members['experiment.json'].sha256;
    await assert.rejects(openWorkspace(indexBytesFor(changed), changedMembers), /host refit differs/);
  }
  const corrupt = { ...members, [objectPath(sha256)]: state };
  await assert.rejects(openWorkspace(indexBytes, corrupt), /integrity/);
});

const namedHostFixture = process.env.NIRS4ALL_WORKSPACE_NAMED_HOST_FIXTURE;
test('workspace binds named host refits to exact measured outputs', { skip: !namedHostFixture }, async () => {
  const { index, indexBytes, members } = snapshotInputs(namedHostFixture);
  const record = index.catalog.runs.find(run => run.host_refit?.outputs);
  assert.ok(record);
  const { run_id: run, host_refit: refit } = record;
  assert.equal(refit.outputs.length, 2);
  const workspace = await openWorkspace(indexBytes, members);
  const resolved = workspace.resolve(run);
  assert.equal(resolved.modelRetained, true);
  assert.equal(resolved.portableModelRetained, false);
  assert.equal(createHash('sha256').update(resolved.read('host_state')).digest('hex'), refit.sha256);
  const rows = workspace.predictions(run);
  for (const output of refit.outputs) {
    const matches = rows.filter(row => row.variant_id === output.variant_id
      && row.score_links[row.partition].report.producer_node === output.requirement.node
      && row.score_links[row.partition].report.producer_port === output.producer_port);
    assert.equal(matches.length, 1);
    assert.deepEqual(matches[0].sample_ids, ['b', 'a']);
  }
  await assert.rejects(workspace.predictMethods(run), /host_runtime_required/);
  const exported = workspace.export();
  const reopened = await openWorkspace(exported.indexBytes, exported.members);
  assert.deepEqual(reopened.predictions(run), rows);
  workspace.close();
  reopened.close();

  const catalogOnly = structuredClone(index);
  catalogOnly.catalog.runs.find(entry => entry.run_id === run).host_refit.outputs.reverse();
  await assert.rejects(openWorkspace(indexBytesFor(catalogOnly), members), /host refit differs/);

  async function refuse(change, message = /host refit differs/) {
    const forged = structuredClone(index);
    const objects = { ...members };
    const entry = forged.catalog.runs.find(item => item.run_id === run);
    const rows = 'results/predictions.parquet';
    const header = JSON.parse(objects[objectPath(entry.sha256)]);
    const parquet = change(entry.host_refit.outputs, objects[objectPath(entry.members[rows].sha256)], entry);
    // Rewrite the members and their hash inventory consistently so the
    // test reaches declaration and output binding validation.
    const manifest = retainObject(forged, objects, indexBytesFor({
      ...JSON.parse(objects[objectPath(entry.members['results/manifest.json'].sha256)]), host_refit: entry.host_refit }));
    if (parquet) entry.members[rows] = retainObject(forged, objects, parquet);
    header.results['manifest.json'] = manifest.sha256;
    header.results['predictions.parquet'] = entry.members[rows].sha256;
    const experiment = retainObject(forged, objects, indexBytesFor(header));
    entry.members['results/manifest.json'] = manifest;
    entry.members['experiment.json'] = experiment;
    entry.sha256 = experiment.sha256;
    await assert.rejects(openWorkspace(indexBytesFor(forged), objects), message);
  }

  await refuse(outputs => { outputs[1].producer_port = 'other'; });
  await refuse(outputs => { outputs[1].variant_id = 'variant:absent'; });
  await refuse(outputs => { outputs[1].output_binding_id = outputs[0].output_binding_id; });
  await refuse((outputs, parquet) => {
    const row = rows.find(item => item.variant_id === outputs[1].variant_id);
    const [{ report }] = Object.values(row.score_links);
    // An absent fold_id is a null one. Its place holds the longer purpose.
    const { fold_id: _, ...key } = report;
    const text = JSON.stringify({ [row.partition]: { purpose: 'model_selection', report: key } });
    const stored = Buffer.from(parquet).toString('latin1').match(/\{"(train|test|val)":\{"(purpose|report)".*?\}\}/gu)
      .find(item => item.includes(outputs[1].variant_id));
    return rewriteParquet(parquet, [stored], [text.padEnd(stored.length)]);
  }, /unique primary measurement/); // The owner refuses it first.
  await refuse((_, __, entry) => { entry.requirements[0].lock_sha256 = 'f'.repeat(64); });
});

test('workspace refuses the retired SDK index and malformed UTF-8', async () => {
  await assert.rejects(openWorkspace(indexBytesFor({ schema: 'nirs4all.workspace.v1', files: {} }), {}), /Unsupported native workspace snapshot/);
  await assert.rejects(openWorkspace(Uint8Array.of(0xff), {}), /encoded data|UTF-8/);
});


const pairFixture = process.env.NIRS4ALL_WORKSPACE_PAIR_FIXTURE;
test('workspace validates both complementary experiments and retains the model in either catalog order', { skip: !pairFixture }, async () => {
  const { index, indexBytes, members } = snapshotInputs(pairFixture);
  const [first] = index.catalog.runs, [second] = index.catalog.experiment_variants;
  const retained = first.model_retained ? first : second;
  const original = await openWorkspace(indexBytes, members);
  assert.deepEqual(original.export().indexBytes, new Uint8Array(indexBytes));
  assert.equal(original.resolve(first.run_id).sha256, retained.sha256);
  assert.deepEqual(original.resolve(first.run_id).read('model.n4a'), new Uint8Array(members[objectPath(retained.members['model.n4a'].sha256)]));

  const reversed = structuredClone(index);
  reversed.catalog.runs[0] = second;
  reversed.catalog.experiment_variants[0] = first;
  const opened = await openWorkspace(indexBytesFor(reversed), members);
  assert.equal(opened.resolve(first.run_id).sha256, retained.sha256);
  assert.deepEqual(opened.predictions(first.run_id), original.predictions(first.run_id));
  assert.deepEqual(opened.compare(first.run_id), original.compare(first.run_id));
  if (process.env.NIRS4ALL_METHODS_JS && process.env.NIRS4ALL_WORKSPACE_PREDICT_DATA) {
    const methods = await import(pathToFileURL(process.env.NIRS4ALL_METHODS_JS));
    const data = JSON.parse(fs.readFileSync(process.env.NIRS4ALL_WORKSPACE_PREDICT_DATA));
    const replay = await opened.predictMethods(first.run_id, {
      X: data.x, rows: data.x.length, cols: data.x[0].length, sampleIds: data.sample_ids,
    }, { methods });
    assert.deepEqual(replay.sampleIds, data.sample_ids);
  }

  const duplicate = structuredClone(index);
  duplicate.catalog.experiment_variants.push(second);
  await assert.rejects(openWorkspace(indexBytesFor(duplicate), members), /Ambiguous workspace experiment/);
  duplicate.catalog.experiment_variants = [first];
  await assert.rejects(openWorkspace(indexBytesFor(duplicate), members), /Ambiguous workspace experiment/);

  const inconsistent = structuredClone(index);
  const scoreOnly = structuredClone(first.model_retained ? second : first);
  const experiment = JSON.parse(members[objectPath(scoreOnly.sha256)]);
  const parquet = members[objectPath(scoreOnly.members['results/predictions.parquet'].sha256)];
  const { predictions: [{ dataset }] } = await recordResults(scoreOnly, members);
  scoreOnly.members['results/predictions.parquet'] = retainObject(inconsistent, members,
    rewriteParquet(parquet, [dataset], [dataset.replace(/./gu, '-')]));
  experiment.results['predictions.parquet'] = scoreOnly.members['results/predictions.parquet'].sha256;
  scoreOnly.members['experiment.json'] = retainObject(inconsistent, members, indexBytesFor(experiment));
  scoreOnly.sha256 = scoreOnly.members['experiment.json'].sha256;
  inconsistent.catalog.runs[0] = retained;
  inconsistent.catalog.experiment_variants[0] = scoreOnly;
  await assert.rejects(openWorkspace(indexBytesFor(inconsistent), members), /Complementary workspace experiments disagree/);
});

const calibratedFixture = process.env.NIRS4ALL_WORKSPACE_CALIBRATED_FIXTURE;
test('calibrated snapshot prediction returns owner finite and unbounded intervals', {
  skip: !calibratedFixture || !process.env.NIRS4ALL_METHODS_JS,
}, async () => {
  const { indexBytes, members } = snapshotInputs(path.join(calibratedFixture, 'extracted'));
  const workspace = await openWorkspace(indexBytes, members);
  const [{ runId }] = workspace.runs();
  const data = JSON.parse(fs.readFileSync(path.join(calibratedFixture, 'independent.json')));
  const oracle = JSON.parse(fs.readFileSync(path.join(calibratedFixture, 'oracle.json')));
  const methods = await import(pathToFileURL(process.env.NIRS4ALL_METHODS_JS));
  const options = { methods };
  const features = { X: data.x, rows: data.x.length, cols: data.x[0].length, sampleIds: data.sample_ids };
  const replay = await workspace.predictMethods(runId, features, options);
  assert.deepEqual(replay.sampleIds, oracle.sample_ids);
  const presentation = replay.conformalPresentation;
  assert.deepEqual(presentation, JSON.parse(replay.conformalPresentationJson));
  assert.equal(presentation.archive_sha256, oracle.archive_sha256);
  assert.equal(presentation.calibration_fingerprint, oracle.calibration_fingerprint);
  assert.deepEqual(presentation.sample_ids, oracle.sample_ids);
  assert.deepEqual(presentation.interval_block.sample_ids, oracle.interval_block.sample_ids);
  const intervals = presentation.interval_block.intervals;
  assert.deepEqual(intervals.map(interval => interval.coverage), [0.8, 0.999]);
  for (const [i, interval] of intervals.entries()) {
    assert.equal(interval.cells.length, data.x.length);
    for (const [row, [actual]] of interval.cells.entries()) {
      const expected = oracle.interval_block.intervals[i].cells[row][0];
      assert.equal(actual.status, expected.status);
      if (expected.status === 'finite') {
        assert.ok(Math.abs(actual.lower - expected.lower) <= 1e-8);
        assert.ok(Math.abs(actual.upper - expected.upper) <= 1e-8);
      } else {
        assert.deepEqual(actual, { status: 'unbounded' });
      }
    }
  }
  const [known] = workspace.predictions(runId).flatMap(row => row.sample_ids);
  const sampleIds = [known, ...features.sampleIds.slice(1)];
  await assert.rejects(workspace.predictMethods(runId, { ...features, sampleIds }, options), /overlap|independent/);
});

const recordsFixture = process.env.NIRS4ALL_WORKSPACE_RECORDS_FIXTURE;
test('workspace reads exact opaque host records and verifies their catalog references', { skip: !recordsFixture }, async () => {
  const { index, indexBytes, members } = snapshotInputs(recordsFixture);
  const snapshot = await openWorkspace(indexBytes, members);
  const profile = 'example.report.v1', recordId = 'café.1';
  const base = snapshot.record(profile, recordId);
  assert.equal(base.payload_json, '{"nombre":987654321098765432109876543210,"label":"café"}');
  assert.equal(base.fingerprint, 'declared');
  assert.equal(snapshot.record('example.other.v1', recordId), null);
  assert.equal(snapshot.record(profile, 'missing'), null);
  const linked = snapshot.record(profile, 'linked');
  assert.deepEqual(linked.references.map(reference => reference.kind), ['run', 'record']);
  assert.equal(linked.references[0].run_id, index.catalog.runs[0].run_id);
  assert.equal(linked.references[1].record_id, recordId);
  assert.deepEqual(snapshot.records(profile), [linked, base]);
  assert.deepEqual(snapshot.records(profile, { offset: 1, limit: 1 }), [base]);
  assert.deepEqual(snapshot.records(profile, { offset: 1 }), [base]);
  assert.deepEqual(snapshot.records(profile, { limit: 0 }), []);
  assert.deepEqual(snapshot.records(profile, { offset: Number.MAX_SAFE_INTEGER }), []);
  assert.deepEqual(snapshot.records('example.other.v1'), []);
  assert.throws(() => snapshot.records(profile, { offset: -1 }), /nonnegative safe integers/);
  assert.throws(() => snapshot.records(profile, { limit: 1.5 }), /nonnegative safe integers/);
  snapshot.close();
  assert.throws(() => snapshot.record(profile, recordId), /closed/);
  assert.throws(() => snapshot.records(profile), /closed/);

  const retired = structuredClone(index);
  const first = retired.catalog.runs.shift();
  retired.catalog.removed_runs = [{
    run_id: first.run_id, profile: first.profile, sha256: first.sha256, removed_revision: ++retired.revision,
  }];
  const compact = { ...members };
  delete compact[objectPath(first.sha256)];
  delete retired.files[objectPath(first.sha256)];
  const history = await openWorkspace(indexBytesFor(retired), compact);
  assert.deepEqual(history.record(profile, 'linked'), linked);
  assert.deepEqual(history.records(profile), [linked, base]);
  assert.throws(() => history.resolve(first.run_id));
  retired.catalog.removed_runs[0].sha256 = 'f'.repeat(64);
  const unrelated = await openWorkspace(indexBytesFor(retired), compact);
  assert.throws(() => unrelated.record(profile, 'linked'), /reference differs from catalog/);
  assert.throws(() => unrelated.records(profile, { limit: 1 }), /reference differs from catalog/);

  const changed = structuredClone(index);
  const summary = changed.catalog.records.find(record => record.record_id === 'linked');
  const body = JSON.parse(members[objectPath(summary.sha256)]);
  summary.fingerprint = 'forged';
  const tampered = await openWorkspace(indexBytesFor(changed), members);
  assert.throws(() => tampered.record(profile, 'linked'), /object differs from catalog summary/);
  assert.throws(() => tampered.records(profile), /object differs from catalog summary/);
  assert.deepEqual(tampered.records(profile, { offset: 1 }), [base]);
  summary.fingerprint = body.fingerprint;
  body.references[0].sha256 = 'f'.repeat(64);
  summary.references[0].sha256 = body.references[0].sha256;
  summary.sha256 = retainObject(changed, members, indexBytesFor(body)).sha256;
  const dangling = await openWorkspace(indexBytesFor(changed), members);
  assert.throws(() => dangling.record(profile, 'linked'), /reference differs from catalog/);
  changed.catalog.records.push(summary);
  await assert.rejects(openWorkspace(indexBytesFor(changed), members), /Ambiguous workspace record/);
});

test('workspace record dataset references bind identity and retained bytes alongside a run', { skip: !recordsFixture }, async () => {
  const { index, members } = snapshotInputs(recordsFixture);
  const summary = index.catalog.records.find(record => record.record_id === 'linked');
  const companion = JSON.parse(members[objectPath(summary.sha256)]);
  const run = companion.references.find(reference => reference.kind === 'run');
  assert.ok(run);
  const datasetBytes = Buffer.from('{"input":"spectral coordinates 🌱"}');
  const retained = retainObject(index, members, datasetBytes);
  const dataset = { kind: 'dataset', dataset_id: 'spectres.ete', sha256: retained.sha256 };
  const entry = { dataset_id: dataset.dataset_id, sha256: dataset.sha256, input_content_fingerprint: retained.sha256 };
  (index.catalog.datasets ??= []).push(entry);

  async function snapshot(reference, catalog = index) {
    const changed = structuredClone(catalog);
    const bytes = { ...members };
    const envelope = { ...companion, references: [run, reference] };
    const replacement = retainObject(changed, bytes, Buffer.from(JSON.stringify(envelope)));
    Object.assign(changed.catalog.records.find(record => record.record_id === 'linked'),
      replacement, { references: envelope.references });
    return openWorkspace(indexBytesFor(changed), bytes);
  }

  const opened = await snapshot(dataset);
  assert.deepEqual(opened.record(summary.profile, summary.record_id).references, [run, dataset]);
  assert.deepEqual(opened.records(summary.profile, { limit: 1 })[0].references, [run, dataset]);
  const exported = opened.export();
  assert.deepEqual(exported.members[objectPath(dataset.sha256)], new Uint8Array(datasetBytes));
  exported.members[objectPath(dataset.sha256)][0] ^= 1;
  assert.deepEqual(opened.export().members[objectPath(dataset.sha256)], new Uint8Array(datasetBytes));

  for (const reference of [
    { ...dataset, dataset_id: 'missing' },
    { ...dataset, sha256: run.sha256 },
  ]) {
    const wrong = await snapshot(reference);
    assert.throws(() => wrong.record(summary.profile, summary.record_id), /reference differs from catalog/);
  }
  for (const field of ['artifact', 'path']) {
    const pathReference = await snapshot({ ...dataset, [field]: '../private.json' });
    assert.throws(() => pathReference.record(summary.profile, summary.record_id), /Invalid workspace record reference/);
  }
  const pathId = await snapshot({ ...dataset, dataset_id: '../private.json' });
  assert.throws(() => pathId.record(summary.profile, summary.record_id), /Invalid workspace record reference/);
  const duplicate = structuredClone(index);
  duplicate.catalog.datasets.push(entry);
  await assert.rejects(snapshot(dataset, duplicate), /Ambiguous workspace dataset/);

  const fingerprintOnly = structuredClone(index);
  delete fingerprintOnly.catalog.datasets.at(-1).sha256;
  const unretained = await snapshot(dataset, fingerprintOnly);
  assert.throws(() => unretained.record(summary.profile, summary.record_id), /reference differs from catalog/);

  const corrupt = { ...members, [objectPath(dataset.sha256)]: Buffer.from('altered dataset') };
  await assert.rejects(openWorkspace(indexBytesFor(index), corrupt), /Workspace member integrity mismatch/);
});
