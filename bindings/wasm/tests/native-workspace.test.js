import assert from 'node:assert/strict';
import { access, mkdtemp, readFile, rename, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { nativeWorkspace, nativeWorkspaceCapabilities, openWorkspaceExperiment } from '../src/index.js';
import { RESULTS, nativeResults } from './native-results.mjs';

test('workspace refuses ambiguous local operations before dispatch', async () => {
  const operation = { name: 'list' };
  const path = 'unused';
  await assert.rejects(nativeWorkspace(path, operation, { expectedRevision: 2 ** 53 }), RangeError);
  for (const expectedWorkspaceId of ['', 123, null]) {
    await assert.rejects(nativeWorkspace(path, operation, { expectedWorkspaceId }), TypeError);
  }
  await assert.rejects(nativeWorkspace(path, operation, { readOnly: null }), TypeError);
  await assert.rejects(nativeWorkspace(path, '{"name":"list"},"read_only":false'), SyntaxError);
  await assert.rejects(nativeWorkspace(path, '[]'), TypeError);
});

test('native project access pins revisions and preserves exact recipes', {
  skip: !process.env.NIRS4ALL_CORE_CLI,
}, async t => {
  const dir = await mkdtemp(join(tmpdir(), 'native workspace-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, 'project');
  const capabilities = await nativeWorkspaceCapabilities();
  assert.equal(capabilities.operations.list.read_only, true);
  assert.equal(capabilities.operations.save_recipe.read_only, false);
  const create = { name: 'create', project_id: 'orchard' };
  await assert.rejects(nativeWorkspace(path, create), /read_only/);
  const initial = await nativeWorkspace(path, create, { readOnly: false });
  assert.equal(initial.schema, capabilities.request_schema);
  const recipe = `{"name":"save_recipe","recipe_id":"one","pipeline":{
    "steps":[{"method_id":"models.ridge","role":"regressor","params":{"alpha":1.0}}],
    "candidates":[{}]},"source_policies":[]}`;
  const saved = await nativeWorkspace(path, recipe, { readOnly: false, expectedRevision: initial.revision });
  await assert.rejects(nativeWorkspace(path, recipe, {
    readOnly: false, expectedRevision: initial.revision,
  }), /revision_conflict/);
  const current = await nativeWorkspace(path, { name: 'list' }, { expectedRevision: saved.revision });
  assert.equal(current.workspace_id, initial.workspace_id);
  assert.equal(current.result.recipes.length, 1);
  assert.match(current.toNativeJSON(), /"alpha":\s*1\.0\b/);
  await assert.rejects(nativeWorkspace(path, { name: 'query', run_id: 'absent' }), /unknown_entry/);
});

test('workspace identity guards snapshot packing after path substitution', {
  skip: !process.env.NIRS4ALL_CORE_CLI,
}, async t => {
  const dir = await mkdtemp(join(tmpdir(), 'native snapshot pin-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, 'project');
  const create = { name: 'create', project_id: 'orchard' };
  const initial = await nativeWorkspace(path, create, { readOnly: false });
  const pinned = { expectedWorkspaceId: initial.workspace_id, expectedRevision: initial.revision };
  const destination = join(dir, 'project.n4w');
  const pack = { name: 'pack', destination };
  const packed = await nativeWorkspace(path, pack, pinned);
  assert.equal(packed.workspace_id, initial.workspace_id);
  assert.equal(packed.revision, initial.revision);
  assert.match(packed.result.sha256, /^[0-9a-f]{64}$/);

  await rename(path, join(dir, 'original'));
  const replacement = await nativeWorkspace(path, create, { readOnly: false });
  assert.equal(replacement.project_id, initial.project_id);
  assert.equal(replacement.revision, initial.revision);
  assert.notEqual(replacement.workspace_id, initial.workspace_id);
  await assert.rejects(nativeWorkspace(path, '{"name":"identity"}', pinned), /workspace_identity_mismatch/);
  const refused = join(dir, 'refused.n4w');
  await assert.rejects(nativeWorkspace(path, { name: 'pack', destination: refused }, pinned), /workspace_identity_mismatch/);
  await assert.rejects(access(refused), { code: 'ENOENT' });

  // A pin is serialized as JSON data, even when it contains quotes.
  await assert.rejects(nativeWorkspace(path, { name: 'identity' }, {
    expectedWorkspaceId: 'other"workspace',
  }), /workspace_identity_mismatch/);
});

test('a read can name an earlier revision', { skip: !process.env.NIRS4ALL_CORE_CLI }, async t => {
  const dir = await mkdtemp(join(tmpdir(), 'native revision-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, 'project'), write = { readOnly: false };
  const { revision } = await nativeWorkspace(path, { name: 'create', project_id: 'orchard' }, write);
  const record = { name: 'append_record', profile: 'study.v1', record_id: 'one', fingerprint: 'score:1', payload_json: '{}' };
  const appended = await nativeWorkspace(path, record, write);
  assert.equal((await nativeWorkspace(path, { name: 'list' })).result.records.length, 1);
  const earlier = await nativeWorkspace(path, { name: 'list' }, { atRevision: revision });
  assert.equal(earlier.revision, revision);
  assert.equal(earlier.result.records, undefined);
  await assert.rejects(nativeWorkspace(path, { name: 'list' }, { expectedRevision: revision }), /revision_conflict/);
  await assert.rejects(nativeWorkspace(path, { name: 'list' }, { atRevision: revision, expectedRevision: appended.revision }), /revision/);
  await assert.rejects(nativeWorkspace(path, record, { ...write, atRevision: revision }), /revision/);
  await assert.rejects(nativeWorkspace(path, { name: 'list' }, { atRevision: -1 }), RangeError);
});

const fixture = process.env.NIRS4ALL_EXPERIMENT_FIXTURE;

test('public workspace experiment reader uses the exact view without fitted state', {
  skip: !fixture || !process.env.NIRS4ALL_CORE_CLI,
}, async t => {
  const dir = await mkdtemp(join(tmpdir(), 'native experiment-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, 'project');
  const view = await nativeResults(Object.fromEntries(await Promise.all(
    RESULTS.map(async name => [name, await readFile(join(fixture, name))]))));
  const hostRefit = view.manifest.host_refit;
  const run = view.manifest.run_id;
  const created = await nativeWorkspace(path, { name: 'create', project_id: 'orchard' }, { readOnly: false });
  const write = { readOnly: false, expectedRevision: created.revision };
  await nativeWorkspace(path, hostRefit
    ? { name: 'import_host_experiment', artifact: fixture, workspace_id: created.workspace_id }
    : { name: 'import_experiment', artifact: fixture }, write);
  const catalog = await nativeWorkspace(path, { name: 'list' });
  const [entry] = catalog.result.runs;
  const model = entry.members['host_state'] ?? entry.members['model.n4a'];
  assert.ok(entry.model_retained && model, 'Fixture must retain a fitted model');
  await rm(join(path, 'objects', model.sha256));

  const pinned = { expectedRevision: catalog.revision, expectedWorkspaceId: catalog.workspace_id };
  const experiment = await openWorkspaceExperiment(path, run, pinned);
  assert.equal(experiment.validationLevel, 'core_workspace_projection');
  assert.equal(experiment.workspaceId, catalog.workspace_id);
  assert.equal(experiment.workspaceRevision, catalog.revision);
  assert.equal(experiment.runId, run);
  assert.equal(experiment.winnerVariantId, view.manifest.selected_variant_id);
  assert.deepEqual(experiment.view, view);
  assert.deepEqual(experiment.predictions(), view.predictions);
  assert.deepEqual(experiment.compare().map(({ isWinner, ...report }) => report), view.score_set.reports);
  assert.deepEqual(JSON.parse(experiment.toNativeJSON()).result, view);
  experiment.view.predictions[0].sample_ids.reverse();
  assert.deepEqual(experiment.predictions(), view.predictions);
  assert.equal(experiment.predictMethods, undefined);
  await assert.rejects(openWorkspaceExperiment(path, run, { expectedRevision: created.revision }), /revision_conflict/);
  await assert.rejects(openWorkspaceExperiment(path, run, { ...pinned, expectedWorkspaceId: 'other' }), /workspace_identity_mismatch/);
  assert.deepEqual((await openWorkspaceExperiment(path, run)).view, view);
  assert.equal((await nativeWorkspace(path, { name: 'list' })).toNativeJSON(), catalog.toNativeJSON());
});
