import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { nativeWorkspace, nativeWorkspaceCapabilities, openWorkspaceExperiment } from '../src/index.js';

test('workspace refuses ambiguous local operations before dispatch', async () => {
  const operation = { name: 'list' };
  const path = 'unused';
  await assert.rejects(nativeWorkspace(path, operation, { expectedRevision: 2 ** 53 }), RangeError);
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

const fixture = process.env.NIRS4ALL_EXPERIMENT_FIXTURE;

test('public workspace experiment reader uses the exact view without fitted state', {
  skip: !fixture || !process.env.NIRS4ALL_CORE_CLI,
}, async t => {
  const dir = await mkdtemp(join(tmpdir(), 'native experiment-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, 'project');
  const view = JSON.parse(await readFile(join(fixture, 'result_view.json'), 'utf8'));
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

  const experiment = await openWorkspaceExperiment(path, run, { expectedRevision: catalog.revision });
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
  assert.deepEqual((await openWorkspaceExperiment(path, run)).view, view);
  assert.equal((await nativeWorkspace(path, { name: 'list' })).toNativeJSON(), catalog.toNativeJSON());
});
