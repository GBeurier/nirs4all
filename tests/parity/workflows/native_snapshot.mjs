import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const { openWorkspace } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE));
const methods = await import(pathToFileURL(process.env.NIRS4ALL_METHODS_JS));
const calibrated = process.argv[2] === '--calibrated';
const request = JSON.parse(readFileSync('request.json'));
const indexBytes = readFileSync('workspace.json');
const index = JSON.parse(indexBytes);
const members = Object.fromEntries(
  Object.keys(index.files).map(name => [name, readFileSync(`snapshot/${name}`)]),
);
const workspace = await openWorkspace(indexBytes, members);
try {
  assert.equal(workspace.validationLevel, 'hashed_native_snapshot_and_native_experiments');
  assert.equal(workspace.workspaceId, index.workspace_id);
  assert.equal(workspace.revision, index.revision);
  assert.deepEqual(workspace.runs().map(run => run.runId), [request.run_id]);
  assert.deepEqual(workspace.predictions(request.run_id), JSON.parse(readFileSync('rows.json')));

  await methods.loadModule();
  const module = methods.getModule();
  const original = module.ccall;
  module.ccall = function (name, ...args) {
    if (/^n4m_(model|role_pipeline|estimator)_fit/.test(name)) {
      throw new Error('Workspace replay FIT is forbidden');
    }
    return original.call(this, name, ...args);
  };
  try {
    const replay = await workspace.predictMethods(request.run_id, {
      X: request.x, rows: request.x.length, cols: request.x[0].length, sampleIds: request.sample_ids,
    }, { methods });
    assert.equal(replay.rows, request.x.length);
    assert.equal(replay.cols, 1);
    assert.equal(replay.data.length, replay.rows * replay.cols);
    if (calibrated) {
      const presentation = JSON.parse(replay.conformalPresentationJson);
      assert.deepEqual(replay.conformalPresentation, presentation);
      assert.deepEqual(presentation.sample_ids, replay.sampleIds);
      assert.deepEqual(presentation.point_prediction.sample_ids, replay.sampleIds);
      assert.deepEqual(presentation.point_prediction.target_names, replay.targetNames);
      assert.deepEqual(presentation.point_prediction.values.flat(), Array.from(replay.data));
      writeFileSync('wasm-conformal.json', replay.conformalPresentationJson);
    }
    writeFileSync('wasm-prediction.json', JSON.stringify({
      sample_ids: replay.sampleIds, shape: [replay.rows, replay.cols], y_pred: Array.from(replay.data),
    }));
  } finally {
    module.ccall = original;
  }

  members['catalog.sqlite'][0] ^= 1;
  await assert.rejects(openWorkspace(indexBytes, members), /integrity/);
} finally {
  workspace.close();
}
assert.throws(() => workspace.predictions(request.run_id), /closed/);
