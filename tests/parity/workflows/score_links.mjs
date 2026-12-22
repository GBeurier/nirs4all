import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const { openExperiment, openWorkspaceExperiment } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href);

if (process.argv[2] === '--projection-target') {
  function open(directory) {
    const names = ['result_view.json', 'results/manifest.json', 'results/score_set.json', 'results/predictions.parquet'];
    const members = Object.fromEntries(names.map(name => [name, readFileSync(join(directory, name))]));
    return openExperiment(readFileSync(join(directory, 'experiment.json')), members);
  }

  const [original, changed] = process.argv.slice(3);
  const view = await open(original);
  assert.equal(view.validationLevel, 'hashed_native_projection');
  assert.equal(view.modelPredictionClosure, false);
  assert.deepEqual(view.predictions({ partition: 'test', foldId: 'final' })[0].target_names, ['y']);
  let message;
  await assert.rejects(() => open(changed), error => {
    message = error.message;
    return message === 'Projected score target axis differs from prediction row';
  });
  process.stdout.write(JSON.stringify({
    validation_level: view.validationLevel,
    model_prediction_closure: view.modelPredictionClosure,
    message,
  }));
} else {
  const [project, runId, revision] = process.argv.slice(2);
  const experiment = await openWorkspaceExperiment(project, runId, { expectedRevision: Number(revision) });
  process.stdout.write(experiment.toNativeJSON());
}
