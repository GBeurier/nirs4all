/** Execute fold-local Methods augmentation through the WASM DAG scheduler. */
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { requireMethodsArtifact } from './methods-artifact.js';
import { run, use_wasm } from '../src/index.js';
import { Dataset } from '@nirs4all/io-wasm/public-dataset';

test('Execute fold-local Methods augmentation through the WASM DAG scheduler.', async (t) => {
  const artifact = requireMethodsArtifact(t);
  if (!artifact) return;
  const methods = await import(artifact.indexUrl);
  await methods.loadModule();
  // The population shared with the Rust native augmenter node (cross-binding fixture).
  const shared = JSON.parse(
    await readFile(
      join(
        dirname(fileURLToPath(import.meta.url)),
        '../../rust/nirs4all/tests/fixtures/methods/examples/fixtures/augmentation/append_population.v1.json',
      ),
      'utf8',
    ),
  );
  const { sample_ids: sample_ids, x: X, y: Y } = shared;
  const target_names = ['y'];
  const index = new Map(sample_ids.map((id, i) => [id, i]));
  const dense = (values) => ({
    data: Float64Array.from(values.flat()),
    rows: values.length,
    cols: values[0].length,
  });
  const select = (data, ids) => ids.map((id) => data[index.get(id)]);
  // IO's package identifiers permit hyphens, whereas the DAG-only fixture
  // uses colons. Apply one bijection to the public input and its expectations.
  const key = (id) => id.replace(':', '-');
  const foldIds = sample_ids.map(
    (id) => 'fold-' + shared.folds.findIndex((f) => f.validation_sample_ids.includes(id)),
  );
  const input = Dataset.fromSources(
    { spectra: X },
    { sample_ids: sample_ids.map(key), foldIds, y: Y, target_names },
  ).toJSON();
  const receipts = [];
  const node = ({ method_id, params }) => ({ class: 'n4m:' + method_id, params });
  const pipeline = [{ sample_augmentation: { transformers: [node(shared.augmenter)] } }, { model: node(shared.learner) }];
  const modelParams = shared.learner.params;
  use_wasm({ methods, on_training_augmentation: (r) => receipts.push(r) });
  const result = await run(pipeline, input);
  const oof = result.outcome.oof_averages[0].predictions;
  const predictions = new Map(oof.unit_ids.map(({ id }, i) => [id, oof.values[i]]));
  assert.equal(receipts.length, 4);
  for (const [i, receipt] of receipts.slice(0, 3).entries()) {
    const fold = shared.folds[i];
    assert.equal(receipt.phase, 'FIT_CV');
    assert.equal(receipt.fold_id, 'fold:declared:' + i);
    assert.deepEqual(receipt.calibration_ids, fold.train_sample_ids.map(key));
    assert.deepEqual(receipt.evaluation_ids, fold.validation_sample_ids.map(key));
    assert.ok(receipt.parent_ids.flat().every((id) => receipt.calibration_ids.includes(id)));
    assert.equal(receipt.spectra.length, receipt.calibration_ids.length);
    const validation = { values: receipt.evaluation_ids.map((id) => predictions.get(id)) };
    const Xfit = select(X, fold.train_sample_ids),
      Yfit = select(Y, fold.train_sample_ids);
    const Xeval = dense(select(X, fold.validation_sample_ids));
    const model = new methods.Ridge(modelParams),
      unaugmented = new methods.Ridge(modelParams);
    try {
      model.fit(dense([...Xfit, ...receipt.spectra]), dense([...Yfit, ...receipt.targets]));
      assert.deepEqual(validation.values.flat(), [...model.predict(Xeval).data]);
      unaugmented.fit(dense(Xfit), dense(Yfit));
      assert.notDeepEqual(validation.values.flat(), [...unaugmented.predict(Xeval).data]);
    } finally {
      model.dispose();
      unaugmented.dispose();
    }
  }
  assert.equal(receipts[3].phase, 'REFIT');
  assert.deepEqual(receipts[3].calibration_ids, sample_ids.map(key));
  assert.deepEqual(receipts[3].evaluation_ids, []);
  assert.equal(result.outcome.execution_bundle.refit_artifacts.length, 1);
});
