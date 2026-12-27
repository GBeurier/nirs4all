/** Execute fold-local Methods augmentation through the WASM DAG scheduler. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { requireMethodsArtifact } from './methods-artifact.js';
import { run, useWasm } from '../src/index.js';
import { Dataset } from '@nirs4all/io-wasm/public-dataset';

test('Execute fold-local Methods augmentation through the WASM DAG scheduler.', async (t) => {
  const artifact = requireMethodsArtifact(t);
  if (!artifact) return;
  const methods = await import(artifact.indexUrl);
  await methods.loadModule();
  const digest = (value) => createHash('sha256').update(value).digest('hex');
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
  const { sample_ids: sampleIds, x: X, y: Y } = shared;
  const targetNames = ['y'],
    seed = 19;
  const index = new Map(sampleIds.map((id, i) => [id, i]));
  const dense = (values) => ({
    data: Float64Array.from(values.flat()),
    rows: values.length,
    cols: values[0].length,
  });
  const select = (data, ids) => ids.map((id) => data[index.get(id)]);
  // IO's package identifiers permit hyphens, whereas the DAG-only fixture
  // uses colons. Apply one bijection to the public input and its expectations.
  const key = (id) => id.replace(':', '-');
  const foldIds = sampleIds.map(
    (id) => 'fold-' + shared.folds.findIndex((f) => f.validation_sample_ids.includes(id)),
  );
  const input = Dataset.fromSources(
    { spectra: X },
    { sampleIds: sampleIds.map(key), foldIds, y: Y, targetNames },
  ).toJSON();
  const receipts = [];
  const pipeline = {
    steps: [
      {
        ...shared.augmenter,
        role: 'augmenter',
        augmentation_policy: { sample_scope: 'train_only', feature_scope: 'none' },
      },
      { ...shared.learner, role: 'regressor' },
    ],
    candidates: [{}],
  };
  const modelParams = shared.learner.params;
  useWasm({ methods, onTrainingAugmentation: (r) => receipts.push(r) });
  const result = await run({ ...pipeline, seed }, input);
  const oof = result.outcome.oof_averages[0].predictions;
  const predictions = new Map(oof.unit_ids.map(({ id }, i) => [id, oof.values[i]]));
  assert.equal(receipts.length, 4);
  for (const [i, receipt] of receipts.slice(0, 3).entries()) {
    const fold = shared.folds[i];
    assert.equal(receipt.phase, 'FIT_CV');
    assert.equal(receipt.foldId, 'native.fold.' + i);
    assert.deepEqual(receipt.calibrationIds, fold.train_sample_ids.map(key));
    assert.deepEqual(receipt.evaluationIds, fold.validation_sample_ids.map(key));
    assert.ok(receipt.parentIds.flat().every((id) => receipt.calibrationIds.includes(id)));
    // Same declared append policy, same fitted population as the Rust route.
    const expected = shared.expected[fold.fold_id];
    assert.deepEqual(
      receipt.parentIds.map((parents) => parents[1]),
      expected.partners.map(key),
    );
    const f64Digest = (values) => digest(Buffer.from(Float64Array.from(values).buffer));
    assert.equal(f64Digest(receipt.parentWeights.map((weights) => weights[0])), expected.primary_weights_sha256);
    // Bit-identical generated matrices across the Rust and JS bindings.
    assert.equal(f64Digest(receipt.spectra.flat()), expected.generated_x_sha256);
    assert.equal(f64Digest(receipt.targets.flat()), expected.generated_y_sha256);
    const validation = { values: receipt.evaluationIds.map((id) => predictions.get(id)) };
    const Xfit = select(X, fold.train_sample_ids),
      Yfit = select(Y, fold.train_sample_ids);
    const Xeval = dense(select(X, fold.validation_sample_ids));
    const model = new methods.Ridge(modelParams),
      unaugmented = new methods.Ridge(modelParams);
    try {
      model.fit(dense([...Xfit, ...receipt.spectra]), dense([...Yfit, ...receipt.targets]));
      assert.deepEqual(validation.values.flat(), [...model.predict(Xeval).data]);
      validation.values
        .flat()
        .forEach((value, row) =>
          assert.ok(Math.abs(value - expected.validation_predictions[row]) <= 1e-12, `${fold.fold_id} row ${row}`),
        );
      unaugmented.fit(dense(Xfit), dense(Yfit));
      assert.notDeepEqual(validation.values.flat(), [...unaugmented.predict(Xeval).data]);
    } finally {
      model.dispose();
      unaugmented.dispose();
    }
  }
  assert.equal(receipts[3].phase, 'REFIT');
  assert.deepEqual(receipts[3].calibrationIds, sampleIds.map(key));
  assert.deepEqual(receipts[3].evaluationIds, []);
  assert.equal(result.outcome.execution_bundle.refit_artifacts.length, 1);
});
