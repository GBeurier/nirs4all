import assert from 'node:assert/strict';
import test from 'node:test';
import { load_dag_ml_wasm } from '../src/index.js';
import { load_core_native } from '../src/native.js';
import { N4mWasmEstimatorControllers } from '../src/methods/n4m_estimator_controller.mjs';

test('Core derives estimator roles before DAG-ML builds generic manifests', async () => {
  const coreNative = await load_core_native();
  const { derive_controller_manifest_list_json } = await load_dag_ml_wasm();
  const manifest = {
    abi: '2.13.0',
    methods: [{
      method_id: 'models.pls.pls_regression',
      roles: ['transformer', 'regressor'],
      node_kinds: ['model', 'transform'],
    }, { method_id: 'filters.y_outlier', roles: ['sample_filter'], node_kinds: ['exclude'] }],
  };
  const controllers = new N4mWasmEstimatorControllers({
    coreNative, dag_ml: { derive_controller_manifest_list_json },
    methods: { manifest: () => manifest, NativeEstimator: class {} },
    digest: coreNative.sha256_bytes, target_names: [],
    resolve_features: assert.fail, resolve_targets: assert.fail,
  });
  assert.deepEqual(controllers.manifests.map(item => item.controller_id), [
    'controller:n4m.augmenter', 'controller:n4m.feature_join', 'controller:n4m.regressor', 'controller:n4m.sample_filter', 'controller:n4m.transformer',
  ]);
  controllers.close();
});
