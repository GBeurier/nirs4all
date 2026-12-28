/** The base models of a nested stack keep the names of their columns. */
import assert from 'node:assert/strict';
import test from 'node:test';
import { refit_methods_nested_stack } from '../src/methods/n4m_controller.mjs';
import { requireMethodsArtifact } from './methods-artifact.js';

test('A nested stack refuses a query whose columns are in another order.', async (t) => {
  const artifact = requireMethodsArtifact(t);
  if (!artifact) return;
  const methods = await import(artifact.indexUrl);
  await methods.loadModule();
  const sample_ids = ['a', 'b', 'c', 'd'], rows = [[1, 2], [2, 1], [3, 5], [5, 4]], y = [[1.5], [0.7], [2.5], [4.2]];
  const ridge = (alpha) => ({ class: 'n4m:models.regularized.ridge', params: { alpha } });
  const branch = (id, alpha) => ({ target_node: id, candidates: [{ candidate_id: 'only', params: {} }],
    graph: { nodes: [{ id, operator: { type: 'n4m:models.regularized.ridge' }, params: { alpha } }] } });
  const matrix = (values, names) => ({ matrix: { data: Float64Array.from(values.flat()), rows: values.length, cols: 2 }, feature_names: names });
  const chosen = { full_fit: { decision: { selected_candidate_id: 'only' } } };
  const stack = refit_methods_nested_stack({ methods, meta_steps: [ridge(0.1)],
    request: { target_name: 'y', outer_folds: { sample_ids }, branches: [branch('one', 0.1), branch('two', 1)] },
    selection: { branches: { one: chosen, two: chosen }, calibration: {
      features: { sample_ids, columns: ['one__y', 'two__y'], values: y.map(([v]) => [v, v + 0.1]) },
      targets: { level: 'sample', unit_ids: sample_ids.map((id) => ({ level: 'sample', id })), target_names: ['y'], values: y },
    } },
    resolve_training_features: () => ({ sample_ids, ...matrix(rows, ['1200', '1300']) }) });
  const query = (names) => stack.predict(['q'], () => ({ sample_ids: ['q'], ...matrix([[2, 3]], names) }));
  assert.equal(query(['1200', '1300']).data.length, 1);
  assert.throws(() => query(['1300', '1200']), /feature|name|order/i);
  stack.close();
});
