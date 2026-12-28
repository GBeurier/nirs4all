// Searches and explanations that give the same numbers in the program of Core, in a page and in Chromium.
const X = Array.from({ length: 24 }, (_, i) => Array.from({ length: 6 }, (_, c) => Math.sin(i * 0.7 + c) + 0.1 * i)), y = X.map((row, i) => 2 * row[0] - row[3] + (i % 3) * 0.1);
const split = { split: 'kfold', params: { n_splits: 4 } }, ridge = { model: { class: 'n4m:models.regularized.ridge' }, name: 'ridge' };

/** `finetune_params` with two kinds of axes: the scores, the winner and its picture. */
export async function finetuned(n4a) {
  const pls = { class: 'n4m:models.pls.pls_regression' };
  const run = await n4a.run([split, { model: pls, finetune_params: { n_trials: 5, seed: 7, model_params: { n_components: ['int', 1, 4], scale_x: [true, false] } } }], { X, y }, { random_state: 3, save_artifacts: false });
  const [top] = await n4a.results(run);
  return { params: top.params, score: top.rank_score, y_pred: (await n4a.predict(run, X.slice(0, 5))).y_pred,
    picture: await n4a.chart('observed_predicted', { result: run, format: 'svg' }) };
}

/** `tuning` on a choice of steps with a pruner: every trial that the callback received. */
export async function tuned(n4a) {
  const told = [], tuning = { n_trials: 8, metric: 'rmse', pruner: 'median', space: { 'ridge.alpha': { type: 'float', low: 0.001, high: 10, log: true } },
    progress_callback: ({ checkpoint }) => { told.push(checkpoint.trials); } };
  const run = await n4a.run([{ _or_: [null, { class: 'n4m:preprocessing.scatter.snv' }] }, split, ridge], { X, y }, { random_state: 3, save_artifacts: false, tuning });
  const [top] = await n4a.results(run);
  return { counts: told.map((trials) => trials.length), trials: told.at(-1), params: top.params, score: top.rank_score };
}

/** One explanation with each method of Methods, on a pipeline that is affine and on one that is not. */
export async function explained(n4a) {
  const straight = await n4a.run([split, ridge], { X, y }, { random_state: 3, save_artifacts: false });
  const pls = await n4a.run([split, { model: { class: 'n4m:models.pls.pls_regression', params: { n_components: 1 } } }], { X, y }, { random_state: 3, save_artifacts: false });
  const curved = await n4a.run([n4a.operator('n4m:preprocessing.scatter.snv'), split, ridge], { X, y }, { random_state: 3, save_artifacts: false });
  const options = { sample_indices: [0, 5, 7], n_background: 9, random_state: 11, group_width: 2 }, found = {};
  for (const method of ['auto', 'permutation', 'kernel', 'exact', 'lime', 'occlusion']) found[method] = await n4a.explain(curved, X, { ...options, method });
  for (const method of ['vip', 'selectivity_ratio']) found[method] = await n4a.explain(pls, X, { ...options, method });
  found.standardized = await n4a.explain(curved, X, { ...options, method: 'coefficients' });
  found.coefficients = await n4a.explain(straight, X, { method: 'coefficients', visualizations: ['spectral'] });
  found.interpolate = await n4a.explain(curved, X, { ...options, baseline: 'interpolate' });
  found.linear = await n4a.explain(await n4a.export(straight), X, { ...options, group_width: undefined });
  return found;
}

/** `found` has the names and the texts of `expected`, and its numbers to `limit`. */
export function same(found, expected, limit) {
  if (expected === null || typeof expected !== 'object') {
    const equal = typeof expected === 'number' ? Math.abs(found - expected) <= limit * Math.max(1, Math.abs(expected)) : found === expected;
    if (!equal) throw new Error(`${found} is not ${expected}`);
    return;
  }
  same(String(Object.keys(found ?? {})), String(Object.keys(expected)));
  for (const key of Object.keys(expected)) same(found[key], expected[key], limit);
}
