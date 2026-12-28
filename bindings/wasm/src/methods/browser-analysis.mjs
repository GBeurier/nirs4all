// Structured owner calls. Core has already gathered the keyed observations.
const matrix = (values, cols) => ({ data: Float64Array.from(values), rows: values.length / cols, cols });
const source = (s) => matrix(s.x, s.cols);
const optional = (v, type) => (v == null ? undefined : type.from(v));
const snake = (value) =>
  Object.fromEntries(Object.entries(value).map(([k, v]) => [k.replace(/[A-Z]/g, (c) => '_' + c.toLowerCase()), v]));
function explain(m, model, op, X) {
  const grouping = op.groups
    ? { featureGroup: Int32Array.from(op.groups.codes), nGroups: op.groups.count }
    : undefined;
  const t = op.ensemble,
    a = op.model;
  if (t)
    return m.treeShap({
      X,
      grouping,
      trees: {
        treeOffsets: t.tree_offsets,
        feature: t.feature,
        threshold: Float64Array.from(t.threshold),
        left: t.left,
        right: t.right,
        defaultLeft: optional(t.default_left, Uint8Array),
        cover: Float64Array.from(t.cover),
        value: Float64Array.from(t.value),
        nOutputs: t.n_outputs,
        decisionType: Number(t.strictly_less),
        baseOffset: optional(t.base_offset, Float64Array),
        treeScale: t.tree_scale,
      },
    });
  if (a?.kind === 'affine')
    return m.linearShap({
      X,
      grouping,
      coefficients: matrix(a.coefficients, a.intercept.length),
      intercept: Float64Array.from(a.intercept),
      reference: Float64Array.from(a.reference),
    });
  if (a) return model.explainLinear(X, source(a.background), grouping);
  return m.explainModelSync({
    X,
    grouping,
    background: source(op.background),
    predictBatch: (data, rows, cols) => model.predict({ data, rows, cols }).data,
    options: {
      method: op.method + '_shap',
      baseline: op.baseline,
      n_permutations: op.n_permutations,
      nCoalitions: op.n_coalitions,
      maxBatchRows: op.max_batch_rows,
      seed: op.seed,
    },
  });
}
function qualification(m, k, X) {
  const g = k.groups ?? undefined;
  switch (k.kind) {
    case 'summary':
      return { summary: m.preflightSummary(X.data, optional(k.valid_mask, Uint8Array)) };
    case 'pca':
      return snake(m.preflightPca(X, k.components));
    case 'local_contrast':
      return snake(m.preflightLocalContrast(X.data, k.neighbors, k.neighbors.length / X.rows, k.categorical, g));
    case 'nearest_neighbors': {
      const r = m.preflightNearestNeighbors(X, source(k.reference), k.k, g?.query, g?.reference);
      return { indices: r.indices, distances: matrix(r.distances, r.k), reference_ids: k.reference.sample_ids };
    }
    case 'within_tolerance':
      return snake(m.preflightPairsWithinTolerance(X, k.tolerance, k.max_pairs, undefined, g));
    case 'across_tolerance':
      return {
        ...snake(
          m.preflightPairsWithinTolerance(X, k.tolerance, k.max_pairs, source(k.reference), g?.query, g?.reference),
        ),
        reference_ids: k.reference.sample_ids,
      };
    default:
      throw new Error('Unsupported qualification operation');
  }
}
export function analysis(m, model, op, X) {
  let out;
  if (op.kernel) out = qualification(m, op.kernel, X);
  else if (op.validation_scores) {
    const e = op.evaluation;
    const r = m.fanova(
      X,
      matrix(op.validation_scores, 1),
      Uint32Array.from(op.feature_types),
      matrix(op.bounds.flat(), 2),
      {
        n_trees: op.num_trees,
        max_depth: op.max_depth,
        min_samples_leaf: op.min_samples_leaf,
        max_features: op.max_features,
        seed: op.seed,
        max_order: op.max_order,
        max_marginal_evaluations: op.max_marginal_evaluations,
        ...(e && { X_valid: source(e.source), y_valid: matrix(e.response, 1) }),
      },
    );
    if (r.state !== 'ready') throw new Error('fANOVA unavailable (N4M_WITH_RFR): ' + r.reason);
    const pairs = Array.from({ length: X.cols ** 2 }, () => [null, null]);
    for (const {
      indices: [i, j],
      fraction,
      tree_sd,
    } of r.interactions)
      pairs[i * X.cols + j] = pairs[j * X.cols + i] = [fraction, tree_sd];
    const { validation_r2, ...diagnostics } = r.diagnostics;
    out = {
      main_effects: r.feature_importance.map((v) => [v.fraction, v.tree_sd]),
      pair_effects: pairs,
      diagnostics,
    };
  } else if (op.group_columns) {
    const { method_id, response, group_columns, ...options } = op;
    const r = m.mixedEffects(
      X,
      matrix(response, 1),
      { rows: X.rows, cols: group_columns.length / X.rows, data: BigInt64Array.from(group_columns, BigInt) },
      Object.fromEntries(Object.entries(options).filter(([, v]) => v !== null)),
    );
    if (r.state !== 'ready') throw new Error('Mixed effects unavailable (N4M_WITH_MIXEFF): ' + r.reason);
    out = {
      beta: r.beta,
      standard_errors: r.standard_errors,
      covariance: { rows: X.cols, cols: X.cols, data: r.covariance.flat() },
      variances: r.variances,
      diagnostics: r.diagnostics,
    };
  } else {
    const r = explain(m, model, op, X);
    out = {
      attributions: r.attributions,
      n_groups: r.nGroups,
      expected: matrix(r.expected, r.nOutputs),
      predictions: matrix(r.predictions, r.nOutputs),
    };
    if (op.fitted) out.std_error = r.stdError;
  }
  return JSON.stringify(out, (_, v) => (ArrayBuffer.isView(v) ? Array.from(v) : v));
}
