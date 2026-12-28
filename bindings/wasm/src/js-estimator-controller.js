/** Host-owned JavaScript estimators behind the native DAG-ML controller contract. */

const MODEL_SCHEMA = 'nirs4all.js-estimator-model.v1';

function requireFunction(value, name) {
  if (typeof value !== 'function') throw new TypeError(`${name} must be a function.`);
  return value;
}

function rowsFrom(input, label, requireTargets) {
  if (!input || typeof input !== 'object') throw new TypeError(`${label} must be a dataset.`);
  const { sample_ids } = input;
  if (!Array.isArray(sample_ids) || sample_ids.length === 0 ||
      sample_ids.some((id) => typeof id !== 'string' || !id) ||
      new Set(sample_ids).size !== sample_ids.length) {
    throw new TypeError(`${label}.sample_ids must contain unique nonempty strings.`);
  }
  const count = sample_ids.length;
  const declared = input.cols ?? input.n_features;
  let X;
  if (Array.isArray(input.X) && Array.isArray(input.X[0])) {
    X = input.X.map((row) => Array.from(row));
  } else {
    if (!Number.isInteger(declared) || declared < 1 || !input.X || input.X.length !== count * declared) {
      throw new TypeError(`${label}.X must be rows or a flat matrix with cols.`);
    }
    X = Array.from({ length: count }, (_, row) =>
      Array.from(input.X.slice(row * declared, (row + 1) * declared)));
  }
  const cols = X[0]?.length;
  if (X.length !== count || !Number.isInteger(cols) || cols < 1 || (declared !== undefined && declared !== cols) ||
      X.some((row) => row.length !== cols || row.some((value) => !Number.isFinite(value)))) {
    throw new TypeError(`${label}.X must be a finite rectangular matrix aligned to sample_ids.`);
  }
  const y = input.y == null ? null : Array.from(input.y);
  if (requireTargets && (!y || y.length !== count || y.some((value) => !Number.isFinite(value)))) {
    throw new TypeError(`${label}.y must be a finite target vector aligned to sample_ids.`);
  }
  const index = new Map(sample_ids.map((id, row) => [id, row]));
  return { sample_ids, X, y, index, cols };
}

function select(data, ids, withTargets) {
  if (!Array.isArray(ids) || ids.length === 0 || new Set(ids).size !== ids.length) {
    throw new TypeError('A controller cohort must contain unique sample IDs.');
  }
  const indices = ids.map((id) => {
    const row = data.index.get(id);
    if (row === undefined) throw new RangeError(`Unknown controller sample ID '${id}'.`);
    return row;
  });
  return {
    X: indices.map((row) => data.X[row]),
    y: withTargets ? indices.map((row) => data.y[row]) : undefined,
  };
}

/** The error of the estimator itself: a comparison goes on without its variant. */
function operatorFailure(cause) {
  const error = new Error(cause?.message ?? String(cause), { cause });
  error.name = cause?.name ?? 'Error';
  error.code = 'operator_failure';
  return error;
}

function columnOf(result, rows) {
  const values = Array.from(result ?? []);
  if (values.length !== rows) {
    throw new TypeError('Estimator predictions must contain one finite number per sample.');
  }
  const bad = values.filter((value) => !Number.isFinite(value)).length;
  if (bad) throw operatorFailure(`non-finite predictions in ${bad} of ${rows} rows`);
  return values.map((value) => [value]);
}

function predictions(estimator, X, rows) {
  let result;
  try {
    result = estimator.predict(X);
  } catch (error) {
    throw operatorFailure(error);
  }
  if (result && typeof result.then === 'function') {
    throw new TypeError('DAG-ML synchronous controllers require synchronous predict().');
  }
  return columnOf(result, rows);
}

function train(estimator, X, y) {
  const fit = estimator.fit ?? estimator.train;
  if (typeof fit !== 'function' || typeof estimator.predict !== 'function') {
    throw new TypeError('An estimator must expose fit()/train() and predict().');
  }
  let fitted;
  try {
    fitted = fit.call(estimator, X, y);
  } catch (error) {
    throw operatorFailure(error);
  }
  if (fitted && typeof fitted.then === 'function') {
    throw new TypeError('DAG-ML synchronous controllers require synchronous fit()/train().');
  }
  return estimator;
}

async function trainAsync(estimator, X, y) {
  const fit = estimator.fit ?? estimator.train;
  if (typeof fit !== 'function' || typeof estimator.predict !== 'function') {
    throw new TypeError('An estimator must expose fit()/train() and predict().');
  }
  try {
    await fit.call(estimator, X, y);
  } catch (error) {
    throw operatorFailure(error);
  }
  return estimator;
}

async function predictionsAsync(estimator, X, rows) {
  let result;
  try {
    result = await estimator.predict(X);
  } catch (error) {
    throw operatorFailure(error);
  }
  return columnOf(result, rows);
}

function seedFor(exact_seed) {
  if (exact_seed == null) return { exact_seed: null, seed: 0 };
  if (typeof exact_seed !== 'string' || !/^\d+$/.test(exact_seed)) {
    throw new TypeError('DAG-ML must supply the exact seed as a decimal string.');
  }
  const value = BigInt(exact_seed);
  if (value > 0xffffffffffffffffn) throw new RangeError('DAG-ML seed exceeds u64.');
  return { exact_seed, seed: Number(value & 0xffffffffn) };
}

export function create_dag_ml_node_result(task, prediction = null) {
  const node = task.node_plan;
  const block = prediction && {
    prediction_id: `pred:${node.node_id}:${task.variant_id ?? 'base'}:${task.fold_id ?? 'nofold'}:${task.phase}`,
    producer_node: node.node_id,
    partition: task.phase === 'FIT_CV' ? 'validation' : 'final',
    fold_id: task.fold_id ?? null,
    sample_ids: prediction.sample_ids,
    values: prediction.values,
    target_names: prediction.target_names,
  };
  return {
    node_id: node.node_id,
    outputs: {},
    predictions: block ? [block] : [],
    observation_predictions: [],
    aggregated_predictions: [],
    explanations: [],
    shape_deltas: [],
    artifacts: [],
    artifact_handles: {},
    lineage: {
      record_id: `lineage:${node.node_id}:${task.phase}:${task.variant_id ?? 'base'}:${task.fold_id ?? 'nofold'}`,
      run_id: task.run_id,
      node_id: node.node_id,
      phase: task.phase,
      controller_id: node.controller_id,
      controller_version: node.controller_version,
      variant_id: task.variant_id ?? null,
      fold_id: task.fold_id ?? null,
      branch_path: task.branch_path ?? [],
      input_lineage: [],
      artifact_refs: [],
      params_fingerprint: node.params_fingerprint,
      data_model_shape_fingerprint: null,
      aggregation_policy_fingerprint: null,
      seed: null, // The DAG-ML WASM bridge injects its exact u64 seed.
      unsafe_flags: [],
      metrics: {},
    },
  };
}

/** Derive the shared model manifest in native DAG-ML instead of mirroring its defaults. */
export function create_dag_ml_model_manifest({
  dag_ml,
  controller_id,
  controller_version = '1.0.0',
  operator_selectors = [],
  priority = 20,
  artifact_policy = 'host_only',
}) {
  if (typeof dag_ml?.derive_controller_manifest_json !== 'function' ||
      typeof dag_ml?.validate_controller_manifest_json !== 'function') {
    throw new TypeError('A current dag-ml-wasm module is required.');
  }
  const spec = {
    controller_id,
    controller_version,
    operator_kind: 'model',
    priority,
    rng_policy: 'uses_core_seed',
    artifact_policy,
    operator_selectors,
    input_ports: [{ name: 'x', kind: 'data', representation: 'tabular_numeric', cardinality: 'one', description: '' }],
    output_ports: [{ name: 'oof', kind: 'prediction', representation: null, cardinality: 'one', description: '' }],
  };
  const manifest = JSON.parse(dag_ml.derive_controller_manifest_json(JSON.stringify(spec)));
  dag_ml.validate_controller_manifest_json(JSON.stringify(manifest));
  return manifest;
}

function controllerSetup({
  dag_ml,
  controller_id,
  controller_version,
  create_estimator,
  dataset,
  fold_set,
  operator_selectors,
  params_for_task,
}) {
  requireFunction(create_estimator, 'create_estimator');
  requireFunction(params_for_task, 'params_for_task');
  const training = rowsFrom(dataset, 'dataset', true);
  if (!fold_set || !Array.isArray(fold_set.folds) || fold_set.folds.length === 0) {
    throw new TypeError('A native DAG-ML FoldSet is required.');
  }
  if (!Array.isArray(fold_set.sample_ids) || fold_set.sample_ids.length !== training.sample_ids.length ||
      new Set(fold_set.sample_ids).size !== training.sample_ids.length ||
      fold_set.sample_ids.some((id) => !training.index.has(id))) {
    throw new TypeError('The DAG-ML FoldSet sample IDs must exactly match the training dataset.');
  }
  const folds = new Map(fold_set.folds.map((fold) => [fold.fold_id, fold]));
  if (folds.size !== fold_set.folds.length) throw new TypeError('Fold IDs must be unique.');
  for (const fold of folds.values()) {
    const trainIds = fold.train_sample_ids;
    const validationIds = fold.validation_sample_ids;
    select(training, trainIds, true);
    select(training, validationIds, false);
    if (trainIds.some((id) => validationIds.includes(id))) {
      throw new TypeError('DAG-ML fold train and validation cohorts overlap.');
    }
  }
  // The split decides the rows: the final model learns no row that every fold leaves out.
  const named = new Set([...folds.values()].flatMap((fold) => [...fold.train_sample_ids, ...fold.validation_sample_ids]));
  const refitIds = fold_set.sample_ids.filter((id) => named.has(id));
  const leftOut = fold_set.sample_ids.length - refitIds.length;
  if (leftOut > 0) {
    console.warn(`${leftOut} of ${fold_set.sample_ids.length} training rows are in no fold, so the final model does not ` +
      'learn from them either. To keep them, use folds that name every training row.');
  }
  const manifest = create_dag_ml_model_manifest({
    dag_ml, controller_id, controller_version, operator_selectors,
  });
  return { training, folds, manifest, refitIds };
}

/**
 * Adapt a synchronous JS estimator to DAG-ML's native model-controller wire.
 * The host owns feature matrices and fitted objects; DAG-ML owns folds and lineage.
 */
export function create_js_estimator_controller({
  dag_ml,
  controller_id,
  controller_version = '1.0.0',
  create_estimator,
  restore_estimator,
  dataset,
  fold_set,
  target_name = 'y',
  operator_selectors = [],
  params_for_task = (params) => params,
}) {
  const { training, folds, manifest, refitIds } = controllerSetup({
    dag_ml, controller_id, controller_version, create_estimator,
    dataset, fold_set, operator_selectors, params_for_task,
  });
  let predictionData = null;
  let selectedVariant = null;
  const fitted = new Map();

  function fitOn(ids, params, exact_seed, variant_id = null) {
    const cohort = select(training, ids, true);
    const estimator = create_estimator({ params, ...seedFor(exact_seed) });
    train(estimator, cohort.X, cohort.y);
    fitted.set(variant_id ?? 'base', estimator);
    return estimator;
  }

  function predictFrom(estimator, data, ids) {
    const cohort = select(data, ids, false);
    return predictions(estimator, cohort.X, ids.length);
  }

  function invoke(id, task_json, exact_seed) {
    if (id !== controller_id) throw new Error(`Unexpected controller '${id}'.`);
    const task = JSON.parse(task_json);
    if (task.node_plan?.controller_id !== controller_id ||
        task.node_plan?.controller_version !== controller_version) {
      throw new Error('NodeTask controller identity does not match its registered implementation.');
    }
    const variant_id = task.variant_id ?? 'base';
    const params = params_for_task(task.node_plan.params ?? {});
    if (task.phase === 'FIT_CV') {
      const fold = folds.get(task.fold_id);
      if (!fold) throw new Error(`Unknown DAG-ML fold '${task.fold_id}'.`);
      const cohort = select(training, fold.train_sample_ids, true);
      const estimator = create_estimator({ params, ...seedFor(exact_seed) });
      train(estimator, cohort.X, cohort.y);
      const values = predictFrom(estimator, training, fold.validation_sample_ids);
      return JSON.stringify(create_dag_ml_node_result(task, {
        sample_ids: fold.validation_sample_ids, values, target_names: [target_name],
      }));
    }
    if (task.phase === 'REFIT') {
      fitOn(refitIds, params, exact_seed, variant_id);
      selectedVariant = variant_id;
      return JSON.stringify(create_dag_ml_node_result(task));
    }
    if (task.phase === 'PREDICT') {
      const estimator = fitted.get(variant_id) ?? fitted.get(selectedVariant);
      if (!estimator) throw new Error('Predict requires a refitted or restored estimator.');
      if (!predictionData) throw new Error('Call set_prediction_dataset() before DAG-ML PREDICT.');
      return JSON.stringify(create_dag_ml_node_result(task, {
        sample_ids: predictionData.sample_ids,
        values: predictFrom(estimator, predictionData, predictionData.sample_ids),
        target_names: [target_name],
      }));
    }
    throw new Error(`Unsupported DAG-ML phase '${task.phase}'.`);
  }

  return {
    manifest,
    invoke,
    set_prediction_dataset(value) {
      const next = rowsFrom(value, 'prediction dataset', false);
      if (next.cols !== training.cols) throw new RangeError('Prediction feature count differs from training.');
      predictionData = next;
    },
    fit_full(params = {}, seed = '0') {
      const estimator = fitOn(refitIds, params_for_task(params), seed);
      selectedVariant = 'base';
      return estimator;
    },
    predict(value) {
      const estimator = fitted.get(selectedVariant);
      if (!estimator) throw new Error('Fit or restore an estimator before prediction.');
      const data = rowsFrom(value, 'prediction dataset', false);
      if (data.cols !== training.cols) throw new RangeError('Prediction feature count differs from training.');
      return predictFrom(estimator, data, data.sample_ids).map((row) => row[0]);
    },
    export_model() {
      const estimator = fitted.get(selectedVariant);
      if (!estimator || typeof estimator.toJSON !== 'function') {
        throw new Error('This estimator has no JSON model export.');
      }
      const model = estimator.toJSON();
      if (model && typeof model.then === 'function') {
        throw new TypeError('This estimator exports asynchronously; use export_model_async().');
      }
      return {
        schema: MODEL_SCHEMA, controller_id, controller_version,
        n_features: training.cols, model,
      };
    },
    async export_model_async() {
      const estimator = fitted.get(selectedVariant);
      if (!estimator || typeof estimator.toJSON !== 'function') {
        throw new Error('This estimator has no JSON model export.');
      }
      return {
        schema: MODEL_SCHEMA, controller_id, controller_version,
        n_features: training.cols, model: await estimator.toJSON(),
      };
    },
    import_model(payload) {
      if (payload?.schema !== MODEL_SCHEMA || payload.controller_id !== controller_id ||
          payload.controller_version !== controller_version || payload.n_features !== training.cols) {
        throw new Error('JS estimator artifact is incompatible with this controller.');
      }
      requireFunction(restore_estimator, 'restore_estimator');
      const estimator = restore_estimator(payload.model);
      if (estimator && typeof estimator.then === 'function') {
        throw new TypeError('This estimator restores asynchronously; use import_model_async().');
      }
      if (typeof estimator?.predict !== 'function') throw new TypeError('Restored estimator lacks predict().');
      fitted.set('base', estimator);
      selectedVariant = 'base';
    },
    async import_model_async(payload) {
      if (payload?.schema !== MODEL_SCHEMA || payload.controller_id !== controller_id ||
          payload.controller_version !== controller_version || payload.n_features !== training.cols) {
        throw new Error('JS estimator artifact is incompatible with this controller.');
      }
      requireFunction(restore_estimator, 'restore_estimator');
      const estimator = await restore_estimator(payload.model);
      if (typeof estimator?.predict !== 'function') throw new TypeError('Restored estimator lacks predict().');
      fitted.set('base', estimator);
      selectedVariant = 'base';
    },
  };
}

/**
 * Await a host estimator outside the synchronous DAG-ML WASM callback.
 * The host supplies native NodeTasks and awaits invoke_async before continuing.
 * This is intentionally not a drop-in callback for execute_*_phase_json.
 */
export function create_async_js_estimator_controller({
  dag_ml,
  controller_id,
  controller_version = '1.0.0',
  create_estimator,
  restore_estimator,
  dataset,
  fold_set,
  target_name = 'y',
  operator_selectors = [],
  params_for_task = (params) => params,
}) {
  const { training, folds, manifest, refitIds } = controllerSetup({
    dag_ml, controller_id, controller_version, create_estimator,
    dataset, fold_set, operator_selectors, params_for_task,
  });
  let predictionData = null;
  let selectedVariant = null;
  const fitted = new Map();

  async function fitOn(ids, params, exact_seed, variant_id = 'base') {
    const cohort = select(training, ids, true);
    const estimator = await create_estimator({ params, ...seedFor(exact_seed) });
    await trainAsync(estimator, cohort.X, cohort.y);
    fitted.set(variant_id, estimator);
    return estimator;
  }

  async function predictFrom(estimator, data, ids) {
    const cohort = select(data, ids, false);
    return predictionsAsync(estimator, cohort.X, ids.length);
  }

  function validateArtifact(payload) {
    if (payload?.schema !== MODEL_SCHEMA || payload.controller_id !== controller_id ||
        payload.controller_version !== controller_version || payload.n_features !== training.cols) {
      throw new Error('JS estimator artifact is incompatible with this controller.');
    }
  }

  return {
    manifest,
    async invoke_async(id, task_json, exact_seed) {
      if (id !== controller_id) throw new Error(`Unexpected controller '${id}'.`);
      const task = JSON.parse(task_json);
      if (task.node_plan?.controller_id !== controller_id ||
          task.node_plan?.controller_version !== controller_version) {
        throw new Error('NodeTask controller identity does not match its registered implementation.');
      }
      const variant_id = task.variant_id ?? 'base';
      const params = params_for_task(task.node_plan.params ?? {});
      if (task.phase === 'FIT_CV') {
        const fold = folds.get(task.fold_id);
        if (!fold) throw new Error(`Unknown DAG-ML fold '${task.fold_id}'.`);
        const cohort = select(training, fold.train_sample_ids, true);
        const estimator = await create_estimator({ params, ...seedFor(exact_seed) });
        await trainAsync(estimator, cohort.X, cohort.y);
        const values = await predictFrom(estimator, training, fold.validation_sample_ids);
        return JSON.stringify(create_dag_ml_node_result(task, {
          sample_ids: fold.validation_sample_ids, values, target_names: [target_name],
        }));
      }
      if (task.phase === 'REFIT') {
        await fitOn(refitIds, params, exact_seed, variant_id);
        selectedVariant = variant_id;
        return JSON.stringify(create_dag_ml_node_result(task));
      }
      if (task.phase === 'PREDICT') {
        const estimator = fitted.get(variant_id) ?? fitted.get(selectedVariant);
        if (!estimator) throw new Error('Predict requires a refitted or restored estimator.');
        if (!predictionData) throw new Error('Call set_prediction_dataset() before DAG-ML PREDICT.');
        return JSON.stringify(create_dag_ml_node_result(task, {
          sample_ids: predictionData.sample_ids,
          values: await predictFrom(estimator, predictionData, predictionData.sample_ids),
          target_names: [target_name],
        }));
      }
      throw new Error(`Unsupported DAG-ML phase '${task.phase}'.`);
    },
    set_prediction_dataset(value) {
      const next = rowsFrom(value, 'prediction dataset', false);
      if (next.cols !== training.cols) throw new RangeError('Prediction feature count differs from training.');
      predictionData = next;
    },
    async fit_full(params = {}, seed = '0') {
      const estimator = await fitOn(refitIds, params_for_task(params), seed);
      selectedVariant = 'base';
      return estimator;
    },
    async predict(value) {
      const estimator = fitted.get(selectedVariant);
      if (!estimator) throw new Error('Fit or restore an estimator before prediction.');
      const data = rowsFrom(value, 'prediction dataset', false);
      if (data.cols !== training.cols) throw new RangeError('Prediction feature count differs from training.');
      return (await predictFrom(estimator, data, data.sample_ids)).map((row) => row[0]);
    },
    async export_model() {
      const estimator = fitted.get(selectedVariant);
      if (!estimator || typeof estimator.toJSON !== 'function') {
        throw new Error('This estimator has no JSON model export.');
      }
      return { schema: MODEL_SCHEMA, controller_id, controller_version,
        n_features: training.cols, model: await estimator.toJSON() };
    },
    async import_model(payload) {
      validateArtifact(payload);
      requireFunction(restore_estimator, 'restore_estimator');
      const estimator = await restore_estimator(payload.model);
      if (typeof estimator?.predict !== 'function') throw new TypeError('Restored estimator lacks predict().');
      fitted.set('base', estimator);
      selectedVariant = 'base';
    },
  };
}
