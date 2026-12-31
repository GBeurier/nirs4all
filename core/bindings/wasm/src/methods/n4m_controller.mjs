/** Methods-backed regression controllers for DAG-ML's synchronous WASM ABI.
 * Heavy feature buffers stay in the host. Folds, OOF construction and scoring
 * stay in DAG-ML; fitting, preprocessing and prediction stay in Methods.
 */

/** @typedef {import("./n4m_controller.d.ts").MethodsRecipeStep} MethodsRecipeStep */

export const N4M_PIPELINE_STEPS_PARAM = "pipeline_steps_v1";
export const N4M_PIPELINE_STEPS_CONTROLLER_VERSION = "1.1.0";
export const N4M_PIPELINE_STEPS_PROFILE = "pipeline_steps.v1";

function requireCondition(condition, message) {
  if (!condition) throw new Error(message);
}

function ids(value, label) {
  requireCondition(Array.isArray(value) && value.length > 0 &&
    value.every(id => typeof id === "string" && id.length > 0) &&
    new Set(value).size === value.length, label + " needs unique nonempty sample IDs");
  return value;
}

function sameIds(actual, expected, label) {
  ids(actual, label);
  requireCondition(actual.length === expected.length &&
    actual.every((id, i) => id === expected[i]), label + " sample IDs disagree with the native task");
}

function matrix(value, sample_ids, label) {
  requireCondition(value && Number.isSafeInteger(value.rows) &&
    Number.isSafeInteger(value.cols) && value.rows === sample_ids.length &&
    value.cols > 0 && value.data instanceof Float64Array &&
    value.data.length === value.rows * value.cols &&
    value.data.every(Number.isFinite), label + " needs a finite, row-major Float64Array matrix");
  return value;
}

function featureNamespace(key) {
  return key.replace(/:(validation|outer|refit|predict|test)$/, "");
}

function orderFeatureEntries(entries) {
  return entries.sort(([a], [b]) => {
    const left = featureNamespace(a), right = featureNamespace(b);
    return left < right ? -1 : left > right ? 1 : a < b ? -1 : a > b ? 1 : 0;
  });
}

function join(blocks) {
  requireCondition(blocks.length > 0, "No feature blocks were supplied");
  const sample_ids = blocks[0].sample_ids;
  let width = 0;
  for (const block of blocks) {
    sameIds(block.sample_ids, sample_ids, "Feature join");
    matrix(block.matrix, sample_ids, "Feature join");
    width += block.matrix.cols;
  }
  const data = new Float64Array(sample_ids.length * width);
  for (let row = 0; row < sample_ids.length; row++) {
    let offset = row * width;
    for (const block of blocks) {
      data.set(block.matrix.data.subarray(row * block.matrix.cols, (row + 1) * block.matrix.cols), offset);
      offset += block.matrix.cols;
    }
  }
  const feature_names = blocks.flatMap(block => block.feature_names);
  return { sample_ids, matrix: { data, rows: sample_ids.length, cols: width }, feature_names };
}

function validateRecipeSteps(steps) {
  requireCondition(Array.isArray(steps) && steps.length > 0,
    "pipeline_steps_v1 needs a nonempty recipe");
  for (const step of steps) {
    requireCondition(step && typeof step === "object" && !Array.isArray(step) &&
      Object.keys(step).every(key => ["class", "methodId", "params"].includes(key)) &&
      ((typeof step.class === "string" && step.class.length > 0 && step.methodId === undefined) ||
       (typeof step.methodId === "string" && step.methodId.length > 0 && step.class === undefined)) &&
      (step.params === undefined || (step.params && typeof step.params === "object" && !Array.isArray(step.params))) &&
      !Object.hasOwn(step.params ?? {}, N4M_PIPELINE_STEPS_PARAM),
    "Recipe steps use one nonempty class/methodId and optional params object; pipeline_steps_v1 is reserved for node parameters");
  }
}

function recipe(node, operator) {
  requireCondition(operator && (typeof operator.type === "string"),
    "A native Methods operator is required");
  const params = { ...node.params };
  const hasRecipe = Object.hasOwn(params, N4M_PIPELINE_STEPS_PARAM);
  let steps;
  if (hasRecipe) {
    requireCondition(node.controller_version === N4M_PIPELINE_STEPS_CONTROLLER_VERSION &&
      operator.type === "N4mRolePipeline",
    "pipeline_steps_v1 requires N4mRolePipeline controller version 1.1.0");
    validateRecipeSteps(params[N4M_PIPELINE_STEPS_PARAM]);
    steps = structuredClone(params[N4M_PIPELINE_STEPS_PARAM]);
    if (operator.steps !== undefined) sameRecipe(operator.steps, steps);
    delete params[N4M_PIPELINE_STEPS_PARAM];
  } else if (operator.type === "N4mRolePipeline") {
    requireCondition(Array.isArray(operator.steps) && operator.steps.length > 0,
      "N4mRolePipeline needs a nonempty native recipe");
    steps = structuredClone(operator.steps);
  } else {
    requireCondition(operator.type.startsWith("n4m:"), "Operator must be n4m:<method-id> or N4mRolePipeline");
    steps = [{ class: operator.type, params: {} }];
  }
  const last = steps.at(-1);
  requireCondition(last && typeof last === "object" && !Array.isArray(last) &&
    (typeof last.class === "string" || typeof last.methodId === "string"),
    "Recipe steps use {class, params} or {methodId, params}");
  last.params = { ...last.params, ...params };
  return steps;
}

function sameRecipe(actual, expected) {
  const ordered = value => Array.isArray(value) ? value.map(ordered) :
    value && typeof value === "object" ? Object.fromEntries(
      Object.keys(value).sort().map(key => [key, ordered(value[key])])) : value;
  requireCondition(JSON.stringify(ordered(actual)) === JSON.stringify(ordered(expected)),
    "Portable Methods recipe disagrees with the effective planned operator and parameters");
}

/** Construct after await methods.loadModule(). One controller owns its artifacts. */
export class N4mWasmRegressionController {
  /** @param {import("./n4m_controller.d.ts").MethodsRegressionControllerOptions} options */
  constructor({ methods, operators, resolve_features, resolve_targets, target_names = ["y"],
    controller_id = "controller:methods.wasm.regression", controller_version = "1.0.0", digest = null }) {
    requireCondition(methods?.RolePipeline && typeof resolve_features === "function" &&
      typeof resolve_targets === "function", "Methods and synchronous feature/target resolvers are required");
    requireCondition(operators && typeof operators === "object" && !Array.isArray(operators) &&
      Object.keys(operators).length > 0, "Bind model node IDs to their compiled graph operators");
    ids(target_names, "Target names");
    requireCondition(typeof controller_id === "string" && controller_id.length > 0 &&
      typeof controller_version === "string" && controller_version.length > 0,
    "Controller identity must be nonempty");
    requireCondition(digest === null || typeof digest === "function", "digest must be synchronous SHA-256");
    this.methods = methods;
    this.operators = structuredClone(operators);
    this.resolve_features = resolve_features;
    this.resolve_targets = resolve_targets;
    this.target_names = [...target_names];
    this.controller_id = controller_id;
    this.controller_version = controller_version;
    this.digest = digest;
    this.artifacts = new Map();
    this.models = new Map();
    this.nextHandle = 1;
    this.closed = false;
    this.callback = this.invoke.bind(this);
  }

  manifest(dag_ml) {
    return JSON.parse(dag_ml.derive_controller_manifest_json(JSON.stringify({
      controller_id: this.controller_id, controller_version: this.controller_version,
      operator_kind: "model", added_capabilities: ["consumes_oof_predictions"],
      rng_policy: "externally_deterministic",
    })));
  }

  _hash(bytes, operation = "REFIT/portable replay") {
    requireCondition(this.digest !== null, `${operation} requires a synchronous SHA-256 digest(bytes)`);
    const result = this.digest(bytes);
    requireCondition(typeof result === "string" && /^[0-9a-f]{64}$/.test(result),
      "digest(bytes) must return a lowercase SHA-256 string synchronously");
    return result;
  }

  _lineageId(task) {
    const parts = ["lineage:methods-wasm", task.run_id, task.node_plan.node_id, task.phase,
      task.variant_id ?? "base", task.fold_id ?? "full"];
    const id = parts.join(":");
    const encoder = new TextEncoder();
    if (encoder.encode(id).length <= 128) return id;
    return `${parts[0]}:${this._hash(encoder.encode(JSON.stringify(parts)), "Extended lineage identifiers")}`;
  }

  _handle(entry) {
    requireCondition(Number.isSafeInteger(this.nextHandle), "Controller handle space exhausted");
    const handle = this.nextHandle++;
    this.models.set(handle, entry);
    return { handle, kind: "model", owner_controller: this.controller_id };
  }

  _targets(sample_ids, task) {
    const resolved = this.resolve_targets({ sample_ids: [...sample_ids],
      target_names: [...this.target_names], task: structuredClone(task) });
    requireCondition(resolved && typeof resolved.then !== "function",
      "Target resolver must return synchronously");
    sameIds(resolved.sample_ids, sample_ids, "Targets");
    matrix(resolved.matrix, sample_ids, "Targets");
    requireCondition(resolved.matrix.cols === this.target_names.length, "Target width disagrees with target names");
    return resolved.matrix;
  }

  _features(task, partition) {
    const blocks = [];
    for (const [key, view] of orderFeatureEntries(Object.entries(task.data_views ?? {}))) {
      if (view.partition !== partition) continue;
      const expected = ids(view.sample_ids, "Native view");
      const resolved = this.resolve_features({ key, view: structuredClone(view), task: structuredClone(task) });
      requireCondition(resolved && typeof resolved.then !== "function",
        "Feature resolver must return synchronously");
      sameIds(resolved.sample_ids, expected, "Features");
      matrix(resolved.matrix, expected, "Features");
      const names = resolved.feature_names ?? Array.from({ length: resolved.matrix.cols }, (_, i) => String(i));
      requireCondition(Array.isArray(names) && names.length === resolved.matrix.cols &&
        names.every(name => typeof name === "string" && name.length > 0) &&
        new Set(names).size === names.length, "Feature names must be unique and match matrix width");
      // Validation suffix is operational, not a different feature namespace.
      const namespace = featureNamespace(key);
      blocks.push({ ...resolved, feature_names: names.map(name => namespace + "/" + name) });
    }
    return join(blocks);
  }

  _predictions(task, outer) {
    const suffix = task.phase === "FIT_CV" ? ":outer" : task.phase === "REFIT" ? ":refit" : ":predict";
    const entries = orderFeatureEntries(Object.entries(task.prediction_inputs ?? {})
      .filter(([key]) => outer ? key.endsWith(suffix) : !/:(outer|refit|predict|test)$/.test(key)));
    return join(entries.map(([key, input]) => {
      const sample_ids = ids(input.sample_ids, "Native prediction inputs");
      if (task.phase === "FIT_CV" || (task.phase === "REFIT" && !outer)) {
        requireCondition(input.partition === "validation", "Meta training must consume native validation OOF");
        if (task.phase === "FIT_CV" && !outer) requireCondition(!(input.fold_ids ?? []).includes(task.fold_id),
          "Outer-fold predictions cannot be used for fitting its meta-model");
      }
      if (outer && task.phase !== "FIT_CV") requireCondition(
        ["test", "final"].includes(input.partition), "Meta prediction needs native off-fold rows");
      requireCondition(Array.isArray(input.values) && input.values.length === sample_ids.length &&
        input.values.every(row => Array.isArray(row) && row.length === input.prediction_width),
      "Native prediction feature width is inconsistent");
      const names = Array.from({ length: input.prediction_width },
        (_, column) => featureNamespace(key) + "/" + column);
      return { sample_ids, feature_names: names, matrix: {
        data: Float64Array.from(input.values.flat()), rows: sample_ids.length, cols: input.prediction_width,
      } };
    }));
  }

  artifact_payload(artifact_id) {
    requireCondition(!this.closed, "Controller is closed");
    const entry = this.artifacts.get(artifact_id);
    requireCondition(entry, "Unknown controller artifact");
    return entry.payload.slice();
  }

  hydrate(request, payload) {
    requireCondition(!this.closed && payload instanceof Uint8Array &&
      request.controller_id === this.controller_id &&
      typeof request.artifact?.id === "string" && request.artifact.id.length > 0,
    "Invalid portable artifact owner or payload");
    requireCondition(this._hash(payload) === request.artifact.content_fingerprint,
      "Portable Methods payload fingerprint mismatch");
    const saved = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(payload));
    const recipeProfile = this.controller_version === N4M_PIPELINE_STEPS_CONTROLLER_VERSION;
    requireCondition((recipeProfile ? saved.schema === "dagml.methods.regression.v2" &&
      saved.controller_version === this.controller_version && saved.recipe_profile === N4M_PIPELINE_STEPS_PROFILE :
      saved.schema === "dagml.methods.regression.v1") &&
      saved.node_id === request.node_id && saved.params_fingerprint === request.params_fingerprint,
    "Portable Methods payload belongs to another controller profile, node or parameter binding");
    if (recipeProfile) validateRecipeSteps(saved.steps);
    sameIds(saved.target_names, this.target_names, "Portable target names");
    ids(saved.feature_names, "Portable feature names");
    requireCondition(Array.isArray(saved.states) && saved.states.length > 0 &&
      saved.states.every(state => Array.isArray(state) && state.length > 0 &&
        state.every(byte => Number.isInteger(byte) && byte >= 0 && byte <= 255)),
    "Portable Methods states must be nonempty byte arrays");
    const model = this.methods.RolePipeline.fromStates(saved.steps,
      saved.states.map(state => Uint8Array.from(state)), { featureNames: saved.feature_names });
    return this._handle({ model, node_id: saved.node_id, paramsFingerprint: saved.params_fingerprint,
      artifact_id: request.artifact.id, contentFingerprint: request.artifact.content_fingerprint,
      steps: structuredClone(saved.steps), feature_names: [...saved.feature_names] });
  }

  invoke(controller_id, task_json) {
    requireCondition(!this.closed && controller_id === this.controller_id, "Wrong or closed Methods controller");
    const task = JSON.parse(task_json);
    if (task.operation) {
      requireCondition(task.schema_version === 1, "Unsupported portable bridge schema");
      if (task.operation === "export_artifact_payload") return JSON.stringify({
        operation: "exported_artifact_payload", schema_version: 1,
        payload: Array.from(this.artifact_payload(task.artifact_id)),
      });
      if (task.operation === "hydrate_artifact_payload") {
        requireCondition(Array.isArray(task.payload) &&
          task.payload.every(byte => Number.isInteger(byte) && byte >= 0 && byte <= 255),
        "Portable payload must be a byte array");
        return JSON.stringify({ operation: "hydrated_artifact_payload", schema_version: 1,
          handle: this.hydrate(task.request, Uint8Array.from(task.payload)) });
      }
      requireCondition(task.operation === "release_hydrated_artifact_payload" &&
        task.handle.owner_controller === this.controller_id, "Unsupported portable bridge operation");
      const entry = this.models.get(task.handle.handle);
      requireCondition(entry, "Unknown hydrated Methods handle");
      entry.model.dispose();
      this.models.delete(task.handle.handle);
      return JSON.stringify({ operation: "released_hydrated_artifact_payload", schema_version: 1 });
    }
    const node = task.node_plan;
    requireCondition(node.kind === "model" && node.controller_id === this.controller_id &&
      node.controller_version === this.controller_version, "Methods controller identity or kind mismatch");
    requireCondition(["FIT_CV", "REFIT", "PREDICT"].includes(task.phase), "Unsupported Methods phase");
    requireCondition(Object.keys(task.data_view_receipts ?? {}).length === 0,
      "Generated views require a consumption-attesting controller");
    requireCondition(!(task.required_loss_attestations ?? []).length &&
      !task.residual_targets, "Custom losses and residual targets require a specialized controller");
    requireCondition(!task.fit_influence ||
      (task.fit_influence.mechanism === "uniform_rows" && !(task.fit_influence.row_weights ?? []).length),
    "This controller requires uniform row influence");
    const meta = Object.keys(task.prediction_inputs ?? {}).length > 0;
    requireCondition(!(task.phase === "FIT_CV" &&
      Object.keys(task.prediction_inputs ?? {}).some(key => key.endsWith(":test"))),
    "Additional CV test streams require a specialized controller");
    const fitting = task.phase !== "PREDICT";
    let model, kept = false;
    let artifacts = [], artifactHandles = {};
    try {
      if (fitting) {
        if (task.phase === "REFIT") this._hash(new Uint8Array());
        const train = meta ? this._predictions(task, false) :
          this._features(task, task.phase === "FIT_CV" ? "fold_train" : "full_train");
        const valid = task.phase === "FIT_CV" ?
          (meta ? this._predictions(task, true) : this._features(task, "fold_validation")) :
          meta && Object.keys(task.prediction_inputs).some(key => key.endsWith(":refit")) ?
            this._predictions(task, true) : train;
        if (task.phase === "FIT_CV") requireCondition(
          train.sample_ids.every(id => !valid.sample_ids.includes(id)), "Fit and validation sample IDs overlap");
        const targets = this._targets(train.sample_ids, task);
        const steps = recipe(node, this.operators[node.node_id]);
        model = this.methods.RolePipeline.fromSteps(steps);
        model.fit(train.matrix, targets, { featureNames: train.feature_names });
        if (task.phase === "REFIT") {
          const payload = new TextEncoder().encode(JSON.stringify({
            ...(this.controller_version === N4M_PIPELINE_STEPS_CONTROLLER_VERSION ? {
              schema: "dagml.methods.regression.v2", controller_version: this.controller_version,
              recipe_profile: N4M_PIPELINE_STEPS_PROFILE,
            } : { schema: "dagml.methods.regression.v1" }), node_id: node.node_id,
            params_fingerprint: node.params_fingerprint, target_names: this.target_names,
            steps, feature_names: train.feature_names,
            states: model.exportStates().map(state => Array.from(state.n4me)),
          }));
          const artifact_id = ["artifact:methods", task.run_id, node.node_id, task.variant_id ?? "base", "refit"].join(":");
          requireCondition(!this.artifacts.has(artifact_id), "Duplicate Methods REFIT artifact");
          const contentFingerprint = this._hash(payload);
          artifacts = [{ id: artifact_id, kind: "methods_role_pipeline", controller_id: controller_id,
            backend: "raw", uri: "artifacts/" + contentFingerprint + ".json",
            content_fingerprint: contentFingerprint, size_bytes: payload.length,
            plugin: "dagml.methods.wasm.regression", plugin_version: this.controller_version }];
          // Prediction/export must succeed before publishing a retained model.
          const result = JSON.parse(this._result(task, valid, model, artifacts, {}));
          const handle = this._handle({ model, node_id: node.node_id, paramsFingerprint: node.params_fingerprint,
            artifact_id, contentFingerprint: artifacts[0].content_fingerprint,
            steps: structuredClone(steps), feature_names: [...train.feature_names] });
          artifactHandles[artifact_id] = handle;
          result.artifact_handles = artifactHandles;
          this.artifacts.set(artifact_id, { payload, handle });
          kept = true;
          return JSON.stringify(result);
        }
        return this._result(task, valid, model, artifacts, artifactHandles);
      }
      const inputs = Object.entries(task.artifact_inputs ?? {});
      requireCondition(inputs.length === 1, "PREDICT requires one attested model artifact");
      const [key, input] = inputs[0];
      const handle = task.input_handles?.[key];
      requireCondition(handle?.owner_controller === controller_id && handle.kind === "model",
        "PREDICT model handle has another owner or kind");
      const entry = this.models.get(handle.handle);
      requireCondition(entry && entry.node_id === node.node_id &&
        entry.paramsFingerprint === node.params_fingerprint &&
        input.params_fingerprint === node.params_fingerprint &&
        input.artifact?.id === entry.artifact_id &&
        input.artifact?.content_fingerprint === entry.contentFingerprint,
      "PREDICT model binding mismatch");
      model = entry.model;
      kept = true;
      sameRecipe(entry.steps, recipe(node, this.operators[node.node_id]));
      const features = meta ? this._predictions(task, true) : this._features(task, "predict");
      requireCondition(entry.feature_names.length === features.feature_names.length &&
        entry.feature_names.every((name, index) => name === features.feature_names[index]),
      "Portable Methods feature order disagrees with the current resolved inputs");
      return this._result(task, features, model, [], {});
    } finally {
      if (model && !kept) model.dispose();
    }
  }

  _result(task, features, model, artifacts, artifactHandles) {
    const predicted = matrix(model.predict(features.matrix, features.feature_names), features.sample_ids, "Predictions");
    requireCondition(predicted.cols === this.target_names.length, "Prediction width disagrees with targets");
    const rows = data => Array.from({ length: data.rows }, (_, row) =>
      Array.from(data.data.subarray(row * data.cols, (row + 1) * data.cols)));
    const node = task.node_plan;
    const targets = task.phase === "FIT_CV" ? [{
      level: "sample", unit_ids: features.sample_ids.map(id => ({ level: "sample", id })),
      values: rows(this._targets(features.sample_ids, task)), target_names: this.target_names,
    }] : [];
    return JSON.stringify({
      node_id: node.node_id, outputs: {},
      predictions: [{ producer_node: node.node_id,
        partition: task.phase === "FIT_CV" ? "validation" : "final",
        fold_id: task.fold_id, sample_ids: features.sample_ids,
        values: rows(predicted), target_names: this.target_names }],
      regression_targets: targets, artifacts, artifact_handles: artifactHandles,
      lineage: {
        record_id: this._lineageId(task),
        run_id: task.run_id, node_id: node.node_id, phase: task.phase,
        controller_id: this.controller_id, controller_version: this.controller_version,
        variant_id: task.variant_id, fold_id: task.fold_id, branch_path: task.branch_path,
        input_lineage: [], artifact_refs: artifacts, params_fingerprint: node.params_fingerprint,
        data_model_shape_fingerprint: null, aggregation_policy_fingerprint: null,
        seed: null, unsafe_flags: [], metrics: {}, loss_attestations: [], early_stopping_records: [],
      },
    });
  }

  close() {
    if (this.closed) return;
    for (const { model } of this.models.values()) model.dispose();
    this.models.clear();
    this.artifacts.clear();
    this.closed = true;
  }
}

/** Fit the selected base recipes and the meta recipe on DAG-ML's OOF design. */
export function refit_methods_nested_stack({ methods, request, selection, resolve_training_features, meta_steps,
  response_names = [request.target_name] }) {
  const { features, targets } = selection.calibration;
  const sample_ids = ids(features.sample_ids, "Calibration");
  sameIds(sample_ids, request.outer_folds.sample_ids, "Calibration partition");
  ids(response_names, "Responses");
  requireCondition(targets.level === "sample" && targets.unit_ids.every(unit => unit.level === "sample") &&
    targets.target_names.length === response_names.length && targets.target_names.every((name, i) => name === response_names[i]) &&
    (targets.validity_masks == null || targets.validity_masks.every(row => row.every(Boolean))),
  "Nested stack refit requires complete declared responses");
  sameIds(targets.unit_ids.map(unit => unit.id), sample_ids, "Calibration targets");
  const stackRows = (rows, cols) => matrix({
    data: Float64Array.from(rows.flat()), rows: rows.length, cols,
  }, sample_ids, "Calibration");
  const y = stackRows(targets.values, response_names.length);
  const x = stackRows(features.values, features.columns.length);
  const branches = new Map(request.branches.map(branch => [branch.target_node, branch]));
  const byColumn = new Map([...branches.keys()].flatMap(id => response_names.map((name, index) =>
    [`${id}__${name}`, { id, index }])));
  requireCondition(branches.size === request.branches.length && x.cols === byColumn.size &&
    new Set(features.columns).size === byColumn.size && features.columns.every(column => byColumn.has(column)),
  "Calibration columns must identify every branch response exactly once");
  const models = new Map();
  const featureAxes = new Map();
  let meta;
  let closed = false;
  const close = () => {
    if (closed) return;
    closed = true;
    meta?.dispose();
    for (const model of models.values()) model.dispose();
    models.clear();
  };
  try {
    for (const [id, branch] of branches) {
      requireCondition(branch.graph.nodes.length === 1 && (branch.graph.edges?.length ?? 0) === 0,
        "Nested stack refit requires one Methods role pipeline node per branch");
      const node = branch.graph.nodes[0];
      const winner = selection.branches[id].full_fit.decision.selected_candidate_id;
      const picked = branch.candidates.find(candidate => candidate.candidate_id === winner);
      requireCondition(node.id === id && picked, "Selected stack branch must name a declared node and candidate");
      const rows = resolve_training_features({ node_id: id, sample_ids: [...sample_ids] });
      sameIds(rows.sample_ids, sample_ids, "Base calibration");
      const model = methods.RolePipeline.fromSteps(recipe({ params: { ...node.params, ...picked.params } }, node.operator));
      models.set(id, model);
      model.fit(matrix(rows.matrix, sample_ids, "Base calibration"), y, { featureNames: rows.feature_names });
      featureAxes.set(id, rows.feature_names ? [...rows.feature_names] : null);
    }
    meta = methods.RolePipeline.fromSteps(meta_steps);
    meta.fit(x, y);
    function predict_base(query_ids, resolve_features) {
      requireCondition(!closed, "Nested stack refit is closed");
      const sample_ids = ids(query_ids, "Nested stack query");
      const predictions = new Map();
      for (const [node_id, model] of models) {
        const rows = resolve_features({ node_id, sample_ids: [...sample_ids] });
        sameIds(rows.sample_ids, sample_ids, "Base query");
        const output = matrix(model.predict(matrix(rows.matrix, sample_ids, "Base query"), rows.feature_names),
          sample_ids, "Base prediction");
        requireCondition(output.cols === response_names.length, "Stack branch width differs from the declared responses");
        predictions.set(node_id, output.data);
      }
      const columns = features.columns.map(column => byColumn.get(column));
      const data = Float64Array.from({ length: sample_ids.length * columns.length }, (_, index) => {
        const column = columns[index % columns.length];
        return predictions.get(column.id)[Math.floor(index / columns.length) * response_names.length + column.index];
      });
      return { data, rows: sample_ids.length, cols: columns.length };
    }
    return {
      predict_base,
      predict(query_ids, resolve_features) {
        return matrix(meta.predict(predict_base(query_ids, resolve_features)), query_ids, "Stack prediction");
      },
      export_affine() {
        requireCondition(!closed, "Nested stack refit is closed");
        requireCondition(methods.LinearStackCompress, "Methods native stack compression is required");
        const axes = [...featureAxes.values()];
        requireCondition(axes.every(axis => JSON.stringify(axis) === JSON.stringify(axes[0])),
          "Affine stack export requires the same raw feature axis for every branch");
        const columnOrder = features.columns.map(column => byColumn.get(column).id);
        requireCondition(response_names.length === 1, "Affine stack export requires one target");
        const base = columnOrder.map(id => models.get(id).inputAffineCoefficients());
        const width = base[0].nFeaturesIn;
        requireCondition(base.every(model => model.nFeaturesIn === width && model.coefficients.cols === 1),
          "Affine stack export requires a common raw feature width and one target");
        const head = meta.inputAffineCoefficients();
        requireCondition(head.nFeaturesIn === base.length && head.coefficients.cols === 1,
          "Affine stack meta coefficients disagree with the declared branches");
        const compressor = new methods.LinearStackCompress({
          base_intercepts: base.map(model => model.intercept[0]),
          meta_weights: Array.from(head.coefficients.data),
          meta_intercept: Array.from(head.intercept),
        });
        return compressor.run({
          data: Float64Array.from({ length: width * base.length }, (_, index) =>
            base[index % base.length].coefficients.data[Math.floor(index / base.length)]),
          rows: width, cols: base.length,
        });
      },
      close,
    };
  } catch (error) {
    close();
    throw error;
  }
}

/** Derive the default ordered Ridge strengths for one exact training matrix. */
export function prepare_linear_ridge_candidates(methods, matrix) {
  requireCondition(methods.LinearRidgeGrid, "Methods native Ridge grid preparation is required");
  const { alphas } = new methods.LinearRidgeGrid().run(matrix);
  return Array.from(alphas.data, (alpha, index) => ({
    candidate_id: `alpha:${String(index).padStart(3, "0")}`, params: { alpha },
  }));
}

function linearRidgeParameter(methods, branch) {
  requireCondition(branch.graph.nodes.length === 1 && (branch.graph.edges?.length ?? 0) === 0,
    "Linear Ridge grid needs one Methods role pipeline node per branch");
  const node = branch.graph.nodes[0];
  const operator = typeof node.operator === "string" ? { type: node.operator } : node.operator;
  const final = recipe(node, operator).at(-1);
  const method = (final.class ?? final.methodId).replace(/^n4m:/, "");
  if (method === "aom_pop.aom_chain_fixed_fit") {
    const declared = methods.manifest().methods.find(item => item.method_id === method).params.find(item => item.name === "head");
    if ((final.params.head ?? declared.default) === "ridge") return "param";
  }
  requireCondition(method === "models.regularized.ridge", "Linear Ridge grid requires a Ridge estimator");
  return "alpha";
}

/** Lower the default Linear Ridge Stack policy for one shared raw feature source. */
export function prepare_linear_ridge_stack_request({ methods, dag_ml, request, resolve_raw_features, inner_splits = 3 }) {
  requireCondition(!request.scope_overrides || Object.keys(request.scope_overrides).length === 0,
    "Linear Ridge default lowering owns the ordered inner search scopes");
  const lowered = structuredClone(request);
  const outer = lowered.outer_folds;
  const scopes = JSON.parse(dag_ml.contiguous_stack_training_scopes_json(JSON.stringify(outer), inner_splits));
  const candidates = sample_ids => {
    const rows = resolve_raw_features({ sample_ids: [...sample_ids] });
    sameIds(rows.sample_ids, sample_ids, "Raw Ridge grid features");
    return prepare_linear_ridge_candidates(methods, matrix(rows.matrix, sample_ids, "Raw Ridge grid features"));
  };
  const parameters = new Map(lowered.branches.map(branch => [branch.target_node, linearRidgeParameter(methods, branch)]));
  const forBranch = (grid, node) => grid.map(candidate => ({
    candidate_id: candidate.candidate_id, params: { [parameters.get(node)]: candidate.params.alpha },
  }));
  const full = candidates(outer.sample_ids);
  for (const branch of lowered.branches) branch.candidates = forBranch(full, branch.target_node);
  lowered.scope_overrides = Object.fromEntries(Object.entries(scopes).map(([id, folds]) => {
    const grid = candidates(folds.inner_fold_set.sample_ids);
    return [id, { folds, candidates: Object.fromEntries(lowered.branches.map(branch => [branch.target_node, forBranch(grid, branch.target_node)])) }];
  }));
  return lowered;
}
