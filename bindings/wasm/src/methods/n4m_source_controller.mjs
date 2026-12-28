/** Native Methods source composition. DAG owns every fold and OOF admission. */
import { N4mWasmRegressionController } from './n4m_controller.mjs';
import { strictJson } from './n4m_multimodal_controller.mjs';

export const N4M_SOURCE_PROFILE = 'source_composition.v1';
export const N4M_SOURCE_CONTROLLER_VERSION = '1.0.0';
export const N4M_SOURCE_RECIPE_PARAM = 'source_composition_v1';
const SCHEMA = 'dagml.methods.source_composition.v1';
const require = (condition, message) => { if (!condition) throw new Error(message); };
const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const canonical = value => Array.isArray(value) ? value.map(canonical) : object(value) ?
  Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])])) : value;
const same = (a, b) => JSON.stringify(canonical(a)) === JSON.stringify(canonical(b));
const ids = (value, label) => {
  require(Array.isArray(value) && value.length > 0 && value.every(id => typeof id === 'string' && id.length > 0) &&
    new Set(value).size === value.length, `${label} requires unique nonempty identities`);
  return value;
};
const matrix = (value, samples) => {
  const rows = typeof samples === 'number' ? samples : samples.length;
  require(value && value.data instanceof Float64Array && Number.isSafeInteger(value.cols) && value.cols > 0 &&
    value.rows === rows && value.data.length === value.rows * value.cols && value.data.every(Number.isFinite),
  'Source composition requires a complete finite Float64 matrix');
  return value;
};
const steps = value => {
  require(Array.isArray(value) && value.every(step => object(step) && typeof step.methodId === 'string' &&
    step.methodId.length > 0 && object(step.params ?? {}) && Object.keys(step).every(key => ['methodId', 'params'].includes(key))),
  'Native source steps require explicit methodId/params');
  return value;
};
const stateBytes = value => {
  require(Array.isArray(value) && value.length > 0 && value.every(byte => Number.isInteger(byte) && byte >= 0 && byte <= 255),
    'Fitted source state requires exact native bytes');
  return Uint8Array.from(value);
};

function operatorRecipe(operator) {
  require(object(operator) && operator.type === 'N4mSourcePipeline' && Array.isArray(operator.source_ops) &&
    object(operator.source_schemas) && typeof operator.hybrid === 'boolean' && steps(operator.steps).length > 0 &&
    Object.keys(operator).every(key => ['type', 'source_ops', 'source_schemas', 'steps', 'hybrid'].includes(key)),
  'An explicit source-composition recipe is required');
  const order = operator.source_ops.map(source => source.source_id);
  if (order.length) ids(order, 'Source order');
  require(same([...Object.keys(operator.source_schemas)].sort(), [...order].sort()), 'Source schema inventory differs');
  for (const source of operator.source_ops) {
    require(object(source) && Object.keys(source).every(key => ['source_id', 'steps'].includes(key)), 'Invalid source operation');
    steps(source.steps);
    const schema = operator.source_schemas[source.source_id];
    require(object(schema) && typeof schema.representation === 'string' && Array.isArray(schema.input_shape) &&
      schema.input_shape.length > 0 && schema.input_shape.every(width => Number.isSafeInteger(width) && width > 0) &&
      typeof schema.identity === 'string' && schema.identity.length > 0 && Array.isArray(schema.feature_names) &&
      schema.feature_names.length === schema.input_shape.reduce((n, width) => n * width, 1), 'Invalid source layout contract');
    ids(schema.feature_names, 'Source feature names');
  }
  require(!operator.hybrid || order.length > 0, 'Hybrid requires explicitly selected source operations');
  return structuredClone(operator);
}

function refuseContinuousSupervision(declaration, role) {
  require(declaration.inputs?.y !== 'required',
    `Classification refuses ${role} method ${declaration.method_id} because it requires a continuous y; class ids are not a response`);
}

// One probability row per sample, ordered by the declared vocabulary. Rows are
// never padded, reordered or renormalized here.
const PROBABILITY_TOLERANCE = 1e-8;
function requireDistributions(rows, width, label) {
  require(rows.every(row => row.length === width && row.every(value => Number.isFinite(value) && value >= 0 && value <= 1) &&
    Math.abs(row.reduce((sum, value) => sum + value, 0) - 1) <= PROBABILITY_TOLERANCE),
  `${label} must be finite class-probability distributions over the ${width} declared classes`);
}

function classVocabulary(labels) {
  require(Array.isArray(labels) && labels.length >= 2 && labels.every(label => typeof label === 'string' && label.length > 0) &&
    new Set(labels).size === labels.length, 'Classification requires an ordered vocabulary of at least two unique nonempty class labels');
  return [...labels];
}

function join(blocks) {
  require(blocks.length > 0, 'No raw or prediction features supplied');
  const sample_ids = ids(blocks[0].sample_ids, 'Joined rows');
  let width = 0;
  for (const block of blocks) {
    require(same(sample_ids, block.sample_ids), 'Raw and OOF identities differ');
    width += matrix(block.matrix, sample_ids).cols;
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
  ids(feature_names, 'Joined feature names');
  return { sample_ids, matrix: { data, rows: sample_ids.length, cols: width }, feature_names,
    blocks: blocks.map(block => block.matrix.cols) };
}

// RolePipeline deliberately requires a terminal predictor. A source chain is
// instead an ordered composition of generic native transform estimators; every
// step owns its parameters, fitted state and numerical operation in Methods.
class NativeSourceChain {
  constructor(methods, declarations) {
    this.methods = methods;
    this.declarations = declarations;
    this.estimators = [];
  }

  /** `labels` (class ids) is non-null only in classification mode. */
  fit(X, y, manifest, labels = null) {
    let current = X;
    for (const step of this.declarations) {
      const declaration = manifest.get(step.methodId);
      require(declaration, `Method ${step.methodId} is absent from the loaded native manifest`);
      // Class ids are not a continuous response: a y-supervised transform is refused.
      if (labels !== null) refuseContinuousSupervision(declaration, 'source');
      const Estimator = this.methods.methodClass(step.methodId);
      const estimator = new Estimator();
      require(estimator instanceof this.methods.NativeEstimator && typeof estimator.transform === 'function',
        `Source method ${step.methodId} requires a native transform role`);
      this.estimators.push(estimator);
      estimator.params = structuredClone(step.params ?? {});
      // Route targets per step, never to target-independent preprocessing.
      // Classification routes class ids only to a step that declares labels.
      estimator.fit(current, labels !== null ? (declaration.inputs?.labels === 'required' ? labels : undefined) :
        declaration.inputs?.y === 'required' ? y : undefined);
      current = estimator.transform(current);
      matrix(current, X.rows);
    }
  }

  transform(X) {
    return this.estimators.reduce((current, estimator) => {
      const transformed = estimator.transform(current);
      return matrix(transformed, X.rows);
    }, X);
  }

  exportStates() { return this.estimators.map(estimator => ({ n4me: estimator.toN4me() })); }
  dispose() { this.estimators.forEach(estimator => estimator.dispose()); this.estimators = []; }

  static fromStates(methods, declarations, states) {
    const chain = new NativeSourceChain(methods, declarations);
    try {
      states.forEach((state, index) => {
        const estimator = methods.NativeEstimator.fromN4me(state);
        chain.estimators.push(estimator);
        require(estimator.methodId === declarations[index].methodId && typeof estimator.transform === 'function',
          'Saved source state does not match its declared native transform method');
      });
      return chain;
    } catch (error) { chain.dispose(); throw error; }
  }
}

/** Separate artifact profile: source chains + ordered blocks + native head. */
export class N4mWasmSourceController extends N4mWasmRegressionController {
  constructor({ methods, operators, resolve_source, resolve_targets, target_names = ['y'], digest,
    controller_id = 'controller:methods.wasm.sources', on_task = null, task = 'regression', class_labels = null }) {
    require(typeof resolve_source === 'function' && typeof methods.manifest === 'function', 'Methods manifest and source resolver required');
    require(task === 'regression' || task === 'classification', 'Source composition task must be regression or classification');
    require(task === 'classification' || class_labels === null, 'Class labels are declared only in classification mode');
    const recipes = Object.fromEntries(Object.entries(operators).map(([id, operator]) => [id, operatorRecipe(operator)]));
    super({ methods, operators: recipes, resolve_features: () => { throw new Error('Use the declared source resolver'); },
      resolve_targets, target_names, digest, controller_id, controller_version: N4M_SOURCE_CONTROLLER_VERSION });
    this.resolve_source = resolve_source;
    this.methodManifest = new Map(methods.manifest().methods.map(method => [method.method_id, method]));
    this.on_task = on_task;
    this.audit = [];
    this.task = task;
    if (task === 'classification') {
      // Class ids are the 0..k-1 positions of this declared vocabulary.
      this.class_labels = classVocabulary(class_labels);
      this.classIds = this.class_labels.map((_, id) => id);
      require(this.target_names.length === 1, 'Classification requires exactly one categorical target');
    }
    for (const recipe of Object.values(recipes)) {
      this._headRole(recipe.steps);
      if (this.classification) for (const step of recipe.source_ops.flatMap(source => source.steps)) {
        const declaration = this.methodManifest.get(step.methodId);
        require(declaration, `Method ${step.methodId} is absent from the loaded native manifest`);
        refuseContinuousSupervision(declaration, 'source');
      }
    }
    this.callback = this.invoke.bind(this);
  }

  get classification() { return this.task === 'classification'; }

  /** Refuse a head whose terminal role disagrees with the declared task. */
  _headRole(headSteps) {
    const terminal = this.methodManifest.get(headSteps.at(-1).methodId);
    if (!this.classification) {
      require(!terminal || !(terminal.roles?.includes('classifier') && !terminal.roles?.includes('regressor')),
        `Regression refuses classifier head ${headSteps.at(-1).methodId}; declare task: 'classification'`);
      return null;
    }
    require(terminal && Array.isArray(terminal.roles) && terminal.roles.includes('classifier'),
      `Classification requires a native classifier head; ${headSteps.at(-1).methodId} is not one`);
    for (const step of headSteps.slice(0, -1)) {
      const declaration = this.methodManifest.get(step.methodId);
      require(declaration, `Method ${step.methodId} is absent from the loaded native manifest`);
      refuseContinuousSupervision(declaration, 'head');
    }
    // Only a head with a native predict_proba emits the probability port.
    return { probabilities: (terminal.capabilities ?? []).includes('predict_proba') };
  }

  _targets(sample_ids, task) {
    const resolved = super._targets(sample_ids, task);
    if (this.classification) require(resolved.data.every(value => Number.isInteger(value) && value >= 0 && value < this.classIds.length),
      'Classification targets must be class ids of the declared vocabulary');
    return resolved;
  }

  /** Classification meta-models consume only signed probability rows, never labels. */
  _predictions(task, outer) {
    if (this.classification) for (const [key, input] of Object.entries(task.prediction_inputs ?? {})) {
      require(input.source_port === 'probabilities' && input.prediction_width === this.classIds.length,
        `Classification meta-model refuses prediction input ${key}: only ${this.classIds.length}-class probabilities are admitted, never labels`);
      require(Array.isArray(input.values), 'Native prediction inputs require rows');
      requireDistributions(input.values, this.classIds.length, `Prediction input ${key}`);
    }
    return super._predictions(task, outer);
  }

  manifest(dag_ml) {
    const names = ['x', 'x_original'];
    return JSON.parse(dag_ml.derive_controller_manifest_json(JSON.stringify({
      controller_id: this.controller_id, controller_version: this.controller_version,
      operator_kind: 'model', added_capabilities: ['consumes_oof_predictions'], rng_policy: 'uses_core_seed',
      input_ports: names.map(name => ({ name, kind: 'data', representation: 'tabular_numeric',
        cardinality: 'optional', description: 'Explicit native source-matrix binding' })),
      data_requirements: { schema_version: 1, metadata: {},
        default_fusion: { mode: 'dict_by_source', alignment: 'sample_id', adapter_id: null, params: {} },
        ports: names.map(name => ({ name, accepted_representations: ['tabular_numeric'],
          accepted_types: ['table'], rank: 2, multi_source: true, optional: true, metadata: {} })) },
    })));
  }

  _recipe(task) {
    const recipe = operatorRecipe(this.operators[task.node_plan.node_id]);
    require(object(task.node_plan.params) && Object.keys(task.node_plan.params).length === 1 &&
      same(task.node_plan.params[N4M_SOURCE_RECIPE_PARAM], recipe),
    'Source composition requires its complete immutable recipe in source_composition_v1 node parameters');
    return recipe;
  }

  _raw(task, recipe, partition, requested) {
    return recipe.source_ops.map(source => {
      const available = Object.values(task.data_views ?? {}).filter(view => view.partition === partition &&
        (view.source_ids ?? []).includes(source.source_id));
      require(available.length > 0, `No native ${partition} view admits source ${source.source_id}`);
      const allowed = new Set(available.flatMap(view => view.sample_ids ?? []));
      const sample_ids = requested ?? available[0].sample_ids;
      ids(sample_ids, 'Native source cohort');
      require(sample_ids.every(id => allowed.has(id)), 'A source resolver request exceeds its native fit/predict scope');
      const result = this.resolve_source({ source_id: source.source_id, sample_ids: [...sample_ids], task: structuredClone(task) });
      require(result && typeof result.then !== 'function' && same(result.sample_ids, sample_ids), 'Source resolver must preserve native ordered identities');
      matrix(result.matrix, sample_ids);
      const schema = recipe.source_schemas[source.source_id];
      require(result.matrix.cols === schema.feature_names.length && same(result.feature_names, schema.feature_names),
        'Resolved source shape/feature names disagree with the declared recipe');
      return { sample_ids: [...sample_ids], matrix: result.matrix, feature_names: [...result.feature_names], source_id: source.source_id };
    });
  }

  _cohort(task, recipe, outer) {
    const meta = Object.keys(task.prediction_inputs ?? {}).length > 0;
    const prediction = meta ? this._predictions(task, outer) : null;
    require(meta || !recipe.hybrid, 'Hybrid source composition requires native OOF prediction inputs');
    const refitInputs = Object.entries(task.prediction_inputs ?? {}).filter(([key]) => key.endsWith(':refit'));
    const refitPredict = task.phase === 'REFIT' && outer && prediction !== null &&
      refitInputs.some(([, input]) => input.partition === 'test');
    const partition = task.phase === 'FIT_CV' ? (outer ? 'fold_validation' : 'fold_train') :
      task.phase === 'REFIT' && !refitPredict ? 'full_train' : 'predict';
    const raw = recipe.source_ops.length ? this._raw(task, recipe, partition, prediction?.sample_ids) : [];
    require(!meta || recipe.hybrid || raw.length === 0, 'Prediction-only meta-model must not silently discard raw features');
    require(raw.length > 0 || prediction, 'Source composition needs data or OOF features');
    return { raw, prediction, sample_ids: prediction?.sample_ids ?? raw[0].sample_ids, refitPredict };
  }

  _encoded(cohort, recipe, chains) {
    const blocks = cohort.raw.map((block, index) => {
      const chain = chains[index];
      const transformed = chain ? chain.transform(block.matrix, block.feature_names) : block.matrix;
      matrix(transformed, block.sample_ids);
      const names = transformed.cols === block.feature_names.length ? block.feature_names :
        Array.from({ length: transformed.cols }, (_, column) => `component:${column}`);
      return { ...block, matrix: transformed, feature_names: names.map(name => `source:${block.source_id}/${name}`) };
    });
    if (cohort.prediction) blocks.push({ ...cohort.prediction,
      feature_names: cohort.prediction.feature_names.map(name => `prediction:${name}`) });
    return join(blocks);
  }

  _fit(task, recipe, train, seed) {
    const chains = [];
    let head;
    try {
      const y = this._targets(train.sample_ids, task);
      const labels = this.classification ? Array.from(y.data) : null;
      for (let index = 0; index < recipe.source_ops.length; index++) {
        const source = recipe.source_ops[index], block = train.raw[index];
        if (!source.steps.length) { chains.push(null); continue; }
        const chain = new NativeSourceChain(this.methods, source.steps);
        chains.push(chain);
        chain.fit(block.matrix, y, this.methodManifest, labels);
      }
      const features = this._encoded(train, recipe, chains);
      const effectiveSteps = structuredClone(recipe.steps);
      for (const step of effectiveSteps) if (step.methodId === 'models.neural.multibranch_regressor') {
        require(seed !== null, 'Learned branches require an exact native task seed');
        step.params = { ...step.params, seed: BigInt.asIntN(64, BigInt(seed)).toString() };
        require(Array.isArray(step.params.branch_shapes) && step.params.branch_shapes.length === features.blocks.length * 3,
          'Native multibranch shapes require three integer dimensions per block');
        const shapes = features.blocks.map((_, index) => step.params.branch_shapes.slice(index * 3, index * 3 + 3));
        require(shapes.length === features.blocks.length && shapes.every((shape, index) =>
          shape.every(width => Number.isSafeInteger(width) && width > 0) &&
          shape.reduce((n, width) => n * width, 1) === features.blocks[index]), 'CNN shapes disagree with post-transform block widths');
      }
      head = this.methods.RolePipeline.fromSteps(effectiveSteps);
      const acceptsBlocks = effectiveSteps.some(step => {
        const declaration = this.methodManifest.get(step.methodId);
        require(declaration, `Method ${step.methodId} is absent from the loaded native manifest`);
        return declaration.inputs?.blocks === 'required' || declaration.inputs?.blocks === 'optional';
      });
      head.fit(features.matrix, labels ?? y, { featureNames: features.feature_names, ...(acceptsBlocks ? { blocks: features.blocks } : {}) });
      if (labels !== null) this._requireVocabulary(head, `fit scope ${task.phase}/${task.fold_id ?? 'full'}`);
      this.audit.push({ node_id: task.node_plan.node_id, phase: task.phase, fold_id: task.fold_id,
        sample_ids: [...train.sample_ids], source_ids: recipe.source_ops.map(source => source.source_id),
        blockWidths: [...features.blocks], feature_names: [...features.feature_names], seed });
      return { model: head, chains, recipe, effectiveSteps, feature_names: features.feature_names, blockWidths: features.blocks };
    } catch (error) {
      head?.dispose(); chains.forEach(chain => chain?.dispose()); throw error;
    }
  }

  _dispose(entry) { entry.model.dispose(); entry.chains.forEach(chain => chain?.dispose()); }

  /** Never pad or reorder: every fitted head must know exactly the declared class ids. */
  _requireVocabulary(head, scope) {
    const classes = Array.from(head.classes());
    require(same(classes, this.classIds), `Classifier ${scope} knows classes ${JSON.stringify(classes)}, not the declared ` +
      `vocabulary ids ${JSON.stringify(this.classIds)}; a fit scope lacks a class or the vocabulary is wrong`);
  }

  _result(task, features, model, artifacts, artifactHandles) {
    if (!this.classification) return super._result(task, features, model, artifacts, artifactHandles);
    const node = task.node_plan, k = this.classIds.length;
    const recipe = operatorRecipe(this.operators[node.node_id]), head = this._headRole(recipe.steps);
    const labels = Array.from(model.predictLabels(features.matrix, features.feature_names));
    require(labels.length === features.sample_ids.length && labels.every(label => Number.isInteger(label) && label >= 0 && label < k),
      'Native class predictions must be declared class ids');
    const block = (port, values, target_names) => ({ producer_node: node.node_id, producer_port: port,
      partition: task.phase === 'FIT_CV' ? 'validation' : 'final', fold_id: task.fold_id,
      sample_ids: features.sample_ids, values, target_names: target_names });
    const predictions = [block('oof', labels.map(label => [label]), this.target_names)];
    if (head.probabilities) {
      const proba = model.predictProba(features.matrix, features.feature_names);
      matrix(proba, features.sample_ids);
      require(proba.cols === k, 'Native class probabilities disagree with the declared vocabulary width');
      const rows = Array.from({ length: proba.rows }, (_, row) => Array.from(proba.data.subarray(row * k, (row + 1) * k)));
      requireDistributions(rows, k, 'Native class probabilities');
      // Column j is class id j; names follow the class_probability output contract.
      predictions.push(block('probabilities', rows, this.class_labels.map(label => `${this.target_names[0]}:${label}`)));
    }
    const targets = task.phase === 'FIT_CV' ? [{ level: 'sample', unit_ids: features.sample_ids.map(id => ({ level: 'sample', id })),
      values: Array.from(this._targets(features.sample_ids, task).data, id => [id]), target_names: this.target_names }] : [];
    return JSON.stringify({ node_id: node.node_id, outputs: {}, predictions, regression_targets: targets, artifacts,
      artifact_handles: artifactHandles, lineage: {
        record_id: ['lineage:methods-wasm', task.run_id, node.node_id, task.phase, task.variant_id ?? 'base', task.fold_id ?? 'full'].join(':'),
        run_id: task.run_id, node_id: node.node_id, phase: task.phase, controller_id: this.controller_id,
        controller_version: this.controller_version, variant_id: task.variant_id, fold_id: task.fold_id, branch_path: task.branch_path,
        input_lineage: [], artifact_refs: artifacts, params_fingerprint: node.params_fingerprint, data_model_shape_fingerprint: null,
        aggregation_policy_fingerprint: null, seed: null, unsafe_flags: [], metrics: {}, loss_attestations: [], early_stopping_records: [],
      } });
  }

  hydrate(request, payload) {
    require(!this.closed && request.controller_id === this.controller_id && payload instanceof Uint8Array &&
      this._hash(payload) === request.artifact.content_fingerprint, 'Invalid source-composition payload owner or hash');
    const saved = strictJson(new TextDecoder('utf-8', { fatal: true }).decode(payload));
    require(saved.schema === SCHEMA && saved.profile === N4M_SOURCE_PROFILE &&
      saved.controller_version === this.controller_version && saved.node_id === request.node_id &&
      saved.params_fingerprint === request.params_fingerprint && same(saved.target_names, this.target_names),
    'Source-composition payload belongs to another profile/node/target');
    // Classification fields exist only in classification payloads and bind the vocabulary.
    require(this.classification ? saved.task === 'classification' && same(saved.class_labels, this.class_labels) :
      !Object.hasOwn(saved, 'task') && !Object.hasOwn(saved, 'class_labels'),
    'Source-composition payload task or class vocabulary differs from this controller');
    const recipe = operatorRecipe(saved.recipe);
    require(same(recipe, operatorRecipe(this.operators[request.node_id])),
      'Saved source operations, schemas or head parameters differ from the declared operator');
    ids(saved.feature_names, 'Fitted feature names');
    require(Array.isArray(saved.block_widths) && saved.block_widths.length === recipe.source_ops.length + (saved.prediction_width ? 1 : 0) &&
      saved.block_widths.every(width => Number.isSafeInteger(width) && width > 0) &&
      saved.block_widths.reduce((n, width) => n + width, 0) === saved.feature_names.length &&
      Array.isArray(saved.source_states) && saved.source_states.length === recipe.source_ops.length,
    'Incomplete fitted source/block inventory');
    const chains = [];
    let head;
    try {
      recipe.source_ops.forEach((source, index) => {
        const states = saved.source_states[index];
        require(Array.isArray(states) && states.length === source.steps.length, 'Source chain/state count differs');
        chains.push(source.steps.length ? NativeSourceChain.fromStates(this.methods, source.steps, states.map(stateBytes)) : null);
      });
      require(Array.isArray(saved.head_states) && saved.head_states.length === saved.effective_steps.length, 'Head state/step inventory differs');
      steps(saved.effective_steps);
      const expected = structuredClone(recipe.steps);
      for (const step of expected) if (step.methodId === 'models.neural.multibranch_regressor')
        step.params.seed = BigInt.asIntN(64, BigInt(saved.execution_seed)).toString();
      require(same(expected, saved.effective_steps), 'Effective head recipe differs');
      head = this.methods.RolePipeline.fromStates(saved.effective_steps, saved.head_states.map(stateBytes), { featureNames: saved.feature_names });
      if (this.classification) this._requireVocabulary(head, 'hydrated head');
      return this._handle({ model: head, chains, recipe, effectiveSteps: saved.effective_steps,
        feature_names: saved.feature_names, blockWidths: saved.block_widths, node_id: saved.node_id,
        paramsFingerprint: saved.params_fingerprint, artifact_id: request.artifact.id,
        contentFingerprint: request.artifact.content_fingerprint });
    } catch (error) { head?.dispose(); chains.forEach(chain => chain?.dispose()); throw error; }
  }

  invoke(controller_id, task_json, exact_seed = null) {
    require(!this.closed && controller_id === this.controller_id, 'Wrong or closed source controller');
    const task = strictJson(task_json);
    if (task.operation) {
      // Reuse the existing attested byte transport, but release all source chains.
      if (task.operation === 'release_hydrated_artifact_payload') {
        require(task.schema_version === 1 && task.handle?.owner_controller === this.controller_id, 'Foreign source handle');
        const entry = this.models.get(task.handle.handle);
        require(entry, 'Unknown source handle'); this._dispose(entry); this.models.delete(task.handle.handle);
        return JSON.stringify({ operation: 'released_hydrated_artifact_payload', schema_version: 1 });
      }
      return super.invoke(controller_id, task_json);
    }
    const node = task.node_plan;
    require(node.kind === 'model' && node.controller_id === this.controller_id && node.controller_version === this.controller_version &&
      ['FIT_CV', 'REFIT', 'PREDICT'].includes(task.phase), 'Invalid source controller task');
    require(!Object.keys(task.data_view_receipts ?? {}).length && !(task.required_loss_attestations ?? []).length &&
      !task.residual_targets && (!task.fit_influence || task.fit_influence.mechanism === 'uniform_rows' &&
      !(task.fit_influence.row_weights ?? []).length), 'Source profile does not support generated views/custom losses/weighted influence');
    require(!(task.phase === 'FIT_CV' && Object.keys(task.prediction_inputs ?? {}).some(key => key.endsWith(':test'))),
      'Additional CV test streams require a specialized controller');
    const token = exact_seed ?? strictJson(task_json, 'seed');
    const seed = token === 'null' || token === null ? null : String(token);
    require(seed === null || /^\d+$/.test(seed) && BigInt(seed) <= 18446744073709551615n, 'Task seed must be an exact decimal u64');
    this.on_task?.({ node_id: node.node_id, phase: task.phase, fold_id: task.fold_id });
    const recipe = this._recipe(task);
    let entry, kept = false;
    try {
      if (task.phase === 'PREDICT') {
        const inputs = Object.entries(task.artifact_inputs ?? {});
        require(inputs.length === 1, 'PREDICT requires one source-composition artifact');
        const [key, input] = inputs[0], handle = task.input_handles?.[key];
        require(handle?.owner_controller === this.controller_id && handle.kind === 'model', 'Foreign fitted source model');
        entry = this.models.get(handle.handle);
        require(entry && entry.node_id === node.node_id && entry.paramsFingerprint === node.params_fingerprint &&
          input.params_fingerprint === node.params_fingerprint && input.artifact?.id === entry.artifact_id &&
          input.artifact?.content_fingerprint === entry.contentFingerprint && same(entry.recipe, recipe), 'Fitted source recipe binding differs');
        kept = true;
      } else {
        const train = this._cohort(task, recipe, false);
        if (task.phase === 'FIT_CV') {
          const valid = this._cohort(task, recipe, true);
          require(train.sample_ids.every(id => !valid.sample_ids.includes(id)), 'Source fit and validation identities overlap');
        }
        entry = this._fit(task, recipe, train, seed);
      }
      const cohort = this._cohort(task, recipe, task.phase !== 'REFIT' ||
        Object.keys(task.prediction_inputs ?? {}).some(key => key.endsWith(':refit')));
      const features = this._encoded(cohort, recipe, entry.chains);
      require(same(features.feature_names, entry.feature_names) && same(features.blocks, entry.blockWidths), 'Fitted feature order or block widths differ');
      if (task.phase === 'REFIT') {
        const state = { schema: SCHEMA, profile: N4M_SOURCE_PROFILE, controller_version: this.controller_version,
          node_id: node.node_id, params_fingerprint: node.params_fingerprint, target_names: this.target_names,
          recipe, execution_seed: seed, effective_steps: entry.effectiveSteps, feature_names: entry.feature_names,
          block_widths: entry.blockWidths, prediction_width: cohort.prediction?.matrix.cols ?? 0,
          source_states: entry.chains.map(chain => chain ? chain.exportStates().map(state => Array.from(state.n4me)) : []),
          head_states: entry.model.exportStates().map(state => Array.from(state.n4me)),
          ...(this.classification ? { task: 'classification', class_labels: this.class_labels } : {}) };
        const payload = new TextEncoder().encode(JSON.stringify(state)), hash = this._hash(payload);
        const artifact_id = `artifact:sources:${this._hash(new TextEncoder().encode(JSON.stringify([task.run_id, node.node_id, task.variant_id])))}`;
        require(!this.artifacts.has(artifact_id), 'Duplicate source REFIT artifact');
        const artifact = { id: artifact_id, kind: 'methods_source_pipeline', controller_id: this.controller_id,
          backend: 'raw', uri: `artifacts/${hash}.json`, content_fingerprint: hash, size_bytes: payload.length,
          plugin: 'dagml.methods.wasm.sources', plugin_version: this.controller_version };
        const result = strictJson(this._result(task, features, entry.model, [artifact], {}));
        if (cohort.refitPredict) result.predictions.forEach(block => { block.partition = 'test'; });
        // A native REFIT task may carry an explicitly admitted test data view.
        // Emit its predictions in addition to the final training-cohort rows;
        // no raw test row is ever used to fit a source chain or the head.
        if (!cohort.prediction && Object.values(task.data_views ?? {}).some(view => view.partition === 'predict')) {
          const testRaw = this._raw(task, recipe, 'predict');
          const testFeatures = this._encoded({ raw: testRaw, prediction: null }, recipe, entry.chains);
          require(same(testFeatures.feature_names, entry.feature_names) && same(testFeatures.blocks, entry.blockWidths),
            'REFIT test feature/block contract differs');
          const testResult = strictJson(this._result(task, testFeatures, entry.model, [], {}));
          testResult.predictions.forEach(block => { block.partition = 'test'; });
          result.predictions.push(...testResult.predictions);
        }
        const handle = this._handle({ ...entry, node_id: node.node_id, paramsFingerprint: node.params_fingerprint,
          artifact_id, contentFingerprint: hash });
        this.artifacts.set(artifact_id, { payload, handle }); result.artifact_handles = { [artifact_id]: handle }; kept = true;
        return JSON.stringify(result);
      }
      return this._result(task, features, entry.model, [], {});
    } finally { if (entry && !kept) this._dispose(entry); }
  }

  close() {
    if (this.closed) return;
    for (const entry of this.models.values()) this._dispose(entry);
    this.models.clear(); this.artifacts.clear(); this.closed = true;
  }
}
