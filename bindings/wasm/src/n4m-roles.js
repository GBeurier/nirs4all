// Generic n4m role recipes and trained envelopes (nirs4all.n4m.trained_pipeline.v8).
//
// A recipe step is the language-neutral token "n4m:<catalog method id>" (or
// {class: "n4m:<id>", params}), resolved through the @nirs4all/methods
// manifest. The recipe runs in the native role pipeline of Methods
// (RolePipeline, ABI 2.14), which validates the recipe, routes every target
// column to the steps that need it, keeps filters on the training rows, checks
// the input column names and refuses states that contradict the recipe. This
// module only reads and writes the JSON envelope shared with the Python, R and
// Rust bindings: schema, recipe, n_features, feature_names (when the fit had
// names) and, per stateful step, method_id, n4me_base64, sha256,
// contains_training_rows and class_names (classifier trained on label names).
// Envelopes written before feature_names / contains_training_rows still load.
//
// Every input this module reshapes or reads is checked here before it reaches
// the native pipeline: nested X and Y rows must match the declared shape,
// n_features is a positive JSON integer equal to the native width, column
// names hold no NUL character, and class_names is a non-empty table of unique
// strings or finite numbers that labels every fitted class id (index = id; it
// may keep labels a sample filter removed). The recipe is snapshotted at fit
// and import, so the exported recipe is the one the states attest.

import { loadMethodsWasm } from './index.js';
import { numericCells } from './host-options.js';
import {
  binary64Matrix,
  checkSpectra,
  declaresAxisInput,
  manifestOf,
  ownerCoordinates,
  sameAxis,
  spectralAxis,
} from './n4m-role-spectra.js';

const BIGINT = 'nirs4all:bigint';
export const N4M_ROLE_PREFIX = 'n4m:';
export const N4M_TRAINED_PIPELINE_SCHEMA = 'nirs4all.n4m.trained_pipeline.v8';

const RECIPE_ROLES = new Set(['sample_filter', 'transformer', 'selector', 'regressor', 'classifier']);
const OPERATION_OUTPUTS = {
  transform: 'transformed_matrix', predict: 'predictions', predict_labels: 'class_labels',
  predict_proba: 'class_probabilities', decision_function: 'decisions',
  selected_indices: 'selected_indices', apply_mask: 'mask', fit_result: 'fit_result',
};
const ROW_OPERANDS = ['sampleWeight', 'groups', 'foldIds', 'externalParameter'];
const FIT_OPERANDS = new Set([...ROW_OPERANDS, 'featureGroups', 'blocks', 'axis', 'XTarget', 'draws']);

/** Catalog method id of an "n4m:<id>" class name, else null. */
export function n4mRoleMethodId(name) {
  return typeof name === 'string' && name.startsWith(N4M_ROLE_PREFIX) ? name.slice(N4M_ROLE_PREFIX.length) : null;
}

/** True when an "n4m:<id>" class name resolves to a Methods role class. */
export function resolvesN4mRole(name, methods) {
  const methodId = n4mRoleMethodId(name);
  if (methodId === null || typeof methods?.methodClass !== 'function') return false;
  try {
    methods.methodClass(methodId);
    return true;
  } catch {
    return false;
  }
}

/** Manifest-derived recipe steps: every Methods estimator usable in a role recipe. */
export async function n4mRoleCapabilities(options = {}) {
  const methods = await readyMethods(options);
  return methods.manifest().methods
    .filter((item) => item.kind === 'estimator' && item.roles.some((role) => RECIPE_ROLES.has(role)))
    .map((item) => ({
      token: N4M_ROLE_PREFIX + item.method_id,
      methodId: item.method_id,
      roles: [...item.roles],
      nodeKinds: [...item.node_kinds],
      parameters: item.params.map((param) => param.name),
      inputs: Object.fromEntries(Object.entries(item.inputs).filter(([, usage]) => usage !== 'none')),
      requiredWhen: clone(item.required_when ?? []),
      operations: ['fit', ...item.capabilities.filter((op) => Object.hasOwn(OPERATION_OUTPUTS, op))],
      outputs: item.capabilities.filter((op) => Object.hasOwn(OPERATION_OUTPUTS, op)).map((op) => OPERATION_OUTPUTS[op]),
    }));
}

/** A fitted recipe of n4m role steps, portable as N4ME states (envelope v8). */
export class N4mRolePipeline {
  #recipe;
  #digests;
  #methods;
  // {axis, axisUnit} recorded by fitSpectra, in memory only (the envelope does not store it).
  #spectralFit;
  // Spectral coordinates published by each fitted state, by state index (states are immutable).
  #owners = new Map();
  // The sample IDs of the rows given to the Methods fit by fitSpectra, in order (in memory only).
  #fitSampleIds;

  constructor(recipe, pipeline, digests, methods) {
    this.#recipe = clone(recipe);
    /** The fitted Methods RolePipeline (transform, decisionFunction, predictProba, stepsInfo). */
    this.pipeline = pipeline;
    this.#digests = digests;
    this.#methods = methods;
  }

  /** The recipe of the fitted states (a copy: editing it changes neither the model nor its export). */
  get recipe() {
    return clone(this.#recipe);
  }

  /** Input width. */
  get nFeatures() {
    const fitted = this.pipeline.stepsInfo().find((step) => step.stateIndex >= 0);
    if (fitted === undefined) throw new Error(RETENTION_ONLY);
    return fitted.nFeaturesIn;
  }

  /** Fitted input column names, in order (undefined: positional input). */
  get featureNames() {
    return this.pipeline.featureNames;
  }

  /**
   * Fits `recipe` natively on `dataset`. The target holds regression responses
   * or classifier labels. Methods validates the optional named `fitInputs`
   * against the steps in the recipe.
   */
  static async fit(recipe, dataset, options = {}) {
    const methods = await readyMethods(options);
    const X = coerceFeatures(dataset, dataset?.sampleIds !== undefined);
    const fitInputs = fitOperands(methods, dataset, X.rows, X.cols);
    return N4mRolePipeline.#fit(methods, recipe, X, dataset, fitInputs);
  }

  /**
   * Fits `recipe` on typed spectra `{sampleIds, X, axis, axisUnit, y, featureNames?, fitInputs?}`.
   * X and axis are binary64 (Float64Array or JS numbers). The axis reaches, as the `axis` fit
   * input, the steps whose Methods manifest declares it. The fit axis and unit are kept in memory
   * (not in the envelope) and every step's Methods axis fact is checked against them now, unless
   * `options.output` is 'component_scores': the recipe then ends in a projection and its typed
   * result is componentScores. `spectra.rowInputs` holds named per-sample inputs keyed by sample
   * ID (externalParameter, Methods ABI 2.28).
   */
  static async fitSpectra(recipe, spectra, options = {}) {
    if (options.output !== undefined && options.output !== 'spectra' && options.output !== 'component_scores') {
      throw new TypeError("fitSpectra options.output is 'spectra' (default) or 'component_scores'.");
    }
    const methods = await readyMethods(options);
    const typed = checkSpectra(spectra);
    if (spectra.fitInputs?.axis !== undefined) {
      throw new TypeError('fitSpectra passes spectra.axis to the steps that take it; fitInputs.axis is refused.');
    }
    const manifest = manifestOf(methods);
    const usesAxis = recipeSteps(recipe).some((token) => declaresAxisInput(manifest, stepMethodId(token)));
    const fitInputs = fitOperands(methods, spectra, typed.rows, typed.cols);
    if (usesAxis) fitInputs.axis = typed.axis;
    const X = { data: typed.X, rows: typed.rows, cols: typed.cols };
    const fitted = await N4mRolePipeline.#fit(methods, recipe, X, spectra, fitInputs);
    try {
      fitted.#spectralFit = { axis: typed.axis, axisUnit: typed.axisUnit };
      fitted.#fitSampleIds = typed.sampleIds;
      if (options.output === 'component_scores') {
        // The typed result is componentScores, not spectra on an axis: the last transformer must
        // project (not column-aligned), and the held-out input is checked against this fit axis.
        if (projectionStep(fitted.pipeline) === undefined) {
          throw new Error('output component_scores needs a recipe whose last transformer projects onto components '
            + '(not column-aligned).');
        }
      } else {
        fitted.#spectralAxis(typed.axis, typed.axisUnit);
      }
      return fitted;
    } catch (error) {
      fitted.dispose();
      throw error;
    }
  }

  static async #fit(methods, recipe, X, dataset, fitInputs) {
    const attested = clone(recipe);
    checkColumnNames(dataset.featureNames);
    const steps = recipeSteps(attested);
    const manifest = manifestOf(methods);
    const y = fitTarget(dataset.y, X.rows, {
      responses: steps.some((step) => readsResponses(manifest, step)),
      labels: manifest.get(stepMethodId(steps.at(-1)))?.roles.includes('classifier'),
    });
    const pipeline = methods.RolePipeline.fromSteps(steps);
    try {
      pipeline.fit(X, y, { ...fitInputs, featureNames: dataset.featureNames });
      return await N4mRolePipeline.#wrap(attested, pipeline, methods);
    } catch (error) {
      pipeline.dispose();
      throw error;
    }
  }

  /** Rebuilds the fitted pipeline of a v8 envelope (object or JSON text) from its N4ME states. */
  static async fromJSON(source, options = {}) {
    const methods = await readyMethods(options);
    const envelope = typeof source === 'string' ? parseEnvelope(source) : source;
    if (!envelope || typeof envelope !== 'object' || envelope.schema !== N4M_TRAINED_PIPELINE_SCHEMA) {
      throw new Error('Unsupported trained n4m pipeline envelope.');
    }
    const nFeatures = envelope.n_features;
    if (!Number.isInteger(nFeatures) || nFeatures <= 0) {
      throw new TypeError(`n_features must be a positive JSON integer, got ${JSON.stringify(nFeatures)}.`);
    }
    const states = Array.isArray(envelope.states) ? envelope.states : [];
    const payloads = [];
    for (const state of states) {
      const payload = base64ToBytes(state.n4me_base64);
      if (await sha256Hex(payload) !== state.sha256) {
        throw new Error(`N4ME state of ${state.method_id} fails its checksum.`);
      }
      payloads.push(payload);
    }
    const featureNames = envelope.feature_names;
    if (featureNames !== undefined && !(Array.isArray(featureNames) && featureNames.every((name) => typeof name === 'string'))) {
      throw new TypeError('feature_names must be an array of strings.');
    }
    checkColumnNames(featureNames);
    const last = states.at(-1);
    const classNames = last !== undefined && 'class_names' in last ? last.class_names : undefined;
    if (classNames !== undefined) checkLabelTable(classNames);
    const recipe = clone(envelope.recipe);
    const steps = recipeSteps(recipe);
    let pipeline = methods.RolePipeline.fromStates(steps, payloads, { featureNames });
    try {
      const fitted = pipeline.stepsInfo().filter((step) => step.stateIndex >= 0);
      fitted.forEach((step, i) => {
        const state = states[i];
        if (state.method_id !== step.methodId) {
          throw new Error(`N4ME state ${state.method_id} does not match its recipe step.`);
        }
        if ((state.contains_training_rows ?? step.containsTrainingRows) !== step.containsTrainingRows) {
          throw new Error(`contains_training_rows of ${state.method_id} contradicts its N4ME state.`);
        }
      });
      if (nFeatures !== fitted[0].nFeaturesIn) {
        throw new RangeError(`n_features is ${nFeatures} but the states take ${fitted[0].nFeaturesIn} columns.`);
      }
      if (classNames !== undefined) {
        if (pipeline.stepsInfo().at(-1).role !== 'classifier') {
          throw new Error('class_names label the classes of a final classifier.');
        }
        for (const classId of pipeline.classes()) {
          if (!(classId >= 0 && classId < classNames.length)) {
            throw new RangeError(`class id ${classId} has no entry in class_names (${classNames.length} labels).`);
          }
        }
        const labelled = methods.RolePipeline.fromStates(steps, payloads, { featureNames, classNames });
        pipeline.dispose();
        pipeline = labelled;
      }
      pipeline.stepsInfo().forEach(({ stateIndex }, i) => {
        if (stateIndex >= 0) steps[i] = nameFormerDefaults(methods, steps[i], payloads[stateIndex]);
      });
      return await N4mRolePipeline.#wrap(recipe, pipeline, methods);
    } catch (error) {
      pipeline.dispose();
      throw error;
    }
  }

  /**
   * The v8 envelope (JSON.stringify(pipeline) writes it). A state that embeds training
   * rows (kernel PLS, LW-PLS, ...) is refused unless `allowTrainingRows` is set.
   */
  toJSON(options) {
    if (isRetentionRecipe(this.pipeline)) throw new Error(RETENTION_ONLY);
    const allowTrainingRows = options?.allowTrainingRows === true; // JSON.stringify passes a key string
    return roleEnvelope(this, allowTrainingRows, (_, base64) => this.#digests.get(base64));
  }

  /**
   * Predictions of the final model: {data, rows, cols} for a regressor, {labels, rows}
   * (class names, or ids when trained on integer labels) for a classifier. With
   * `dataset.featureNames`, renamed or reordered columns are refused.
   */
  predict(dataset) {
    const X = coerceFeatures(dataset);
    checkColumnNames(dataset.featureNames);
    if (this.pipeline.stepsInfo().at(-1).role === 'classifier') {
      return { labels: this.pipeline.predictLabels(X, dataset.featureNames), rows: X.rows };
    }
    const predicted = this.pipeline.predict(X, dataset.featureNames);
    return { data: Array.from(predicted.data), rows: predicted.rows, cols: predicted.cols };
  }

  /**
   * Transformed held-out spectra `{sampleIds, X, axis, axisUnit}` (the transformers and selectors)
   * as `{sampleIds, X, rows, cols, axis, axisUnit, axisSteps}`: the input sample IDs in order and
   * the output axis and unit that Methods states. After fitSpectra the input axis and unit must
   * equal the fit ones. A pipeline restored from an envelope (or fitted untyped) has no recorded
   * fit axis: its output is labelled only when Methods state proves every output axis value and
   * the output unit, and is refused otherwise (use the untyped transform).
   * `spectra.rowInputs.externalParameter` ({sampleIds, values}, the same IDs in the same order)
   * gives the measured value of each held-out row to the steps that declare it (EPO, Methods ABI
   * 2.28); without it they apply their calibration-only transform.
   */
  transformSpectra(spectra) {
    const typed = checkSpectra(spectra);
    checkColumnNames(spectra.featureNames);
    const fit = this.#spectralFit;
    if (fit !== undefined && !(sameAxis(fit.axis, typed.axis) && fit.axisUnit === typed.axisUnit)) {
      throw new RangeError(`held-out spectra must be on the fitted axis and unit (${fit.axis.length} values in ${fit.axisUnit}).`);
    }
    const plan = this.#spectralAxis(typed.axis, typed.axisUnit);
    if (fit === undefined && !(plan.axisProven && plan.unitProven)) {
      const missing = [plan.axisProven ? null : 'every output axis value', plan.unitProven ? null : 'the output axis unit']
        .filter(Boolean).join(' or ');
      throw new Error(`no recorded fit axis, and the fitted Methods states do not prove ${missing}; a restored pipeline `
        + 'does not relabel its output with the caller\'s axis or unit. Use transform() for untyped output, or fitSpectra.');
    }
    const out = this.#transformRows(typed, spectra);
    if (out.rows !== typed.rows || out.cols !== plan.axis.length) {
      throw new RangeError(`transform returned ${out.rows} x ${out.cols} values for ${typed.rows} rows on ${plan.axis.length} axis values.`);
    }
    return {
      sampleIds: typed.sampleIds,
      X: Float64Array.from(out.data),
      rows: out.rows,
      cols: out.cols,
      axis: Float64Array.from(plan.axis),
      axisUnit: plan.unit,
      axisSteps: plan.axisSteps,
    };
  }

  /**
   * The typed `component_scores` result of held-out spectra `{sampleIds, X, axis, axisUnit,
   * rowInputs?}` when the last transformer of the recipe projects onto components (Methods does
   * not report its fitted step as columnAligned, as the LVSE / GCU spectral encoding role):
   * `{name, sampleIds, values, rows, cols, axis, axisUnit, axisProvenance}` with one row per input
   * sample ID in order and the columns numbered from 1 in the Methods output order (`axis`), which
   * is that order and not a spectral coordinate. The spectra must be on the axis and unit recorded
   * by fitSpectra (refused after an untyped fit or an envelope restore). Column-aligned outputs
   * are spectra: use transformSpectra.
   */
  componentScores(spectra) {
    const typed = checkSpectra(spectra);
    checkColumnNames(spectra.featureNames);
    const fit = this.#spectralFit;
    if (fit === undefined) {
      throw new Error('component scores need the axis and unit recorded by fitSpectra; this pipeline was fitted untyped '
        + 'or restored from an envelope.');
    }
    if (!(sameAxis(fit.axis, typed.axis) && fit.axisUnit === typed.axisUnit)) {
      throw new RangeError(`held-out spectra must be on the fitted axis and unit (${fit.axis.length} values in ${fit.axisUnit}).`);
    }
    const last = lastTransformer(this.pipeline);
    if (last === undefined) throw new Error('the recipe has no transformer: it produces no component scores.');
    if (projectionStep(this.pipeline) === undefined) {
      throw new Error(`${last.methodId} is column-aligned: its output is spectra on the input axis, not component `
        + 'scores; use transformSpectra.');
    }
    const out = this.#transformRows(typed, spectra);
    if (out.rows !== typed.rows || out.cols !== last.nFeaturesOut) {
      throw new RangeError(`transform returned ${out.rows} x ${out.cols} values for ${typed.rows} rows and `
        + `${last.nFeaturesOut} components.`);
    }
    return {
      name: 'component_scores',
      sampleIds: typed.sampleIds,
      values: Float64Array.from(out.data),
      rows: out.rows,
      cols: out.cols,
      axis: Float64Array.from({ length: out.cols }, (_, j) => j + 1),
      axisUnit: 'component index',
      axisProvenance: 'One-based output order',
    };
  }

  // The transformers and selectors over typed rows, with their aligned row inputs.
  #transformRows(typed, spectra) {
    const X = { data: typed.X, rows: typed.rows, cols: typed.cols };
    const externalParameter = alignedRowInput(this.#methods, spectra, typed.sampleIds);
    if (externalParameter === undefined) return this.pipeline.transform(X, spectra.featureNames);
    return this.pipeline.transform(X, spectra.featureNames, { externalParameter });
  }

  #spectralAxis(axis, unit) {
    const methods = this.#methods;
    return spectralAxis(this.pipeline.stepsInfo(), manifestOf(methods), (step, label) => this.#ownerCoordinates(step, label), axis, unit);
  }

  // The coordinates of one step's fitted state, read from that state alone (an in-memory N4ME
  // export imported as a Methods estimator). This metadata read is separate from the envelope
  // transport of #wrap, which already exports every state at fit and import.
  #ownerCoordinates(step, label) {
    if (!(step.stateIndex >= 0)) throw new Error(`${label}: has no fitted state.`);
    let coordinates = this.#owners.get(step.stateIndex);
    if (coordinates === undefined) {
      const estimator = this.#methods.NativeEstimator.fromN4me(this.#exportState(step, label));
      try {
        coordinates = ownerCoordinates(estimator.fitResult(), label, step.nFeaturesIn);
      } finally {
        estimator.dispose();
      }
      this.#owners.set(step.stateIndex, coordinates);
    }
    return coordinates;
  }

  // Runtime capability probe: the Methods version cannot tell (builds with and without the
  // coordinate contract are both 1.6.0), so Core checks the API it calls. exportState serializes
  // this one state; the training-row opt-in follows that state only.
  #exportState(step, label) {
    const pipeline = this.pipeline;
    if (typeof pipeline.exportState !== 'function') {
      throw new Error(`${label}: typed spectra read the coordinates of one fitted state, and this Methods `
        + 'build has no RolePipeline.exportState. Use transform() for untyped output.');
    }
    return pipeline.exportState(step.stateIndex, { allowTrainingRows: step.containsTrainingRows }).n4me;
  }

  /**
   * The calibration keep mask of a fitSpectra fit, as the typed `calibration-keep-mask` result
   * `{name, inputPartition: 'fit', sampleIds, values, retainedIds}`: the fit sample IDs in their
   * fit order, one boolean per ID (true when every sample filter of the recipe kept the row) and
   * the kept IDs in order. The mask is the Methods RolePipeline fit keep mask (ABI 2.27) of this
   * very fit, mapped to the caller's IDs by row; it covers the fit rows only, never held-out
   * rows. A recipe of sample filters only (a retention recipe) has this result and no model.
   * Refused for an untyped fit or a pipeline restored from an envelope (no fit sample IDs, and the
   * mask is not stored in N4ME states) and for a Methods build without the keep mask.
   */
  calibrationRetention() {
    const sampleIds = this.#fitSampleIds;
    if (sampleIds === undefined) {
      throw new Error('calibration retention maps the Methods fit keep mask to the sample IDs given to fitSpectra; '
        + 'this pipeline was fitted untyped or restored from an envelope, so it has no fit sample IDs. Refit it with fitSpectra.');
    }
    if (typeof this.pipeline.fitKeepMask !== 'function') {
      throw new Error('this Methods build has no RolePipeline.fitKeepMask (Methods ABI 2.27): calibration retention is unavailable.');
    }
    const values = this.pipeline.fitKeepMask(sampleIds.length);
    if (values.length !== sampleIds.length || !values.every((value) => typeof value === 'boolean')) {
      throw new Error(`Methods returned ${values.length} keep-mask entries for ${sampleIds.length} fit rows.`);
    }
    return {
      name: 'calibration-keep-mask',
      inputPartition: 'fit',
      sampleIds: [...sampleIds],
      values: [...values],
      retainedIds: sampleIds.filter((_, row) => values[row]),
    };
  }

  /** Fits the same recipe afresh on new training rows. */
  retrain(dataset, options = {}) {
    return N4mRolePipeline.fit(this.#recipe, dataset, options);
  }

  /** Releases the native pipeline. */
  dispose() {
    this.pipeline.dispose();
  }

  // The SHA-256 of every state is computed once here (WebCrypto is asynchronous), so
  // that toJSON stays synchronous; the exported bytes are deterministic. This envelope
  // transport predates typed spectra: it exports every state, training rows included, at
  // each fit and import, and keeps their base64 text for the life of the pipeline.
  static async #wrap(recipe, pipeline, methods) {
    const digests = new Map();
    for (const state of pipeline.exportStates({ allowTrainingRows: true })) {
      digests.set(bytesToBase64(state.n4me), await sha256Hex(state.n4me));
    }
    return new N4mRolePipeline(recipe, pipeline, digests, methods);
  }
}

const RETENTION_ONLY = 'the recipe holds sample filters only (a retention recipe): it keeps no fitted state, has no '
  + 'input width, no v8 envelope and no predict-time operation; its result is calibrationRetention().';

// The synchronous browser controller receives the same refit states from
// DAG and hashes them with Core. The public facade has already cached digests.
export function roleEnvelope({pipeline, recipe, nFeatures, featureNames}, allowTrainingRows, digest) {
  const states = pipeline.exportStates({ allowTrainingRows }).map((state) => {
    const n4meBase64 = bytesToBase64(state.n4me);
    return {
      method_id: state.methodId,
      n4me_base64: n4meBase64,
      sha256: digest(state.n4me, n4meBase64),
      contains_training_rows: state.containsTrainingRows,
    };
  });
  // Classifier label names (N4ME holds integer class ids only): the facade's label table.
  const classNames = pipeline.labelNames();
  if (classNames !== undefined) states.at(-1).class_names = [...classNames];
  const envelope = { schema: N4M_TRAINED_PIPELINE_SCHEMA, recipe, n_features: nFeatures };
  if (featureNames !== undefined) envelope.feature_names = featureNames;
  envelope.states = states;
  return envelope;
}

// True for a recipe of sample filters only: no step keeps a fitted state.
function isRetentionRecipe(pipeline) {
  return pipeline.stepsInfo().every((step) => step.role === 'sample_filter');
}

async function readyMethods(options) {
  const methods = options.methods ?? await loadMethodsWasm();
  if (typeof methods.loadModule === 'function') {
    await methods.loadModule();
  }
  return methods;
}

// The last transformer or selector of a fitted recipe (undefined: none).
function lastTransformer(pipeline) {
  return pipeline.stepsInfo().slice(0, -1).filter((step) => step.role !== 'sample_filter').at(-1);
}

// That step when it projects onto components: Methods does not report it columnAligned.
function projectionStep(pipeline) {
  const last = lastTransformer(pipeline);
  return last !== undefined && last.columnAligned !== true ? last : undefined;
}

// `spectra.rowInputs.externalParameter` ({sampleIds, values}) as binary64 values in row order. Its
// IDs must be the spectra IDs in the same order: a misaligned input is refused, never reordered.
// The Methods build must route it (ABI 2.28): an older one would ignore the key and fit EPO on y.
function alignedRowInput(methods, spectra, sampleIds) {
  const rowInputs = spectra.rowInputs;
  if (rowInputs === undefined) return undefined;
  if (rowInputs === null || typeof rowInputs !== 'object' || Array.isArray(rowInputs)) {
    throw new TypeError('rowInputs must be an object of named row inputs.');
  }
  const unknown = Object.keys(rowInputs).filter((name) => name !== 'externalParameter');
  if (unknown.length > 0) throw new TypeError(`unknown row input ${unknown.join(', ')} (only externalParameter).`);
  return alignedOperand(methods, 'externalParameter', rowInputs.externalParameter, sampleIds);
}

function alignedOperand(methods, name, input, sampleIds) {
  if (input === undefined) return undefined;
  if (name === 'externalParameter') requireOperandAbi(methods, name, 28);
  if (!Array.isArray(input?.sampleIds) || input.sampleIds.length !== sampleIds.length
      || input.sampleIds.some((id, row) => id !== sampleIds[row])) {
    throw new RangeError(`${name} is not aligned to the spectra: its sampleIds must match in order.`);
  }
  const values = input.values;
  if (name === 'draws' || name === 'XTarget') return values;
  if (name === 'groups' || name === 'foldIds') {
    if (!Array.isArray(values) || values.length !== sampleIds.length || !Array.from(values).every(Number.isSafeInteger)) {
      throw new TypeError(`${name} needs one safe integer per sample ID.`);
    }
    return values;
  }
  if (!(values instanceof Float64Array || Array.isArray(values)) || values.length !== sampleIds.length
      || !Array.from(values).every(Number.isFinite)) {
    throw new TypeError(`${name} needs one finite number per sample ID (${sampleIds.length}).`);
  }
  return Float64Array.from(values);
}

function requireOperandAbi(methods, name, minor) {
  const abi = typeof methods.abiVersion === 'function' ? methods.abiVersion() : [0, 0, 0];
  if (!(abi[0] === 2 && abi[1] >= minor)) {
    throw new Error(`${name} needs Methods ABI 2.${minor} or later (this build is ABI ${abi.join('.')}).`);
  }
}

function checkIds(ids, count, label) {
  if (!Array.isArray(ids) || ids.length !== count || new Set(ids).size !== count
      || !Array.from(ids).every((id) => typeof id === 'string' && id.length > 0)) {
    throw new TypeError(`${label} requires one unique nonempty sample ID per row.`);
  }
}

function fitOperands(methods, { fitInputs, rowInputs, sampleIds, targetDomain, orderedDraws }, rows, cols) {
  for (const [label, value] of [['fitInputs', fitInputs], ['rowInputs', rowInputs]]) {
    if (value !== undefined && (value === null || typeof value !== 'object' || Array.isArray(value))) {
      throw new TypeError(`${label} must be an object of named operands.`);
    }
  }
  const inputs = { ...fitInputs };
  for (const name of Object.keys(inputs)) {
    if (!FIT_OPERANDS.has(name)) throw new TypeError(`Unknown Methods fit input ${name}.`);
  }
  if (sampleIds !== undefined) {
    checkIds(sampleIds, rows, 'fit');
    for (const name of [...ROW_OPERANDS, 'XTarget', 'draws']) {
      if (inputs[name] !== undefined) throw new TypeError(`${name} requires an identified operand when sampleIds are present.`);
    }
  }
  if (rowInputs !== undefined || targetDomain !== undefined || orderedDraws !== undefined) {
    checkIds(sampleIds, rows, 'fit');
  }
  for (const [name, operand] of Object.entries(rowInputs ?? {})) {
    if (!ROW_OPERANDS.includes(name)) throw new TypeError(`Unknown Methods row input ${name}.`);
    inputs[name] = alignedOperand(methods, name, operand, sampleIds);
  }
  if (targetDomain !== undefined) {
    const { alignment, sampleIds: domainIds, values } = targetDomain;
    if (!values || values.cols !== cols || values.rows <= 0 || !(values.data instanceof Float64Array)
        || values.data.length !== values.rows * cols) throw new TypeError('Invalid binary64 target domain matrix.');
    checkIds(domainIds, values.rows, 'target domain');
    if (alignment === 'paired') alignedOperand(methods, 'XTarget', targetDomain, sampleIds);
    else if (alignment !== 'independent') throw new TypeError('Target domain alignment must be paired or independent.');
    inputs.XTarget = values;
  }
  if (orderedDraws !== undefined) inputs.draws = alignedOperand(methods, 'draws', orderedDraws, sampleIds);
  if (inputs.draws !== undefined) {
    requireOperandAbi(methods, 'draws', 29);
    if (!Array.isArray(inputs.draws) || !inputs.draws.length || !Array.from(inputs.draws).every((values) =>
      (Array.isArray(values) || values instanceof Float64Array) && values.length && Array.from(values).every(Number.isFinite))) {
      throw new TypeError('draws requires nonempty ordered binary64 records.');
    }
  }
  if (inputs.externalParameter !== undefined && sampleIds === undefined) requireOperandAbi(methods, 'externalParameter', 28);
  return inputs;
}

/** The rule of `name_former_defaults` in the Rust sources of Core, for a recipe step and its N4ME state. */
export function nameFormerDefaults(methods, token, bytes) {
  let state;
  try { state = methods.NativeEstimator.fromN4me(bytes); } catch { return token; }
  try {
    const present = new (methods.methodClass(stepMethodId(token)))(token.params ?? {}).getParams();
    const former = Object.entries(state.getParams())
      .filter(([name, value]) => JSON.stringify(value) !== JSON.stringify(present[name]));
    if (former.length === 0) return token;
    return { class: token.class ?? token, params: { ...token.params, ...Object.fromEntries(former) } };
  } finally { state.dispose(); }
}

function stepMethodId(token) {
  return n4mRoleMethodId(token && typeof token === 'object' ? token.class : token);
}

function recipeSteps(recipe) {
  const pipeline = recipe?.pipeline;
  if (!Array.isArray(pipeline)) {
    throw new TypeError('An n4m role recipe is {pipeline: [n4m:<method id> steps]}.');
  }
  for (const token of pipeline) {
    if (n4mRoleMethodId(token && typeof token === 'object' ? token.class : token) === null) {
      throw new Error(`n4m role recipes contain n4m:<method id> steps only, got ${JSON.stringify(token)}.`);
    }
  }
  return pipeline;
}

// True when the manifest requires y for this step, always or for its parameter values.
// Most transformers declare y as optional: they accept it and do not read it.
function readsResponses(manifest, step) {
  const entry = manifest.get(stepMethodId(step));
  return entry?.inputs.y === 'required' || (entry?.required_when ?? []).some(({ input, parameter, values }) =>
    input === 'y' && values.includes(step.params?.[parameter] ?? entry.params.find(({ name }) => name === parameter)?.default));
}

// One row of targets per sample becomes a row-major response matrix once every row is
// checked. Responses that a step reads are read cell by cell. The class labels of a final
// classifier pass as they are, because Methods encodes and checks them. So does a target
// that no step reads: it has no effect on the fit.
function fitTarget(y, rows, { responses, labels }) {
  if (!(Array.isArray(y) && Array.isArray(y[0]))) {
    return Array.isArray(y) && responses && !labels ? numericCells(y, 'Dataset y') : y;
  }
  const cols = y[0].length;
  if (y.length !== rows) {
    throw new RangeError(`y has ${y.length} rows but X has ${rows}.`);
  }
  if (cols === 0) throw new RangeError('y rows must hold at least one target.');
  y.forEach((row, r) => {
    if (!Array.isArray(row) || row.length !== cols) {
      throw new RangeError(`y row ${r} has ${row?.length} targets but row 0 has ${cols}.`);
    }
  });
  const cells = y.flat();
  return { data: responses || labels ? numericCells(cells, 'Dataset y') : Float64Array.from(cells), rows, cols };
}

// Column names reach the native pipeline as C strings: refuse NUL first.
function checkColumnNames(names) {
  for (const name of names ?? []) {
    if (typeof name === 'string' && name.includes('\0')) {
      throw new TypeError(`column name ${JSON.stringify(name)} contains a NUL character.`);
    }
  }
}

// A label table (index = class id): non-empty, unique, all strings or all finite numbers.
function checkLabelTable(names) {
  if (!Array.isArray(names) || names.length === 0) {
    throw new TypeError('class_names must be a non-empty list of labels.');
  }
  const seen = new Set();
  for (const name of names) {
    if (typeof name !== 'string' && !(typeof name === 'number' && Number.isFinite(name))) {
      throw new TypeError(`class label ${String(name)} is not a string or a finite number.`);
    }
    if (seen.has(name)) throw new TypeError(`class label ${JSON.stringify(name)} is duplicated.`);
    seen.add(name);
  }
  if (new Set(names.map((name) => typeof name)).size > 1) {
    throw new TypeError('class_names mixes strings and numbers.');
  }
  const inexact = names.find((name) => Number.isInteger(name) && Math.abs(name) > 2 ** 53);
  if (inexact !== undefined) {
    throw new RangeError(`class label ${inexact} is not exactly representable as float64 (beyond ±2^53).`);
  }
}

async function sha256Hex(bytes) {
  const digest = new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, (byte) => byte.toString(16).padStart(2, '0')).join('');
}

function bytesToBase64(bytes) {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

function base64ToBytes(text) {
  if (typeof text !== 'string') throw new TypeError('n4me_base64 must be a base64 string.');
  return Uint8Array.from(atob(text), (char) => char.charCodeAt(0));
}

// A JSON copy that keeps each BigInt, and refuses non-finite numbers: JSON would turn them
// into null, the Methods notation for "use the default".
function clone(value) {
  if (value == null) return value;
  const text = JSON.stringify(value, (_, item) => {
    if (typeof item === 'bigint') return { [BIGINT]: String(item) };
    if (typeof item === 'number' && !Number.isFinite(item)) throw new TypeError('Expected finite JSON numbers');
    return ArrayBuffer.isView(item) ? Array.from(item) : item;
  });
  return JSON.parse(text, (_, item) => (item?.[BIGINT] === undefined ? item : BigInt(item[BIGINT])));
}

// Envelope text written by JSON.stringify holds the shortest digits of a double, which Number
// reads back exactly. An integer that Number would change comes from another host: keep it.
function parseEnvelope(text) {
  return JSON.parse(text, (_, value, context) => {
    const digits = context?.source;
    return typeof value === 'number' && !Number.isSafeInteger(value) && /^-?\d+$/.test(digits)
      && String(value) !== digits && BigInt(value) !== BigInt(digits) ? BigInt(digits) : value;
  });
}

function coerceFeatures(dataset, binary64 = false) {
  if (!dataset || typeof dataset !== 'object') {
    throw new TypeError('Portable prediction requires a feature dataset object.');
  }
  const rows = Number(dataset.rows ?? dataset.n_samples ?? 0);
  const cols = Number(dataset.cols ?? dataset.n_features ?? 0);
  if (!Number.isInteger(rows) || rows <= 0 || !Number.isInteger(cols) || cols <= 0) {
    throw new TypeError('Dataset X shape must provide positive integer rows/cols.');
  }
  const X = binary64 ? binary64Matrix(dataset.X, rows, cols) : flattenMatrix(dataset.X, rows, cols, 'X');
  return { data: X, rows, cols };
}

function flattenMatrix(value, rows, cols, label) {
  if (!Number.isInteger(rows) || rows <= 0 || !Number.isInteger(cols) || cols <= 0) {
    throw new TypeError(`Dataset ${label} shape must provide positive integer rows/cols.`);
  }
  if (value instanceof Float64Array) {
    if (value.length !== rows * cols) {
      throw new RangeError(`Dataset ${label} length ${value.length} does not match ${rows}x${cols}.`);
    }
    return value;
  }
  if (Array.isArray(value) && Array.isArray(value[0])) {
    if (value.length !== rows) {
      throw new RangeError(`Dataset ${label} has ${value.length} rows but declares ${rows}.`);
    }
    value.forEach((row, r) => {
      if (!Array.isArray(row) || row.length !== cols) {
        throw new RangeError(`Dataset ${label} row ${r} has ${row?.length} values but declares ${cols} columns.`);
      }
    });
    const out = new Float64Array(rows * cols);
    value.forEach((row, r) => out.set(numericCells(row, `Dataset ${label} row ${r}`), r * cols));
    return out;
  }
  if (Array.isArray(value) || ArrayBuffer.isView(value)) {
    if (value.length !== rows * cols) {
      throw new RangeError(`Dataset ${label} length ${value.length} does not match ${rows}x${cols}.`);
    }
    return numericCells(value, `Dataset ${label}`);
  }
  throw new TypeError(`Dataset ${label} must be a Float64Array, a flat array, or a nested row array.`);
}

