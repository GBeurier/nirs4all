import { exactJson, parseExact } from '../json.js';
import { analysis } from './browser-analysis.mjs';
import { explainOperations } from './browser-explain.mjs';
import { optimizerOperations } from './browser-optimizer.mjs';
import { transferOperations } from './browser-transfer.mjs';

// The stack controller calls the Ridge ABI with a single supplied penalty.
// Keep both views and the penalty alive until Methods copies the result.
function ridge(methods, context, x, y, lambda, scaleX) {
  const cfg = methods.Config.create(),
    module = methods.getModule();
  const ptr = module._malloc(8);
  let result;
  try {
    if (!ptr) throw new Error('Ridge parameter allocation failed');
    // Without this setting, Methods scales the inputs.
    if (scaleX !== undefined && module.ccall('n4m_config_set_scale_x', 'number', ['number', 'number'], [cfg.handle, scaleX ? 1 : 0]) !== 0)
      throw new Error('The scaling of the Ridge inputs could not be set');
    module.setValue(ptr, lambda, 'double');
    result = methods.MethodResult.run(
      'n4m_estimators_ridge_fit',
      context.handle,
      cfg.handle,
      [x, y],
      [
        { kind: 'int', value: ptr },
        { kind: 'int64', value: 1 },
      ],
    );
    return methods.NativeModel.fromLinearPredictor(
      context,
      result.matrix('coefficients'),
      result.matrix('intercept').data,
      x.rows,
    );
  } finally {
    result?.destroy();
    module._free(ptr);
    cfg.destroy();
  }
}

function inspectModel(methods, owner, bytes) {
  const info = methods.inspectN4mm(bytes);
  if (info.pipeline) throw new Error('Expected a standalone stack meta-model');
  const [major, minor, patch] = info.writerAbi;
  return exactJson({
    descriptor_type: 'dagml.native_predictor_descriptor.v1',
    schema_version: 1,
    owner_controller: owner,
    artifact_sha256: '',
    format: 'N4MM',
    format_version: info.formatVersion,
    writer_abi: { major, minor, patch },
    storage_algorithm: info.algorithm,
    capabilities: info.capabilities,
    dimensions: {
      training_samples: info.trainingSamples,
      n_features: info.nFeatures,
      n_targets: info.nTargets,
      n_components: info.nComponents,
    },
    descriptor_fingerprint: '',
  });
}

const rows = (m) =>
  m ? Array.from({ length: m.rows }, (_, i) => Array.from(m.data.subarray(i * m.cols, (i + 1) * m.cols))) : [];
function receipt(text, X, Y) {
  const { mixing, ...r } = parseExact(text);
  return {
    ...r,
    evaluationIds: r.evaluationIds ?? [],
    spectra: rows(X),
    targets: rows(Y),
    parentIds: r.calibrationIds.map((id, i) => (mixing ? [id, mixing[i].partner] : [id])),
    parentWeights: r.calibrationIds.map((_, i) =>
      mixing ? [mixing[i].primary_weight, 1 - mixing[i].primary_weight] : [1],
    ),
  };
}

function refitEnvelope(methods, digest, text, bytes) {
  const recipe = parseExact(text);
  const pipeline = methods.RolePipeline.fromStates(recipe.pipeline, bytes);
  try {
    // Core has already enforced the node retention policy on state export.
    const nFeatures = pipeline.stepInfo(0).nFeaturesIn;
    return exactJson(roleEnvelope({ pipeline, recipe, nFeatures }, true, (b) => digest(b)));
  } finally {
    pipeline.dispose();
  }
}

/** The unit and the positions of the columns that a fitted step gives, when it says them. */
function outputAxis(result) {
  const axis = result?.axis?.data;
  return axis === undefined ? null : [result.axis_unit?.[0], axis];
}

/** Wire form of the typed entries of `NativeProcedure.runTyped`, in native order. */
function wireOutputs(entries) {
  return entries.map(({ name, kind, value }) => {
    if (kind === "double_matrix") {
      const { data, rows, cols } = value;
      return { kind, name, rows, cols, values: Array.from({ length: rows },
        (_, row) => Array.from(data.subarray(row * cols, (row + 1) * cols))) };
    }
    if (kind === "scalar") return { kind, name, value };
    if (kind === "int_vector" || kind === "int64_vector" || kind === "string_vector") {
      return { kind, name, values: Array.from(value) };
    }
    throw new Error(`Methods result entry '${name}' has no typed procedure kind`);
  });
}

function f64Json(value) {
  if (Number.isNaN(value)) return "\"NaN\"";
  if (value === Infinity) return "\"Infinity\"";
  if (value === -Infinity) return "\"-Infinity\"";
  return Object.is(value, -0) ? "-0.0" : JSON.stringify(value);
}

/** Exact NodeResult wire text of typed outputs: `-0.0`, NaN/Infinity tokens, int64 beyond 2^53 - 1 as text. */
function n4mProcedureOutputsJson(outputs) {
  return "[" + outputs.map(output => {
    const head = `{"kind":${JSON.stringify(output.kind)},"name":${JSON.stringify(output.name)}`;
    if (output.kind === "scalar") return `${head},"value":${f64Json(output.value)}}`;
    if (output.kind === "double_matrix") {
      return `${head},"rows":${output.rows},"cols":${output.cols},"values":[` +
        output.values.map(row => "[" + row.map(f64Json).join(",") + "]").join(",") + "]}";
    }
    if (output.kind === "int64_vector") {
      return `${head},"values":[` + output.values.map(value => Number.isSafeInteger(Number(value)) ? String(value) : JSON.stringify(String(value))).join(",") + "]}";
    }
    return `${head},"values":${JSON.stringify(output.values)}}`;
  }).join(",") + "]";
}

function roleEnvelope({pipeline, recipe, nFeatures, featureNames}, allowTrainingRows, digest) {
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
  const envelope = { schema: 'nirs4all.n4m.trained_pipeline.v8', recipe, n_features: nFeatures };
  if (featureNames !== undefined) envelope.feature_names = featureNames;
  envelope.states = states;
  return envelope;
}

/** The rule of `name_former_defaults` in the Rust sources of Core, for a recipe step and its N4ME state. */
function nameFormerDefaults(methods, token, bytes) {
  let state;
  try { state = methods.NativeEstimator.fromN4me(bytes); } catch { return token; }
  try {
    const present = new (methods.methodClass((token.class ?? token).slice('n4m:'.length)))(token.params ?? {}).getParams();
    const former = Object.entries(state.getParams())
      .filter(([name, value]) => JSON.stringify(value) !== JSON.stringify(present[name]));
    if (former.length === 0) return token;
    return { class: token.class ?? token, params: { ...token.params, ...Object.fromEntries(former) } };
  } finally { state.dispose(); }
}

/** The fitted pipeline of an envelope that `roleEnvelope` wrote. */
function loadFitted(methods, digest, { schema, recipe, states, feature_names: featureNames }) {
  if (schema !== 'nirs4all.n4m.trained_pipeline.v8') throw new Error('The fitted model must be a nirs4all.n4m.trained_pipeline.v8');
  const bytes = states.map(({ n4me_base64: text, sha256, method_id: id }) => {
    const state = Uint8Array.from(atob(text), (char) => char.charCodeAt(0));
    if (digest(state) !== sha256) throw new Error(`The state of ${id} fails its checksum`);
    return state;
  });
  return methods.RolePipeline.fromStates(recipe.pipeline, bytes, { featureNames, classNames: states.at(-1).class_names });
}

function bytesToBase64(bytes) {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

// Under a preset Methods reads a value equal to the default of the method as absent.
function namedValues(info, params) {
  const given = Object.fromEntries(params);
  const byDefault = (name, value) =>
    JSON.stringify(info.params.find((param) => param.name === name)?.default) === JSON.stringify(value);
  if (given.preset === undefined || byDefault('preset', given.preset)) return given;
  return Object.fromEntries(params.filter(([name, value]) => !byDefault(name, value)));
}

// The synchronous callback handles Methods objects only. Core owns the task,
// selected rows, projection and state lifetime. DAG owns every phase and fold.
export function bindOperations(methods, native, options, inspectState) {
  const manifest = methods.manifest(),
    catalog = new Map(manifest.methods.map((m) => [m.method_id, m]));
  const manifestJson = JSON.stringify(manifest);
  const payloads = new WeakMap(),
    contexts = new WeakMap();
  const create = (id, params) => new (methods.methodClass(id))(parseExact(params));
  const owned = (make) => {
    const ctx = methods.Context.create();
    try {
      const model = make(ctx);
      contexts.set(model, ctx);
      return model;
    } catch (error) {
      ctx.destroy();
      throw error;
    }
  };
  const ops = {
    abi: () => methods.abiVersion().slice(0, 2).join('.'),
    version: () =>
      JSON.stringify({
        abi: methods.abiVersion().join('.'),
        version: methods.version(),
        revision: methods.gitRevision(),
        sha256: options.methodsWasmSha256,
      }),
    manifest: () => manifestJson,
    methodInfo: (id) => {
      if (!catalog.has(id)) throw new TypeError('Unknown Methods method ' + id);
      return JSON.stringify(catalog.get(id));
    },
    summary: (values) => methods.preflightSummary(values),
    principalComponents: (x, components) => {
      const { scores, eigenvalues, fullMoments } = methods.preflightPca(x, components);
      return [scores, eigenvalues, Float64Array.from(fullMoments)];
    },
    observing: () => typeof options.onTrainingAugmentation === 'function',
    augmentation: (...args) => options.onTrainingAugmentation(receipt(...args)),
    create,
    dispose: (model) => model.dispose(),
    fit: (model, x, { y, ...inputs }) => model.fit(x, y, inputs),
    transform: (model, x) => model.transform(x),
    inverse: (model, x) => model.inverseTransform(x),
    predict: (model, x) => model.predict(x),
    labels: (model, x) => JSON.stringify(model.predictLabels(x)),
    classes: (model) => JSON.stringify(model.classes()),
    probabilities: (model, x) => model.predictProba(x),
    mask: (model, x, y) => JSON.stringify(model.getMask(x, y?.data)),
    outputAxis: (model) => exactJson(outputAxis(model.fitResult())),
    fitResult: (model) => {
      const found = model.fitResult();
      return found && Object.entries(found).map(([name, value]) => ({ name, value }));
    },
    indices: (model) => JSON.stringify(model.selectedIndices()),
    outputColumns: (id, params, columns) => JSON.stringify(create(id, params).outputColumns(columns)),
    id: (model) => model.methodId,
    import: (bytes) => {
      const model = methods.NativeEstimator.fromN4me(bytes);
      payloads.set(model, bytes);
      return model;
    },
    export: (model, allowTrainingRows) => model.toN4me({ allowTrainingRows }),
    capabilities: (model) =>
      String(inspectState(methods, payloads.get(model), catalog.get(model.methodId), {}).bits),
    check: (model, id, params) =>
      inspectState(methods, payloads.get(model), catalog.get(id), namedValues(catalog.get(id), parseExact(params))),
    formerDefaults: (token, bytes) => exactJson(nameFormerDefaults(methods, parseExact(token), bytes)),
    rolePipeline: (steps) => methods.RolePipeline.fromSteps(parseExact(steps)),
    roleFit: (pipeline, x, { y, labels, ...inputs }, featureNames) => {
      if (y !== undefined && labels !== undefined) throw new TypeError('Expected either targets or class IDs');
      // Rust supplies i64 IDs. Methods rejects integers outside the safe JS range.
      const target = labels === undefined ? y : Array.from(labels, Number);
      pipeline.fit(x, target, { ...inputs, featureNames });
    },
    rolePredict: (pipeline, x, names) => pipeline.predict(x, names),
    roleLabels: (pipeline, x, names) => exactJson(pipeline.predictLabels(x, names), true),
    roleExport: (pipeline, allowTrainingRows) =>
      pipeline.exportStates({ allowTrainingRows }).map(({ n4me }) => n4me),
    roleImport: (steps, states, featureNames) => methods.RolePipeline.fromStates(parseExact(steps), states, { featureNames }),
    rowTransform: (pipeline, x, inputs, names) => pipeline.transform(x, names, inputs),
    roleEnvelope: (text, bytes) => refitEnvelope(methods, native.sha256_bytes, text, bytes),
    procedure: (id, params, x, { y, ...inputs }) => {
      const procedure = create(id, params);
      if (catalog.get(id).roles.includes('splitter')) return JSON.stringify(procedure.split(x, y, inputs.groups));
      return procedure.runTyped(x, y, inputs);
    },
    entry: (entries, name) => {
      const entry = entries.find((e) => e.name === name);
      if (!entry) throw new Error('Missing Methods result ' + name);
      return entry.value;
    },
    scalars: (entries) => JSON.stringify(entries.filter((e) => e.kind === 'scalar').map((e) => [e.name, e.value])),
    outputs: (entries) => n4mProcedureOutputsJson(wireOutputs(entries)),
    ridge: (x, y, lambda, scaleX) => owned((ctx) => ridge(methods, ctx, x, y, lambda, scaleX)),
    n4mm: (model) => model.toN4mm(),
    model: (b) => owned((ctx) => methods.NativeModel.fromN4mm(ctx, b)),
    inspectModel: (id, bytes) => inspectModel(methods, id, bytes),
    destroy: (model) => {
      model.destroy();
      contexts.get(model).destroy();
    },
    ...explainOperations(methods),
    ...optimizerOperations(methods),
    ...transferOperations(methods),
    analysis: (text, x) => {
      const operation = parseExact(text), fitted = operation.fitted ?? operation.model?.fitted;
      const model = fitted && loadFitted(methods, native.sha256_bytes, fitted);
      try { return analysis(methods, model, operation, x); } finally { model?.dispose(); }
    },
  };
  return (name, ...args) => ops[name](...args);
}
