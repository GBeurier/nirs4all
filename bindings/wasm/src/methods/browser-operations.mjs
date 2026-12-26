import { ownerCoordinates } from '../n4m-role-spectra.js';
import { nameFormerDefaults, roleEnvelope } from '../n4m-roles.js';
import { wireOutputs, n4mProcedureOutputsJson } from './n4m_procedure_chart.mjs';
import { analysis } from './browser-analysis.mjs';
import { transferOperations } from './browser-transfer.mjs';

export const parseExact = (text) =>
  JSON.parse(text, (_, value, context) =>
    typeof value === 'number' &&
    Number.isInteger(value) &&
    !Number.isSafeInteger(value) &&
    /^-?\d+$/.test(context?.source)
      ? BigInt(context.source)
      : value,
  );

export function exactJson(value, requireExactIntegers = false) {
  return JSON.stringify(value, (_, v) => {
    if (typeof v === 'bigint') return JSON.rawJSON(v.toString());
    if (ArrayBuffer.isView(v)) return Array.from(v);
    if (requireExactIntegers && Number.isInteger(v) && !Number.isSafeInteger(v))
      throw new TypeError('Unsafe integer parameter type. Supply a BigInt for exact transport');
    if (typeof v === 'number' && !Number.isFinite(v)) throw new TypeError('Expected finite JSON numbers');
    return v;
  });
}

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
    options: () => exactJson({ seed: options.seed, folds: options.folds, schema: options.schema }),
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
    outputAxis: (model, label, width) => {
      const { axis, axisUnit } = ownerCoordinates(model.fitResult(), label, width);
      return exactJson(axis ? [axisUnit, axis] : null);
    },
    fitResult: (model) => {
      const found = model.fitResult();
      return found && Object.entries(found).map(([name, value]) => ({ name, value }));
    },
    indices: (model) => JSON.stringify(model.selectedIndices()),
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
      inspectState(methods, payloads.get(model), catalog.get(id), Object.fromEntries(parseExact(params))),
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
    ...transferOperations(methods),
    analysis: (operation, x) => analysis(methods, options.explainedModel, parseExact(operation), x),
  };
  return (name, ...args) => ops[name](...args);
}
