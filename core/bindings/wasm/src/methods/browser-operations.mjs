import { exactJson, parseExact } from '../json.js';
import { analysis } from './browser-analysis.mjs';
import { explainOperations } from './browser-explain.mjs';
import { optimizerOperations } from './browser-optimizer.mjs';
import { transferOperations } from './browser-transfer.mjs';

const rows = (m) =>
  m ? Array.from({ length: m.rows }, (_, i) => Array.from(m.data.subarray(i * m.cols, (i + 1) * m.cols))) : [];
function receipt(text, X, Y) {
  const { mixing, ...r } = parseExact(text);
  return {
    ...r,
    evaluation_ids: r.evaluation_ids ?? [],
    spectra: rows(X),
    targets: rows(Y),
    parent_ids: r.calibration_ids.map((id, i) => (mixing ? [id, mixing[i].partner] : [id])),
    parent_weights: r.calibration_ids.map((_, i) =>
      mixing ? [mixing[i].primary_weight, 1 - mixing[i].primary_weight] : [1],
    ),
  };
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

/** The pipeline of a fitted recipe, from the envelope of its states. */
function loadFitted(methods, digest, { schema, recipe, states, feature_names: feature_names }) {
  if (schema !== 'nirs4all.n4m.trained_pipeline.v8') throw new Error('The fitted model must be a nirs4all.n4m.trained_pipeline.v8');
  const bytes = states.map(({ n4me_base64: text, sha256, method_id: id }) => {
    const state = Uint8Array.from(atob(text), (char) => char.charCodeAt(0));
    if (digest(state) !== sha256) throw new Error(`The state of ${id} fails its checksum`);
    return state;
  });
  return methods.RolePipeline.fromStates(recipe.pipeline, bytes, { featureNames: feature_names, classNames: states.at(-1).class_names });
}

// Under a preset Methods reads a value equal to the default of the method as absent.
function namedValues(info, params) {
  const given = Object.fromEntries(params);
  const byDefault = (name, value) =>
    JSON.stringify(info.params.find((param) => param.name === name)?.default) === JSON.stringify(value);
  if (given.preset === undefined || byDefault('preset', given.preset)) return given;
  return Object.fromEntries(params.filter(([name, value]) => !byDefault(name, value)));
}

// The callback handles Methods and the JavaScript operators of this command. Core owns the task,
// selected rows, projection and state lifetime. DAG owns every phase and fold.
export function bindOperations(methods, native, options, inspectState) {
  const manifest = methods.manifest(),
    catalog = new Map(manifest.methods.map((m) => [m.method_id, m]));
  const manifest_json = JSON.stringify(manifest);
  const payloads = new WeakMap();
  const create = (id, params) => new (methods.methodClass(id))(parseExact(params));
  const ops = {
    javascript: options.javascript,
    abi: () => methods.abiVersion().slice(0, 2).join('.'),
    version: () =>
      JSON.stringify({
        abi: methods.abiVersion().join('.'),
        version: methods.version(),
        revision: methods.gitRevision(),
        sha256: options.methodsWasmSha256,
      }),
    manifest: () => manifest_json,
    methodInfo: (id) => {
      if (!catalog.has(id)) throw new TypeError('Unknown Methods method ' + id);
      return JSON.stringify(catalog.get(id));
    },
    summary: (values) => methods.preflightSummary(values),
    principalComponents: (x, components) => {
      const { scores, eigenvalues, fullMoments } = methods.preflightPca(x, components);
      return [scores, eigenvalues, Float64Array.from(fullMoments)];
    },
    observing: () => typeof options.on_training_augmentation === 'function',
    augmentation: (...args) => options.on_training_augmentation(receipt(...args)),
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
    fitEntries: (model, names) => {
      const result = model.fitResult();
      const entries = names.map((name) => {
        const value = result?.[name];
        return [name, value?.data ? rows(value) : ArrayBuffer.isView(value) ? Array.from(value) : value];
      });
      return JSON.stringify(Object.fromEntries(entries), (_, v) => {
        if (typeof v === 'bigint') return JSON.rawJSON(v.toString());
        return typeof v === 'number' && !Number.isFinite(v) ? String(v) : v;
      });
    },
    indices: (model) => JSON.stringify(model.selectedIndices()),
    outputColumns: (id, params, columns) => JSON.stringify(create(id, params).outputColumns(columns)),
    id: (model) => model.methodId,
    fittedParams: (model) => exactJson(model.params),
    import: (bytes) => {
      const model = methods.NativeEstimator.fromN4me(bytes);
      payloads.set(model, bytes);
      return model;
    },
    containsTrainingRows: (model) => model.containsTrainingRows(),
    export: (model, allow_training_rows) => model.toN4me({ allowTrainingRows: allow_training_rows }),
    capabilities: (model) =>
      String(inspectState(methods, payloads.get(model), catalog.get(model.methodId), {}).bits),
    check: (model, id, params) =>
      inspectState(methods, payloads.get(model), catalog.get(id), namedValues(catalog.get(id), parseExact(params))),
    rolePipeline: (steps) => methods.RolePipeline.fromSteps(parseExact(steps)),
    roleImport: (steps, states, feature_names) => methods.RolePipeline.fromStates(parseExact(steps), states, { featureNames: feature_names }),
    rowTransform: (pipeline, x, inputs, names) => pipeline.transform(x, names, inputs),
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
    scalars: (entries) => JSON.stringify(entries.filter((e) => e.kind === 'scalar').map((e) => [e.name, Number.isFinite(e.value) ? e.value : String(e.value)])),
    outputs: (entries) => n4mProcedureOutputsJson(wireOutputs(entries)),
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
