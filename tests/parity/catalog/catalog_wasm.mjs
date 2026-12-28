import * as core from 'nirs4all';
import * as m from '@nirs4all/methods';
import { parseExact, exactJson } from '/src/json.js';

await m.loadModule();
const sha = async (file) =>
  Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', await (await fetch(file)).arrayBuffer())), (b) =>
    b.toString(16).padStart(2, '0'),
  ).join('');
const options = { methods: m, methodsWasmSha256: await sha('/methods/n4m.wasm') };
export async function inventory() {
  return {
    ...m.manifest(),
    sha256: options.methodsWasmSha256,
    build: {
      linkage: 'wasm',
      version: m.version(),
      revision: m.gitRevision(),
      rfr: Boolean(m.getModule().ccall('n4m_fanova_backend_available_v1', 'number', [], [])),
      mixeff: Boolean(m.getModule().ccall('n4m_mixed_effects_backend_available_v1', 'number', [], [])),
      core_wasm: await sha('/native/nirs4all_core_wasm_native_bg.wasm'),
    },
  };
}
const mat = (x, rows = x.length) => ({ data: Float64Array.from(x.flat()), rows, cols: x.flat().length / rows });
const rows = (x) =>
  Array.from({ length: x.rows }, (_, i) => Array.from(x.data.slice(i * x.cols, (i + 1) * x.cols)));
const ridge = 'models.regularized.ridge';
const bg = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
  ],
  target = [0, 1, 2, 6];
function predictData(dataset) {
  const copy = structuredClone(dataset),
    d = copy.dataset;
  d.y = null;
  d.groups = null;
  d.partitions.values.fill('predict');
  d.partitions.dtype = '<U7';
  copy.fold_ids.fill(null);
  return copy;
}
core.use_wasm({ methods: m, methodsWasmSha256: options.methodsWasmSha256 });
export async function exchange(text, data) {
  if (text) return core.predict(await core.load_model(text), predictData(data));
  return core.native_json(await core.run(data.pipeline, data.dataset));
}
/** The model of a terminal block of a run, in Methods. */
function restore({ recipe, states, feature_names: feature_names }) {
  const bytes = states.map(({ n4me_base64: text }) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0)));
  const steps = recipe.pipeline.map((step) => (typeof step === 'string' ? { class: step } : step));
  return m.RolePipeline.fromStates(steps.map((step) => ({ methodId: (step.method_id ?? step.class).replace(/^n4m:/, ''), params: step.params ?? {} })), bytes,
    { featureNames: feature_names, classNames: states.at(-1)?.class_names });
}
async function sdk(c, replay) {
  if (c.operation) {
    const { x, ...source } = c.source;
    const { record_json } = await core.command('procedure-charts-run', {}, {
      ...source, x: Array.from(x, (value) => (Number.isFinite(value) ? value : null)), package_id: 'package:wasm:catalog', operation: c.operation,
    });
    return { record: { record_json } };
  }
  if (c.numerical) {
    const operation = structuredClone(c.numerical);
    if (operation.background) {
      const made = await core.run({ steps: [{ method_id: ridge, role: 'regressor', params: {} }], candidates: [{}] },
        await core.dataset(rows({ data: bg, rows: 4, cols: 2 }), Array.from(target)), { prediction_names: ['y'] });
      operation.fitted = made.blocks.at(-1).fitted;
    }
    return { record: await core.command('numerical-procedure-run', {}, { source: c.source, operation, sample_ids: c.sample_ids }) };
  }
  const model = await core.run(c.stack ?? c.pipeline, await core.dataset(c.dataset, null, { operands: c.operands }), { prediction_names: c.prediction_names });
  if (model.blocks) {
    if (!replay) return { record: model };
    const pipeline = restore(model.blocks.at(-1).fitted);
    try {
      const X = mat(c.dataset.dataset.sources[0].array.values), classifier = pipeline.stepsInfo().at(-1).role === 'classifier';
      const cold = { values: classifier ? Array.from(pipeline.predictLabels(X), (v) => [v]) : rows(pipeline.predict(X)) };
      const prob = classifier ? { classes: pipeline.classes(), probabilities: rows(pipeline.predictProba(X)) } : undefined;
      return { record: model, cold, prob };
    } finally {
      pipeline.dispose();
    }
  }
  const cold = replay || c.stack ? await core.predict(await core.load_model(core.native_json(model)), predictData(c.dataset)) : undefined;
  return { record: c.stack ? parseExact(core.native_json(model)) : { training_outcome: model.outcome }, cold };
}
function inputs(d) {
  const a = {};
  for (const [key, name] of Object.entries({
    axis: 'axis',
    sample_weight: 'sampleWeight',
    external_parameter: 'externalParameter',
    groups: 'groups',
    labels: 'labels',
    fold_ids: 'foldIds',
    blocks: 'blocks',
    feature_groups: 'featureGroups',
    draws: 'draws',
  }))
    if (d[key]) a[name] = d[key];
  if (d.target_domain) a.XTarget = mat(d.target_domain);
  return a;
}
// Project the native result independently of Core's chart serializer.
function entry({ kind, name, value }) {
  const number = (v) => (Number.isFinite(v) ? v : String(v));
  if (kind === 'scalar') return { kind, name, value: number(value) };
  if (kind === 'double_matrix')
    return { kind, name, rows: value.rows, cols: value.cols, values: rows(value).map((row) => row.map(number)) };
  return { kind, name, values: Array.from(value) };
}
function direct(c, d) {
  if (c.stack) return stack(c.stack, d);
  if (c.numerical) return { sample_ids: d.train_ids, outputs: numerical(c.numerical, d) };
  let x = mat(d.x),
    probe = mat(d.probe),
    result;
  for (const [i, s] of c.pipeline.steps.entries()) {
    const role = s.role,
      a = i ? {} : inputs(d),
      y = (i || d.first_uses_y) && role !== 'classifier' ? mat(d.y, x.rows) : undefined;
    const params = role === 'augmenter' && y ? { ...s.params, return_lineage: true } : s.params;
    const model = new (m.methodClass(s.method_id))(params);
    if (role === 'procedure') return { sample_ids: d.train_ids, outputs: model.runTyped(x, y, a).map(entry) };
    if (role === 'splitter')
      return model
        .split(x, y, d.groups)
        .map((f) => ({
          train_sample_ids: f.train.map((k) => d.train_ids[k]),
          validation_sample_ids: f.test.map((k) => d.train_ids[k]),
        }));
    if (role === 'augmenter') {
      if (!y) return { values: rows(model.augment(x, d.axis)) };
      const { X, Y, lineage } = model.augment(x, y, d.axis);
      return {
        values: rows(X),
        targets: rows(Y),
        partner_indices: lineage.partnerIndices,
        primary_weights: lineage.primaryWeights,
      };
    }
    try {
      if (role === 'classifier') a.labels = d.y;
      model.fit(x, y, a);
      if (role === 'sample_filter') return { sample_ids: d.train_ids, keep: model.getMask(x, y?.data) };
      if (role === 'transformer' || role === 'selector') {
        x = model.transform(x);
        probe = model.transform(probe);
        result = {
          sample_ids: d.train_ids,
          values: rows(x),
          validation: { sample_ids: d.sample_ids, values: rows(probe) },
        };
        if (role === 'selector') result.feature_ids = model.selectedIndices().sort((a, b) => a - b).map((j) => 'f' + j);
      } else {
        result = {
          sample_ids: d.sample_ids,
          values: role === 'classifier' ? model.predictLabels(probe).map((v) => [v]) : rows(model.predict(probe)),
        };
        if (role === 'classifier' && c.prediction_names)
          Object.assign(result, { classes: model.classes(), probabilities: rows(model.predictProba(probe)) });
      }
    } finally {
      model.dispose();
    }
  }
  return result;
}
function stack(s, d) {
  const inner = [],
    held = d.x.map(() => []),
    full = d.probe.map(() => []);
  for (let fold = 0; fold < 3; fold++) {
    const train = (v) => v.filter((_, i) => i % 2 !== fold),
      valid = (v) => v.filter((_, i) => i % 2 === fold);
    if (fold < 2) inner.push({ train: train(d.train_ids), validation: valid(d.train_ids) });
    for (const b of s.bases) {
      const p = new (m.methodClass(b.method_id))(b.params);
      try {
        p.fit(mat(train(d.x)), mat(train(d.y)), { foldIds: train(d.fold_ids) });
        const values = p.predict(mat(fold < 2 ? valid(d.x) : d.probe)).data;
        (fold < 2 ? valid(held) : full).forEach((row, i) => row.push(values[i]));
      } finally {
        p.dispose();
      }
    }
  }
  const p = new (m.methodClass(ridge))({ alpha: s.ridge_lambda, scale_x: true });
  try {
    p.fit(mat(held), mat(d.y));
    return {
      inner,
      sample_ids: d.sample_ids,
      base_oof: held,
      base_predictions: full,
      values: rows(p.predict(mat(full))),
      meta_training_predictions: d.sample_ids.every((id, i) => id === d.train_ids[i])
        ? rows(p.predict(mat(held)))
        : undefined,
    };
  } finally {
    p.dispose();
  }
}
export async function run(text) {
  const message = parseExact(text),
    c = message.request;
  const check = async (fn) => {
    const start = performance.now();
    try {
      return { status: 'pass', ...(await fn()), elapsed_ns: Math.round((performance.now() - start) * 1e6) };
    } catch (e) {
      return {
        status: 'fail',
        elapsed_ns: Math.round((performance.now() - start) * 1e6),
        reason: String(e) + ' ' + (e.stack?.split('\n')[1] ?? ''),
      };
    }
  };
  const cli = await check(() => ({ output: message.direct.map((f) => direct(c, f)) }));
  const n4a = await check(() => sdk(c, message.replay));
  return exactJson({ schema_version: message.schema_version, fixture: message.fixture, cli, n4a });
}

// Independent calls with ordered fixtures, without the SDK's identity joins.
function numerical(op, d) {
  const X = mat(d.x),
    Y = mat(d.y),
    background = mat(bg);
  if (op.validation_scores) {
    const r = m.fanova(
      X,
      Y,
      Uint32Array.of(0, 2),
      mat([
        [0, 1],
        [0, 1],
      ]),
      {
        n_trees: 12,
        max_depth: 8,
        min_samples_leaf: 2,
        max_features: 0,
        seed: 9007199254740993n,
        max_order: 2,
        max_marginal_evaluations: 1000000,
        X_valid: background,
        y_valid: mat(target),
      },
    );
    const pairs = [
      [null, null],
      [null, null],
      [null, null],
      [null, null],
    ];
    for (const i of r.interactions) pairs[1] = pairs[2] = [i.fraction, i.tree_sd];
    const { validation_r2, ...diagnostics } = r.diagnostics;
    return {
      main_effects: r.feature_importance.map((e) => [e.fraction, e.tree_sd]),
      pair_effects: pairs,
      diagnostics,
    };
  }
  if (op.group_columns) {
    const r = m.mixedEffects(
      X,
      Y,
      { rows: X.rows, cols: 2, data: BigInt64Array.from(d.groups, BigInt) },
      { reml: op.reml },
    );
    return {
      beta: r.beta,
      standard_errors: r.standard_errors,
      covariance: mat(r.covariance),
      variances: r.variances,
      diagnostics: r.diagnostics,
    };
  }
  if (op.kernel) {
    const r = m.preflightNearestNeighbors(X, background, 2);
    return {
      indices: r.indices,
      distances: mat(Array.from(r.distances), X.rows),
      reference_ids: ['b0', 'b1', 'b2', 'b3'],
    };
  }
  let r;
  if (op.model)
    r = m.linearShap({
      X,
      coefficients: mat([2, -3]),
      reference: Float64Array.of(0.5, 0.5),
      intercept: Float64Array.of(1),
      grouping: { featureGroup: Int32Array.of(0, 0), nGroups: 1 },
    });
  else if (op.ensemble)
    r = m.treeShap({
      X,
      trees: {
        treeOffsets: [0, 3],
        feature: [0, -1, -1],
        threshold: Float64Array.of(0.5, 0, 0),
        left: [1, -1, -1],
        right: [2, -1, -1],
        defaultLeft: Uint8Array.of(1, 0, 0),
        cover: Float64Array.of(8, 2, 6),
        value: Float64Array.of(0, 1, 3),
        nOutputs: 1,
        decisionType: 0,
        baseOffset: Float64Array.of(0.25),
        treeScale: 0.5,
      },
    });
  else {
    const p = new m.Ridge();
    try {
      p.fit(background, mat(target));
      r = m.explainModelSync({
        X,
        background,
        predictBatch: (data, rows, cols) => p.predict({ data, rows, cols }).data,
        options: {
          method: 'permutation_shap',
          baseline: 'background',
          n_permutations: 5,
          nCoalitions: 0,
          maxBatchRows: 7,
          seed: 93,
        },
      });
    } finally {
      p.dispose();
    }
  }
  return {
    attributions: r.attributions,
    n_groups: r.nGroups,
    expected: mat(Array.from(r.expected)),
    predictions: mat(Array.from(r.predictions)),
    std_error: op.background ? r.stdError : undefined,
  };
}
