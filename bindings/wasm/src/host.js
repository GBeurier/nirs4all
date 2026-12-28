// Models of JavaScript in a recipe of any language. A recipe names `javascript:<module>#<export>`, as
// `./model.mjs#ridge`, whose value is a controller. Core starts `serve` in Node.js for it. The frames are
// those of docs/host_programs.md. A web page cannot start a program.
import { check_options } from './dataset.js';

const isFunction = (value) => typeof value === 'function';

/** The functions of an operator. A plain object with the same names is one too.
 *
 * `fit(x, y, params, info)` gives the fitted state, which `v8.serialize` can write. `predict(state, x)`,
 * `predict_proba(state, x)` and `transform(state, x)` give one number or one row for each row of `x`. `x` and
 * `y` are `{ rows, cols, values }`, row after row. `info` has the seed, weights, classes, task, groups, metadata, sample ids and axis.
 * `split(x, y, params, info)` gives folds of train and validation indices from zero. `keep(state, x, y, info)`
 * gives one boolean per row. With `metadata_only`, a filter reads only the metadata before the split.
 * `Math.random` takes no seed: a model that draws makes its numbers from `info.seed`.
 *
 * `task` is `regression`, `classification` or both. `multi_output` is for a model of several targets and
 * `weights` for one that reads sample weights. `params` are the parameters with their defaults: a
 * recipe with another name is refused, and a search reads them.
 *
 * `columns` says how many columns a transformation gives, for `pipeline_columns`: `{ form: 'exact' }` for as many as
 * it receives, `{ form: 'exact', columns: 5 }`, `{ form: 'at_most', columns: 5 }`, or a function of the parameters.
 * `exact` is a promise for every fit: a recipe that needs more columns is refused before the first one. */
export function controller(functions) {
  const calls = ['fit', 'predict', 'predict_proba', 'transform', 'keep', 'split'];
  const made = { task: 'regression', multi_output: false, weights: false,
    ...check_options(functions, [...calls, 'metadata_only', 'task', 'multi_output', 'weights', 'params', 'columns']) };
  for (const name of calls)
    if (made[name] !== undefined && !isFunction(made[name])) throw new TypeError(`${name} must be a function`);
  if (made.metadata_only && (!made.keep || made.fit)) throw new TypeError('metadata_only needs keep without fit');
  if (made.split || made.keep) {
    if (made.split && (made.keep || made.fit) || made.predict || made.predict_proba || made.transform)
      throw new TypeError('Give a splitter, a filter, a transformation or a model');
  } else if (!made.transform && !(made.fit && (made.predict || made.predict_proba)))
    throw new TypeError('A model needs fit, and predict or predict_proba; a transformation needs transform');
  made.task = [made.task].flat();
  if (!made.task.every((task) => ['regression', 'classification'].includes(task))) throw new TypeError('task is regression or classification');
  return made;
}

const MARK = 'N4AHOST1';
const TASKS = { regressor: 'regression', classifier: 'classification' };

function described(made, code, params) {
  const isModel = made.predict || made.predict_proba;
  const roles = isModel ? Object.keys(TASKS).filter((role) => made.task.includes(TASKS[role]))
    : made.split ? ['splitter'] : made.keep ? ['sample_filter'] : ['transformer', 'augmenter'];
  const labels = [made.transform, made.predict, made.predict_proba].some((f) => f?.length > 2);
  return {
    roles, library: null, code,
    capabilities: [...labels ? ['labelled_rows'] : [], ...made.fit ? [] : ['stateless'], ...made.params ? [] : ['open_params']],
    params: Object.entries(made.params ?? {}).map(([name, value]) => ({ name, type: 'any', default: value })),
    inputs: made.metadata_only ? { x: 'none', y: 'none', metadata: 'required' }
      : { groups: 'optional', y: isModel ? 'required' : 'optional', sample_weight: made.weights ? 'optional' : 'none' },
    columns: isFunction(made.columns) ? made.columns(params) : made.columns,
  };
}

/** The parameters of the recipe, with the defaults of the others. */
function completed(made, { operator, params }) {
  for (const name of Object.keys(params ?? {}))
    if (made.params && !Object.hasOwn(made.params, name)) throw new Error(`${operator} has no parameter ${name}: it has ${Object.keys(made.params).join(', ')}`);
  // Undefined leaves the library's own default in effect.
  return Object.fromEntries(Object.entries({ ...made.params, ...params }).filter(([, value]) => value !== undefined));
}

// The ml.js adapters take arrays of rows and save the library's own model.
async function mlController(key, found) {
  const { create_ml_js_estimator, create_ml_js_pca } = await import('./ml-estimator-adapters.js');
  const ml = { [key]: found };
  // ml.js ignores unknown options. Name the ones its constructors read, without setting their defaults.
  const parameters = (...names) => Object.fromEntries(names.map((name) => [name, undefined]));
  const arrays = ({ rows, cols, values }) => Array.from({ length: rows }, (_, i) => Array.from(values.subarray(i * cols, (i + 1) * cols)));
  if (key === 'PCA') return controller({
    params: parameters('center', 'scale', 'isCovarianceMatrix', 'method', 'nCompNIPALS', 'ignoreZeroVariance'),
    fit: (x, y, params) => JSON.stringify(create_ml_js_pca({ ml, params }).fit(arrays(x)).toJSON()),
    transform: (state, x) => create_ml_js_pca({ ml }).load(JSON.parse(state)).transform(arrays(x)),
  });
  const estimator_name = key === 'KNN' ? 'KNeighborsClassifier' : key.replace(/Regression$/, 'Regressor');
  const estimator = (params) => create_ml_js_estimator({ ml, estimator_name, params });
  const fit = (x, y, params) => estimator(params).fit(arrays(x), Array.from(y.values)).toJSON();
  return controller({
    params: key === 'KNN' ? parameters('k', 'distance')
      : key.startsWith('DecisionTree') ? parameters('gainFunction', 'splitFunction', 'minNumSamples', 'maxDepth', 'gainThreshold')
      : parameters('maxFeatures', 'replacement', 'seed', 'nEstimators', 'treeOptions', 'useSampleBagging', 'noOOB', 'maxSamples',
        ...key === 'RandomForestRegression' ? ['selectionMethod'] : []),
    task: estimator_name.endsWith('Classifier') ? 'classification' : 'regression',
    fit: key.startsWith('RandomForest') ? (x, y, params, info) => fit(x, y, { seed: info.seed, ...params }) : fit,
    predict: (state, x) => estimator().load(state).predict(arrays(x)),
    predict_proba: key === 'RandomForestClassifier'
      ? (state, x, { classes }) => estimator().load(state).predict_proba(arrays(x), classes) : undefined,
  });
}

/** Answer the calls of Core on the standard input, until it ends. */
export async function serve() {
  const [{ readFileSync, readSync, writeSync }, v8, path, { pathToFileURL }, { createHash }] = await Promise.all([
    import('node:fs'), import('node:v8'), import('node:path'), import('node:url'), import('node:crypto'),
  ]);
  const read = (size) => {
    const block = Buffer.alloc(size);
    for (let done = 0; done < size;) {
      const count = readSync(0, block, done, size - done, null);
      if (!count) return null;
      done += count;
    }
    return block;
  };
  const answer = (fields, block) => {
    const text = Buffer.from(JSON.stringify(fields)), sizes = Buffer.alloc(16);
    sizes.writeBigInt64LE(BigInt(text.length), 0);
    sizes.writeBigInt64LE(BigInt(block ? block.length : -1), 8);
    const frame = Buffer.concat([Buffer.from(MARK), sizes, text, block ?? Buffer.alloc(0)]);
    for (let done = 0; done < frame.length;) done += writeSync(1, frame, done);
  };
  const matrix = (block, shape) => block && {
    rows: shape[0], cols: shape[1], values: Float64Array.from({ length: block.length / 8 }, (_, i) => block.readDoubleLE(i * 8)),
  };
  const isFile = (operator) => /^[./]/.test(operator);
  const exported = async (operator) => {
    const [name, member = 'default'] = operator.split('#');
    const found = (await import(isFile(name) ? pathToFileURL(path.resolve(name)).href : name))[member];
    if (found === undefined) throw new Error(`${name} exports no ${member}`);
    return { name, member, found };
  };
  const controllerOf = async (operator) => {
    const { name, member, found } = await exported(operator);
    if (!isFunction(found)) return controller(found);
    if (['ml', 'ml-cart', 'ml-random-forest', 'ml-knn', 'ml-pca'].includes(name))
      return mlController(name === 'ml-knn' ? 'KNN' : member, found);
    return controller(found.length ? { transform: (params, x, info) => found(x, params, info) } : await found());
  };
  // A digest of a module of the user. Core warns when it changed since the training.
  const codeOf = (operator) => (isFile(operator)
    ? createHash('sha256').update(readFileSync(path.resolve(operator.split('#')[0]))).digest('hex').slice(0, 12) : null);
  const written = (values, rows) => {
    const table = Array.from(values, (row) => (typeof row === 'number' ? [row] : Array.from(row))), width = table[0]?.length;
    if (table.length !== rows || table.some((row) => row.length !== width)) throw new Error(`the model gives ${table.length} rows for ${rows}`);
    const block = Buffer.alloc(rows * width * 8);
    table.flat().forEach((value, i) => block.writeDoubleLE(value, i * 8));
    return [{ shape: [rows, width] }, block];
  };
  const fitted = new Map();
  let last = 0;
  const keep = (model, more) => { fitted.set(++last, model); return [{ handle: last, ...model.classes && { classes: model.classes }, ...more }]; };
  const act = async (call, x, y, state) => {
    const { action, operator, handle, rows = {}, task = {} } = call;
    if (action === 'release') { fitted.delete(handle); return [{}]; }
    if (action === 'render') {
      const { found: draw } = await exported(operator);
      const picture = await draw(call.params.chart);
      if (typeof picture === 'string')
        return [{ result: /^\s*(?:<\?xml[^>]*>\s*)?<svg\b/i.test(picture) ? 'svg' : 'html' }, Buffer.from(picture)];
      return [{ result: picture.format }, Buffer.from(picture.content)];
    }
    if (action === 'describe') {
      const made = await controllerOf(operator);
      return [{ operator: described(made, codeOf(operator), completed(made, call)) }];
    }
    if (action === 'load') return keep(v8.deserialize(state));
    const model = fitted.get(handle);
    if (action === 'export') return [{}, v8.serialize(model)];
    const made = await controllerOf(operator);
    const inputs = matrix(x, rows.x), targets = matrix(y, rows.y);
    const info = { seed: task.seed ?? 0, sample_ids: rows.sample_ids, metadata: rows.metadata, groups: rows.groups ?? rows.group_names, axis: rows.axis };
    if (action === 'split') {
      const folds = await made.split(inputs, targets, completed(made, call), info);
      return [{ folds, seeded: made.split.length > 3 ? ['info.seed'] : [] }];
    }
    if (action === 'mask') {
      const kept = await made.keep(model.state, inputs, targets, info);
      return written(Array.from(kept, Number), inputs.rows);
    }
    if (action === 'fit') {
      const params = completed(made, call);
      const classes = task.role === 'classifier' ? [...new Set(targets.values)].sort((a, b) => a - b) : undefined;
      if (targets?.cols > 1 && TASKS[task.role] && !made.multi_output) throw new Error(`${operator} learns one target, and the dataset has ${targets.cols}`);
      const fitInfo = { ...info, classes, task: TASKS[task.role] ?? 'transformation', weights: rows.sample_weight };
      const learned = made.fit ? await made.fit(inputs, targets, params, fitInfo) : params;
      return keep({ state: learned, classes }, made.fit?.length > 3 ? { seeded: ['info.seed'] } : {});
    }
    if (action === 'predict_proba' && !made.predict_proba) return [{}];
    const use = { predict: made.predict ?? made.predict_proba, predict_proba: made.predict_proba, transform: made.transform }[action];
    if (!use) throw new Error(`the JavaScript program does not answer ${action}`);
    let found = await use(model.state, inputs, { ...info, classes: model.classes });
    if (action === 'predict' && !made.predict) found = Array.from(found, (row) => model.classes[row.indexOf(Math.max(...row))]);
    return written(found, rows.x[0]);
  };
  answer({ protocol: 1, language: 'javascript', version: `Node.js ${process.versions.node}` });
  for (let head; (head = read(32));) {
    const parts = [0, 8, 16, 24].map((at) => Number(head.readBigInt64LE(at))).map((size) => (size < 0 ? null : read(size)));
    try {
      answer(...await act(JSON.parse(parts[0].toString()), ...parts.slice(1)));
    } catch (error) {
      answer({ error: { message: String(error?.message ?? error), refused: true } });
    }
  }
}
