// Models of JavaScript in a recipe of any language. A recipe names `javascript:<module>#<export>`, as
// `./model.mjs#ridge`, whose value is a controller. Core starts `serve` in Node.js for it. The frames are
// those of docs/host_programs.md. A page calls the same controllers directly.
import { check_options } from './dataset.js';

const isFunction = (value) => typeof value === 'function';

/** The functions of an operator. A plain object with the same names is one too.
 *
 * `fit(x, y, params, info)` gives the fitted state, which a page saves as JSON. `predict(state, x)`,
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
    ...check_options(functions, [...calls, 'metadata_only', 'retains_training_rows', 'task', 'multi_output', 'weights', 'params', 'columns']) };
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

const YOURS = 'yours#';

/** The metrics that this program gave as functions or as objects, by the name that its recipes use. */
export const yours = {};

/** A metric as a recipe writes it. A function of the measured and the predicted values, an object
 * with `score` and a class of such objects get a name. A name and an `operator` stay as they are. */
export function metric_step(metric) {
  if (!isFunction(metric) && !isFunction(metric?.score)) return metric;
  let name = Object.keys(yours).find((one) => yours[one] === metric);
  if (name === undefined) {
    const own = isFunction(metric) ? metric.name : metric.constructor.name, word = /^(?!Object$)\w+$/.test(own) ? own : 'metric';
    name = YOURS + word;
    for (let more = 2; Object.hasOwn(yours, name); more++) name = `${YOURS}${word}_${more}`;
    yours[name] = metric;
  }
  return { class: `javascript:${name}` };
}

/** Answer Core about the metric `found`. With one target it receives two lists of numbers, and with
 * several ones two lists of rows. A class is its place in the classes of the run, whose names are in
 * `class_names`, a list for each target. `origin` has the library of the metric, or the code of its file. */
export function call_metric({ action, operator, params, rows }, found, predicted, measured, origin) {
  if (found === undefined) throw new Error(`The metric ${operator} was a function of another program: export it from a module, and write operator('./metrics.mjs#${operator.replace(YOURS, '')}')`);
  if (action === 'describe') return [{ operator: isFunction(found) || isFunction(found?.score) ? { roles: [], ...origin } : null }];
  const shaped = (values, [count, width]) => (width === 1 ? values : Array.from({ length: count }, (_, row) => values.subarray(row * width, (row + 1) * width)));
  const given = [shaped(measured, rows.y), shaped(predicted, rows.x), params, { class_names: rows.class_names ?? [] }];
  const metric = found.prototype?.score ? new found(params) : found;
  return after(isFunction(metric.score) ? metric.score(...given) : metric(...given), (value) => {
    if (typeof value !== 'number') throw new TypeError(`The metric ${operator} gave ${typeof value}: it must give one number`);
    return [{ result: Number.isFinite(value) ? value : null }];
  });
}

const MARK = 'N4AHOST1';
const TASKS = { regressor: 'regression', classifier: 'classification' };

function described(made, origin, params) {
  const isModel = made.predict || made.predict_proba;
  const roles = isModel ? Object.keys(TASKS).filter((role) => made.task.includes(TASKS[role]))
    : made.split ? ['splitter'] : made.keep ? ['sample_filter'] : ['transformer', 'augmenter'];
  const labels = [made.transform, made.predict, made.predict_proba].some((f) => f?.length > 2);
  return {
    roles, ...origin,
    capabilities: [...labels ? ['labelled_rows'] : [], ...made.fit ? [] : ['stateless'], ...made.params ? [] : ['open_params'],
      ...made.retains_training_rows ? ['retains_training_rows'] : []],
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
    retains_training_rows: key === 'KNN',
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

// Literal imports also let a bundler find the libraries of a page.
const libraries = new Map([
  ['ml', () => import('ml')],
  ['ml-cart', () => import('ml-cart')],
  ['ml-random-forest', () => import('ml-random-forest')],
  ['ml-knn', () => import('ml-knn')],
  ['ml-pca', () => import('ml-pca')],
]);

const from_library = (operator) => libraries.has(operator.split('#')[0]);

async function exported(operator, resolve) {
  const [name, member = 'default'] = operator.split('#');
  const found = (await (libraries.get(name)?.() ?? resolve(name)))[member];
  if (found === undefined) throw new Error(`${name} exports no ${member}`);
  return found;
}

// A page needs the result immediately. Node also accepts a promise.
const after = (value, use) => isFunction(value?.then) ? value.then(use) : use(value);

// Each call has its own controller: what a factory keeps in its closure never passes from one fit to another.
function controllerOf(operator, found) {
  if (!isFunction(found)) return controller(found);
  const [name, member] = operator.split('#');
  if (from_library(operator)) return mlController(name === 'ml-knn' ? 'KNN' : member, found);
  if (found.prototype?.fit) {
    // Each fit has its own instance. A saved instance keeps its fields, and gets its methods here.
    const apply = (method) => found.prototype[method] && ((state, x, info) =>
      Object.create(found.prototype, Object.getOwnPropertyDescriptors(state))[method](x, info));
    return controller({
      fit(x, y, params, info) {
        const instance = new found(params);
        return after(instance.fit(x, y, params, info), () => ({ ...instance }));
      },
      predict: apply('predict'), predict_proba: apply('predict_proba'), transform: apply('transform'),
      task: found.task ?? 'regression', params: found.params, retains_training_rows: found.retains_training_rows,
    });
  }
  return found.length ? controller({ transform: (params, x, info) => found(x, params, info) }) : after(found(), controller);
}

const json = {
  serialize: (model, check) => new TextEncoder().encode(JSON.stringify(model, check)),
  deserialize: (bytes) => JSON.parse(new TextDecoder().decode(bytes)),
};
// JSON would change these values without a word.
const kept = {
  ...json,
  serialize: (model) => json.serialize(model, function (key, value) {
    const held = this[key], kind = held && typeof held === 'object' && Object.getPrototypeOf(held);
    if (typeof held === 'number' ? !Number.isFinite(held) : kind ? kind !== Object.prototype && kind !== Array.prototype : isFunction(held) || held === undefined && Array.isArray(this))
      throw new TypeError(`The fitted state has ${kind ? `a ${held.constructor.name}` : isFunction(held) ? 'a function' : held} in ${key}. A page saves finite numbers, text, lists and plain objects`);
    return value;
  }),
};

function controllers(serializer = kept) {
  const matrix = (values, shape) => values && { rows: shape[0], cols: shape[1], values };
  const written = (values, rows) => {
    const table = Array.from(values, (row) => (typeof row === 'number' ? [row] : Array.from(row))), width = table[0]?.length;
    if (table.length !== rows || table.some((row) => row.length !== width)) throw new Error(`the model gives ${table.length} rows for ${rows}`);
    const block = new Uint8Array(rows * width * 8), view = new DataView(block.buffer);
    table.flat().forEach((value, i) => view.setFloat64(i * 8, value, true));
    return [{ shape: [rows, width] }, block];
  };
  const fitted = new Map();
  let last = 0;
  const keep = (model, more) => { fitted.set(++last, model); return [{ handle: last, ...model.classes && { classes: model.classes }, ...more }]; };
  return (call, made, x, y, state, origin) => {
    const { action, operator, handle, rows = {}, task = {} } = call;
    if (action === 'release') { fitted.delete(handle); return [{}]; }
    if (action === 'describe') {
      return [{ operator: described(made, origin, completed(made, call)) }];
    }
    const codec = from_library(operator) ? json : serializer;
    if (action === 'load') return keep(codec.deserialize(state));
    const model = fitted.get(handle);
    if (action === 'export') return [{}, codec.serialize(model)];
    const inputs = matrix(x, rows.x), targets = matrix(y, rows.y);
    const info = { seed: task.seed ?? 0, sample_ids: rows.sample_ids, metadata: rows.metadata, groups: rows.groups ?? rows.group_names, axis: rows.axis };
    if (action === 'split') {
      return after(made.split(inputs, targets, completed(made, call), info),
        (folds) => [{ folds, seeded: made.split.length > 3 ? ['info.seed'] : [] }]);
    }
    if (action === 'mask') {
      return after(made.keep(model.state, inputs, targets, info), (kept) => written(Array.from(kept, Number), inputs.rows));
    }
    if (action === 'fit') {
      const params = completed(made, call);
      const classes = task.role === 'classifier' ? [...new Set(targets.values)].sort((a, b) => a - b) : undefined;
      if (targets?.cols > 1 && TASKS[task.role] && !made.multi_output) throw new Error(`${operator} learns one target, and the dataset has ${targets.cols}`);
      const fitInfo = { ...info, classes, task: TASKS[task.role] ?? 'transformation', weights: rows.sample_weight };
      const learned = made.fit ? made.fit(inputs, targets, params, fitInfo) : params;
      return after(learned, (state) => keep({ state, ...classes && { classes } }, made.fit?.length > 3 ? { seeded: ['info.seed'] } : {}));
    }
    if (action === 'predict_proba' && !made.predict_proba) return [{}];
    const use = { predict: made.predict ?? made.predict_proba, predict_proba: made.predict_proba, transform: made.transform }[action];
    if (!use) throw new Error(`the JavaScript program does not answer ${action}`);
    return after(use(model.state, inputs, { ...info, classes: model.classes }), (found) => {
      if (action === 'predict' && !made.predict) found = Array.from(found, (row) => model.classes[row.indexOf(Math.max(...row))]);
      return written(found, rows.x[0]);
    });
  };
}

const without_controller = ({ action }) => ['load', 'export', 'release'].includes(action);
const of_metric = ({ task }) => task?.role === 'metric';

// Node accepts local paths on both hosts, including absolute Windows drive paths.
const isModuleFile = (name, path) => name.startsWith('.') || path.isAbsolute(name);

/** Resolve the operators before Core starts the synchronous command. */
export async function page_controllers(names, operators = {}) {
  const loaded = new Map(), act = controllers();
  for (const operator of names) {
    const found = Object.hasOwn(operators, operator) ? operators[operator] : await exported(operator, async (name) => {
      const base = globalThis.document?.baseURI ?? globalThis.location?.href;
      let url;
      if (base === undefined) {
        const [path, { pathToFileURL }] = await Promise.all([import('node:path'), import('node:url')]);
        if (isModuleFile(name, path)) url = pathToFileURL(name);
      } else if (/^[./]/.test(name)) {
        const source = new URL(name, base);
        if (source.origin === new URL(base).origin) url = source;
      }
      if (!url) throw new Error(`Give ${operator} in use_wasm({ operators })`);
      return import(/* @vite-ignore */ url.href);
    });
    loaded.set(operator, from_library(operator) ? await controllerOf(operator, found) : found);
  }
  return (fields, x, y, state) => {
    const call = JSON.parse(fields);
    const found = loaded.get(call.operator);
    const made = without_controller(call) || of_metric(call) ? undefined : controllerOf(call.operator, found);
    const library = from_library(call.operator ?? '') ? call.operator.split('#')[0] : null;
    const answer = of_metric(call) ? call_metric(call, found, x, y, { library }) : isFunction(made?.then) ? made : act(call, made, x, y, state, { library });
    if (answer.then) {
      answer.catch(() => {});
      throw new TypeError(`${call.operator} must answer ${call.action} synchronously in a page`);
    }
    return [JSON.stringify(answer[0]), answer[1]];
  };
}

/** Answer the calls of Core on the standard input, until it ends. */
export async function serve() {
  const [{ existsSync, readFileSync, readSync, writeSync }, v8, path, { pathToFileURL }, { createHash }] = await Promise.all([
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
  // The package of an operator with its version, or a digest of a module of the user. Core warns when it changed since the training.
  const originOf = (operator) => {
    const [name] = operator.split('#');
    if (isModuleFile(name, path)) return { code: createHash('sha256').update(readFileSync(path.resolve(name))).digest('hex').slice(0, 12) };
    const places = [];
    for (let folder = new URL('.', import.meta.resolve(name)); folder.href !== places.at(-1)?.href; folder = new URL('..', folder)) places.push(folder);
    const packages = places.map((folder) => new URL('package.json', folder)).filter((file) => file.protocol === 'file:' && existsSync(file));
    const own = packages.map((file) => JSON.parse(readFileSync(file))).find((one) => one.name && one.version);
    return own && { library: `${own.name} ${own.version}` };
  };
  // Share JSON state with a page. Node also accepts values such as Maps, typed arrays and cycles.
  const act = controllers({
    serialize(model) { try { return kept.serialize(model); } catch { return v8.serialize(model); } },
    // The JSON object starts with '{'. V8 writes a binary header.
    deserialize: (bytes) => bytes[0] === '{'.charCodeAt(0) ? json.deserialize(bytes) : v8.deserialize(bytes),
  });
  const resolve = (name) => import(isModuleFile(name, path) ? pathToFileURL(name).href : name);
  const values = (block) => block && Float64Array.from({ length: block.length / 8 }, (_, i) => block.readDoubleLE(i * 8));
  const respond = async (call, x, y, state) => {
    const { action, operator } = call;
    if (action === 'render') {
      const draw = await exported(operator, resolve);
      const picture = await draw(call.params.chart);
      if (typeof picture === 'string')
        return [{ result: /^\s*(?:<\?xml[^>]*>\s*)?<svg\b/i.test(picture) ? 'svg' : 'html' }, Buffer.from(picture)];
      return [{ result: picture.format }, Buffer.from(picture.content)];
    }
    if (operator?.startsWith(YOURS)) {
      const { ADDRESS, askCaller } = await import('./callers.js');
      return process.env[ADDRESS] ? askCaller(process.env[ADDRESS], call, x, y) : call_metric(call);
    }
    if (of_metric(call)) return call_metric(call, await exported(operator, resolve), values(x), values(y), action === 'describe' ? originOf(operator) : undefined);
    const made = without_controller(call) ? undefined : await controllerOf(operator, await exported(operator, resolve));
    return act(call, made, values(x), values(y), state, action === 'describe' ? originOf(operator) : undefined);
  };
  answer({ protocol: 1, language: 'javascript', version: `Node.js ${process.versions.node}` });
  for (let head; (head = read(32));) {
    const parts = [0, 8, 16, 24].map((at) => Number(head.readBigInt64LE(at))).map((size) => (size < 0 ? null : read(size)));
    try {
      answer(...await respond(JSON.parse(parts[0].toString()), ...parts.slice(1)));
    } catch (error) {
      answer({ error: { message: String(error?.message ?? error), refused: true } });
    }
  }
}
