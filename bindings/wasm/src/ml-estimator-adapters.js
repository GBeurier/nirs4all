/** Optional classical-ML libraries. Numerical work stays in the selected library. */

import { create_async_js_estimator_controller, create_js_estimator_controller } from './js-estimator-controller.js';

const MLJS_MODELS = Object.freeze({
  RandomForestRegressor: { exportName: 'RandomForestRegression', training: 'train' },
  RandomForestClassifier: { exportName: 'RandomForestClassifier', training: 'train' },
  DecisionTreeRegressor: { exportName: 'DecisionTreeRegression', training: 'train' },
  DecisionTreeClassifier: { exportName: 'DecisionTreeClassifier', training: 'train' },
  KNeighborsClassifier: { exportName: 'KNN', training: 'constructor' },
});

const SCIKITJS_SYNC_MODELS = new Set(['DecisionTreeRegressor', 'DecisionTreeClassifier']);

function normalizeOutput(output, method) {
  if (output && typeof output.then === 'function') {
    return output.then((value) => normalizeOutput(value, method));
  }
  if (output && typeof output.arraySync === 'function') {
    const values = output.arraySync();
    output.dispose?.();
    return values;
  }
  if (output && typeof output.to2DArray === 'function') return output.to2DArray();
  if (ArrayBuffer.isView(output)) return Array.from(output);
  if (!Array.isArray(output)) throw new TypeError(`${method}() must return an array or tensor.`);
  return output;
}

function resolved(name, value) {
  if (typeof value !== 'function') throw new TypeError(`The selected library has no ${name} estimator.`);
  return value;
}

// Worker postMessage/structuredClone strips ml-matrix prototypes from CART
// leaves. ml-cart.load accepts a dense array and rebuilds the matrix itself.
function restoreClassifierLeaves(payload) {
  const restoreNode = (node) => {
    if (!node || typeof node !== 'object') return node;
    const distribution = node.distribution;
    let repaired = distribution;
    if (distribution && !Array.isArray(distribution)
      && typeof distribution.maxRowIndex !== 'function'
      && Number.isInteger(distribution.rows) && Number.isInteger(distribution.columns)
      && Array.isArray(distribution.data)) {
      repaired = distribution.data.map((row) => Array.from(
        { length: distribution.columns }, (_, column) => row[column],
      ));
      if (repaired.length !== distribution.rows
        || repaired.some((row) => row.some((value) => !Number.isFinite(value)))) {
        throw new TypeError('Invalid ml.js classifier leaf distribution.');
      }
    }
    return { ...node, ...(repaired !== distribution ? { distribution: repaired } : {}),
      ...(node.left ? { left: restoreNode(node.left) } : {}),
      ...(node.right ? { right: restoreNode(node.right) } : {}) };
  };
  if (payload?.name === 'RFClassifier') {
    return { ...payload, baseModel: { ...payload.baseModel,
      estimators: payload.baseModel.estimators.map((tree) => ({
        ...tree, root: restoreNode(tree.root),
      })) } };
  }
  if (payload?.name === 'DTClassifier') return { ...payload, root: restoreNode(payload.root) };
  return payload;
}

/** Load the browser-oriented ml.js collection only when a consumer needs it. */
export async function load_ml_js() {
  try {
    return await import('ml');
  } catch (error) {
    if (error?.code !== 'ERR_MODULE_NOT_FOUND') throw error;
    throw new Error('Install the optional ml package to use ml.js estimators.', { cause: error });
  }
}

/**
 * Scikitjs 1.x needs TensorFlow.js 3.x. Its ESM package has extensionless
 * imports that Node cannot resolve, so Node uses its published CJS entrypoint.
 */
export async function load_scikit_js(tensorflow = null) {
  let sk;
  try {
    const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);
    sk = isNode ? await import(/* @vite-ignore */ 'scikitjs/node') : await import('scikitjs');
    const tfModule = tensorflow ?? await import('@tensorflow/tfjs');
    sk = sk.default ?? sk;
    sk.setBackend(tfModule.default ?? tfModule);
  } catch (error) {
    if (error?.code !== 'ERR_MODULE_NOT_FOUND') throw error;
    throw new Error('Install optional scikitjs and @tensorflow/tfjs packages.', { cause: error });
  }
  return sk;
}

/** Structural sklearn-style estimator: get/set parameters, fit, predict, transform. */
export function create_ml_js_estimator({ ml, estimator_name, params = {} }) {
  const spec = MLJS_MODELS[estimator_name];
  if (!spec) throw new RangeError(`Unsupported ml.js estimator '${estimator_name}'.`);
  const Constructor = resolved(spec.exportName, ml?.[spec.exportName]);
  let options = { ...params };
  let model = null;
  const api = {
    get_params() { return { ...options }; },
    set_params(next) { options = { ...options, ...next }; model = null; return api; },
    clone() { return create_ml_js_estimator({ ml, estimator_name, params: options }); },
    fit(X, y) {
      if (spec.training === 'constructor') {
        model = new Constructor(X, y, options);
      } else {
        model = new Constructor(options);
        model.train(X, y);
      }
      return api;
    },
    predict(X) {
      if (!model) throw new Error('Fit or restore this ml.js estimator first.');
      return normalizeOutput(model.predict(X), 'predict');
    },
    /**
     * Class probabilities of a random-forest classifier: the share of trees voting
     * for each class, in the order of the caller's declared class labels (each row
     * sums to 1). ml.js predictProbability() is not used: its vote reduction has no
     * initial value, so it drops the first tree's vote.
     */
    predict_proba(X, classes) {
      if (estimator_name !== 'RandomForestClassifier') {
        throw new Error(`predict_proba is available for RandomForestClassifier, not ${estimator_name}.`);
      }
      if (!model) throw new Error('Fit or restore this ml.js estimator first.');
      if (!Array.isArray(classes) || classes.length < 2 || new Set(classes).size !== classes.length) {
        throw new TypeError('predict_proba needs at least two distinct declared class labels.');
      }
      const index = new Map(classes.map((label, position) => [label, position]));
      const votes = model.predictionValues(X);
      const rows = votes.rows, trees = votes.columns;
      return Array.from({ length: rows }, (_, row) => {
        const shares = new Array(classes.length).fill(0);
        for (const vote of votes.getRow(row)) {
          const position = index.get(vote);
          if (position === undefined) throw new Error(`A tree voted for undeclared class ${vote}.`);
          shares[position] += 1;
        }
        return shares.map((count) => count / trees);
      });
    },
    toJSON() {
      if (!model) throw new Error('Fit this ml.js estimator before export.');
      const payload = model.toJSON();
      // ml-knn relies on KDTree.toJSON() to flatten its root. Worker transfer
      // strips that method, so flatten before handing the artifact to a host.
      return estimator_name === 'KNeighborsClassifier'
        ? JSON.parse(JSON.stringify(payload)) : payload;
    },
    load(payload) {
      // ml-knn.load() mutates every tree node by adding parent links. Keep the
      // caller's persisted artifact acyclic so it remains JSON serializable.
      model = Constructor.load(restoreClassifierLeaves(
        estimator_name === 'KNeighborsClassifier' ? structuredClone(payload) : payload,
      ));
      return api;
    },
  };
  return api;
}

/** PCA is fitted by its constructor in ml.js; expose a TransformerMixin-like API. */
export function create_ml_js_pca({ ml, params = {} }) {
  const Constructor = resolved('PCA', ml?.PCA);
  let options = { ...params };
  let model = null;
  const api = {
    get_params() { return { ...options }; },
    set_params(next) { options = { ...options, ...next }; model = null; return api; },
    clone() { return create_ml_js_pca({ ml, params: options }); },
    fit(X) { model = new Constructor(X, options); return api; },
    transform(X) {
      if (!model) throw new Error('Fit or restore PCA before transform.');
      return normalizeOutput(model.predict(X), 'transform');
    },
    fit_transform(X) { return api.fit(X).transform(X); },
    inverse_transform(X) {
      if (!model) throw new Error('Fit or restore PCA before inverse_transform.');
      return normalizeOutput(model.invert(X), 'inverse_transform');
    },
    toJSON() {
      if (!model) throw new Error('Fit PCA before export.');
      return model.toJSON();
    },
    load(payload) { model = Constructor.load(payload); return api; },
  };
  return api;
}

/** Bind a supported ml.js classifier/regressor to native DAG-ML folds and phases. */
export function create_ml_js_controller({ ml, estimator_name, controller_id, ...options }) {
  if (!ml) throw new TypeError('Load ml.js once with load_ml_js(), then pass the module to this synchronous controller factory.');
  const module = ml;
  if (!MLJS_MODELS[estimator_name]) throw new RangeError(`Unsupported ml.js estimator '${estimator_name}'.`);
  return create_js_estimator_controller({
    ...options,
    controller_id: controller_id ?? `controller:mljs.${estimator_name.toLowerCase()}`,
    create_estimator: ({ params, seed }) => {
      const { n_estimators, n_neighbors, ...rest } = params;
      return create_ml_js_estimator({
        ml: module, estimator_name,
        params: {
          ...rest,
          ...(n_estimators == null ? {} : { nEstimators: n_estimators }),
          ...(n_neighbors == null ? {} : { k: n_neighbors }),
          seed,
        },
      });
    },
    restore_estimator: (payload) => create_ml_js_estimator({ ml: module, estimator_name }).load(payload),
  });
}

/**
 * Scikitjs host facade. Its sync and async estimators keep their own fit
 * semantics; output tensors are converted to arrays at the JS boundary.
 */
export function create_scikit_js_estimator({ scikit_js, estimator_name, params = {} }) {
  const Constructor = resolved(estimator_name, scikit_js?.[estimator_name]);
  let options = { ...params };
  let model = new Constructor(options);
  const api = {
    get_params() { return { ...options }; },
    set_params(next) { options = { ...options, ...next }; model = new Constructor(options); return api; },
    clone() { return create_scikit_js_estimator({ scikit_js, estimator_name, params: options }); },
    fit(X, y) {
      const result = model.fit(X, y);
      return result && typeof result.then === 'function' ? result.then(() => api) : api;
    },
    predict(X) {
      if (typeof model.predict !== 'function') throw new TypeError(`${estimator_name} has no predict().`);
      return normalizeOutput(model.predict(X), 'predict');
    },
    transform(X) {
      if (typeof model.transform !== 'function') throw new TypeError(`${estimator_name} has no transform().`);
      return normalizeOutput(model.transform(X), 'transform');
    },
    fit_transform(X, y) {
      const trained = api.fit(X, y);
      return trained && typeof trained.then === 'function'
        ? trained.then(() => api.transform(X)) : api.transform(X);
    },
    toJSON() { return model.toJSON(); },
    async load(payload) { model = await scikit_js.fromJSON(payload); return api; },
  };
  return api;
}

/** Only synchronous scikitjs estimators can enter DAG-ML's current WASM callback. */
export function create_scikit_js_controller({ scikit_js, estimator_name, controller_id, ...options }) {
  if (!SCIKITJS_SYNC_MODELS.has(estimator_name)) {
    throw new RangeError(`${estimator_name} cannot use the synchronous DAG-ML WASM callback; use the scikitjs host estimator API.`);
  }
  if (!scikit_js) throw new TypeError('Load scikitjs once with load_scikit_js(), then pass the module to this synchronous controller factory.');
  const module = scikit_js;
  return create_js_estimator_controller({
    ...options,
    controller_id: controller_id ?? `controller:scikitjs.${estimator_name.toLowerCase()}`,
    create_estimator: ({ params, seed }) => create_scikit_js_estimator({
      scikit_js: module, estimator_name, params: { ...params, randomState: seed },
    }),
    restore_estimator: (payload) => create_scikit_js_estimator({ scikit_js: module, estimator_name }).load(payload),
  });
}

/** Await any scikitjs estimator in an asynchronous host phase executor. */
export function create_scikit_js_async_controller({ scikit_js, estimator_name, controller_id, ...options }) {
  if (!scikit_js) throw new TypeError('Load scikitjs once with load_scikit_js().');
  resolved(estimator_name, scikit_js[estimator_name]);
  return create_async_js_estimator_controller({
    ...options,
    controller_id: controller_id ?? `controller:scikitjs.${estimator_name.toLowerCase()}`,
    create_estimator: ({ params, seed }) => create_scikit_js_estimator({
      scikit_js, estimator_name, params: { ...params, randomState: seed },
    }),
    restore_estimator: (payload) => create_scikit_js_estimator({ scikit_js, estimator_name }).load(payload),
  });
}
