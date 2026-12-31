// Recipes, run by the same code in Node.js and in a browser page.
// `train` returns the predictions and the saved bytes; `reload` opens them.
// No Math.sin here: its last bits depend on the JavaScript engine.
const X = Array.from({ length: 24 }, (_, i) => Array.from({ length: 9 }, (_, j) => (((i + 3) * (j + 2) * 7919) % 101) / 101 + i * 0.11 + j * 0.2));
const Y = X.map((row, i) => 2 * row[0] - row[2] + (i % 5) * 0.13);
const train = Array.from(X.keys()).slice(0, 18), query = Array.from(X.keys()).slice(18);
const data = (io) => [[train, { y: train.map((row) => Y[row]) }], [query, { partitions: query.map(() => 'predict') }]].map(([rows, more]) =>
  io.Dataset.fromSources({ spectra: rowsOf(rows) }, { target_names: ['y'], sample_ids: ids(rows), ...more }).toJSON());
const encode = (value) => new TextEncoder().encode(JSON.stringify(value));
const step = (method_id, role, params = {}) => ({ method_id, role, params });
const scale = { class: 'n4m:preprocessing.scaling.standard_scale' }, folds = { split: 'n4m:splitters.spxy_fold', params: { n_splits: 3 } };
const ridge = (alpha) => ({ model: { class: 'n4m:models.regularized.ridge', params: { alpha } } });

const ids = (rows) => rows.map((row) => `s${row}`), rowsOf = (rows) => rows.map((row) => X[row]);
const values = ({ outputs: [{ predictions: [{ sample_ids, values }] }], y_proba: probabilities }) => ({ sample_ids, values, probabilities });

/** One recipe by the common functions, saved as the bytes of a .n4a file. */
function pipeline(recipe, y = Y) {
  const show = async (model, { predict }) => values(await predict(model, rowsOf(query), { sample_ids: ids(query) }));
  return {
    async train(peers, nirs4all) {
      const model = await nirs4all.run(recipe, { X: rowsOf(train), y: train.map((row) => y[row]), sample_ids: ids(train) }, { random_state: 3 });
      return { predictions: await show(model, nirs4all), saved: await nirs4all.export(model) };
    },
    reload: async (saved, peers, nirs4all) => show(saved, nirs4all),
  };
}

const modulePath = new URL('./controllers/models.mjs', import.meta.url).pathname;
export const recipes = {
  javascript: pipeline([scale, folds, { model: { class: `javascript:${modulePath}#line`, params: { alpha: 0.1 } } }]),
  variants: pipeline([scale, folds, { _range_: [1, 4], param: 'n_components', model: { class: 'n4m:models.pls.pls_regression', params: {} } }]),
  ridge: pipeline([scale, folds, ridge(1)]),
  stack: pipeline([folds, { branch: [[ridge(0.25)], [scale, ridge(16)]] }, { merge: 'predictions' }, ridge(0.75)]),
  classification: pipeline([{ class: 'n4m:preprocessing.scatter.snv' }, folds, { model: { class: 'n4m:models.classification.pls_logistic', params: { n_components: 2 } } }],
    X.map((_, i) => 'ab'[Math.floor(i / 3) % 2])),
  // The actions that nirs4all-ui reads.
  n4a: {
    async train(peers, { produce_n4a_native, predict_n4a_native }) {
      const [dataset, rows] = data(peers.io);
      const recipe = { steps: [step('preprocessing.scatter.snv', 'transformer'), step('models.pls.pls_regression', 'regressor')], candidates: [{ n_components: 1 }, { n_components: 2 }] };
      const { archive_bytes } = await produce_n4a_native(encode(dataset), { ...peers, source_id: 'spectra', recipe });
      const { replay } = await predict_n4a_native(archive_bytes, { ...peers, source_id: 'spectra', entrypoint: 'predict-external', record: encode(rows) });
      return { predictions: values(replay), saved: archive_bytes };
    },
    async reload(saved, peers, { predict_n4a_native }) {
      const { replay } = await predict_n4a_native(saved, { ...peers, source_id: 'spectra', entrypoint: 'predict-external', record: encode(data(peers.io)[1]) });
      return values(replay);
    },
  },
};
