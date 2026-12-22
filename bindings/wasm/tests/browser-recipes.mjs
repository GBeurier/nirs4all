// Five public recipes, run by the same code in Node and in a browser page.
// `train` returns the predictions and the saved bytes or text; `reload` opens them.
// No Math.sin here: its last bits depend on the JavaScript engine.
const X = Array.from({ length: 24 }, (_, i) => Array.from({ length: 9 }, (_, j) => (((i + 3) * (j + 2) * 7919) % 101) / 101 + i * 0.11 + j * 0.2));
const Y = X.map((row, i) => 2 * row[0] - row[2] + (i % 5) * 0.13);
const train = Array.from(X.keys()).slice(0, 18), query = Array.from(X.keys()).slice(18);
const encode = (value) => new TextEncoder().encode(JSON.stringify(value));
const step = (method_id, role, params = {}) => ({ method_id, role, params });
const scale = step('preprocessing.scaling.standard_scale', 'transformer');

function data(io, y, classes) {
  const sources = (rows) => ({ spectra: rows.map((row) => X[row]) }), sampleIds = (rows) => rows.map((row) => `s${row}`);
  const options = { targetNames: ['y'], ...(classes ? { taskType: 'classification' } : {}) };
  return [io.Dataset.fromSources(sources(train), { ...options, sampleIds: sampleIds(train), y: train.map((row) => y[row]) }).toJSON(),
    io.Dataset.fromSources(sources(query), { ...options, sampleIds: sampleIds(query), partitions: query.map(() => 'predict') }).toJSON()];
}
const values = (replay) => replay.outputs[0].predictions[0];

function pipeline(recipe, y = Y, classes = false) {
  const show = async (model, { io }, options) => values(await model.predict(data(io, y, classes)[1], options));
  return {
    async train(peers, { runBrowserPipeline }) {
      const options = { ...peers, ...recipe }, model = await runBrowserPipeline(data(peers.io, y, classes)[0], options);
      return { predictions: await show(model, peers, peers), saved: model.export() };
    },
    reload: async (saved, peers, { loadBrowserPipeline }) => show(await loadBrowserPipeline(saved), peers, peers),
  };
}

export const recipes = {
  workflow: {
    async train(peers, { run, predict }) {
      const [dataset, rows] = data(peers.io, Y), model = await run(dataset, { ...peers, components: [1, 2, 3] });
      return { predictions: values(await predict(model, rows, peers)), saved: model.export() };
    },
    reload: async (saved, peers, { load, predict }) => values(await predict(await load(saved, peers), data(peers.io, Y)[1], peers)),
  },
  ridge: pipeline({ pipeline: { steps: [scale, step('models.regularized.ridge', 'regressor')], candidates: [{ alpha: 0.1 }, { alpha: 1 }] } }),
  stack: pipeline({ stack: { method_id: 'models.ensembles.moment_stack', inner_folds: 2, ridge_lambda: 0.75,
    bases: [0.25, 16].map((alpha) => step('models.regularized.ridge', 'regressor', { alpha })) } }),
  classification: pipeline({ pipeline: { steps: [step('preprocessing.scatter.snv', 'transformer'),
    step('models.classification.pls_logistic', 'classifier', { n_components: 2 })], candidates: [{}] } },
  X.map((_, i) => Math.floor(i / 3) % 2), true),
  n4a: {
    async train(peers, { produceN4aNative, predictN4aNative }) {
      const [dataset, rows] = data(peers.io, Y);
      const recipe = { steps: [step('preprocessing.scatter.snv', 'transformer'), step('models.pls.pls_regression', 'regressor')], candidates: [{ n_components: 1 }, { n_components: 2 }] };
      const { archiveBytes } = await produceN4aNative(encode(dataset), { ...peers, sourceId: 'spectra', recipe });
      const { replay } = await predictN4aNative(archiveBytes, { ...peers, sourceId: 'spectra', entrypoint: 'predict-external', record: encode(rows) });
      return { predictions: values(replay), saved: archiveBytes };
    },
    async reload(saved, peers, { predictN4aNative }) {
      const { replay } = await predictN4aNative(saved, { ...peers, sourceId: 'spectra', entrypoint: 'predict-external', record: encode(data(peers.io, Y)[1]) });
      return values(replay);
    },
  },
};
