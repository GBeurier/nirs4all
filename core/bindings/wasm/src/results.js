// The results of runs, their models, and one model. Core filters, ranks and scores: these objects
// write the questions and hold the answers.
import { calibrate, robustness } from './audit.js';
import { store, warned } from './core.js';
import { parseExact } from './json.js';
import { explain, export_archive, export_fitted, predict, retrain, transform } from './model.js';
import { averaging, Predictions } from './predictions.js';
import { named, present, Question, split } from './question.js';

const PROPERTIES = ['id', 'name', 'operator', 'preprocessings', 'steps', 'branch', 'source', 'group', 'params', 'refit_params', 'choices', 'dataset', 'run',
  'recipe_id', 'task', 'role', 'input_of', 'targets', 'refitted', 'chosen', 'selected_by', 'metric', 'state', 'error', 'seconds', 'n_features', 'n_train', 'n_excluded',
  'seed', 'search'];
const COUNTING = ['score_on', 'average_scans'];
const SCORING = ['unit', 'target', 'output'];

/** What a fitted model does, for a `Model` and for the best one of `Results`. */
class Fitted {
  /** Predict new rows. A dataset with measured values gives the scores too. `predictor` is `refit`, `average`,
   * `weighted_average` or a fold. */
  predict(data, ...given) { return predict(this, data, named(['sample_ids', 'predictor'], given)); }
  /** The rows after the fitted steps, or after the one that `step` names. */
  transform(data, ...given) {
    const { step, ...options } = named(['step', 'sample_ids'], given);
    return transform(this, data, step, options);
  }
  /** Explain the predictions. The options are those of the function `explain`. */
  explain(data, options) { return explain(this, data, options); }
  /** Train again on new data. `mode` is `full`, the whole recipe, or `model`, the steps and the parameters of this model
   * alone: both give `Results`. `transfer` keeps the fitted steps, and gives a `Model`. */
  retrain(data, ...given) { return retrain(this, data, named(['mode', 'new_model', 'random_state'], given)); }
  /** Intervals or class sets, from measured rows that the model never saw. */
  calibrate(data, options) { return calibrate(this, data, options); }
  /** The errors of the model when its spectra change. */
  robustness(data, scenarios, options) { return robustness(this, data, scenarios, options); }
  /** Write the `.n4a` file of the model. Without a path, its bytes. */
  export(path, ...given) { return export_archive(this, path, named(['contents'], given)); }
  /** Write the fitted model alone, in the format of its library. Without a path, its bytes. `fold` names the model of
   * one fold. */
  export_model(path, ...given) { return export_fitted(this, path, named(['fold'], given)); }
}

/** The answer of `run`, or what a folder, a file or a workspace holds.
 *
 * `best`, `warnings`, `notices` and `random_state` are there at once. Each table is a promise.
 * `predict` and the other methods of a model use the one that `best` predicts with.
 *
 *     const result = await run(recipe, data);
 *     console.log(result.best.name, await result.best.score('test.rmse'));
 *     console.log(await result.models.top(5).table());
 *     await result.save('wheat'); */
export class Results extends Fitted {
  #handle; #question; #best; #effective; #refusal;
  /** `known` has the records of the questions `facts` and `best`, or the refusal of this one. */
  constructor(handle, { facts, best, refusal }) {
    super();
    this.#handle = handle;
    this.#question = new Question(handle);
    this.#refusal = refusal;
    this.#effective = best?.effective;
    this.#best = best && modelOf(this.#question, best.models[0]);
    Object.assign(this, { warnings: facts.warnings, notices: [...facts.notices, ...handle.drawn.map((path) => `the chart ${path}`)], random_state: facts.runs[0]?.random_state?.seed ?? null, transformed: rowsOf(handle.transformed) });
  }

  /** The files behind these results, for the other functions. */
  get handle() { return this.#handle; }
  /** All the models, without the base models of a stack. */
  get models() { return new Models(this.#question); }
  /** The model that the run chose. Results that were put together have no choice: take `models.top(1)`. */
  get best() {
    if (this.#refusal) throw this.#refusal;
    return this.#best;
  }
  /** One line for each run. */
  get runs() { return this.#question.table('runs'); }
  /** One line for each dataset, with its best model. */
  get datasets() { return this.#question.table('datasets'); }
  /** What failed, at which stage and why. */
  get failures() { return this.#question.table('failures'); }
  /** The trials of the searches. */
  get searches() { return this.#question.table('searches'); }
  /** What the methods chose inside each fit. */
  get choices() { return this.#question.table('choices'); }
  /** Which samples each fold learned and predicted. */
  get fold_samples() { return this.#question.table('fold_samples'); }

  /** One `Results` from these ones and from `others`. */
  async join(others) { return opened(await this.#handle.join([others].flat().map((one) => one.#handle))); }

  /** New results with the predictions of another program beside the run. They are joined by the names of
   * the samples, then scored and ranked as the others. For published scores alone, as
   * `{ 'test.rmse': 0.31 }`, `predictions` is null. */
  async add(predictions, ...given) {
    const said = named(['name', 'partition', 'dataset', 'scores'], given);
    const added = predictions ? await predictions.alone() : await (await store()).given_results(said, {});
    return opened(await this.#handle.add(added, said));
  }

  /** Check the predictions. `threshold` is the share of missing predictions that is accepted. */
  async validate(...given) {
    const { raise_on_failure, threshold } = named(['threshold', 'raise_on_failure'], given);
    const { record } = await this.#question.ask('validate', { threshold });
    if (raise_on_failure && !record.valid) throw new Error(record.checks.filter(({ valid }) => !valid).map(({ message }) => message).join('; '));
    return record;
  }

  /** What a person reads first. */
  text() { return this.#question.text(); }
  /** Write the results and the models in a folder, or in one file with the suffix `zip`. With `html`, it is
   * a page to read. A page writes no file: `save()` gives the bytes of each file of the folder by its name, and
   * `save('wheat.html')` those of the page to read. */
  save(path) { return this.#handle.save(path); }
  /** Free the memory and the temporary files. */
  close() { this.#handle.close(); }

  /** The fitted model that answers for these results. */
  async fitted() {
    if (this.#best && !this.#effective) return this.#best.fitted();
    if (this.#best && this.#effective !== this.#best.id) console.warn(`The best model, ${this.#best.name}, has no refit: ${this.#effective} predicts`);
    return this.#handle.model();
  }
}

/** The tables of one run, or those of each run when there are several. */
const rowsOf = (runs) => (runs.length > 1 ? runs.map((rows) => [rows]) : runs.length ? runs : null);

/** The `Results` of some files, with what they say at once. */
export async function opened(handle) {
  const question = new Question(handle);
  const best = question.ask('best').then(({ record }) => ({ best: record }), (refusal) => ({ refusal }));
  const { record: facts } = await question.ask('facts');
  return new Results(handle, { facts, ...await best });
}

/** Open what `Results.save` wrote, a folder or a zip file, or a `.n4a` file that holds results. A page
 * gives the bytes of a file, or those of each file of the folder by its name. */
export const open_results = async (path) => opened(await (await store()).file_results(path));

/** A selection of models. `filter`, `sort`, `top`, `score_on` and `average_scans` give a new one and ask
 * nothing. They apply in the order of the calls.
 *
 *     const few = result.models.filter({ preprocessings: 'SNV*' }).sort('test.rmse');
 *     for await (const model of few) console.log(model.name, model.params);
 *     console.log(await few.length, await few.table(['name', 'test.rmse'])); */
export class Models {
  #question; #models;
  constructor(question) { this.#question = question; }
  #then(op, fields) { return new Models(this.#question.then(op, fields)); }

  /** Keep the models whose fields have these values. A condition is a value, a list of values, a pattern
   * as `SNV*`, limits `{ min, max }`, or null for a field without a value. `params`, `choices` and
   * `scores` take a record by name. */
  filter(conditions) { return this.#then('filter', { where: conditions }); }
  /** Order the models by a score, the best first. Without `by`, by the score that chose. */
  sort(...given) { return this.#then('sort', named(['by', 'descending'], given)); }
  /** The `n` best models, or the `n` best for each value of the fields `each`. */
  top(...given) { return this.#then('top', named(['n', 'by', 'each'], given)); }
  /** The model with this id, or at this place from 0. */
  async get(model) { return (await new Models(this.#question.then('get', { models: [model] })).#all())[0]; }
  /** Count the scores by `scan` or by `sample`, on one target, or on one output of the models. */
  score_on(...given) { return this.#then('score_on', named(SCORING, given)); }
  /** Join the scans of each sample before the scores. `by` names the metadata columns of a sample. */
  average_scans(...given) { return this.#then('average_scans', averaging(given)); }

  #all() {
    // A model keeps how its selection counts the scores.
    const counting = this.#question.select.filter(({ op }) => COUNTING.includes(op));
    return this.#models ??= this.#question.ask('models').then(({ record }) => record.models.map((about) => modelOf(this.#question, about, counting)));
  }
  /** The number of models. */
  get length() { return this.#all().then(({ length }) => length); }
  async *[Symbol.asyncIterator]() { yield* await this.#all(); }

  /** One line for each model. `columns` names fields and scores, as `['name', 'test.rmse']`. */
  table(...given) { return this.#question.table('table', named(['columns', 'offset', 'limit'], given)); }
  /** The predictions of these models. Without `partition`, those that chose the model. */
  predictions(...given) { return new Predictions(this.#question, named(['partition', 'predictor'], given)); }
  /** The errors of the models on each sample. */
  sample_errors(...given) { return this.#question.table('sample_errors', named(['partition'], given)); }
  /** All the scores. `each` adds a line for each `target`, `class` or `fold`. */
  scores(...given) { return this.#question.table('scores', named(['each'], given)); }
  /** One line for each fold of each model. */
  folds() { return this.#question.table('folds'); }
  /** Compare the models with a reference on the samples that they share. */
  compare(...given) {
    return this.#question.table('compare', named(['reference', 'score', 'test', 'adjust', 'group', 'level', 'random_state'], given));
  }
  /** Count, mean, deviation, quartiles and limits of the scores for each group of models. */
  summary(...given) { return this.#question.table('summary', named(['each', 'scores', 'folds', 'level'], given)); }
  /** One rank of the recipes over several datasets. */
  consensus(...given) { return this.#question.table('consensus', named(['by', 'over', 'method'], given)); }
  /** The usual table of a calibration, in the words of `nirs` or of `ml`. */
  report(...given) { return this.#question.table('report', named(['vocabulary'], given)); }
  /** The best different chains of preprocessing, as steps for a recipe. */
  async top_preprocessings(...given) { return (await this.#question.ask('top_preprocessings', named(['n', 'by', 'exclude'], given))).record.steps; }
  /** The seconds of each step and fold. */
  timings() { return this.#question.table('timings'); }
  /** Where each model comes from, and the versions. */
  provenance() { return this.#question.table('provenance'); }
  /** A chart of these models: its description, its text with `format`, or the path of the picture `file`. */
  chart(name, ...given) { return this.#question.chart(name, given); }
  /** Write a table: `table`, `report`, `summary`, `compare`, `consensus`, `scores` or `folds`, with the options of this
   * method. The suffix gives the format: csv, parquet, md, tex, html or json. A page receives the bytes. */
  save(path, ...given) {
    const [{ what = 'table', ...file }, options] = split(['what', 'caption', 'label', 'digits'], given);
    return this.#question.save(path, { what, ...present(options) }, file);
  }
  /** What a person reads first. */
  text() { return this.#question.text(); }
}

/** One model: of a run, or of its file. Its fields, as `name`, `params` and `dataset`, are there at once.
 *
 *     const model = await result.models.get(0);
 *     console.log(model.name, model.params, await model.score('test.rmse'));
 *     await model.export('model.n4a');
 *     const predicted = await (await load_model('model.n4a')).predict(rows); */
export class Model extends Fitted {
  #about; #question; #fitted;
  /** `about` is the description of Core. `question` selects this model in its results, if there are any, and
   * `fitted` gives its fitted state. */
  constructor(about, question, fitted) {
    super();
    this.#about = about;
    this.#question = question;
    this.#fitted = fitted;
    for (const name of PROPERTIES) this[name] = about[name] ?? null;
    const classes = (about.targets ?? []).map((target) => target.classes);
    this.classes = classes.some((names) => names?.length) ? (classes.length === 1 ? classes[0] : classes) : null;
  }

  /** The base models of a stack. */
  get inputs() { return new Models(new Question(this.#results.handle).then('get', { models: this.#about.inputs })); }

  get #results() {
    if (!this.#question) throw new Error("The file of this model has no results: write them with export(path, 'results')");
    return this.#question;
  }
  #counting(op, fields) { return new Model(this.#about, this.#results.then(op, fields), this.#fitted); }

  /** One score, as `test.rmse`. Without a name, the score that chose the model. `score` is also a metric of
   * yours: a function of the measured and the predicted values, or an object with such a function in `score`. */
  score(score, ...given) { return this.#results.score(score, named(['partition'], given).partition); }
  /** All the scores of the model. `each` adds a line for each `target`, `class` or `fold`. */
  scores(...given) { return this.#results.table('scores', named(['each'], given)); }
  /** The predictions of the run. `predictor` is `refit`, `average`, `weighted_average` or a fold. */
  predictions(...given) { return new Predictions(this.#results, named(['partition', 'predictor'], given)); }
  /** One line for each fold. */
  folds() { return this.#results.table('folds'); }
  /** The seconds of each step and fold. */
  timings() { return this.#results.table('timings'); }
  /** Two tables in the words of `nirs` or of `ml`: `scores`, the line of this model in the usual table of a calibration,
   * and `partitions`, its statistics on each partition. */
  async report(...given) {
    const [scores, partitions] = (await this.#results.ask('report', named(['vocabulary'], given))).tables;
    warned({ warnings: scores.notes });
    return { scores, partitions };
  }
  /** The same model with other scores: see `Models.score_on`. */
  score_on(...given) { return this.#counting('score_on', named(SCORING, given)); }
  /** The same model with its scans joined by sample: see `Models.average_scans`. */
  average_scans(...given) { return this.#counting('average_scans', averaging(given)); }
  /** A chart of this model: its description, its text with `format`, or the path of the picture `file`. */
  chart(name, ...given) { return this.#results.chart(name, given); }
  /** What a person reads first. */
  text() { return this.#results.text(); }

  /** The fitted state of this model. */
  fitted() { return this.#fitted(); }
}

const modelOf = ({ handle }, about, counting = []) =>
  new Model(about, new Question(handle, [{ op: 'get', models: [about.id] }, ...counting]), () => handle.model(about.id, about.run));

/** The model of a file, with its scores when the file holds them. */
export async function describedModel(handle) {
  const { id, name, class_names } = parseExact(await handle.facts()), fitted = () => handle;
  if (id !== undefined && handle.results) {
    const question = new Question(handle.results).then('get', { models: [id] }), [about] = (await question.ask('models')).record.models;
    return new Model(about, question, fitted);
  }
  return new Model({ name, targets: class_names && [{ classes: class_names }] }, undefined, fitted);
}
