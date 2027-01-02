// The predicted and the measured values of samples.
import { onPage } from './core.js';
import { check_options, isList, matrix, namesOf, targets as targetColumns } from './dataset.js';
import { Table } from './frame.js';
import { named, present, Question } from './question.js';

/** The module that holds the results: folders on Node.js, and WebAssembly on a page. */
export const store = () => (onPage() ? import('./page.js') : import('./node-results.js'));

/** The predictions of a run, of `predict`, or of another program.
 *
 * Each field is a promise. Core gives them all at once when the first one is needed. A column of
 * numbers is a `Float64Array`. With several targets, `measured`, `predicted` and `residuals` are
 * records with one column for each name. A field that these predictions do not have is `undefined`.
 *
 *     const predictions = result.best.predictions('test');
 *     console.log(await predictions.predicted, await predictions.score('rmse'));
 *     await predictions.filter({ metadata: { site: 'Montpellier' } }).table(); */
export class Predictions {
  #question; #whole; #rows; #answer;
  constructor(question, rows = {}) {
    this.#rows = rows;
    this.#whole = question;
    this.#question = new Question(question.handle, question.select, rows);
  }

  get #read() {
    return this.#answer ??= this.#whole.ask('predictions', this.#rows).then(({ tables: [table], record }) => ({ table, record }));
  }
  async #column(name) { return (await this.#read).table.columns[name]; }
  async #starting(word) {
    const columns = Object.entries((await this.#read).table.columns).filter(([title]) => title.startsWith(`${word}.`));
    return Object.fromEntries(columns.map(([title, cells]) => [title.slice(word.length + 1), cells]));
  }
  async #by_target(word) {
    const several = await this.#starting(word);
    return Object.keys(several).length ? several : this.#column(word);
  }
  async #said(name) { return (await this.#read).record[name]; }

  /** The number of rows. */
  get length() { return this.#read.then(({ table }) => table.rows); }
  /** The name of the sample of each row. */
  get sample_ids() { return this.#column('sample_ids'); }
  /** The names of the scans, when a sample has several. */
  get scan_ids() { return this.#column('scan_ids'); }
  /** Missing for a row without a target. */
  get measured() { return this.#by_target('measured'); }
  get predicted() { return this.#by_target('predicted'); }
  /** Predicted minus measured. */
  get residuals() { return this.#by_target('residual'); }
  /** One column for each class. */
  get probabilities() { return this.#starting('probability').then((found) => (Object.keys(found).length ? found : undefined)); }
  get classes() { return this.#said('classes'); }
  /** The `name`, the `unit` and the `classes` of each target. */
  get targets() { return this.#said('targets'); }
  /** The id of the model, or the one of each row when there are several. */
  get model() { return this.#column('model').then((each) => each ?? this.#said('model')); }
  /** The partition, or the one of each row when there are several. */
  get partition() { return this.#column('partition').then((each) => each ?? this.#said('partition')); }
  get fold() { return this.#column('fold'); }
  get group() { return this.#column('group'); }
  get repetition() { return this.#column('repetition'); }
  /** The place of each row in the dataset, from 0. */
  get positions() { return this.#column('positions'); }
  get n_scans() { return this.#column('n_scans'); }
  get n_excluded() { return this.#column('n_excluded'); }
  /** The columns of the samples by name. */
  get metadata() { return this.#starting('metadata'); }
  /** The rows without a prediction, with the reason. */
  get unpredicted() { return this.#said('unpredicted'); }
  /** What to know before these values are used. */
  get warnings() {
    return Promise.all([this.#whole.ask('facts'), this.#said('not_independent')]).then(([{ record }, shared]) => [...record.warnings, ...shared]);
  }

  /** A table with a line for each row, target and coverage. */
  get intervals() {
    return this.#read.then(({ table: { columns }, record: { intervals, targets } }) => stacked('intervals', ['sample_ids', 'target', 'coverage', 'lower', 'upper'],
      intervals.flatMap(({ coverage }) => targets.map(({ name }) => {
        const own = targets.length > 1 ? `${coverage}.${name}` : coverage, lower = columns[`lower.${own}`], upper = columns[`upper.${own}`];
        return { sample_ids: columns.sample_ids, target: Array(lower.length).fill(name), coverage: new Float64Array(lower.length).fill(coverage), lower, upper };
      }))));
  }
  /** A table with a line for each class that the set of a sample holds. */
  get class_sets() {
    return this.#read.then(({ table: { rows, columns: { sample_ids } }, record }) => stacked('class_sets', ['sample_ids', 'coverage', 'class'],
      (record.class_sets ?? []).map(({ coverage, sets }) => {
        if (sets.length !== rows) throw new Error('The sets of classes are those of all the rows: read them before `filter`');
        return { sample_ids: sets.flatMap((set, row) => set.map(() => sample_ids[row])), coverage: sets.flat().map(() => coverage), class: sets.flat() };
      })));
  }

  /** Keep rows by `sample_ids`, `fold`, `group` or `metadata`, a record of its columns. */
  filter(conditions) {
    const known = this.#rows.filter ?? {}, twice = Object.keys(conditions).find((name) => name in known);
    if (twice) throw new TypeError(`These rows already have a condition on ${twice}: give all its values in one filter`);
    return new Predictions(this.#whole, { ...this.#rows, filter: { ...known, ...conditions } });
  }

  /** One prediction for each sample that has several scans. */
  average_scans(...given) { return new Predictions(this.#whole.then('average_scans', averaging(given)), this.#rows); }

  /** The same predictions with values that were measured after them: in the order of the rows, or by the
   * names of the samples, as `{ 'leaf 1': 12.4 }`. */
  async with_measured(values) {
    const columns = {}, lines = values instanceof Map ? [...values] : isList(values) || isList(Object.values(values)[0]) || values.rows !== undefined ? undefined : Object.entries(values);
    if (lines) { columns.sample_ids = lines.map(([name]) => String(name)); values = lines.map(([, value]) => value); }
    const names = (await this.targets).map(({ name }) => name);
    Object.assign(columns, columnsOf('measured', values, names.length > 1 ? names : undefined));
    return of(await (await this.alone()).with_measured(columns));
  }

  /** These rows as results of their own, for what takes the predictions of one model. */
  async alone() {
    const { handle, select } = this.#whole;
    if (!handle.in_workspace && !Object.keys(this.#rows).length && !select.length) return handle;
    const { table, record } = await this.#read, { model, dataset, partition, task, classes } = record;
    if (model === null || typeof partition !== 'string') throw new TypeError("Take the predictions of one model and of one partition, as result.best.predictions('test')");
    const { fold: _, partition: __, ...columns } = table.columns;
    return (await store()).given_results(present({ name: model, dataset, partition, task, classes }), columns);
  }

  /** One score of these rows: a name as `rmse`, or a metric of yours, as for `Model.score`. */
  score(metric) { return this.#question.score(metric); }
  /** All the scores of these rows. `each` adds a line for each target, class or fold. */
  scores(...given) { return this.#question.table('scores', named(['each'], given)); }
  /** `long` has a line for each sample and model, and `wide` a column for each model. */
  table(...given) { return this.#whole.table('predictions', { ...this.#rows, ...named(['layout'], given) }); }
  /** A chart of these rows: its description, its text with `format`, or the path of the picture `file`. */
  chart(name, ...given) { return this.#question.chart(name, given); }
  /** Write the table. The suffix gives the format: csv, parquet, md, tex, html or json. */
  save(path, ...given) {
    const { layout, digits } = named(['layout', 'digits'], given);
    return this.#whole.save(path, present({ what: 'predictions', ...this.#rows, layout }), { digits });
  }
  text() { return this.#question.text(); }
}

export const averaging = (given) => named(['by', 'method', 'exclude_outliers', 'outlier_level', 'weights'], given);

/** The predictions of the results `handle`, which hold those of one model. */
export const of = (handle) => new Predictions(new Question(handle));

/** The lines of these parts under each other. */
function stacked(name, titles, parts) {
  const columns = Object.fromEntries(titles.map((title) => [title, parts.flatMap((part) => Array.from(part[title]))]));
  for (const title of ['coverage', 'lower', 'upper']) if (columns[title]) columns[title] = Float64Array.from(columns[title]);
  return new Table(name, columns.coverage.length, columns);
}

/** The columns `word` of some targets: one list, or one for each target. A table with names keeps them, and `names` are
 * those of a table without any. */
function columnsOf(word, values, names) {
  const { targets, target_names: own } = targetColumns(values, {}), titles = own ?? names;
  const unknown = names && own?.find((name) => !names.includes(name));
  if (unknown !== undefined) throw new TypeError(`${word} has a column ${unknown}: the targets are ${names.join(', ')}`);
  if (titles && titles.length !== targets.length) throw new TypeError(`There are ${titles.length} names for the ${targets.length} columns of ${word}`);
  if (!titles && targets.length === 1) return { [word]: targets[0] };
  return Object.fromEntries(targets.map((cells, at) => [`${word}.${titles?.[at] ?? `y${at}`}`, cells]));
}

/** Make `Predictions` from the values of another program, to score them, draw them or add them to results. With
 * `probabilities`, `predicted` can be null.
 *
 *     const mine = await predictions([12.1, 11.4], { sample_ids: ['a', 'b'], measured: [12.4, 11.9], name: 'my network' });
 *     console.log(await mine.score('rmse')); */
export async function predictions(predicted, options) {
  const { sample_ids, measured, probabilities, classes, targets, metadata, name } =
    check_options(options, ['sample_ids', 'measured', 'probabilities', 'classes', 'targets', 'metadata', 'name']);
  const columns = { ...sample_ids && { sample_ids: namesOf(sample_ids, 'sample_ids') }, ...predicted && columnsOf('predicted', predicted, targets), ...measured && columnsOf('measured', measured, targets) };
  if (probabilities) {
    if (!classes) throw new TypeError('Give `classes`, the name of each column of `probabilities`');
    const rows = matrix(probabilities, 'probabilities');
    for (const [at, label] of classes.entries()) columns[`probability.${label}`] = rows.map((row) => row[at]);
  }
  for (const [title, cells] of Object.entries(metadata ?? {})) columns[`metadata.${title}`] = cells;
  return of(await (await store()).given_results(present({ name, classes: classes?.map(String) }), columns));
}
