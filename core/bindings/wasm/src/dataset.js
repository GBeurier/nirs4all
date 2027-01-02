// The values of a user as columns and matrices. IO makes the dataset of a run from them or from files, and answers
// the questions about its rows. The spectra stay here.
import { ask, isPath, onPage, store, warned } from './core.js';
import { columnOf, readFrame, writeFrame } from './frame.js';
import { answered, exactJson, isAnswer, list, object, optional, textOf } from './json.js';

/** The options of a function. An unknown name is refused, so that no misspelled one is lost. */
export function check_options(given, known) {
  const unknown = Object.keys(given ?? {}).filter((name) => !known.includes(name));
  if (unknown.length) throw new TypeError(`Unknown option ${unknown.join(', ')}: the options are ${known.join(', ')}`);
  return given ?? {};
}

export const isList = (value) => Array.isArray(value) || ArrayBuffer.isView(value);
const isBlock = (value) => Boolean(value && isList(value.data ?? value.values) && value.rows !== undefined);
const isTable = (value) => isList(value) || isBlock(value);
const isMatrix = (value) => isBlock(value) || isList(value) && isList(value[0]);

/** A measured number, or null for a missing one. */
function number(value, what) {
  if (value === null || value === undefined || Number.isNaN(value)) return null;
  if (typeof value === 'bigint' && BigInt(Number(value)) === value) return Number(value);
  if (typeof value !== 'number') throw new TypeError(`${what} has ${typeof value === 'bigint' ? 'an integer that a double rounds' : JSON.stringify(value) ?? String(value)}, which is no number`);
  if (!Number.isFinite(value)) throw new TypeError(`${what} has an infinite value: write NaN for a missing one`);
  return value;
}

/** Put these cells in `values` from the place `at`. The names of the columns are for the errors. */
function fill(values, at, cells, what, names) {
  const said = (i) => (names ? `${what} column ${names[i % names.length]}` : what);
  if (cells instanceof Float64Array || cells instanceof Float32Array) {
    if (values !== cells) values.set(cells, at);
    const i = cells.findIndex((value) => value === Infinity || value === -Infinity);
    if (i >= 0) number(cells[i], said(i));
  } else for (let i = 0; i < cells.length; i++) {
    const value = cells[i];
    values[at + i] = typeof value === 'number' && Number.isFinite(value) ? value : number(value, said(i)) ?? NaN;
  }
}

/** A matrix as `{ values, rows, cols }`, a `Float64Array` with row after row. The user gives a list of rows, or
 * `{ data, rows, cols }`. `NaN` is a missing value. */
export function matrix(X, what = 'X') {
  if (!isList(X)) {
    const data = X?.data ?? X?.values;
    if (!isBlock(X) || data.length !== X.rows * X.cols) throw new TypeError(`${what} must be a list of rows, or { data, rows, cols }`);
    const values = data instanceof Float64Array ? data : new Float64Array(data.length);
    fill(values, 0, data, what, X.columns);
    return { values, rows: X.rows, cols: X.cols };
  }
  const cols = X[0]?.length ?? 0, values = new Float64Array(X.length * cols);
  for (let row = 0; row < X.length; row++) {
    if (!isList(X[row])) throw new TypeError(`${what} must be a list of rows: for one sample, write [values]`);
    if (X[row].length !== cols) throw new TypeError(`${what} has ${cols} columns in its first row and ${X[row].length} in the row ${row}`);
    fill(values, row * cols, X[row], what, X.columns);
  }
  return { values, rows: X.length, cols };
}

/** A cell in JSON. A large measured value has an exponent, so that no reader takes it for an exact integer. */
const written = (cell) => (typeof cell === 'number' && Number.isInteger(cell) && !Number.isSafeInteger(cell) ? JSON.rawJSON(cell.toExponential()) : Number.isNaN(cell) ? null : cell);
/** The rows of a matrix as lists, for a request in JSON. */
export const rowsIn = ({ values, rows, cols }) => Array.from({ length: rows }, (_, row) => Array.from(values.subarray(row * cols, (row + 1) * cols), written));

/** Names of rows or of columns: text, or whole numbers. `count` is the number of rows, when it is known. */
export function namesOf(ids, what, count = ids.length) {
  if (ids.length !== count) throw new TypeError(`${what} needs one name for each row: ${ids.length} for ${count} rows`);
  return Array.from(ids, (id) => {
    if (typeof id === 'bigint' || Number.isSafeInteger(id)) return String(id);
    if (typeof id !== 'string') throw new TypeError(`${what} must be text or whole numbers below 2^53`);
    return id;
  });
}

/** The cells of a column, where null is a missing one. A whole number that a double rounds is a BigInt. */
const cellsOf = (values) => Array.from(values, (value) => {
  if (value === undefined || value === null || Number.isNaN(value)) return null;
  if (typeof value === 'bigint') return BigInt.asIntN(54, value) === value ? Number(value) : value;
  // `exactJson` has the words of a refusal.
  if (typeof value === 'number' && !(Number.isInteger(value) ? Number.isSafeInteger(value) : Number.isFinite(value))) exactJson(value, true);
  return value.toJSON ? value.toJSON() : value;
});

/** The columns of the metadata: an object with one list for each. */
export const columns = (metadata) => Object.fromEntries(Object.entries(metadata).map(([name, values]) => {
  if (!isList(values)) throw new TypeError(`The metadata column ${name} needs a list with one value for each row`);
  return [name, cellsOf(values)];
}));

/** One list of cells for each target. */
export function targets(y, { task_type, target_names }) {
  if (y === undefined || y === null) return { task_type };
  const named = !isTable(y);
  let lists, arrays;
  if (named) lists = arrays = Object.values(y);
  else if (isBlock(y)) {
    const { values, rows, cols } = matrix(y, 'y');
    lists = Array.from({ length: cols }, (_, column) => Array.from({ length: rows }, (_, row) => values[row * cols + column]));
    arrays = [y.data ?? y.values];
  } else {
    if (y.some((row) => isList(row) !== isList(y[0]) || isList(row) && row.length !== y[0].length)) throw new TypeError('Every row of y needs the same number of columns');
    lists = isList(y[0]) ? Array.from(y[0], (_, column) => Array.from(y, (row) => row[column])) : [y];
    arrays = isList(y[0]) ? y : [y];
  }
  const cell = (value) => (typeof value === 'string' || typeof value === 'boolean' ? value : number(value, 'y'));
  return {
    targets: lists.map((column) => Array.from(column, cell)), target_dtype: arrays.every((array) => array instanceof Float32Array) ? 'float32' : undefined,
    target_names: target_names ?? (named ? Object.keys(y) : y.columns?.map(String)), task_type,
  };
}

/** Row values and their headings, also for an object of columns. */
export function targetRows(table, key) {
  const { targets: columns, target_names } = targets(table, {});
  if (!columns.length && isList(table)) return { rows: Array.from(table, () => []) };
  sameLength(columns, key);
  return { rows: Array.from(columns[0] ?? [], (_, i) => columns.map((column) => written(column[i]))), columns: target_names };
}

function sameLength(columns, key) {
  if (columns.some((column) => column.length !== columns[0].length)) throw new TypeError(`${key} columns need the same length, got ${columns.map((column) => column.length).join(', ')}`);
}

/** The matrix of each source, and what the user says of its columns. */
function sourcesOf(X, { wavelengths, unit, feature_names }) {
  if (!isTable(X) && Object.values(X).every((column) => isList(column) && !isList(column[0]))) {
    const names = Object.keys(X), values = Object.values(X);
    sameLength(values, 'X');
    X = Array.from(values[0], (_, i) => values.map((column) => column[i]));
    X.columns = names;
  }
  const entries = isTable(X) ? [[undefined, X]] : Object.entries(X);
  return {
    matrices: entries.map(([, source]) => matrix(source)),
    about: { sources: entries.map(([name, source]) => ({ name, columns: source.columns })), wavelengths, unit, feature_names },
  };
}

/** The fields that are lists of cells, for the columns of a frame, and the other ones. */
function parted(fields, prefix = '') {
  const others = {}, lists = {};
  for (const [name, value] of Object.entries(fields ?? {})) if (isList(value)) lists[prefix + name] = cellsOf(value); else others[name] = value;
  return [others, lists];
}

/** The columns of a frame for these lists. `left` gets a list that no column holds, with cells of several kinds. */
function placed(lists, left) {
  const made = {};
  for (const [name, cells] of Object.entries(lists)) {
    const column = columnOf(cells);
    if (column) made[name] = column; else left(name, cells.map(written));
  }
  return made;
}

// What Core keeps of a dataset --------------------------------------------------------------------

/** The frame of edited rows, with the matrix of each source. */
const edited = ({ view, matrices }) => ({ arrays: matrices, files: { view } });
const viewOf = ({ files }) => files.find(({ name }) => name === 'view')?.bytes;

/** A dataset in the hands of Core: a file of Node.js, or an object of the page. That of an edit is its `table`, the rows
 * and their matrices, until a call or `record` needs it. */
class Kept {
  #host; #first; #table; #record; #places = new Map();
  constructor(host, { made, table }) {
    this.#host = host;
    this.#first = made;
    this.#table = table;
    if (made) this.#places.set(host, made);
  }

  /** The dataset for the host that runs now. */
  async made() {
    const host = await store();
    if (!this.#places.has(host)) this.#places.set(host, this.#make(host));
    return this.#places.get(host);
  }
  async #make(host) {
    const { made, warnings } = await host.read_dataset({}, this.#first ? await this.#first.frame() : edited(this.#table));
    if (!this.#first) { this.#host = host; this.#first = made; warned({ warnings }); }
    return made;
  }

  get record() { return this.#record ??= this.#host.dataset_record(this.#first ?? edited(this.#table)); }

  /** The rows to ask and to edit, `view`, and the matrix of each source with a line for each of them. */
  table() { return this.#table ??= this.#read(); }
  async #read() {
    const bytes = await this.#first.frame();
    let frame = readFrame(bytes);
    if (!viewOf(frame)) {
      const { made } = await (await store()).read_dataset({ editable: 'true' }, bytes);
      frame = readFrame(await made.frame());
    }
    // The rows of a user with their matrices, or a finished dataset, whose other tables are arrays too.
    const { record: { dataset }, arrays } = frame;
    return { view: viewOf(frame), matrices: dataset ? dataset.dataset.sources.map(({ array }) => arrays[array.array]) : arrays };
  }
}

/** What `dataset` gives. Core writes its `record`, JSON text, when it is asked for. */
export class Dataset {
  constructor(kept, operands, warnings = []) {
    for (const [name, value] of Object.entries({ kept, operands, warnings })) Object.defineProperty(this, name, { value });
  }
  get record() { return this.kept.record; }
  toJSON() { return answered(this.record); }
}

const NAMES = ['sample_ids', 'metadata', 'groups', 'repetition', 'independent_unit_ids', 'partition', 'wavelengths', 'unit', 'feature_names', 'target_names',
  'task_type', 'folds', 'aggregate', 'operands', 'target', 'name', 'files'];
const HELD = ['sample_ids', 'metadata', 'groups', 'independent_unit_ids', 'partition', 'target', 'files', 'wavelengths', 'unit', 'feature_names', 'target_names'];
// The arguments of `dataset` in one object.
const inOneObject = (value) => Boolean(value) && !(value instanceof Dataset) && !isList(value) && value.X !== undefined;
const isRecord = (value) => typeof value?.schema === 'string' && value.dataset !== undefined;

// The text of a record: the record itself, its JSON text, or a dataset of nirs4all-io.
function recordText(X) {
  if (typeof X === 'string') return /^\s*\{.*"nirs4all\.dataset\.v\d+"/s.test(X) ? X : undefined;
  if (typeof X?.toJSON === 'function') X = X.toJSON();
  return isRecord(X) ? (isAnswer(X) ? textOf(X) : exactJson(X, true)) : undefined;
}

const isFile = value => typeof value?.name === 'string' && (value.bytes instanceof Uint8Array || typeof value.arrayBuffer === 'function');

// What IO reads: one path or several, or a configuration, as an object or as its JSON text. `undefined` for arrays.
function files(X) {
  if (typeof X === 'string') return isPath(X) ? exactJson(X) : X;
  if (isList(X) ? typeof X[0] === 'string' : X && !isBlock(X) && !Object.values(X).every(isMatrix)) return exactJson(X);
}

/** The dataset that `host` made. */
export const datasetOf = (host, made, operands, warnings) => new Dataset(new Kept(host, { made }), operands, warnings);

async function read(request, operands, frame, supplied) {
  const host = await store(), { made, warnings } = await host.read_dataset({ ...request, operands }, frame, supplied);
  warned({ warnings });
  return datasetOf(host, made, operands, warnings);
}

/** The rows of a run: spectra `X`, the target `y` and what else is known of the samples. Or the files that hold
 * them, which IO reads. IO has the rules on names, targets, groups, partitions and folds. */
export async function dataset(X, y, options) {
  if (arguments.length === 1 && inOneObject(X)) return asDataset(X);
  const o = check_options(options, NAMES), { folds, aggregate, repetition } = o, operands = optional(o.operands);
  const held = X instanceof Dataset ? undefined : recordText(X);
  if (X instanceof Dataset || held !== undefined) {
    if ((y ?? undefined) !== undefined || HELD.some((name) => o[name] !== undefined)) throw new TypeError('This dataset already holds its target, its names, its partitions and its metadata');
    return settled(X instanceof Dataset ? X : await read({}, operands, { record: object({ dataset: held, folds: optional(folds), aggregate: optional(aggregate), repetition: optional(repetition) }) }),
      { name: o.name, task_type: o.task_type, ...held === undefined && { folds, aggregate, repetition } }, operands);
  }
  const direct = isFile(X) || Array.isArray(X) && isFile(X[0]);
  const supplied = direct ? [X].flat().concat(o.files ?? []) : o.files;
  // The tables in memory of a configuration, what it says of their columns, and those that no columns hold.
  const tables = {}, labels = {}, listed = [];
  if (!direct && X && !isTable(X) && typeof X === 'object') {
    X = { ...X };
    for (const [key, table] of Object.entries(X)) {
      if (!/^(?:(?:train|val|test)_(?:x|y|groups?|m|(sample)?meta(?:data)?)|metadata)$/.test(key) || !table || typeof table !== 'object') continue;
      if (isList(table) && (typeof table[0] === 'string' || table[0]?.input !== undefined)) continue;
      if (!isTable(table) && !Object.values(table).every(isList)) continue;
      X[key] = `<${key}>`;
      const { targets: cells, target_names } = targets(table, {}), made = cells.map(columnOf);
      sameLength(cells, key);
      if (!made.length || made.includes(undefined)) listed.push({ name: X[key], ...targetRows(table, key) });
      else {
        tables[X[key]] = { ...made };
        labels[X[key]] = target_names ? { columns: target_names } : { named: false };
      }
    }
  }
  const input = direct ? exactJson(Array.isArray(X) ? X.map(file => file.name) : X.name) : files(X);
  if (supplied && (!onPage() || !input)) throw new TypeError('Give files with a dataset configuration on a page');
  const { targets: cells, ...target } = targets(y, o), { groups, partition } = o;
  const rows = {
    name: o.name ?? (input ? undefined : 'dataset'), wavelengths: o.wavelengths, unit: o.unit, feature_names: o.feature_names, ...target,
    groups: isList(groups) ? undefined : groups, repetition, independent_unit_ids: o.independent_unit_ids, folds, aggregate,
    // One name for all the rows, or the rows of each partition.
    partitions: typeof partition === 'string' ? [partition] : isList(partition) && partition.length !== 1 ? undefined : partition,
  };
  const lists = { sample_ids: o.sample_ids, groups: isList(groups) ? groups : undefined, partitions: rows.partitions ? undefined : partition };
  const metadata = o.metadata && columns(o.metadata);
  for (const [name, values] of Object.entries(lists)) if (values) lists[name] = cellsOf(values); else delete lists[name];
  const COLUMN = { sample_ids: 'row.name', groups: 'row.group', partitions: 'row.partition' };
  const own = Object.fromEntries(Object.entries(lists).map(([name, one]) => [COLUMN[name], one])), field = Object.fromEntries(Object.entries(COLUMN).map(([name, column]) => [column, name]));
  const frame = placed(own, (name, left) => { rows[field[name]] = left; });
  // A null keeps the place of a column among the lists that stay in the record.
  rows.metadata = metadata && Object.fromEntries(Object.keys(metadata).map((name) => [name, null]));
  for (const [name, one] of Object.entries(metadata ?? {})) Object.assign(frame, placed({ [`metadata.${name}`]: one }, (_, left) => { rows.metadata[name] = left; }));
  Object.assign(frame, targetColumns(cells ?? [], rows));
  if (input) {
    const request = { input, tables: listed.length ? optional(listed) : undefined, target: optional(o.target), rows: exactJson(rows, true), editable: 'true' };
    return read(request, operands, { record: exactJson({ tables: labels }), columns: frame, tables }, supplied);
  }
  const { matrices, about } = sourcesOf(X, o);
  const sources = about.sources.map((source, at) => ({ ...source, values: { array: at } }));
  return read({ editable: 'true' }, operands, { record: exactJson({ rows, sources }, true), columns: frame, arrays: matrices });
}

/** The columns of the targets. When one has cells of several kinds, all of them stay lists. */
function targetColumns(cells, rows) {
  const made = cells.map(columnOf);
  if (made.includes(undefined)) { rows.targets = cells.map((column) => column.map(written)); return {}; }
  // An empty list says that nobody named the targets: the numbers only keep the columns apart.
  if (cells.length) rows.target_names ??= [];
  return Object.fromEntries(made.map((column, at) => [`target.${at}`, column]));
}

/** This dataset with other settings, when the user gives some. */
async function settled(data, settings, operands = data.operands) {
  const given = Object.fromEntries(Object.entries(settings).filter(([, value]) => value !== undefined));
  if (Object.keys(given).length) data = await declare(data, given);
  return operands === data.operands ? data : new Dataset(data.kept, operands, data.warnings);
}

/** What a user gives as one dataset: a result of `dataset`, its arguments in an object, or its first argument. */
export async function asDataset(value) {
  if (value instanceof Dataset) return value;
  if (inOneObject(value)) {
    const { X, y, ...rest } = value;
    return dataset(X, y, rest);
  }
  return dataset(value);
}

/** Put a dataset in the request of a run, with its other operands. */
export async function addDataset(request, value) {
  const { kept, operands } = await asDataset(value);
  Object.assign(request.fields, { dataset: request.named(kept), operands });
}

/** The frame of new rows, which a call keeps as it keeps a dataset. */
class NewRows {
  constructor(frame) { this.frame = frame; }
  async made() { return (await store()).new_rows(this.frame); }
}

/** Put new rows, without a target, in a request: a matrix, `{ X, sample_ids, metadata }`, or a dataset. */
export async function newRows(request, data, ids) {
  const given = isMatrix(data) ? { X: data } : data;
  const alone = given && isMatrix(given.X) && !given.X.columns && Object.keys(given).every((name) => ['X', 'sample_ids', 'metadata'].includes(name));
  if (!alone || ids != null && given.sample_ids != null) {
    Object.assign(request.fields, { dataset: request.named((await asDataset(data)).kept), sample_ids: ids == null ? undefined : list(ids) });
    return;
  }
  const x = matrix(given.X), ownNames = ids ?? given.sample_ids, names = ownNames && namesOf(ownNames, 'sample_ids', x.rows);
  const metadata = given.metadata && columns(given.metadata), cells = names ? { 'row.name': names } : {};
  for (const [name, one] of Object.entries(metadata ?? {})) {
    if (one.length !== x.rows) throw new TypeError(`metadata column '${name}' needs one value for each of the ${x.rows} samples`);
    cells[`metadata.${name}`] = one;
  }
  let mixed = false;
  const held = placed(cells, () => { mixed = true; });
  // Core also reads the rows as lists, for a column with cells of several kinds.
  if (mixed) Object.assign(request.fields, { x: exactJson(rowsIn(x)), sample_ids: optional(names), metadata: optional(metadata) });
  else request.fields.x = request.named(new NewRows({ columns: held, arrays: [{ name: 'x', ...x }] }));
}

/** Rows with their predictions, for a calibration. */
export function predictedRows(y_pred, sample_ids, y_true, { unit_ids, origin_ids, groups, augmented, row_identity, target_names }) {
  const predicted = targetRows(y_pred, 'y_pred');
  for (const row of predicted.rows) for (const cell of row) {
    if (cell === null) throw new TypeError('y_pred has a missing value');
    if (!JSON.isRawJSON(cell)) number(cell, 'y_pred');
  }
  const named = (ids, what) => (ids?.length ? list(namesOf(ids, what)) : undefined);
  const truth = y_true == null ? {} : targetRows(y_true, 'y_true');
  return object({
    sample_ids: named(sample_ids, 'sample_ids'), predictions: exactJson(predicted.rows), unit_ids: named(unit_ids, 'unit_ids'), origin_ids: named(origin_ids, 'origin_ids'),
    prediction_names: optional(target_names ?? predicted.columns), truth_names: optional(truth.columns),
    truth: optional(truth.rows), augmented: augmented && list(Array.from(augmented, Boolean)), groups: groups && optional(columns(groups)),
    row_identity: optional(row_identity),
  });
}

// Questions and edits: IO knows the rows, and the matrices stay here ------------------------------

/** Ask about rows, or change them. `options` are short, and each of the `lists` is a column. Gives the record of the
 * answer, its new view, and its columns, where null is a missing cell. */
async function asked({ view, matrices }, name, { selector, ...options } = {}, lists = {}) {
  const [short, long] = parted(selector, 'selector.');
  const made = placed({ ...lists, ...long }, (label, cells) => {
    if (label in long) short[label.slice('selector.'.length)] = cells; else options[label] = cells;
  });
  const record = exactJson({ options: { ...options, selector: selector ? short : undefined } }, true);
  const answer = readFrame((await ask(name, writeFrame({ record, columns: made, arrays: matrices, files: { view } }))).bytes);
  const found = Object.entries(Object.assign({}, answer.record, ...answer.tables.map(({ columns }) => columns))).filter(([, cells]) => isList(cells));
  return { record: answer.record, view: viewOf(answer), columns: Object.fromEntries(found.map(([label, cells]) => [label, plain(cells)])) };
}

const plain = (cells) => (ArrayBuffer.isView(cells) ? Array.from(cells, (cell) => (Number.isNaN(cell) ? null : cell)) : cells);

const query = async (data, name, options) => asked({ view: (await data.kept.table()).view }, name, options);

/** The rows of the columns `<word>0`, `<word>1`... */
function numbered(columns, word) {
  const lists = Object.keys(columns).filter((name) => name.startsWith(word)).map((_, at) => columns[word + at]);
  return Array.from(lists[0] ?? [], (_, row) => lists.map((cells) => cells[row]));
}

const sides = ['train', 'validation'];
/** The folds of the user for an edit: the name of each one, its rows as columns, and the number of its cross-validation
 * when there are several. */
function foldsOf(folds) {
  const repetitions = folds.map((fold) => fold.metadata?.repetition ?? 0), lists = {};
  folds.forEach((fold, at) => { for (const side of sides) if (fold[`${side}_sample_ids`]) lists[`fold.${at}.${side}`] = cellsOf(fold[`${side}_sample_ids`]); });
  return [{ folds: folds.map(({ fold_id }) => fold_id ?? null), fold_repetitions: repetitions.some(Boolean) ? repetitions : undefined }, lists];
}

async function change(data, name, options, lists, more) {
  const { view, matrices } = await data.kept.table();
  const answer = await asked({ view }, name, more ? { ...options, ...more.about, shapes: more.matrices.map(({ rows, cols }) => [rows, cols]) } : options, lists);
  const { warnings } = warned({ warnings: [answer.record?.warning, answer.record?.earlier].filter(Boolean) });
  const next = more ? answer.record.order.map(({ source, columns }, i) => followed(matrices[i], more.matrices[source], columns)) : matrices;
  return new Dataset(new Kept(await store(), { table: { view: answer.view, matrices: next } }), data.operands, warnings);
}

/** A matrix with the rows of another one after its own. `columns` has the place of each of its columns in the other. */
function followed(first, second, columns) {
  const values = new Float64Array(first.values.length + second.rows * first.cols);
  values.set(first.values);
  if (!columns) values.set(second.values, first.values.length);
  else for (let row = 0; row < second.rows; row++) columns.forEach((from, to) => { values[(first.rows + row) * first.cols + to] = second.values[row * second.cols + from]; });
  return { values, rows: first.rows + second.rows, cols: first.cols };
}

const selection = (selector, include_augmented) => ({ selector, include_augmented });

/** The positions, sample ids, partitions, origins and augmentations of matching rows. */
export const rows = async (data, selector, include_augmented = true) => (await query(data, 'rows', selection(selector, include_augmented))).columns;
/** What the dataset has, with the rows of its folds. */
export async function dataset_summary(data) {
  const { record: { folds, fold_repetitions, ...summary }, columns } = await query(data, 'dataset_summary');
  return {
    ...summary, folds: folds.map((fold_id, at) => ({
      fold_id, train_sample_ids: columns[`fold.${at}.train`], validation_sample_ids: columns[`fold.${at}.validation`],
      ...fold_repetitions[at] && { metadata: { repetition: fold_repetitions[at] } },
    })),
  };
}
export const bands = async (data, unit, src = 0) => (await query(data, 'bands', { unit, src })).columns.bands;
export const y = async (data, selector, include_augmented = true) => numbered((await query(data, 'y', selection(selector, include_augmented))).columns, 'target.');
export const metadata = async (data, selector, include_augmented = true) =>
  Object.fromEntries(Object.entries((await query(data, 'metadata', selection(selector, include_augmented))).columns).map(([name, cells]) => [name.slice('metadata.'.length), cells]));
export async function metadata_numeric(data, column, selector, method = 'label', include_augmented = true) {
  const { record: { how }, columns } = await query(data, 'metadata_numeric', { column, method, ...selection(selector, include_augmented) });
  return { values: columns.values ?? numbered(columns, 'values.'), how: { ...how, ...columns.classes && { classes: columns.classes } } };
}
export const get_tag = async (data, name, selector) => (await query(data, 'get_tag', { name, selector })).columns.values;

/** Join sources side by side, in the order in which the user gave them. */
export async function x(data, selector, include_augmented = true) {
  return spectra(data, (await rows(data, selector, include_augmented)).position);
}

/** Spectra in the requested order, with a copy identified by its own id. */
export async function x_rows(data, sample_ids) {
  const { view } = await data.kept.table();
  return spectra(data, (await asked({ view }, 'dataset_places', {}, { sample: cellsOf(sample_ids) })).columns.position);
}

async function spectra(data, position) {
  const { matrices } = await data.kept.table();
  return position.map((row) => matrices.flatMap(({ values, cols }) => plain(values.subarray(row * cols, (row + 1) * cols))));
}

export const set_tag = (data, name, sample_ids, values) => {
  const [options, lists] = parted({ name, sample: sample_ids, values });
  return change(data, 'set_tag', options, lists);
};
export const remove_tag = (data, name) => change(data, 'remove_tag', { name });
export const set_folds = (data, folds) => change(data, 'set_folds', ...foldsOf(folds));
export const declare = (data, settings) => {
  const { folds, groups, ...options } = settings, [given, lists] = folds ? foldsOf(folds) : [{ folds }, {}];
  if (isList(groups)) lists.groups = cellsOf(groups); else options.groups = groups;
  return change(data, 'declare', { ...options, ...given }, lists);
};
export const add_metadata = (data, metadata) =>
  change(data, 'add_metadata', {}, Object.fromEntries(Object.entries(columns(metadata)).map(([name, cells]) => [`metadata.${name}`, cells])));
export const add_metadata_column = (data, column, values) => change(data, 'add_metadata_column', { column }, { values: cellsOf(values) });
export const update_metadata = (data, column, values, selector, include_augmented = true) =>
  change(data, 'update_metadata', { column, ...selection(selector, include_augmented) }, { values: cellsOf(values) });
export const add_targets = (data, values) => {
  const { targets: cells, target_names } = targets(values, {});
  return change(data, 'add_targets', { target_names }, Object.fromEntries(cells.map((column, at) => [`target.${at}`, column])));
};
export const add_samples = (data, X, indexes = {}, bands = {}) => change(data, 'add_samples', ...parted(indexes), sourcesOf(X, bands));
export const augment_samples = (data, X, augmentation, selector, count = 1) => {
  const [options, lists] = parted({ augmentation, count });
  return change(data, 'augment_samples', { ...options, selector }, lists, sourcesOf(X, {}));
};

/** The declared signal or the signal detected by Methods on the training spectra. */
export async function signal_type(data, src = 0, redetect = false) {
  const { record } = await query(data, 'dataset_signal_info', { src, redetect });
  return record.detect ? (await asked(await data.kept.table(), 'signal_type', { src, redetect })).record : record.signal;
}
