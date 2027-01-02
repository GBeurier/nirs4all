// Core on a page: compiled to WebAssembly, it calls the loaded Methods module and the operators of
// JavaScript. The classes have the same methods as those of `node-results.js` and `node-files.js`.
import { callName, needsNode, pageSettings, warned } from './core.js';
import { readFrame, tableColumns, writeFrame } from './frame.js';
import { page_controllers, yours } from './host.js';
import { answered, exactJson, object, parseExact } from './json.js';
import { N4mWasmEstimatorControllers } from './methods/n4m_estimator_controller.mjs';
import { load_core_native, loaded_core_native } from './native.js';
import { load_methods_wasm } from './upstreams.js';

/** Core's callback into Methods. `settings` are those of `use_wasm`. */
export async function methodsHost(native, settings = {}) {
  const methods = settings.methods ?? await load_methods_wasm();
  await methods.loadModule();
  return N4mWasmEstimatorControllers.bindMethods(methods, native, settings);
}

/** What a call that computes takes at the end: the function that Core calls, and whether it also runs
 * JavaScript. `names` are the operators of the call. */
async function computing(native, names = [], { methods = true } = {}) {
  const settings = pageSettings(), all = [...new Set([...names, ...Object.keys(yours)])];
  const javascript = all.length ? await page_controllers(all, { ...settings.operators, ...yours }) : undefined;
  const host = methods ? await methodsHost(native, { ...settings, javascript }) : javascript && ((name, ...call) => javascript(...call));
  return [host, Boolean(javascript)];
}

const operatorsOf = (native, request) => (request.includes('"javascript:') ? native.javascript_operators(request) : []);

/** What a call of Core reads: the texts of a request, and its datasets or the new rows that it names `x`. */
async function asked(native, request) {
  const { text = request, datasets = [] } = request, one = new native.Asked(text);
  for (const made of await Promise.all(datasets.map((kept) => kept.made()))) {
    if (made instanceof PageDataset) one.with(made.own); else one.with_rows(writeFrame(made, true), made.arrays[0].values);
  }
  return [one, text];
}

/** The commands on datasets, recipes, charts and calibrations. */
export async function pageCommand(command, request, { archive, run, source, numeric }) {
  const native = await load_core_native();
  if (command === 'get_keyword_registry') return { text: native.recipe_keywords_json() };
  if (request instanceof Uint8Array) return { bytes: native.view_command(command, request, ...numeric ? await computing(native) : [undefined, false]) };
  const [given, text] = await asked(native, request);
  if (command === 'expand_recipe') return { text: native.expand_recipe_json(text) };
  const call = numeric ? await computing(native, operatorsOf(native, text)) : [undefined, false];
  const [answer, made] = native.browser_command(command, given, source ?? '', run ?? '', archive, ...call);
  return { text: answer, bytes: new TextEncoder().encode(answer), made };
}

/** A dataset in the memory of Core. */
class PageDataset {
  constructor(own) { this.own = own; }
  async frame() { return this.own.frame(); }
}

const isFile = (value) => typeof value?.name === 'string' && (value.bytes instanceof Uint8Array || typeof value.arrayBuffer === 'function');

/** New rows for a model, from what `frameParts` takes: Core borrows the matrix during the call. */
export const new_rows = (frame) => frame;

/** Make a dataset from what `request` says, the bytes of its `files`, and `frame`, its bytes or what `frameParts` takes.
 * Gives `{ made, warnings }`. */
export async function read_dataset(request, frame, files = []) {
  const bytes = await Promise.all(files.map(async (file) => {
    if (!isFile(file)) throw new TypeError('Give a File or { name, bytes } with a Uint8Array');
    return file.bytes instanceof Uint8Array ? file.bytes : new Uint8Array(await file.arrayBuffer());
  }));
  const { DatasetHandle } = await load_core_native(), own = handle(DatasetHandle, object(request), frame, files.map(({ name }) => name), bytes);
  return { made: new PageDataset(own), warnings: own.warnings() };
}

/** The datasets of a request after a change of their spectra. */
export async function changed_datasets(request) {
  const native = await load_core_native(), [given] = await asked(native, request);
  return native.changed_datasets(given, ...await computing(native)).map((own) => new PageDataset(own));
}

/** The matrices go beside the bytes of the frame. */
const handle = (DatasetHandle, text, frame, names = [], files = []) => (!frame || ArrayBuffer.isView(frame) ? new DatasetHandle(text, frame, [], names, files)
  : new DatasetHandle(text, writeFrame(frame, true), frame.arrays?.map(({ values }) => values) ?? [], names, files));

/** The JSON text of a dataset: one that Core made, or what `frameParts` takes. */
export function dataset_record(given) {
  const own = given.own ?? handle(loaded_core_native().DatasetHandle, '{}', given);
  try { return own.record(); } finally { if (!given.own) own.free(); }
}

/** Whether the answer to `ask` is computed by Methods. A page to read holds the charts of its report. */
const needsMethods = ({ what, content, format }) => (what === 'save' ? content && (format === 'html' || needsMethods(content)) : ['compare', 'summary', 'chart'].includes(what));
const shown = (warnings) => warned({ warnings });

class PageResults {
  #open;
  constructor(own) {
    this.#open = own;
    this.transformed = parseExact(own.rows());
    this.drawn = [];
  }
  get #own() {
    if (!this.#open) throw new Error('These results are closed');
    return this.#open;
  }

  async ask(question) {
    const { metric } = question.ask, methods = needsMethods(question.ask), text = exactJson(question, true);
    let call = [undefined, false];
    if (metric || methods) call = await computing(await load_core_native(), metric ? [metric.class.replace(/^javascript:/, '')] : [], { methods });
    return readFrame(this.#own.ask(text, ...call));
  }

  async model(id) { return new PageModel(this.#own.model(id), this); }
  async join(others) { return new PageResults(others.reduce((all, one) => all.join(one.#own), this.#own)); }
  async add(given, said) { return new PageResults(this.#own.add(given.#own, exactJson(said))); }
  async with_measured(columns) { return new PageResults(this.#own.with_measured(writeFrame({ columns: tableColumns(columns) }))); }
  async calibrated({ text, file }) { return new PageResults(this.#own.calibrated(text, file)); }
  /** The coverage and the widths of the intervals on the measured values. */
  async conformal_metrics({ text, file }) { return answered(this.#own.conformal_metrics(text, file)); }

  /** The answer of a chart of a dataset that also shows these results. */
  async chart(request, format) {
    const native = await load_core_native(), [given] = await asked(native, request);
    return { text: this.#own.chart(given, format, ...await computing(native)) };
  }

  /** The bytes of each file of the folder that the other languages open, by its name. With a name that ends with
   * `.html`, those of a page to read. */
  async save(path) {
    if (path === undefined) return Object.fromEntries(this.#own.files());
    if (/\.html$/i.test(path)) return (await this.ask({ ask: { what: 'save', content: { what: 'report' }, format: 'html' } })).files[0].bytes;
    if (/\.zip$/i.test(path)) throw new TypeError('A page writes no zip file: save() without a path gives the bytes of each file of the folder');
    return needsNode('a path');
  }
  close() {
    this.#open?.free();
    this.#open = undefined;
  }
}

class PageModel {
  #own; #results;
  constructor(own, results) { this.#own = own; this.#results = results; }
  get results() { return this.#results; }
  async facts() { return this.#own.facts(); }

  async #computing(native, text) { return computing(native, [...this.#own.operators(), ...operatorsOf(native, text)]); }

  async #run(command, request, ...more) {
    const native = await load_core_native(), [given, text] = await asked(native, request), name = command === 'predictions' ? 'predict' : command;
    return this.#own[command](given, ...more, callName(name), ...await this.#computing(native, text));
  }

  async call(command, request) {
    if (command !== 'trained_on' && command !== 'training_columns') return this.#run(command, request);
    return this.#own[command]((await asked(await load_core_native(), request))[0]);
  }

  async predictions(request) { return new PageResults(await this.#run('predictions', request)); }

  async retrain(request) {
    const [results, model, warnings] = await this.#run('retrain', request);
    shown(warnings);
    return { results: results && new PageResults(results), model: model && new PageModel(model) };
  }

  async calibrate(request, { makes, path }) {
    if (path !== undefined) throw new TypeError('A page writes no file: `archive: true` answers the bytes of the new .n4a file');
    const [answer, made] = await this.#run('calibrate', request, Boolean(makes));
    return { text: answer, made };
  }

  /** The bytes of the fitted model alone, or of the one of a `fold`. */
  async export_model(path, fold) {
    if (path !== undefined) needsNode('a path');
    return this.#own.fitted_model(fold);
  }

  /** The bytes of the file. A part of `contents` names its files by objects `{ name, bytes }`. */
  async export(path, contents = 'model') {
    if (path !== undefined) needsNode('a path');
    const files = [];
    const named = (part, pieces) => (!Array.isArray(pieces) ? pieces : pieces.map((piece) => {
      if (!(piece?.bytes instanceof Uint8Array)) return piece;
      files.push({ part, ...piece });
      return piece.name;
    }));
    const parts = typeof contents === 'string' || Array.isArray(contents) ? contents
      : Object.fromEntries(Object.entries(contents).map(([part, pieces]) => [part, named(part, pieces)]));
    const [bytes, receipt] = this.#own.export(exactJson(parts), files.map(({ part }) => part), files.map(({ name }) => name), files.map((file) => file.bytes));
    warned(JSON.parse(receipt));
    return bytes;
  }
}

/** Train. */
export async function run_results(request, { source_id, follow }) {
  const native = await load_core_native(), [given, text] = await asked(native, request);
  const [host, javascript] = await computing(native, operatorsOf(native, text));
  let thrown;
  const follows = Boolean(follow.task || follow.trials);
  const followed = (name, ...args) => {
    const [, word] = /^nirs4all-(task|trials)$/.exec(name) ?? [];
    if (!word) return host(name, ...args);
    // As for the program: only the answer of `trials` stops the run.
    try { return follow[word]?.(JSON.parse(args[0])) !== false || word === 'task'; } catch (error) { thrown = { error }; throw error; }
  };
  try {
    const [results, warnings] = native.run_pipeline(given, source_id ?? '', callName('run'), follows ? followed : host, follows, javascript);
    shown(warnings);
    return new PageResults(results);
  } catch (error) { throw thrown ? thrown.error : error; }
}

/** The predictions of another program: what the user says of them, and their columns. */
export async function given_results(said, columns) {
  return new PageResults((await load_core_native()).ResultsHandle.predictions(writeFrame({ record: exactJson(said), columns: tableColumns(columns) })));
}

/** The results of a `.n4a` file, or of the files that `save` gave. */
export async function file_results(given) {
  if (typeof given === 'string') throw new TypeError('A page reads a file from its bytes, a Uint8Array: to read a path, use Node.js');
  const { ResultsHandle } = await load_core_native();
  return new PageResults(given instanceof Uint8Array ? ResultsHandle.of_file(given) : ResultsHandle.of_folder(Object.keys(given), Object.values(given)));
}

/** The model of a file or of a folder of results. */
export async function file_model(given) {
  return (await file_results(given)).model();
}
