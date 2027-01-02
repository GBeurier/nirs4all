// Core on a page: compiled to WebAssembly, it calls the loaded Methods module and the operators of
// JavaScript. The classes have the same methods as those of `node-results.js`.
import { callName, needsNode, pageSettings, warned } from './core.js';
import { readFrame, writeFrame } from './frame.js';
import { page_controllers, yours } from './host.js';
import { exactJson, object, parseExact } from './json.js';
import { N4mWasmEstimatorControllers } from './methods/n4m_estimator_controller.mjs';
import { load_core_native } from './native.js';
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

/** The commands on datasets, recipes, charts and calibrations. */
export async function pageCommand(command, request, { archive, run, source, numeric }) {
  const native = await load_core_native();
  if (command === 'expand_recipe') return { text: native.expand_recipe_json(request) };
  if (command === 'get_keyword_registry') return { text: native.recipe_keywords_json() };
  const call = numeric ? await computing(native, operatorsOf(native, request)) : [undefined, false];
  const [text, made] = native.browser_command(command, request, source ?? '', run ?? '', archive, ...call);
  return { text, made };
}

/** Whether the answer to `ask` is computed by Methods. A page to read holds the charts of its report. */
const needsMethods = ({ what, content, format }) => (what === 'save' ? content && (format === 'html' || needsMethods(content)) : ['compare', 'summary', 'chart'].includes(what));
const shown = (warnings) => warned({ warnings });

class PageResults {
  #open;
  constructor(own) {
    this.#open = own;
    const rows = own.rows();
    this.transformed = rows === undefined ? null : parseExact(rows);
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
  async with_measured(columns) { return new PageResults(this.#own.with_measured(writeFrame({}, columns))); }
  async calibrated({ text, file }) { return new PageResults(this.#own.calibrated(text, file)); }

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

/** The numbers of a matrix, row after row. */
const block = (x) => Float64Array.from(x.flat(), (cell) => (cell === null ? NaN : Number(cell.rawJSON ?? cell)));

class PageModel {
  #own; #results;
  constructor(own, results) { this.#own = own; this.#results = results; }
  get results() { return this.#results; }
  async facts() { return this.#own.facts(); }

  async #computing(text) {
    const native = await load_core_native();
    return computing(native, [...this.#own.operators(), ...operatorsOf(native, text)]);
  }

  async #rows(command, { request, x }) {
    const text = object(request), call = await this.#computing(text);
    return this.#own[command](text, x && block(x), x?.[0]?.length ?? 0, callName(command === 'predictions' ? 'predict' : command), ...call);
  }

  async call(command, given) {
    if (command === 'transform') return this.#rows(command, given);
    const text = object({ ...given.request, x: given.x && exactJson(given.x) });
    if (command === 'training_columns') return this.#own.training_columns(text);
    if (command === 'trained_on') return JSON.stringify({ trained_on: this.#own.trained_on(given.request.dataset) });
    return this.#own[command](text, callName(command), ...await this.#computing(text));
  }

  async predictions(given) { return new PageResults(await this.#rows('predictions', given)); }

  async retrain({ request }) {
    const text = object(request), call = await this.#computing(text);
    const [results, model, warnings] = this.#own.retrain(text, callName('retrain'), ...call);
    shown(warnings);
    return { results: results && new PageResults(results), model: model && new PageModel(model) };
  }

  async calibrate({ request }, { makes, path }) {
    if (path !== undefined) throw new TypeError('A page writes no file: `archive: true` answers the bytes of the new .n4a file');
    const text = object(request), call = await this.#computing(text);
    const [answer, made] = this.#own.calibrate(text, Boolean(makes), callName('calibrate'), ...call);
    return { text: answer, made };
  }

  /** The bytes of the fitted model alone. */
  async export_model(path, fold) {
    if (path !== undefined) needsNode('a path');
    if (fold !== undefined) throw new TypeError('A page gives the final model alone: `fold` needs Node.js');
    return this.#own.fitted_model();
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

/** Train. `request` has the JSON texts of its members. */
export async function run_results(request, { source_id, follow }) {
  const native = await load_core_native(), text = object(request);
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
    const [results, warnings] = native.run_pipeline(text, source_id ?? '', callName('run'), follows ? followed : host, follows, javascript);
    shown(warnings);
    return new PageResults(results);
  } catch (error) { throw thrown ? thrown.error : error; }
}

/** The predictions of another program: what the user says of them, and their columns. */
export async function given_results(said, columns) {
  return new PageResults((await load_core_native()).ResultsHandle.predictions(writeFrame(said, columns)));
}

/** The results of a `.n4a` file, or of the files that `save` gave. */
export async function file_results(given) {
  if (typeof given === 'string') throw new TypeError('A page reads a file from its bytes, a Uint8Array');
  const { ResultsHandle } = await load_core_native();
  return new PageResults(given instanceof Uint8Array ? ResultsHandle.of_file(given) : ResultsHandle.of_folder(Object.keys(given), Object.values(given)));
}

/** The model of a file or of a folder of results. */
export async function file_model(given) {
  return (await file_results(given)).model();
}
