// The results and the models behind the objects of Node.js. The program of Core keeps them in
// folders, and this file says which ones an object needs. `page.js` has the same two classes.
import { ask, call, fullPath, warned } from './core.js';
import { readFrame, tableColumns, writeFrame } from './frame.js';
import { exactJson, optional, parseExact } from './json.js';
import { folder, forget, hold, keep, makeFolder, release, remove, writeFile } from './node-files.js';

export { changed_datasets, dataset_record, new_rows, read_dataset } from './node-files.js';

/** Run a command that writes results or a model: its answer, and the temporary folder that has them. */
async function making(command, request, options = {}) {
  const own = await folder(), { join } = await import('node:path');
  try {
    const flags = { ...options.flags, destination: join(own, 'results') };
    return { own, answer: parseExact((await ask(command, request, { ...options, flags })).text) };
  } catch (error) { remove(own); throw error; }
}

/** The path of a file or of a folder that the user gives as a path, as bytes, or as the bytes of each file. */
async function placed(given) {
  if (typeof given === 'string') return { path: await fullPath(given), own: [] };
  const own = await folder(), { join } = await import('node:path');
  for (const [name, bytes] of Object.entries(given instanceof Uint8Array ? { 'results.n4a': given } : given)) writeFile(join(own, name), bytes);
  return { path: given instanceof Uint8Array ? join(own, 'results.n4a') : own, own: [own] };
}

/** Results to ask. `place` has the folders of `results`, or a `workspace` with its `filter` or the name of its
 * `saved_predictions`. `transformed` has the rows of each recipe without a model, and `drawn` the pictures of the run. */
class NodeResults {
  #place; #own; #runs = new Map(); #whole;
  constructor(place, own = [], { transformed = [], drawn = [] } = {}) {
    Object.assign(this, { transformed, drawn });
    this.#place = place; this.#own = own;
    keep(this, own);
  }

  get #open() {
    if (!this.#place) throw new Error('These results are closed');
    return this.#place;
  }
  #hold(path) {
    this.#own.push(path);
    hold([path]);
    return path;
  }

  async ask(question) {
    return readFrame((await ask('ask', exactJson({ ...this.#open, question }, true))).bytes);
  }

  /** The folder of one run of a workspace. */
  async #run(run) {
    if (!this.#runs.has(run)) {
      const { workspace } = this.#open, { workspace: change } = await import('./workspace.js'), { join } = await import('node:path');
      const path = join(this.#hold(await folder()), 'results');
      await change(workspace, 'export_run', { run, destination: path, read_only: true });
      this.#runs.set(run, path);
    }
    return this.#runs.get(run);
  }

  /** The folders that have these results. */
  async folders() {
    if (this.#open.results) return this.#open.results;
    if (this.#open.saved_predictions) return [await this.folder()];
    const { run, status } = (await this.ask({ ask: { what: 'runs' } })).tables[0].columns, folders = [];
    for (const [at, name] of run.entries()) if (status[at] !== 'failed') folders.push(await this.#run(name));
    return folders;
  }

  /** One folder that has these results. */
  async folder() {
    const { results, workspace, saved_predictions } = this.#open;
    if (results?.length === 1) return results[0];
    if (!this.#whole) {
      const { own, answer } = await making('save', exactJson(saved_predictions ? { workspace, saved_predictions } : { results: await this.folders() }));
      this.#hold(own);
      this.#whole = answer.results;
    }
    return this.#whole;
  }

  /** What a command reads as the predictions of one model. */
  async #predictions() { return this.#open.saved_predictions ? this.#open : this.folder(); }

  /** The fitted model `id` of `run`. Without an id, the one that `best` predicts with. */
  async model(id, run) {
    const archive = this.#open.workspace && run !== undefined ? await this.#run(run) : await this.folder();
    return new NodeModel({ archive, id }, this);
  }

  async join(others) {
    const all = [this, ...others], folders = await Promise.all(all.map((one) => one.folders()));
    return new NodeResults({ results: [...new Set(folders.flat())] }, all.flatMap((one) => one.#own));
  }

  async #changed(command, request) {
    const { own, answer } = await making(command, request);
    return { own, path: answer.results };
  }
  async add(given, said) {
    const results = await this.folders(), predictions = await given.#predictions();
    const { own, path } = await this.#changed('add_predictions', exactJson({ results, predictions, said }, true));
    return new NodeResults({ results: [...results, path] }, [...this.#own, own]);
  }
  async with_measured(columns) {
    const { own, path } = await this.#changed('with_measured', writeFrame({ record: exactJson({ predictions: await this.#predictions() }), columns: tableColumns(columns) }));
    return new NodeResults({ results: [path] }, [own]);
  }
  /** `calibration` is its JSON text, or the path or the bytes of the `.n4a` file that has it. */
  async #calibration({ text, file }, answer) {
    const from = file && await placed(file);
    try {
      return await answer({ calibration: from ? optional(from.path) : text, predictions: exactJson(await this.#predictions()) });
    } finally { from?.own.forEach(remove); }
  }
  async calibrated(calibration) {
    const { own, path } = await this.#calibration(calibration, (request) => this.#changed('predict_calibrated', request));
    return new NodeResults({ results: [path] }, [own]);
  }
  /** The coverage and the widths of the intervals on the measured values. */
  conformal_metrics(calibration) { return this.#calibration(calibration, (request) => call('conformal_metrics', request)); }

  /** The answer of a chart of a dataset that also shows these results. */
  async chart(request, format) {
    request.fields.results = optional(await this.folder());
    return ask('chart', request, { flags: { format } });
  }

  async save(path) {
    const destination = await fullPath(path);
    await ask('save', exactJson({ results: await this.folders() }), { flags: { destination } });
    return destination;
  }

  close() {
    if (!this.#place) return;
    this.#place = undefined;
    forget(this);
    release(this.#own);
  }
}

/** A fitted model: a file, or the model `id` of a folder of results. */
class NodeModel {
  #place; #results;
  /** `results` keeps the folder of the model as long as the model is there. */
  constructor(place, results) { this.#place = place; this.#results = results; }
  get results() { return this.#results; }

  #options(flags) { return { archive: this.#place.archive, flags: { model: this.#place.id, ...flags } }; }
  /** The text of an answer. */
  async call(command, request) { return (await ask(command, request, this.#options())).text; }
  async facts() { return (await ask('load_model', undefined, this.#options())).text; }

  async predictions(request) {
    const { own, answer } = await making('predict', request, this.#options());
    return new NodeResults({ results: [answer.results] }, [own]);
  }

  /** `{ results }` after a full training, and `{ model }` after a transfer. */
  async retrain(request) {
    const { own, answer } = await making('retrain', request, this.#options());
    const results = new NodeResults({ results: [answer.results ?? answer.model] }, [own]);
    return answer.results ? { results } : { model: new NodeModel({ archive: answer.model }, results) };
  }

  /** The calibration, and the bytes of a copy of the file of the model with it, or this copy at `path`. */
  async calibrate(request, { makes, path }) {
    return ask('calibrate', request, { ...this.#options({ destination: path && await fullPath(path) }), makes });
  }

  /** The file at `path` with the parts `contents`, or its bytes without a path. */
  export(path, contents) { return this.#write('export', path, { contents: optional(contents) }); }
  /** The same for the fitted model alone, or for the one of a fold. */
  export_model(path, fold) { return this.#write('export_model', path, undefined, { fold }); }
  async #write(command, path, request, flags) {
    const { text, made } = await ask(command, request, { ...this.#options({ destination: await fullPath(path), ...flags }), makes: path === undefined });
    const answer = warned(parseExact(text));
    return made ?? answer.path;
  }
}

// An object stays until the end of its calls, also when the user has forgotten it: its folders leave with it.
const calls = new Set();
async function during(objects, work) {
  calls.add(objects);
  try { return await work(); } finally { calls.delete(objects); }
}
for (const { prototype } of [NodeResults, NodeModel]) for (const [name, { value }] of Object.entries(Object.getOwnPropertyDescriptors(prototype))) {
  if (value && name !== 'constructor' && name !== 'close') prototype[name] = function (...given) { return during([this, given], () => value.apply(this, given)); };
}

/** The pictures of the chart steps of each run, in `charts/` of the workspace. The run is complete without them. */
async function draw(runs, workspace) {
  const pictures = [], { join } = await import('node:path');
  for (const { run, charts } of runs) for (const [at, { keyword, description }] of charts.entries()) {
    const destination = join(workspace, 'charts', run.replaceAll(':', '-'), `${String(at + 1).padStart(2, '0')}_${keyword}.png`);
    try {
      makeFolder(destination);
      pictures.push(await call('chart', exactJson(description), { flags: { destination } }));
    } catch (error) { console.warn(`The chart ${keyword} was not drawn: ${error.message}`); }
  }
  return pictures;
}

/** Train. `workspace` is its folder, when the run is kept. */
export async function run_results(request, { source_id, follow, workspace }) {
  const { own, answer: { results, rows, charts } } = await making('run', request, { flags: { source_id }, follow });
  return new NodeResults({ results: [results] }, [own], { transformed: rows.map((one) => one.rows), drawn: await draw(charts, workspace) });
}

/** The predictions of another program: what the user says of them, and their columns. */
export async function given_results(said, columns) {
  const { own, answer } = await making('predictions', writeFrame({ record: exactJson(said), columns: tableColumns(columns) }));
  return new NodeResults({ results: [answer.results] }, [own]);
}

export async function file_results(given) {
  const { path, own } = await placed(given);
  return new NodeResults({ results: [path] }, own);
}

/** The model of a file or of a folder of results. */
export async function file_model(given) {
  const results = await file_results(given);
  return results.model();
}

/** The runs of a workspace, or the predictions that it keeps under a name. */
export const workspace_results = (place) => new NodeResults(place);
