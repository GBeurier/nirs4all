// The results and the models behind the objects of Node.js. The program of Core keeps them in
// folders, and this file says which ones an object needs. `page.js` has the same two classes.
import { ask, fullPath, temporary, warned } from './core.js';
import { exactJson, optional, parseExact } from './json.js';
import { readFrame, writeFrame } from './frame.js';

/** The temporary folders, with the number of objects that use each one. */
const held = new Map();
let fs;
const remove = (path) => fs.rmSync(path, { recursive: true, force: true });

function release(paths) {
  for (const path of paths) {
    const users = held.get(path) - 1;
    if (users) held.set(path, users);
    else { held.delete(path); remove(path); }
  }
}
// An object that the user forgets frees its folders too.
const forgotten = new FinalizationRegistry(release);

async function folder() {
  if (!fs) {
    fs = await import('node:fs');
    process.on('exit', () => { for (const path of held.keys()) remove(path); });
  }
  return temporary();
}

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
  const own = await folder(), { join, dirname } = await import('node:path');
  const files = given instanceof Uint8Array ? { 'results.n4a': given } : given;
  for (const [name, bytes] of Object.entries(files)) {
    fs.mkdirSync(dirname(join(own, name)), { recursive: true });
    fs.writeFileSync(join(own, name), bytes);
  }
  return { path: given instanceof Uint8Array ? join(own, 'results.n4a') : own, own: [own] };
}

/** Results to ask. `place` has the folders of `results`, or a `workspace` with its `filter`. */
class NodeResults {
  #place; #own; #runs = new Map(); #whole;
  constructor(place, own = [], transformed = null) {
    this.#place = place; this.#own = own; this.transformed = transformed;
    for (const path of own) held.set(path, (held.get(path) ?? 0) + 1);
    forgotten.register(this, own, this);
  }

  /** The commands on a folder of results cannot read these ones in their place. */
  get in_workspace() { return this.#open.workspace !== undefined; }
  get #open() {
    if (!this.#place) throw new Error('These results are closed');
    return this.#place;
  }
  #hold(path) {
    this.#own.push(path);
    held.set(path, 1);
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
    const { run, status } = (await this.ask({ ask: { what: 'runs' } })).tables[0].columns, folders = [];
    for (const [at, name] of run.entries()) if (status[at] !== 'failed') folders.push(await this.#run(name));
    return folders;
  }

  async #one() {
    const folders = await this.folders();
    if (folders.length === 1) return folders[0];
    if (!this.#whole) {
      const { own, answer } = await making('save', exactJson({ results: folders }));
      this.#hold(own);
      this.#whole = answer.results;
    }
    return this.#whole;
  }

  /** The fitted model `id` of `run`. Without an id, the one that `best` predicts with. */
  async model(id, run) {
    const archive = this.#open.workspace && run !== undefined ? await this.#run(run) : await this.#one();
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
    const results = await this.folders(), [predictions] = await given.folders();
    const { own, path } = await this.#changed('add_predictions', exactJson({ results, predictions, said }, true));
    return new NodeResults({ results: [...results, path] }, [...this.#own, own]);
  }
  async with_measured(columns) {
    const { own, path } = await this.#changed('with_measured', writeFrame({ predictions: await this.#one() }, columns));
    return new NodeResults({ results: [path] }, [own]);
  }
  /** `calibration` is its JSON text, or the path or the bytes of the `.n4a` file that has it. */
  async calibrated({ text, file }) {
    const from = file && await placed(file);
    const request = { calibration: from ? optional(from.path) : text, predictions: optional(await this.#one()) };
    try {
      const { own, path } = await this.#changed('predict_calibrated', request);
      return new NodeResults({ results: [path] }, [own]);
    } finally { from?.own.forEach(remove); }
  }

  async save(path) {
    const destination = await fullPath(path);
    await ask('save', exactJson({ results: await this.folders() }), { flags: { destination } });
    return destination;
  }

  close() {
    if (!this.#place) return;
    this.#place = undefined;
    forgotten.unregister(this);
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
  /** The text of an answer. `x` has the rows of a matrix, beside the JSON texts of the other members. */
  async call(command, { request, x }) {
    return (await ask(command, { ...request, x: x && exactJson(x) }, this.#options())).text;
  }
  async facts() { return (await ask('load_model', undefined, this.#options())).text; }

  async predictions({ request, x }) {
    const { own, answer } = await making('predict', { ...request, x: x && exactJson(x) }, this.#options());
    return new NodeResults({ results: [answer.results] }, [own]);
  }

  /** `{ results }` after a full training, and `{ model }` after a transfer. */
  async retrain({ request }) {
    const { own, answer } = await making('retrain', request, this.#options());
    const results = new NodeResults({ results: [answer.results ?? answer.model] }, [own]);
    return answer.results ? { results } : { model: new NodeModel({ archive: answer.model }, results) };
  }

  /** The calibration, and the bytes of a copy of the file of the model with it, or this copy at `path`. */
  async calibrate({ request }, { makes, path }) {
    return ask('calibrate', request, { ...this.#options({ destination: path && await fullPath(path) }), makes });
  }

  /** The file at `path` with the parts `contents`, or its bytes without a path. */
  export(path, contents) { return this.#write('export', path, { contents: optional(contents) }); }
  /** The same for the fitted model alone, or for the one of a fold. */
  export_model(path, fold) { return this.#write('export_model', path, { fold: optional(fold) }); }
  async #write(command, path, request) {
    const { text, made } = await ask(command, request, { ...this.#options({ destination: await fullPath(path) }), makes: path === undefined });
    const answer = warned(parseExact(text));
    return made || answer.path;
  }
}

/** Train. `request` has the JSON texts of its members. */
export async function run_results(request, { source_id, follow }) {
  const { own, answer } = await making('run', request, { flags: { source_id }, follow });
  if (answer.results) return new NodeResults({ results: [answer.results] }, [own]);
  remove(own);
  return new NodeResults({ results: [] }, [], answer);
}

/** The predictions of another program: what the user says of them, and their columns. */
export async function given_results(said, columns) {
  const { own, answer } = await making('predictions', writeFrame(said, columns));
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
