// A workspace on the disk. Core reads and writes it, and one that is broken is refused.
import { ask, call, fullPath, needsNode, Request } from './core.js';
import { Dataset } from './dataset.js';
import { tableOf } from './frame.js';
import { answered, exactJson, object, optional, textOf, tokens } from './json.js';
import { workspace_results } from './node-results.js';
import { of } from './predictions.js';
import { named, present } from './question.js';
import { recipeText } from './recipe.js';
import { opened, Results } from './results.js';

/** One operation of Core on a workspace: `list`, `find_runs`, `read_record`... `fields` are those of the
 * operation in snake_case, `read_only`, and `expected_revision` and `expected_workspace_id`, which refuse a
 * workspace that has changed. */
export async function workspace(path, operation, fields) {
  needsNode('a workspace');
  const { read_only = false, ...given } = fields ?? {}, root = {}, members = { name: optional(operation) }, request = new Request();
  Object.assign(root, pins(path));
  for (const [name, value] of Object.entries(given)) {
    const into = ['expected_revision', 'expected_workspace_id', 'at_revision'].includes(name) ? root : members;
    into[name] = ['destination', 'source', 'artifact', 'archive', 'path', 'results', 'predictions'].includes(name) ? optional(await fullPath(value))
      : name === 'recipe' ? await recipeText(value) : value instanceof Dataset ? request.named(value.kept) : optional(value);
  }
  request.fields = { schema: '"nirs4all.native-workspace.v1"', read_only: String(Boolean(read_only)), operation: object(members), ...root };
  const { text } = await ask('workspace', request,
    { flags: { workspace: await fullPath(typeof path === 'string' ? path : path.path), methods_library: process.env.N4M_LIBRARY_PATH || process.env.N4M_LIB_PATH } });
  const answer = tokens(text);
  if (typeof path !== 'string' && given.at_revision === undefined) path.revision = answered(exactJson(answer.revision));
  return answered(exactJson(answer.result ?? null));
}

/** Options where one tag is a list of one. */
const withTags = (options) => (options?.tags ? { ...options, tags: [options.tags].flat() } : options);

/** A folder that keeps runs, recipes, records and predictions, at the revision that it had when it was opened.
 *
 *     const space = await open_workspace('wheat');
 *     console.log(await (await space.results({ dataset: 'corn' })).models.sort('test.rmse').table());
 *
 * A write of this object moves it to its own revision. Every read is refused once another program wrote: open the
 * workspace again. */
export class Workspace {
  constructor(path, workspace_id, revision) { Object.assign(this, { path, workspace_id, revision }); }
  #read(operation, fields) { return workspace(this, operation, { ...fields, read_only: true }); }
  #write(operation, fields) { return workspace(this, operation, fields); }
  /** What a question reads: the workspace as it is at this revision, also after a later write. */
  async #place(fields) {
    await this.#read('identity');
    return { workspace: this.path, pins: { expected_workspace_id: this.workspace_id, at_revision: this.revision }, ...fields };
  }

  /** The runs with these values. `started` takes limits `{ min, max }`, two days. */
  async results(...given) {
    const filter = named(['run', 'dataset', 'status', 'project', 'started'], given);
    return opened(workspace_results(await this.#place({ filter })));
  }
  /** Keep results, or the folder of `Results.save`. The answer has the ids of the runs. */
  async add(results, ...given) {
    const { project } = named(['project'], given), ids = [];
    for (const folder of results instanceof Results ? await results.handle.folders() : [results])
      ids.push(...(await this.#write('add', { results: folder })).runs.map(({ run_id }) => run_id));
    if (project !== undefined) await this.set_project(ids, project);
    return ids;
  }
  /** Remove runs, finished or failed. */
  async remove_run(run) { await this.#write('remove_run', { run }); }
  /** Remove the predictions and the files of models. Their scores stay. The answer counts the bytes, and
   * `dry_run` only counts them. */
  remove_predictions(...given) { return this.#write('remove_predictions', named(['run', 'models', 'dry_run'], given)); }
  /** Put runs in a project. Null takes them out of their project. */
  async set_project(run, project) { await this.#write('set_project', { run, project }); }
  /** The projects with their number of runs. */
  async projects() { return tableOf('projects', await this.#read('projects')); }
  async rename_project(project, name) { await this.#write('rename_project', { project, new_name: name }); }
  /** Keep the predictions of new samples, with a record `metadata` of what you want to know of them. */
  async save_predictions(predictions, name, ...given) {
    const { metadata } = named(['metadata'], given), folder = await (await predictions.alone()).folder();
    await this.#write('save_predictions', { saved_as: name, predictions: folder, metadata });
  }
  async load_predictions(name) { return of(workspace_results(await this.#place({ saved_predictions: name }))); }
  /** The names of the predictions that the workspace keeps. */
  async saved_predictions() { return tableOf('saved_predictions', await this.#read('saved_predictions')); }
  /** Keep a recipe, and give its id. The options are `category`, `description`, `tags`, `replace`, and `from_run`, a run
   * that gives its recipe when `recipe` is null. */
  async save_recipe(name, recipe, options) {
    return (await this.#write('save_recipe', { ...present({ recipe }), ...withTags(options), recipe_id: name })).recipe_id;
  }
  /** A recipe with its description. `pipeline` is what `run` takes. */
  recipe(recipe_id) { return this.#read('read_recipe', { recipe_id }); }
  /** The recipes of a category, with one of `tags`, or with `text`. */
  async find_recipes(...given) { return tableOf('recipes', await this.#read('find_recipes', withTags(named(['category', 'tags', 'text'], given)))); }
  async remove_recipe(recipe_id) { await this.#write('remove_recipe', { recipe_id }); }
  /** A record of a program, or null. */
  record(profile, record_id) { return this.#read('read_record', { profile, record_id }); }
  /** The records of a profile, the last one first. */
  records(...given) { return this.#read('read_records', named(['profile', 'offset', 'limit'], given)); }
  /** Copy what another workspace has and this one does not. */
  merge(source, ...given) { return this.#write('merge', { source: source instanceof Workspace ? source.path : source, ...named(['dataset'], given) }); }
  /** Copy the workspace to a new folder, without the files that nothing uses. */
  async backup(path) { return this.#copy('backup', path); }
  /** Write the workspace in one file, which `import_workspace` reads. */
  async export(path) { return this.#copy('pack', path); }
  async #copy(operation, path) {
    await this.#read(operation, { path });
    return fullPath(path);
  }
  /** All the entries of the workspace. */
  index() { return this.#read('list'); }
  /** Nothing stays open between two calls: this is here for the programs that close what they open. */
  close() {}
}

/** A new workspace in the folder `path`. */
export async function create_workspace(path, name = 'workspace') {
  await workspace(path, 'create', { project_id: name });
  return open_workspace(path);
}

/** Open a workspace. */
export async function open_workspace(path) {
  needsNode('a workspace');
  const folder = await fullPath(path), request = '{"schema":"nirs4all.native-workspace.v1","read_only":true,"operation":{"name":"list"}}';
  const { workspace_id, revision, result } = await call('workspace', request, { flags: { workspace: folder } });
  if (result.unsupported?.length) console.warn(`The workspace holds entries of another version of nirs4all that cannot be read: ${JSON.stringify(result.unsupported)}`);
  return new Workspace(folder, workspace_id, revision);
}

/** Unpack the file of `Workspace.export` into the new folder `path`. */
export async function import_workspace(archive, path) {
  await workspace(path, 'unpack', { archive });
  return open_workspace(path);
}

function pins(space) {
  if (typeof space !== 'string') return { expected_workspace_id: optional(space.workspace_id), opened_revision: optional(space.revision) };
}

/** Keep an answer of Core in a workspace, with the profile that every language reads. Gives the name of the record. */
export async function saveRecord(space, profile, value, { name = '', id, metadata = {} } = {}) {
  needsNode('a workspace');
  const flags = { workspace: await fullPath(space.path ?? space) };
  const input = { workspace: space.path && object(pins(space)), record_id: optional(id), name: JSON.stringify(name), metadata: exactJson(metadata, true), result: textOf(value) };
  const saved = await call(profile === 'conformal' ? 'save_workspace_calibrated_result' : 'save_workspace_robustness_report', input, { flags });
  if (space.path) space.revision = saved.revision;
  return saved.record_id;
}

export async function loadRecord(space, profile, record_id) {
  needsNode('a workspace');
  const flags = { workspace: await fullPath(space.path ?? space), record_id };
  return call(profile === 'conformal' ? 'load_workspace_calibrated_result' : 'load_workspace_robustness_report', pins(space), { flags });
}
