// A workspace on the disk. Core reads and writes it, and one that is broken is refused.
import { ask, call, fullPath, isPath, needsNode } from './core.js';
import { answered, exactJson, object, optional, textOf, tokens } from './json.js';
import { recipeText } from './recipe.js';

/** One operation of Core on a workspace: `list`, `find_runs`, `query`, `read_record`... `fields` are those of the
 * operation in snake_case, `read_only`, and `expected_revision` and `expected_workspace_id`, which refuse a
 * workspace that has changed. */
export async function workspace(path, operation, fields) {
  needsNode('a workspace');
  const { read_only = false, ...given } = fields ?? {}, root = {}, members = { name: optional(operation) };
  Object.assign(root, pins(path));
  for (const [name, value] of Object.entries(given)) {
    const into = ['expected_revision', 'expected_workspace_id', 'at_revision'].includes(name) ? root : members;
    into[name] = ['destination', 'source', 'artifact', 'archive'].includes(name) ? optional(await fullPath(value))
      : name === 'pipeline' ? await recipeText(value) : name === 'source_policies' ? exactJson([value].flat(), true) : optional(value);
  }
  const { text } = await ask('workspace', { schema: '"nirs4all.native-workspace.v1"', read_only: String(Boolean(read_only)), operation: object(members), ...root },
    { flags: { workspace: await fullPath(typeof path === 'string' ? path : path.path), methods_library: process.env.N4M_LIBRARY_PATH || process.env.N4M_LIB_PATH } });
  const answer = tokens(text);
  if (typeof path !== 'string' && given.at_revision === undefined) path.revision = answered(exactJson(answer.revision));
  return answered(exactJson(answer.result ?? null));
}

/** A new workspace in the folder `path`, with a name for the project. */
export async function create_workspace(path, project_id = 'workspace') {
  await workspace(path, 'create', { project_id });
  return open_workspace(path);
}

/** Check a workspace and all its files. `results`, `model` and `workspace` read it. */
export async function open_workspace(path) {
  needsNode('a workspace');
  const folder = await fullPath(path), request = '{"schema":"nirs4all.native-workspace.v1","read_only":true,"operation":{"name":"list","verify_objects":true}}';
  const { workspace_id, revision, result } = await call('workspace', request, { flags: { workspace: folder } });
  if (result.unsupported?.length) console.warn(`The workspace holds entries of another version of nirs4all that cannot be read: ${JSON.stringify(result.unsupported)}`);
  return { kind: 'workspace', path: folder, workspace_id, revision };
}

/** Unpack a workspace that the operation `pack` of `workspace` wrote, into the folder `path`. */
export async function import_workspace(archive, path) {
  await workspace(path, 'unpack', { archive });
  return open_workspace(path);
}

/** Write the scores, the predictions and the model of a run in a new folder. `run` is the result of `run`,
 * or a folder of results with the file of its model. */
export async function save_experiment(object, destination, model_archive) {
  needsNode('a folder');
  const folder = await fullPath(destination);
  if (isPath(object)) await ask('save_experiment', undefined, { flags: { input: await fullPath(object), destination: folder, archive: await fullPath(model_archive) } });
  else {
    const { source } = await import('./model.js');
    await ask('save_experiment', (await source(object)).model, { flags: { destination: folder } });
  }
  return open_experiment(folder);
}

/** Open this folder. `results` reads its scores, and `model` is the path of its `.n4a` file. A page
 * gives the bytes of experiment.json, the three files under results/ and model.n4a when the index names it. */
export async function open_experiment(path) {
  if (typeof path !== 'string') {
    const { pageResults } = await import('./page.js');
    return Object.assign(answered(await pageResults(path)), { kind: 'experiment', model: path['model.n4a'] });
  }
  needsNode('a folder');
  const folder = await fullPath(path), { existsSync } = await import('node:fs'), file = await fullPath(`${folder}/model.n4a`);
  return Object.assign(await call('open_experiment', undefined, { flags: { input: folder } }), { kind: 'experiment', path: folder, model: existsSync(file) ? file : undefined });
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
