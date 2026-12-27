// A workspace on the disk. Core reads and writes it, and one that is broken is refused.
import { ask, call, fullPath, isPath, needsNode } from './core.js';
import { answered, exactJson, object, optional, snake, textOf, tokens } from './json.js';
import { recipeText } from './recipe.js';

/** One operation of Core on a workspace: `list`, `find_runs`, `query`, `read_record`... `fields` are those of the
 * operation in camelCase, `readOnly`, and `expectedRevision` and `expectedWorkspaceId`, which refuse a
 * workspace that has changed. */
export async function workspace(space, operation, fields) {
  needsNode('a workspace');
  const { read_only: readOnly = false, ...given } = snake(fields), root = {}, members = { name: optional(operation) };
  if (typeof space !== 'string' && ['remove_run', 'import_host_experiment'].includes(operation)) given.workspace_id ??= space.workspaceId;
  for (const [name, value] of Object.entries(given)) {
    const into = ['expected_revision', 'expected_workspace_id', 'at_revision'].includes(name) ? root : members;
    into[name] = ['destination', 'source', 'artifact', 'archive'].includes(name) ? optional(await fullPath(value))
      : name === 'pipeline' ? await recipeText(value) : name === 'source_policies' ? exactJson([value].flat(), true) : optional(value);
  }
  const { text } = await ask('workspace', { schema: '"nirs4all.native-workspace.v1"', read_only: String(Boolean(readOnly)), operation: object(members), ...root },
    { flags: { workspace: await fullPath(typeof space === 'string' ? space : space.path), methods_library: process.env.N4M_LIBRARY_PATH || process.env.N4M_LIB_PATH } });
  return answered(exactJson(tokens(text).result ?? null));
}

/** A new workspace in the folder `path`, with a name for the project. */
export async function createWorkspace(path, projectId = 'workspace') {
  await workspace(path, 'create', { projectId });
  return openWorkspace(path);
}

/** Check a workspace and all its files. `results`, `model` and `workspace` read it. */
export async function openWorkspace(path) {
  needsNode('a workspace');
  const folder = await fullPath(path), request = '{"schema":"nirs4all.native-workspace.v1","read_only":true,"operation":{"name":"list","verify_objects":true}}';
  const { workspace_id: workspaceId, revision, result } = await call('workspace', request, { flags: { workspace: folder } });
  if (result.unsupported?.length) console.warn(`The workspace holds entries of another version of nirs4all that cannot be read: ${JSON.stringify(result.unsupported)}`);
  return { kind: 'workspace', path: folder, workspaceId, revision };
}

/** Unpack a workspace that the operation `pack` of `workspace` wrote, into the folder `path`. */
export async function importWorkspace(archive, path) {
  await workspace(path, 'unpack', { archive });
  return openWorkspace(path);
}

/** Write the scores, the predictions and the model of a run in a new folder. `run` is the result of `run`,
 * or a folder of results with the file of its model. */
export async function saveExperiment(run, destination, modelArchive) {
  needsNode('a folder');
  const folder = await fullPath(destination);
  if (isPath(run)) await ask('experiment-save', undefined, { flags: { input: await fullPath(run), destination: folder, archive: await fullPath(modelArchive) } });
  else {
    const { source } = await import('./model.js');
    await ask('pipeline-save', (await source(run)).model, { flags: { destination: folder } });
  }
  return openExperiment(folder);
}

/** Open this folder. `results` reads its scores, and `model` is the path of its `.n4a` file. A page
 * gives the bytes of its files: `{ 'results/manifest.json': bytes, ... }`. */
export async function openExperiment(from) {
  if (typeof from !== 'string') {
    const { pageResults } = await import('./page.js');
    return Object.assign(answered(await pageResults(from)), { kind: 'experiment', model: from['model.n4a'] });
  }
  needsNode('a folder');
  const folder = await fullPath(from), { existsSync } = await import('node:fs'), file = await fullPath(`${folder}/model.n4a`);
  return Object.assign(await call('experiment-open', undefined, { flags: { input: folder } }), { kind: 'experiment', path: folder, model: existsSync(file) ? file : undefined });
}

/** Keep an answer of Core in a workspace, with the profile that every language reads. Gives the name of the record. */
export async function saveRecord(space, profile, value, { name = '', id, metadata = {} } = {}) {
  needsNode('a workspace');
  const [{ createHash, randomUUID }, { existsSync }] = await Promise.all([import('node:crypto'), import('node:fs')]);
  const path = typeof space === 'string' ? space : space.path, recordId = id ?? `r-${randomUUID()}`;
  if (!existsSync(`${path}/catalog.sqlite`)) await createWorkspace(path);
  const payload = object({ name: JSON.stringify(name), metadata: exactJson(metadata, true), result: textOf(value) });
  await workspace(path, 'append_record', { profile, recordId, payloadJson: payload, fingerprint: createHash('sha256').update(payload).digest('hex') });
  return recordId;
}

export async function loadRecord(space, profile, recordId) {
  const record = await workspace(space, 'read_record', { profile, recordId, readOnly: true });
  if (!record) throw new Error(`The workspace has no record ${recordId} of ${profile}`);
  return answered(exactJson(tokens(record.payload_json).result));
}
