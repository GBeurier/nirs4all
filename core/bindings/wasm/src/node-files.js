// The temporary files of Node.js that the programs of Core share with an object, and the datasets in them.
import { ask, program, refusal, temporary, unstarted } from './core.js';
import { frameParts } from './frame.js';
import { parseExact } from './json.js';

/** A module of Node.js. A page loads this file too, and never calls this. */
const node = (name) => process.getBuiltinModule(`node:${name}`);
export const remove = (path) => node('fs').rmSync(path, { recursive: true, force: true });
/** Make the folder of the file `path`. */
export const makeFolder = (path) => node('fs').mkdirSync(node('path').dirname(path), { recursive: true });
export function writeFile(path, bytes) { makeFolder(path); node('fs').writeFileSync(path, bytes); }

/** The temporary folders, with the number of objects that use each one. */
const held = new Map();
let ends = false;

/** A new temporary folder. */
export async function folder() {
  if (!ends) process.on('exit', () => { for (const path of held.keys()) remove(path); });
  ends = true;
  return temporary();
}

/** Keep these folders for one more object. */
export const hold = (paths) => { for (const path of paths) held.set(path, (held.get(path) ?? 0) + 1); };

export function release(paths) {
  for (const path of paths) {
    const users = held.get(path) - 1;
    if (users) held.set(path, users);
    else { held.delete(path); remove(path); }
  }
}
// An object that the user forgets frees its folders too.
const forgotten = new FinalizationRegistry(release);

/** Keep these folders as long as `object` is there, or until `forget`. */
export function keep(object, paths) {
  hold(paths);
  forgotten.register(object, paths, object);
}
export const forget = (object) => forgotten.unregister(object);

/** A dataset that Core wrote in the file `path`, or the new rows of a call. Every command reads this file. */
class NodeDataset {
  constructor(path, own) {
    this.path = path;
    keep(this, [own]);
  }
  /** The bytes of the file. */
  frame() { return node('fs').promises.readFile(this.path); }
}

/** The datasets of a request after a change of their spectra. */
export async function changed_datasets(request) {
  const own = await folder();
  try {
    const { text } = await ask('change_spectra', request, { flags: { output_data: node('path').join(own, 'made') } });
    return parseExact(text).datasets.map((path) => new NodeDataset(path, own));
  } catch (error) { remove(own); throw error; }
}

const bytesOf = (frame) => (ArrayBuffer.isView(frame) ? frame : frameParts(frame));

/** Make a dataset from what `request` says and from `frame`, its bytes or what `frameParts` takes. Gives `{ made,
 * warnings }`. */
export async function read_dataset(request, frame) {
  const own = await folder(), { join } = node('path'), path = join(own, 'dataset.n4f'), given = join(own, 'given.n4f');
  try {
    if (frame) await node('fs').promises.writeFile(given, bytesOf(frame));
    const { text } = await ask('dataset', request, { flags: { data: frame && given, output_data: path } });
    if (frame) await node('fs').promises.rm(given);
    return { made: new NodeDataset(path, own), warnings: parseExact(text).warnings };
  } catch (error) { remove(own); throw error; }
}

/** New rows for a model, from what `frameParts` takes. */
export async function new_rows(frame) {
  const own = await folder(), path = node('path').join(own, 'rows.n4f');
  try { await node('fs').promises.writeFile(path, frameParts(frame)); } catch (error) { remove(own); throw error; }
  return new NodeDataset(path, own);
}

/** The JSON text of a dataset: one that Core made, or what `frameParts` takes. */
export function dataset_record(given) {
  const fs = node('fs'), { join } = node('path'), own = fs.mkdtempSync(join(node('os').tmpdir(), 'nirs4all-'));
  try {
    const [data, record, output] = ['data', 'record', 'output'].map((name) => join(own, name));
    if (!given.path) {
      const file = fs.openSync(data, 'w');
      for (const part of frameParts(given)) fs.writeFileSync(file, part);
      fs.closeSync(file);
    }
    const { error, status, stderr } = node('child_process').spawnSync(program(), ['dataset', '--data', given.path ?? data, '--record', record, '--output', output], { encoding: 'utf8' });
    if (error) throw unstarted(error);
    if (status !== 0) throw refusal(stderr, status);
    return fs.readFileSync(record, 'utf8');
  } finally { remove(own); }
}
