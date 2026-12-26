// One command of Core, with the files that it reads and writes: the program on Node.js, and the
// WebAssembly engine on a page or for a model that it trained.
import { BrowserNativePipeline, browserCommand, loadBrowserPipeline } from './browser-native-pipeline.js';
import { invoke, library } from './native-cli.js';

export const pathOf = (file) => (typeof file === 'string' ? file : undefined);

const onPage = (options, of) => of instanceof BrowserNativePipeline || options.methods !== undefined
  || typeof process === 'undefined' || !process.versions?.node;

/** `members` is the text of the request, or its members as JSON texts; one without a value is left
 * out. `files.archive` is a path or the bytes of a `.n4a` file, `files.makes` asks for the bytes of
 * the file that the command writes, and `files.of` is the model of the request. The answer has
 * `load` when the engine of the page reads its record. */
export async function ask(command, members, options = {}, files = {}) {
  const request = typeof members === 'object' ? `{${Object.entries(members).filter(([, value]) => value !== undefined)
    .map(([name, value]) => `"${name}":${value}`)}}` : members;
  if (onPage(options, files.of)) {
    if (pathOf(files.archive)) throw new TypeError('A page reads a .n4a file from its bytes, a Uint8Array');
    if (files.flags?.destination !== undefined) throw new TypeError('A page has no folder to write in');
    const { text, archive } = await browserCommand(command, request ?? '', options, files);
    return { text, archive, load: loadBrowserPipeline };
  }
  const flags = { ...files.flags };
  if (files.library) flags.methods_library = library(options);
  // Only a command that predicts or trains names its run.
  if (files.library && !['robustness-datasets', 'robustness-predictions'].includes(command))
    flags.run_id = options.runId ?? `run:${command}:${crypto.randomUUID()}`;
  if (pathOf(files.archive)) flags.archive = files.archive;
  const bytes = pathOf(files.archive) ? undefined : files.archive;
  if (!bytes && !files.makes) return { text: await invoke(command, request, options, flags) };
  const [{ mkdtemp, writeFile, readFile, rm }, { tmpdir }, path] = await Promise.all([
    import('node:fs/promises'), import('node:os'), import('node:path')]);
  const folder = await mkdtemp(path.join(tmpdir(), 'nirs4all-model-'));
  try {
    if (bytes) await writeFile(flags.archive = path.join(folder, 'model.n4a'), bytes);
    if (files.makes) flags.destination = path.join(folder, 'made.n4a');
    const text = await invoke(command, request, options, flags);
    return { text, archive: files.makes ? new Uint8Array(await readFile(flags.destination)) : undefined };
  } finally { await rm(folder, { recursive: true, force: true }); }
}
