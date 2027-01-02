// One command of Core: its program on Node.js, or Core compiled to WebAssembly on a page.
import { yours } from './host.js';
import { answered, object } from './json.js';

let page; // The settings of `use_wasm`.
export const pageSettings = () => page ?? {};

/** Run in this process with Core and Methods compiled to WebAssembly, without the program of Core. A
 * page always does. `methods` is the module `@nirs4all/methods` when the bundler gives it, and
 * `on_training_augmentation` receives the rows of each augmentation. `use_wasm(false)` ends it. */
export function use_wasm(settings = {}) { page = settings || undefined; }

const isNode = () => Boolean(globalThis.process?.versions?.node);
export const onPage = () => page !== undefined || !isNode();
/** The module that keeps datasets and results: files on Node.js, and WebAssembly on a page. */
export const store = () => (onPage() ? import('./page.js') : import('./node-results.js'));
export const isPath = (value) => typeof value === 'string' && !/^\s*[[{]/.test(value);

/** Refuse what a page cannot do. */
export function needsNode(what) {
  if (onPage()) throw new TypeError(`A page has no folder and no program for ${what}: use Node.js`);
}

/** The library of Methods that the program of Core loads. */
export function library(needed = true) {
  const path = process.env.N4M_LIBRARY_PATH || process.env.N4M_LIB_PATH;
  if (!path && needed) throw new Error('N4M_LIBRARY_PATH must name the library of nirs4all-methods, libn4m');
  return path || undefined;
}

const RUNS = new Set(['run', 'predict', 'retrain', 'transform', 'explain', 'calibrate', 'robustness']);
const NUMERIC = new Set([...RUNS, 'signal_type', 'pipeline_columns', 'change_spectra', 'robustness_report', 'compare_preprocessings', 'chart', 'numerical-procedure-run', 'procedure-charts-run']);

/** The name of a call that computes, which Core writes in its results. */
export const callName = (command) => (RUNS.has(command) ? `run:javascript:${command}:${globalThis.crypto.randomUUID()}` : undefined);

/** A new temporary folder of Node.js. */
export async function temporary() {
  const [{ mkdtemp }, { tmpdir }, { join }] = await Promise.all([import('node:fs/promises'), import('node:os'), import('node:path')]);
  return mkdtemp(join(tmpdir(), 'nirs4all-'));
}

/** What a command reads: the JSON texts of its `fields` by name, and the datasets that they name by their numbers. */
export class Request {
  datasets = [];
  constructor(fields = {}) { this.fields = fields; }
  /** The text that names a dataset, given as what Core keeps of it. */
  named(kept) {
    if (!this.datasets.includes(kept)) this.datasets.push(kept);
    return `{"frame":${this.datasets.indexOf(kept)}}`;
  }
  get text() { return object(this.fields); }
  /** The datasets for the host that runs now. */
  made() { return Promise.all(this.datasets.map((kept) => kept.made())); }
}

/** Ask Core. `request` is a `Request`, a JSON text, the JSON texts of its members, or the bytes of a frame. `archive` is
 * the path or the bytes of a `.n4a` file, or a folder of results, and `makes` asks for the bytes of the file that the
 * command writes. `follow` has the functions that receive the finished tasks (`task`) and the finished trials (`trials`)
 * of a run. The result is `{ bytes, text, made }`. */
export async function ask(command, request, { archive, makes, flags = {}, follow = {} } = {}) {
  if (request !== null && typeof request === 'object' && !(request instanceof Uint8Array || request instanceof Request)) request = new Request(request);
  if (onPage()) {
    if (typeof archive === 'string') throw new TypeError('A page reads a .n4a file from its bytes, a Uint8Array');
    const { pageCommand } = await import('./page.js');
    return pageCommand(command, request ?? new Request(), { archive, run: callName(command), source: flags.source_id ?? flags.format, numeric: NUMERIC.has(command) });
  }
  const [{ writeFile, readFile, rm }, { join }] = await Promise.all([import('node:fs/promises'), import('node:path')]);
  const [record, datasets] = request instanceof Request ? [request.text, await request.made()] : [request, []];
  const folder = await temporary();
  let caller;
  try {
    const given = { output: join(folder, 'output'), run_id: callName(command), data: datasets.map(({ path }) => path), ...flags };
    if (NUMERIC.has(command)) given.methods_library ??= library();
    if (record !== undefined) await writeFile(given.input = join(folder, 'input'), record);
    if (typeof archive === 'string') given.archive = archive;
    else if (archive) await writeFile(given.archive = join(folder, 'model.n4a'), archive);
    if (makes) given.destination = join(folder, 'made.n4a');
    if (follow.task) given.progress = 'stderr';
    if (follow.trials) given.trials = 'stderr';
    if (follow.task || follow.trials) given.stop = join(folder, 'stop');
    const env = {};
    if (Object.keys(yours).length) {
      const { ADDRESS, answerCalls } = await import('./callers.js');
      caller = await answerCalls(folder);
      env[ADDRESS] = caller.address;
    }
    const options = Object.entries(given).flatMap(([name, values]) => [values].flat().filter((value) => value !== undefined && value !== '')
      .flatMap((value) => [`--${name.replaceAll('_', '-')}`, String(value)]));
    await execute([command, ...options], { follow, stop: given.stop, env });
    const bytes = new Uint8Array(await readFile(given.output));
    return { bytes, get text() { return new TextDecoder().decode(bytes); }, made: makes ? new Uint8Array(await readFile(given.destination)) : undefined };
  } finally {
    datasets.length = 0; // The files of the datasets stay until here, also when the user has forgotten them.
    caller?.close();
    await rm(folder, { recursive: true, force: true });
  }
}

/** The program of Core. */
export const program = () => process.env.NIRS4ALL_CORE_CLI || 'nirs4all-core-archive';
export const unstarted = (error) => (error.code !== 'ENOENT' ? error : new Error(`The program of Core, ${program()}, is not there: set NIRS4ALL_CORE_CLI to its path`));
/** What the program said when it refused. */
export const refusal = (said, status) => new Error(said.trim().replace(/^Core archive refusal: /m, '') || `The program of Core ended with ${status}`);

/** Run the program. It writes its warnings, its finished tasks and its trials on the error stream. An error of the
 * functions of `follow` makes the file `stop`, which ends the run, and so does `false` from `trials`. */
async function execute(args, { follow, stop, env: more }) {
  const [{ spawn }, { createInterface }, { writeFileSync }] = await Promise.all([import('node:child_process'), import('node:readline'), import('node:fs')]);
  // The models of JavaScript in a recipe run in this Node.js.
  const env = { NIRS4ALL_HOST_JAVASCRIPT: process.execPath, ...process.env, ...more };
  const child = spawn(program(), args, { stdio: ['ignore', 'ignore', 'pipe'], env }), said = [];
  let thrown, ends = false;
  const ended = new Promise((resolve, reject) => {
    child.on('error', (error) => reject(unstarted(error)));
    child.on('close', resolve);
  });
  const read = (async () => {
    for await (const line of createInterface({ input: child.stderr })) {
      const [, word, told] = /^nirs4all-(task|trials) (.*)$/.exec(line) ?? [];
      if (!word) { said.push(line); continue; }
      if (ends) continue;
      try { ends = follow[word](JSON.parse(told)) === false && word === 'trials'; } catch (error) { thrown = { error }; ends = true; }
      if (ends) writeFileSync(stop, '');
    }
  })();
  const status = await ended;
  await read;
  if (thrown) throw thrown.error;
  const text = said.join('\n').trim();
  if (status !== 0) throw refusal(text, status);
  if (text) console.warn(text);
}

/** The answer of a command. */
export const call = async (command, request, options) => answered((await ask(command, request, options)).text);

/** Show the warnings of an answer. The program shows those of a run itself. */
export function warned(answer) {
  for (const warning of answer.warnings ?? []) console.warn(warning);
  return answer;
}

/** Write the bytes of an answer in the file of a user, and give its path. */
export async function writeAnswer(path, bytes) {
  needsNode('a path');
  const file = await fullPath(path);
  await (await import('node:fs/promises')).writeFile(file, bytes);
  return file;
}

/** The absolute path of a file. */
export async function fullPath(path) {
  if (path === undefined || path === null || path === '') return undefined;
  return (await import('node:path')).resolve(path);
}
