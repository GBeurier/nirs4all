// One command of Core: its program on Node.js, or Core compiled to WebAssembly on a page.
import { answered, object } from './json.js';

let page; // The settings of `use_wasm`.

/** Run in this process with Core and Methods compiled to WebAssembly, without the program of Core. A
 * page always does. `methods` is the module `@nirs4all/methods` when the bundler gives it, and
 * `on_training_augmentation` receives the rows of each augmentation. `use_wasm(false)` ends it. */
export function use_wasm(settings = {}) { page = settings || undefined; }

const isNode = () => Boolean(globalThis.process?.versions?.node);
export const onPage = () => page !== undefined || !isNode();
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

const RUNS = new Set(['run', 'predict', 'retrain', 'transform', 'explain',
   'calibrate', 'robustness', 'run_multimodal', 'native-multimodal-predict', 'native-multimodal-retrain']);
const NUMERIC = new Set([...RUNS, 'dataset-signal', 'diagnostics', 'pipeline_columns', 'change_spectra', 'robustness_report', 'compare_preprocessings', 'chart', 'portable-pipeline-run', 'numerical-procedure-run', 'procedure-charts-run']);

/** Ask Core. `request` is a JSON text, or the JSON texts of its members. `archive` is the path or the bytes of
 * a `.n4a` file, `makes` asks for the bytes of the file that the command writes, and `output` is a
 * path that takes the answer. `follow` has the functions that receive the finished tasks (`task`) and
 * the finished trials (`trials`) of a run. The result is `{ text, made }`. */
export async function ask(command, request, { archive, matrix, makes, output, flags = {}, follow = {} } = {}) {
  const record = request !== null && typeof request === 'object' ? object(request) : request;
  const run = RUNS.has(command) ? `run:javascript:${command}:${globalThis.crypto.randomUUID()}` : undefined;
  if (onPage()) {
    if (typeof archive === 'string') throw new TypeError('A page reads a .n4a file from its bytes, a Uint8Array');
    const { pageCommand } = await import('./page.js');
    return pageCommand(command, record ?? '', { archive: matrix ?? archive, run, source: flags.source_id ?? flags.format, numeric: NUMERIC.has(command), settings: page ?? {}, follow });
  }
  const [{ mkdtemp, writeFile, readFile, rm }, { tmpdir }, { join }] = await Promise.all([
    import('node:fs/promises'), import('node:os'), import('node:path')]);
  const folder = await mkdtemp(join(tmpdir(), 'nirs4all-'));
  try {
    const answer = output ?? join(folder, 'output'), given = { output: answer, run_id: run, ...flags };
    if (NUMERIC.has(command)) given.methods_library ??= library();
    if (record !== undefined) await writeFile(given.input = join(folder, 'input.json'), record);
    if (matrix) await writeFile(given.matrix = join(folder, 'matrix'), matrix);
    if (typeof archive === 'string') given.archive = archive;
    else if (archive) await writeFile(given.archive = join(folder, 'model.n4a'), archive);
    if (makes) given.destination = join(folder, 'made.n4a');
    if (follow.task) given.progress = 'stderr';
    if (follow.trials) given.trials = 'stderr';
    if (follow.task || follow.trials) given.stop = join(folder, 'stop');
    await execute([command, ...Object.entries(given).filter(([, value]) => value !== undefined && value !== '')
      .flatMap(([name, value]) => [`--${name.replaceAll('_', '-')}`, String(value)])], follow, given.stop);
    const text = output ? undefined : await readFile(answer, 'utf8');
    const written = makes && (command !== 'retrain' || JSON.parse(text).path);
    return { text, made: written && new Uint8Array(await readFile(given.destination)) };
  } finally { await rm(folder, { recursive: true, force: true }); }
}

/** Run the program. It writes its warnings, its finished tasks and its trials on the error stream. An error of the
 * functions of `follow` makes the file `stop`, which ends the run, and so does `false` from `trials`. */
async function execute(args, follow, stop) {
  const [{ spawn }, { createInterface }, { writeFileSync }] = await Promise.all([import('node:child_process'), import('node:readline'), import('node:fs')]);
  const program = process.env.NIRS4ALL_CORE_CLI || 'nirs4all-core-archive';
  // The models of JavaScript in a recipe run in this Node.js.
  const env = { NIRS4ALL_HOST_JAVASCRIPT: process.execPath, ...process.env };
  const child = spawn(program, args, { stdio: ['ignore', 'ignore', 'pipe'], env }), said = [];
  let thrown, ends = false;
  const ended = new Promise((resolve, reject) => {
    child.on('error', (error) => reject(error.code !== 'ENOENT' ? error
      : new Error(`The program of Core, ${program}, is not there: set NIRS4ALL_CORE_CLI to its path`)));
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
  if (status !== 0) throw new Error(text.replace(/^Core archive refusal: /m, '') || `The program of Core ended with ${status}`);
  if (text) console.warn(text);
}

/** The answer of a command. */
export const call = async (command, request, options) => answered((await ask(command, request, options)).text);

/** Show the warnings of an answer. The program shows those of a run itself. */
export function warned(answer) {
  for (const warning of answer.warnings ?? []) console.warn(warning);
  return answer;
}

/** The absolute path of a file. */
export async function fullPath(path) {
  if (path === undefined || path === null || path === '') return undefined;
  return (await import('node:path')).resolve(path);
}
