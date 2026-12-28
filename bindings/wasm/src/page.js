// The commands of Core on a page: Core compiled to WebAssembly, which calls the loaded Methods module.
import { load_archive_v2_native } from './archive-v2.js';
import { page_controllers } from './host.js';
import { load_methods_wasm } from './upstreams.js';
import { N4mWasmEstimatorControllers } from './methods/n4m_estimator_controller.mjs';

/** Core's callback into Methods. `settings` are those of `use_wasm`. */
export async function methodsHost(native, settings = {}) {
  const methods = settings.methods ?? await load_methods_wasm();
  await methods.loadModule();
  return N4mWasmEstimatorControllers.bindMethods(methods, native, settings);
}

export async function pageCommand(command, request, { archive, run, source, numeric, settings, follow }) {
  const native = await load_archive_v2_native();
  if (command === 'expand_recipe') return { text: native.expand_recipe_json(request) };
  if (command === 'get_keyword_registry') return { text: native.recipe_keywords_json() };
  const names = numeric && request.includes('"javascript:') ? native.javascript_operators(request) : [];
  const javascript = names.length ? await page_controllers(names, settings.operators) : undefined;
  const host = numeric ? await methodsHost(native, { ...settings, javascript }) : undefined;
  let thrown;
  const followed = (follow.task || follow.trials) && ((name, ...args) => {
    const [, word] = /^nirs4all-(task|trials)$/.exec(name) ?? [];
    if (!word) return host(name, ...args);
    // As for the program: only the answer of `trials` stops the run.
    try { return follow[word]?.(JSON.parse(args[0])) !== false || word === 'task'; } catch (error) { thrown = { error }; throw error; }
  });
  let answer;
  try { answer = native.browser_command(command, request, source ?? '', run ?? '', archive, followed ?? host, Boolean(followed), Boolean(javascript)); }
  catch (error) { throw thrown ? thrown.error : error; }
  const [text, made] = answer;
  // The program shows these warnings itself.
  if (command === 'run' || command === 'retrain') {
    const read = JSON.parse(text);
    for (const one of [...read.runs ?? [], read]) for (const warning of one.training_outcome?.warnings ?? []) console.warn(warning);
    for (const warning of read.warnings ?? []) console.warn(warning);
  }
  return { text, made };
}

/** The results of an experiment from the bytes of its files. */
export async function pageResults(files) {
  const names = ['experiment.json', 'results/manifest.json', 'results/score_set.json', 'results/predictions.parquet'];
  const read = names.map((name) => files[name]);
  if (!read.every((bytes) => bytes instanceof Uint8Array)) throw new TypeError(`An experiment has the files ${names.join(', ')}`);
  return (await load_archive_v2_native()).read_native_results_json(...read, files['model.n4a']);
}
