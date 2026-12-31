import { exactJson, parseExact } from '../json.js';

/** The optimiser of Methods for the searches of Core. Core names the axes, and Methods draws and prunes. */
export const optimizerOperations = (methods) => ({
  optimizer: (given) => methods.Optimizer.create(...parseExact(given)),
  enqueue: (optimizer, values) => optimizer.enqueue(JSON.parse(values)),
  /** The number of the trial and its values. A choice is given by its place. */
  ask: (optimizer) => {
    const { id, parameters } = optimizer.ask();
    const values = Object.entries(parameters).map(([name, value]) => {
      const { kind, choices } = optimizer.space[name];
      return [name, kind === 'categorical' ? choices.indexOf(value) : value];
    });
    return exactJson({ id, values: Object.fromEntries(values) });
  },
  tell: (optimizer, trial, status, score, error) => optimizer.tell(trial, status, score, error),
  intermediate: (optimizer, trial, step, score) => optimizer.intermediate(trial, step, score),
});
