// One question to results. Core selects, scores, averages, ranks and draws.
import { onPage, warned, writeAnswer } from './core.js';
import { check_options } from './dataset.js';
import { metric_step } from './host.js';

const isRecord = (value) => value !== null && typeof value === 'object' && [Object.prototype, null].includes(Object.getPrototypeOf(value));

/** The fields that the user gave: Core has the value of the others. */
export const present = (fields) => Object.fromEntries(Object.entries(fields).filter(([, value]) => value !== undefined && value !== null));

/** The arguments of a method by their names, and the other options. The user writes the first ones in
 * their order, and any others in one record at the end: `top(5, { each: 'dataset' })`. */
export function split(names, given) {
  const last = given.at(-1), record = isRecord(last) ? last : {}, own = {}, rest = {};
  for (const [at, value] of (isRecord(last) ? given.slice(0, -1) : given).entries()) own[names[at]] = value;
  for (const [name, value] of Object.entries(record)) (names.includes(name) ? own : rest)[name] = value;
  return [present(own), rest];
}

/** The same for a method without other options. */
export function named(names, given) {
  const [own, rest] = split(names, given);
  check_options(rest, names);
  return own;
}

const suffix = (path) => /[^.]*$/.exec(path)[0].toLowerCase();

/** Check where a picture goes, and give its format. Without one, the answer is a description. */
export function pictureFormat({ file, format, renderer }) {
  if (file && onPage()) throw new TypeError("A page writes no file: leave out `file`, and `format: 'svg'` gives the text of the picture");
  if (format !== undefined && (file || !['svg', 'html'].includes(format))) throw new TypeError("`format` is 'svg' or 'html', the text of the picture; for a picture file, give the path in `file` alone");
  if (onPage() && renderer) throw new TypeError('A page cannot start a chart renderer: use Node.js, or pass the description to your function in the page');
  if (typeof renderer === 'function') throw new TypeError('Name an exported renderer, as javascript:./draw.js#bars, in Node.js');
  return file ? suffix(file) : format;
}

/** The results of `handle`, the operations that `select` models there and, for a question about
 * predictions, the rows to read. */
export class Question {
  constructor(handle, select = [], predictions = undefined) { Object.assign(this, { handle, select, predictions }); }

  /** The same question after one more operation. */
  then(op, fields) { return new Question(this.handle, [...this.select, { op, ...fields }], this.predictions); }

  ask(what, fields = {}) {
    return this.handle.ask({ select: this.select, predictions: this.predictions, ask: { what, ...present(fields) } });
  }

  async table(what, fields) {
    const [table] = (await this.ask(what, fields)).tables;
    warned({ warnings: table.notes });
    return table;
  }

  /** One score by its name, or by a metric of the user. `NaN` when there is none. */
  async score(score, partition) {
    const metric = metric_step(score), given = metric === null || typeof metric !== 'object' ? { score: metric } : { metric };
    const { record } = await this.ask('score', { ...given, partition });
    if (record.value === null) console.warn(`There is no score ${record.score}: ${record.reason}`);
    return record.value ?? NaN;
  }

  async chart(name, given) {
    const [{ file, format }, options] = split(['file', 'format'], given);
    const answer = await this.ask('chart', { name, options, format: pictureFormat({ file, format, renderer: options.renderer }) });
    if (answer.text) console.warn(answer.text);
    if (!file && !format) return answer.record;
    return file ? writeAnswer(file, answer.files[0].bytes) : new TextDecoder().decode(answer.files[0].bytes);
  }

  /** Write the table of another question. A page receives the bytes of the file. */
  async save(path, content, fields) {
    const { files: [{ bytes }] } = await this.ask('save', { content, format: suffix(path), ...fields });
    return onPage() ? bytes : writeAnswer(path, bytes);
  }

  async text() { return (await this.ask('text')).text; }
}
