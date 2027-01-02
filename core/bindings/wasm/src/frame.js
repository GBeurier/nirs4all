// The one binary form of the tables that JavaScript and Core exchange: a JSON header that describes
// the columns, then their numbers, little-endian, each column at a multiple of 8.
import { exactJson, parseExact } from './json.js';

const START = 'N4F1';
/** A boolean and a text without a value. */
const NO_BOOL = 255, NO_TEXT = 0xffffffff;
const aligned = (end) => Math.ceil(end / 8) * 8;

/** A table by columns. `columns` has one array for each name: a `Float64Array` of numbers, where a
 * missing one is `NaN`, or a list of texts or booleans, where it is `null`. An iteration gives one
 * object for each of the `rows`.
 *
 *     const table = await result.models.top(5).table();
 *     table.columns.name;                 // ['PLS', 'Ridge', ...]
 *     for (const row of table) console.log(row.name, row['cv.rmse']); */
export class Table {
  constructor(name, rows, columns, notes = []) { Object.assign(this, { name, rows, columns, notes }); }
  *[Symbol.iterator]() {
    const entries = Object.entries(this.columns);
    for (let at = 0; at < this.rows; at++) yield Object.fromEntries(entries.map(([name, cells]) => [name, cells[at]]));
  }
}

function readColumn(data, rows, { type, at, size, values }) {
  // The block can start anywhere in the memory of its owner, and an array of numbers cannot.
  const block = data.slice(at, at + size);
  if (type === 'text') return Array.from(new Uint32Array(block.buffer), (code) => (code === NO_TEXT ? null : values[code]));
  if (type === 'bool') return Array.from(block, (value) => (value === NO_BOOL ? null : value === 1));
  return new Float64Array(block.buffer, 0, rows);
}

/** `{ record, text, tables, files }` of the bytes of an answer. */
export function readFrame(bytes) {
  const start = 8 + new DataView(bytes.buffer, bytes.byteOffset).getUint32(4, true);
  const head = parseExact(new TextDecoder().decode(bytes.subarray(8, start))), data = bytes.subarray(start);
  return {
    record: head.record, text: head.text,
    tables: head.tables.map(({ name, rows, columns, notes }) =>
      new Table(name, rows, Object.fromEntries(columns.map((column) => [column.name, readColumn(data, rows, column)])), notes)),
    files: head.files.map(({ name, at, size }) => ({ name, bytes: data.slice(at, at + size) })),
  };
}

/** The type, the bytes and the texts of a column. A list with a text is a column of texts. */
function written(cells) {
  const given = Array.from(cells, (cell) => (cell === undefined || Number.isNaN(cell) ? null : cell?.rawJSON === undefined ? cell : Number(cell.rawJSON)));
  const found = given.filter((cell) => cell !== null);
  if (found.length && found.every((cell) => typeof cell === 'boolean'))
    return { type: 'bool', bytes: Uint8Array.from(given, (cell) => (cell === null ? NO_BOOL : Number(cell))) };
  if (found.every((cell) => typeof cell === 'number'))
    return { type: 'f64', bytes: new Uint8Array(Float64Array.from(given, (cell) => cell ?? NaN).buffer) };
  const codes = new Map();
  const code = (text) => codes.get(text) ?? codes.set(text, codes.size).get(text);
  const numbers = Uint32Array.from(given, (cell) => (cell === null ? NO_TEXT : code(String(cell))));
  return { type: 'text', bytes: new Uint8Array(numbers.buffer), values: [...codes.keys()] };
}

/** The bytes of a question with one table: `columns` has one list for each name. */
export function writeFrame(record, columns = {}) {
  const entries = Object.entries(columns).map(([name, cells]) => ({ name, rows: cells.length, ...written(cells) }));
  let end = 0;
  for (const entry of entries) { entry.at = aligned(end); end = entry.at + entry.bytes.length; }
  const heads = entries.map(({ name, type, at, bytes, values }) => ({ name, type, at, size: bytes.length, values }));
  const tables = entries.length ? [{ name: 'predictions', rows: entries[0].rows, columns: heads }] : [];
  const head = new TextEncoder().encode(exactJson({ record, tables })), start = 8 + aligned(head.length);
  const frame = new Uint8Array(start + end).fill(32, 0, start);
  frame.set(new TextEncoder().encode(START));
  new DataView(frame.buffer).setUint32(4, start - 8, true);
  frame.set(head, 8);
  for (const { at, bytes } of entries) frame.set(bytes, start + at);
  return frame;
}

/** A table of the lines that an operation on a workspace gives as records. */
export function tableOf(name, lines) {
  const names = [...new Set(lines.flatMap((line) => Object.keys(line)))];
  return new Table(name, lines.length, Object.fromEntries(names.map((one) => [one, lines.map((line) => line[one] ?? null)])));
}
