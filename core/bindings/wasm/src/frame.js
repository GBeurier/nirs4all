// The one binary form of the tables and of the matrices that JavaScript and Core exchange: a JSON header that
// places each block, then the blocks, little-endian, each one at a multiple of 8.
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

/** The numbers of a block. They stay where they are, unless this is no multiple of 8. */
const numbers = (data, at, size) => ((data.byteOffset + at) % 8 ? new Float64Array(data.slice(at, at + size).buffer) : new Float64Array(data.buffer, data.byteOffset + at, size / 8));

function readColumn(data, { type, at, size, values }) {
  if (type === 'text') return Array.from(new Uint32Array(data.slice(at, at + size).buffer), (code) => (code === NO_TEXT ? null : values[code]));
  if (type === 'bool') return Array.from(data.subarray(at, at + size), (value) => (value === NO_BOOL ? null : value === 1));
  return numbers(data, at, size);
}

/** What the bytes of a frame hold: `{ record, text, tables, arrays, files }`. The numbers stay in these bytes. */
export function readFrame(bytes) {
  const all = new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength), start = 8 + new DataView(all.buffer, all.byteOffset).getUint32(4, true);
  const { record, text, tables = [], arrays = [], files = [] } = parseExact(new TextDecoder().decode(all.subarray(8, start))), data = all.subarray(start);
  return {
    record, text,
    tables: tables.map(({ name, rows, columns, notes }) => new Table(name, rows, Object.fromEntries(columns.map((column) => [column.name, readColumn(data, column)])), notes)),
    arrays: arrays.map(({ shape, at, size }) => ({ values: numbers(data, at, size), rows: shape[0], cols: shape[1] })),
    files: files.map(({ name, at, size }) => ({ name, bytes: data.slice(at, at + size) })),
  };
}

const bytesOf = ({ buffer, byteOffset, byteLength }) => new Uint8Array(buffer, byteOffset, byteLength);

/** The type, the bytes and the texts of a column of numbers, of texts or of booleans, where null is a missing cell.
 * Nothing for other cells. */
export function columnOf(cells) {
  const kinds = new Set(Array.from(cells, (cell) => (cell === null ? 'null' : typeof cell)));
  kinds.delete('null');
  const [kind = 'number'] = kinds;
  if (kinds.size > 1) return undefined;
  if (kind === 'boolean') return { type: 'bool', bytes: Uint8Array.from(cells, (cell) => (cell === null ? NO_BOOL : Number(cell))) };
  if (kind === 'number') {
    const whole = cells.every((cell) => cell === null || Number.isSafeInteger(cell));
    return { type: whole ? 'int' : 'f64', bytes: bytesOf(Float64Array.from(cells, (cell) => cell ?? NaN)) };
  }
  if (kind !== 'string') return undefined;
  const codes = new Map();
  const code = (text) => codes.get(text) ?? codes.set(text, codes.size).get(text);
  const places = Uint32Array.from(cells, (cell) => (cell === null ? NO_TEXT : code(cell)));
  return { type: 'text', bytes: bytesOf(places), values: [...codes.keys()] };
}

/** A column of a table of predictions: decimal numbers, or texts when one cell is a text. */
function tableColumn(cells) {
  const given = Array.from(cells, (cell) => (cell === undefined || Number.isNaN(cell) ? null : cell));
  const column = columnOf(given) ?? columnOf(given.map((cell) => (cell === null ? null : String(cell))));
  return column.type === 'int' ? { ...column, type: 'f64' } : column;
}

/** The columns of one table of predictions, for `frameParts`. */
export function tableColumns(columns) {
  const entries = Object.entries(columns), other = entries.find(([, cells]) => cells.length !== entries[0][1].length);
  if (other) throw new TypeError(`${entries[0][0]} has ${entries[0][1].length} rows and ${other[0]} has ${other[1].length}`);
  return Object.fromEntries(entries.map(([name, cells]) => [name, tableColumn(cells)]));
}

const WIDTH = { f64: 8, int: 8, bool: 1, text: 4 };

/** The pieces of a frame, whose bytes follow each other. `record` is a JSON text, `columns` has the columns of
 * `columnOf` by name, which are those of the table `rows`, `tables` has the columns of other tables, `arrays` the matrices
 * `{ values, rows, cols }`, and `files` the bytes of each file. With `lent`, the numbers of the matrices stay out. */
export function frameParts({ record, columns = {}, tables = {}, arrays = [], files = {} }, lent = false) {
  const blocks = [], made = [];
  let end = 0;
  const place = (bytes) => {
    const at = aligned(end);
    blocks.push(new Uint8Array(at - end), bytes);
    end = at + bytes.length;
    return { at, size: bytes.length };
  };
  // The columns of another length, as the rows of a fold, are one more table with the same name.
  for (const [table, own] of Object.entries({ rows: columns, ...tables })) {
    const lengths = new Map();
    for (const [name, { type, bytes, values }] of Object.entries(own)) {
      const rows = bytes.length / WIDTH[type];
      if (!lengths.has(rows)) lengths.set(rows, { name: table, rows, columns: [] });
      lengths.get(rows).columns.push({ name, type, ...place(bytes), values });
    }
    made.push(...lengths.values());
  }
  const shapes = arrays.map(({ name, values, rows, cols }, at) => ({ name: name ?? String(at), shape: [rows, cols], order: 'row', ...!lent && place(bytesOf(values)) }));
  const held = Object.entries(files).map(([name, bytes]) => ({ name, ...place(bytes) }));
  const head = new TextEncoder().encode(`{"record":${record ?? '{}'},${exactJson({ tables: made, arrays: shapes, files: held }).slice(1)}`);
  const start = new Uint8Array(8 + aligned(head.length)).fill(32);
  start.set(new TextEncoder().encode(START));
  new DataView(start.buffer).setUint32(4, start.length - 8, true);
  start.set(head, 8);
  return [start, ...blocks];
}

/** The bytes of a frame. */
export function writeFrame(frame, lent) {
  const parts = frameParts(frame, lent), bytes = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  let at = 0;
  for (const part of parts) { bytes.set(part, at); at += part.length; }
  return bytes;
}

/** A table of the lines that an operation on a workspace gives as records. */
export function tableOf(name, lines) {
  const names = [...new Set(lines.flatMap((line) => Object.keys(line)))];
  return new Table(name, lines.length, Object.fromEntries(names.map((one) => [one, lines.map((line) => line[one] ?? null)])));
}
