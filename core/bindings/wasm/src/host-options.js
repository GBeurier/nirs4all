// Checks shared by the JavaScript entry points.

const asError = (error) => (typeof error === 'string' ? new Error(error) : error);

/** Cells as binary64: numbers, booleans (0 and 1), numeric text and BigInts (the nearest double). null and '' are refused: Number reads them as 0. */
export function numericCells(cells, label) {
  return Float64Array.from(cells, (cell, i) => {
    const value = Number(cell), type = typeof cell;
    if (type === 'number' || type === 'boolean' || type === 'bigint'
        || (type === 'string' && cell.trim() !== '' && !Number.isNaN(value))) return value;
    throw new TypeError(`${label} cell ${i} is ${JSON.stringify(cell) ?? String(cell)}, not a number.`);
  });
}

/** DAG-ML's wasm-bindgen module throws bare strings: surface the refusal text as an Error. */
export function owner(call) {
  try {
    return call();
  } catch (error) {
    throw asError(error);
  }
}

/** The same for an asynchronous call. */
export async function ownerAsync(call) {
  try {
    return await call();
  } catch (error) {
    throw asError(error);
  }
}

/** Refuse a misspelled option, which would otherwise train with the default. */
export function knownOptions(options, known) {
  const unknown = Object.keys(options).filter((name) => !known.includes(name));
  if (unknown.length > 0) throw new TypeError(`Unknown option ${unknown.join(', ')}. The options are ${known.join(', ')}.`);
}
