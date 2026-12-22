// Checks shared by the JavaScript entry points.

const asError = (error) => (typeof error === 'string' ? new Error(error) : error);

/** Cells as binary64, with booleans as 0 and 1. A missing or text cell is refused: null and '' would read as 0. */
export function numericCells(cells, label) {
  return Float64Array.from(cells, (cell, i) => {
    if (!['number', 'boolean', 'bigint'].includes(typeof cell)) {
      throw new TypeError(`${label} cell ${i} is ${JSON.stringify(cell) ?? String(cell)}, not a number.`);
    }
    return Number(cell);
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
