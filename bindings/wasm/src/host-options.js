// Checks shared by the JavaScript entry points.

const asError = (error) => (typeof error === 'string' ? new Error(error) : error);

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
