// Checks shared by the JavaScript entry points.

/** Refuse an option that a training call would otherwise ignore, such as a misspelled `fold`. */
export function knownOptions(call, options, names) {
  const unknown = Object.keys(options).filter((name) => options[name] !== undefined && !names.includes(name));
  if (unknown.length > 0) throw new TypeError(`${call} has no option ${unknown.join(', ')}. Options: ${names.join(', ')}.`);
}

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
