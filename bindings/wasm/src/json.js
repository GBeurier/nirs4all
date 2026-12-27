// JSON between JavaScript and Core. No number loses a digit: an integer that a Number rounds is a BigInt.

export const parseExact = (text) =>
  JSON.parse(text, (_, value, context) =>
    typeof value === 'number' &&
    Number.isInteger(value) &&
    !Number.isSafeInteger(value) &&
    /^-?\d+$/.test(context?.source)
      ? BigInt(context.source)
      : value,
  );

/** JSON text of `value`. With `requireExactIntegers`, an integer that a Number rounds is refused. */
export function exactJson(value, requireExactIntegers = false) {
  return JSON.stringify(value, (_, v) => {
    if (typeof v === 'bigint') return JSON.rawJSON(v.toString());
    if (ArrayBuffer.isView(v)) return Array.from(v);
    if (requireExactIntegers && Number.isInteger(v) && !Number.isSafeInteger(v))
      throw new TypeError('Unsafe integer parameter type. Supply a BigInt for exact transport');
    if (typeof v === 'number' && !Number.isFinite(v)) throw new TypeError('Expected finite JSON numbers');
    return v;
  });
}

/** JSON text of a value of the user, or `undefined` when there is none. */
export const optional = (value) => (value === undefined || value === null ? undefined : exactJson(value, true));

/** JSON list of one value or of several. `NaN` is a missing value: `null`. */
export const list = (values) => exactJson((typeof values === 'string' || typeof values?.[Symbol.iterator] !== 'function'
  ? [values] : Array.from(values)).map((value) => (Number.isNaN(value) ? null : value)), true);

/** JSON object of `members`, names with their JSON texts. One without a text is left out. */
export const object = (members) => `{${Object.entries(members).filter(([, text]) => text !== undefined)
  .map(([name, text]) => `${JSON.stringify(name)}:${text}`)}}`;

/** The object of a JSON text, whose numbers keep their digits when `exactJson` writes them again. */
export const tokens = (text) => JSON.parse(text, (_, value, context) =>
  (typeof value === 'number' ? JSON.rawJSON(context.source) : value));

/** Core names its options `n_trials`, and JavaScript `nTrials`. */
export const snake = (options) => Object.fromEntries(Object.entries(options ?? {})
  .map(([name, value]) => [name.replace(/([a-z0-9])([A-Z])/g, '$1_$2').toLowerCase(), value]));

const texts = new WeakMap();

/** The value of an answer of Core. `textOf` gives its exact text again. */
export function answered(text) {
  const value = parseExact(text);
  if (value !== null && typeof value === 'object') texts.set(value, text);
  return value;
}

/** The exact text of an answer of Core, or the text of the same answer from another place. */
export const textOf = (value) => texts.get(value) ?? exactJson(value, true);
export const isAnswer = (value) => texts.has(value);
