// Node.js as a program that runs JavaScript models for a pipeline of any language. Core starts
// `serve` when a recipe names `javascript:<module>#<export>`, a regression model:
//   { fit(x, y, params, seed) -> state, predict(state, x) -> one number or one row for each row of x }
// `Math.random` takes no seed, so a model that draws makes its numbers from `seed`.
// `x` and `y` are { rows, cols, values }, row after row. The frames are those of
// docs/host_programs.md. A web page cannot start a program.
const MARK = 'N4AHOST1';

/** Answer the calls of Core on the standard input, until it ends. */
export async function serve() {
  const [{ readFileSync, readSync, writeSync }, v8, path, { pathToFileURL }, { createHash }] = await Promise.all([
    import('node:fs'), import('node:v8'), import('node:path'), import('node:url'), import('node:crypto'),
  ]);
  const read = (size) => {
    const block = Buffer.alloc(size);
    for (let done = 0; done < size;) {
      const count = readSync(0, block, done, size - done, null);
      if (!count) return null;
      done += count;
    }
    return block;
  };
  const answer = (fields, block) => {
    const text = Buffer.from(JSON.stringify(fields));
    const sizes = Buffer.alloc(16);
    sizes.writeBigInt64LE(BigInt(text.length), 0);
    sizes.writeBigInt64LE(BigInt(block ? block.length : -1), 8);
    const frame = Buffer.concat([Buffer.from(MARK), sizes, text, block ?? Buffer.alloc(0)]);
    for (let done = 0; done < frame.length;) done += writeSync(1, frame, done);
  };
  const matrix = (block, shape) => block && {
    rows: shape[0], cols: shape[1], values: Float64Array.from({ length: block.length / 8 }, (_, i) => block.readDoubleLE(i * 8)),
  };
  const model = async (operator) => {
    const [name, member = 'default'] = operator.split('#');
    const found = (await import(name.startsWith('.') ? pathToFileURL(path.resolve(name)).href : name))[member];
    return typeof found?.fit === 'function' && typeof found.predict === 'function' ? found : null;
  };
  // A digest of a module of the user. Core warns when it changed since the training.
  const codeOf = (operator) => (operator.startsWith('.')
    ? createHash('sha256').update(readFileSync(path.resolve(operator.split('#')[0]))).digest('hex').slice(0, 12) : null);
  const fitted = new Map();
  let last = 0;
  const keep = (state) => { fitted.set(++last, state); return { handle: last }; };
  const act = async ({ action, operator, params, handle, rows, task }, x, y, state) => {
    if (action === 'describe') {
      const known = await model(operator).catch(() => null);
      return [{ operator: known && { roles: ['regressor'], capabilities: ['open_params'], inputs: { y: 'required' }, library: null, code: codeOf(operator) } }];
    }
    if (action === 'fit') {
      const found = await model(operator);
      const kept = keep(await found.fit(matrix(x, rows.x), matrix(y, rows.y), params, task.seed));
      return [found.fit.length > 3 ? { ...kept, seeded: ['seed'] } : kept];
    }
    if (action === 'load') return [keep(v8.deserialize(state))];
    if (action === 'export') return [{}, v8.serialize(fitted.get(handle))];
    if (action === 'release') { fitted.delete(handle); return [{}]; }
    if (action !== 'predict') throw new Error(`the JavaScript program does not answer ${action}`);
    const found = Array.from(await (await model(operator)).predict(fitted.get(handle), matrix(x, rows.x)), (row) => (typeof row === 'number' ? [row] : Array.from(row)));
    const block = Buffer.alloc(found.length * found[0].length * 8);
    found.flat().forEach((value, i) => block.writeDoubleLE(value, i * 8));
    return [{ shape: [found.length, found[0].length] }, block];
  };
  answer({ protocol: 1, language: 'javascript', version: `Node.js ${process.versions.node}` });
  for (let head; (head = read(32));) {
    const parts = [0, 8, 16, 24].map((at) => Number(head.readBigInt64LE(at))).map((size) => (size < 0 ? null : read(size)));
    try {
      answer(...await act(JSON.parse(parts[0].toString()), ...parts.slice(1)));
    } catch (error) {
      answer({ error: { message: String(error?.message ?? error), refused: true } });
    }
  }
}
