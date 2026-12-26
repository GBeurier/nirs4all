// The session of Methods that ranks the chains of `auto_transfer_preproc`: it names a chain, and
// Core applies the steps. The JavaScript binding of Methods has no class for it.
const NUMERICAL_FAILURE = 7;
// The fields of `n4m_transfer_choice_options_v1_t`, after its size.
const COUNTS = ['n_components', 'depth', 'keep', 'seed'];
const WEIGHTS = ['centroid_weight', 'covariance_weight', 'spread_weight', 'evr_weight'];
const SIZE = 8 * (1 + COUNTS.length + WEIGHTS.length);

export function transferOperations(methods) {
  const module = methods.getModule();
  const native = (name, args) =>
    module.ccall(`n4m_transfer_choice_${name}`, 'number', args.map((arg) => (typeof arg === 'bigint' ? 'i64' : 'number')), args);
  const message = (context) => module.UTF8ToString(module.ccall('n4m_context_last_error', 'number', ['number'], [context.handle]));
  const check = (context, status) => {
    if (status !== 0) throw new Error(message(context) || `Methods refused the transfer choice (${status})`);
  };
  /** Call `use` with buffers of these sizes in bytes. */
  const buffers = (sizes, use) => {
    const held = [];
    try {
      for (const size of sizes) held.push(module._malloc(Math.max(size, 8)));
      if (held.includes(0)) throw new Error('Allocation failed for the transfer choice');
      return use(...held);
    } finally {
      held.forEach((pointer) => module._free(pointer));
    }
  };
  /** Call `use` with the views of the spectra of the two instruments. */
  const views = (pair, use) => {
    const held = [];
    try {
      for (const { data, rows, cols } of pair) held.push(methods.makeMatrixView(data, rows, cols));
      return use(...held.map((view) => view.viewPtr));
    } finally {
      held.forEach((view) => view.free());
    }
  };
  const memory = () => new DataView(module.HEAPU8.buffer);
  const integers = (pointer, values) => values.forEach((value, at) => memory().setBigInt64(pointer + 8 * at, BigInt(value), true));
  const result = (context, name, args) =>
    buffers([4], (out) => {
      check(context, native(name, [context.handle, ...args, out]));
      const made = new methods.MethodResult(module.getValue(out, 'i32'));
      try {
        return made.entries();
      } finally {
        made.destroy();
      }
    });
  return {
    transferContext: () => methods.Context.create(),
    transferOptions: (context) =>
      buffers([SIZE], (options) => {
        check(context, native('options_init_v1', [options]));
        const at = (index) => options + 8 * (index + 1);
        return JSON.stringify(Object.fromEntries([
          ...COUNTS.map((name, index) => [name, Number(memory().getBigInt64(at(index), true))]),
          ...WEIGHTS.map((name, index) => [name, memory().getFloat64(at(COUNTS.length + index), true)]),
        ]));
      }),
    transferCandidates: (context) => {
      const entries = result(context, 'default_candidates_v1', []);
      return JSON.stringify(entries.find(({ name }) => name === 'candidates').value);
    },
    transferOpen: (context, source, target, candidates, given) => {
      const chains = JSON.parse(candidates), settings = JSON.parse(given);
      const offsets = [0];
      for (const chain of chains) offsets.push(offsets.at(-1) + chain.length);
      return views([source, target], (from, to) =>
        buffers([8 * offsets.at(-1), 8 * offsets.length, SIZE, 4], (steps, places, options, out) => {
          integers(steps, chains.flat());
          integers(places, offsets);
          check(context, native('options_init_v1', [options]));
          integers(options + 8, COUNTS.map((name) => settings[name]));
          WEIGHTS.forEach((name, index) => memory().setFloat64(options + 8 * (COUNTS.length + index + 1), settings[name], true));
          check(context, native('create_v1', [context.handle, from, to, steps, places, BigInt(chains.length), options, out]));
          return module.getValue(out, 'i32');
        }));
    },
    /** The number of the round and the steps of the next chain, which are absent at the end. */
    transferNext: (context, session) =>
      buffers([4, 8, 8], (steps, count, round) => {
        check(context, native('next_v1', [context.handle, session, steps, count, round]));
        const start = module.getValue(steps, 'i32') >>> 0;
        const integer = (pointer) => Number(memory().getBigInt64(pointer, true));
        const chain = Array.from({ length: integer(count) }, (_, at) => integer(start + 8 * at));
        return JSON.stringify([integer(round), chain]);
      }),
    /** The reason of Methods for a chain that has no score. */
    transferSubmit: (context, session, source, target) => {
      const status = views([source, target], (from, to) => native('submit_v1', [context.handle, session, from, to]));
      if (status === NUMERICAL_FAILURE) return message(context);
      return check(context, status);
    },
    transferLeaveOut: (context, session) => check(context, native('leave_out_v1', [context.handle, session])),
    transferResult: (context, session) => result(context, 'result_v1', [session]),
    transferClose: (context, session) => {
      if (session !== undefined) module.ccall('n4m_transfer_choice_destroy', null, ['number'], [session]);
      context.destroy();
    },
  };
}
