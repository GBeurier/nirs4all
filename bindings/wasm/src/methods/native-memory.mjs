/** Direct calls of Methods, for the functions that its JavaScript binding has no wrapper for. */
export function nativeMemory(methods) {
  const module = methods.getModule();
  const memory = () => new DataView(module.HEAPU8.buffer);
  /** Call `use` with what `make` gives for each item, then release all of it. */
  const holding = (items, make, release, use) => {
    const held = [];
    try {
      for (const item of items) held.push(make(item));
      return use(held);
    } finally {
      held.forEach(release);
    }
  };
  const message = (context) => module.UTF8ToString(module.ccall('n4m_context_last_error', 'number', ['number'], [context.handle]));
  return {
    module,
    memory,
    message,
    /** An integer of 64 bits is a BigInt, and a pointer or a real number is a number. */
    native: (name, args) => module.ccall(name, 'number', args.map((arg) => (typeof arg === 'bigint' ? 'i64' : 'number')), args),
    check: (context, status) => {
      if (status !== 0) throw new Error(message(context) || `Methods refused the call (${status})`);
    },
    /** Call `use` with buffers of these sizes in bytes. */
    buffers: (sizes, use) =>
      holding(sizes, (size) => {
        const pointer = module._malloc(Math.max(size, 8));
        if (pointer === 0) throw new Error('Methods has no memory left on this page');
        return pointer;
      }, (pointer) => module._free(pointer), (held) => use(...held)),
    /** Call `use` with the views of matrices. */
    views: (tables, use) =>
      holding(tables, ({ data, rows, cols }) => methods.makeMatrixView(data, rows, cols), (view) => view.free(), (held) => use(...held.map((view) => view.viewPtr))),
    integer: (pointer) => Number(memory().getBigInt64(pointer, true)),
    integers: (pointer, values) => values.forEach((value, at) => memory().setBigInt64(pointer + 8 * at, BigInt(value), true)),
  };
}
