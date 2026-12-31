import { nativeMemory } from './native-memory.mjs';

// The codes of `n4m_explain_method_t`; -1 is the linear explanation.
const METHODS = ['exact_shap', 'permutation_shap', 'kernel_shap', 'lime', 'occlusion'];

/** The explanations of Methods. Its JavaScript binding has no function for the groups, the
 * background and the affine form, which are called directly. */
export function explainOperations(methods) {
  const { module, native, check, buffers, views, integer, integers } = nativeMemory(methods);
  const inContext = (use) => {
    const context = methods.Context.create();
    try { return use(context); } finally { context.destroy(); }
  };
  const call = (name, args) => inContext((context) => check(context, native(`n4m_explain_${name}_v1`, [context.handle, ...args])));
  const read = (pointer, count) => Array.from({ length: count }, (_, at) => integer(pointer + 8 * at));
  const reals = (pointer, count) => module.HEAPF64.slice(pointer / 8, pointer / 8 + count);
  const grouping = (codes, nGroups) => codes && { featureGroup: Int32Array.from(codes, Number), nGroups };
  /** The wrappers of Methods put a number before its message, which says nothing to the reader. */
  const plain = (use) => {
    try { return use(); } catch (error) {
      if (error instanceof methods.N4mError) error.message = error.message.replace(/^n4m error -?\d+: /, '');
      throw error;
    }
  };
  return {
    modelImportance: (model, x, kind, outputIndex) => plain(() => methods.modelImportance(model, x, { kind, outputIndex })),
    aggregateProfile: (values, codes, count, rule) => plain(() => methods.aggregateProfile(values, grouping(codes, count), rule)),
    inputAffineCoefficients: (pipeline) => plain(() => {
      const { coefficients, intercept } = pipeline.inputAffineCoefficients();
      return [coefficients, intercept];
    }),
    groupWidth: (method, features) =>
      buffers([8], (out) => {
        call('default_group_width', [METHODS.indexOf(method), BigInt(features), out]);
        return String(integer(out));
      }),
    groupsBySource: (features, width, starts) => {
      const own = JSON.parse(starts);
      return buffers([8 * own.length, 8 * features, 8], (given, codes, count) => {
        integers(given, own);
        call('groups_by_source', [BigInt(features), BigInt(width), given, BigInt(own.length), codes, BigInt(features), count]);
        return JSON.stringify([read(codes, features), integer(count)]);
      });
    },
    backgroundRows: (rows, kept, seed) => {
      const own = JSON.parse(rows), size = Math.min(kept, own.length);
      return buffers([8 * own.length, 8 * size, 8], (given, out, count) => {
        integers(given, own);
        call('background_rows', [given, BigInt(own.length), BigInt(kept), BigInt.asIntN(64, seed), out, BigInt(size), count]);
        return JSON.stringify(read(out, size));
      });
    },
    affineProbes: (x, background, first, rows) => {
      const size = rows * x.cols;
      return buffers([8 * size], (out) => views([x, background], (own, others) => {
        call('affine_probes', [own, others, BigInt(first), BigInt(rows), out, BigInt(size)]);
        return { data: reals(out, size), rows, cols: x.cols };
      }));
    },
    /** The coefficients, the intercept and the reference, or nothing when the model is not affine. */
    affineForm: (tables, tolerance) => {
      const { cols: columns } = tables[0], { cols: outputs } = tables[2];
      const sizes = [columns * outputs, outputs, columns];
      return buffers([...sizes.map((size) => 8 * size), 8], (...held) => views(tables, (...given) => {
        const follows = held.pop();
        call('affine_form', [...given, tolerance, ...held.flatMap((pointer, at) => [pointer, BigInt(sizes[at])]), follows]);
        return module.getValue(follows, 'i32') === 1 ? held.map((pointer, at) => reals(pointer, sizes[at])) : undefined;
      }));
    },
    linearShap: (X, coefficients, reference, intercept, codes, count) =>
      plain(() => methods.linearShap({ X, coefficients, reference, intercept, grouping: grouping(codes, count) })),
    explainer: (X, background, codes, count, nOutputs, options) => ({
      run: (predictBatch) =>
        plain(() => methods.explainModelSync({ X, background, grouping: grouping(codes, count), nOutputs, predictBatch, options: JSON.parse(options) })),
    }),
  };
}
