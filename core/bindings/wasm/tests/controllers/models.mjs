// Models of JavaScript for the tests: plain objects, with the names that `controller` of nirs4all takes.
const mean = (values, weights) => values.reduce((sum, value, i) => sum + value * weights[i], 0);

/** One slope for each column alone, for one or several targets and with weights. */
export const line = {
  fit(x, y, { alpha }, { weights }) {
    console.log('printed by a library');
    let w = weights ?? Array(x.rows).fill(1);
    const total = w.reduce((a, b) => a + b, 0);
    w = Array.from(w, (value) => value / total);
    const column = (m, c) => Array.from({ length: m.rows }, (_, row) => m.values[row * m.cols + c]);
    const xs = Array.from({ length: x.cols }, (_, c) => column(x, c)), centers = xs.map((values) => mean(values, w));
    return Array.from({ length: y.cols }, (_, t) => {
      const target = column(y, t), level = mean(target, w);
      return { level, centers, slopes: xs.map((values, c) => {
        const moved = values.map((value) => value - centers[c]);
        return mean(moved.map((value, i) => value * (target[i] - level)), w) / (mean(moved.map((value) => value * value), w) + alpha) / x.cols;
      }) };
    });
  },
  predict: (state, x) => Array.from({ length: x.rows }, (_, row) => state.map(({ level, centers, slopes }) =>
    slopes.reduce((sum, slope, c) => sum + slope * (x.values[row * x.cols + c] - centers[c]), level))),
  multi_output: true, weights: true, params: { alpha: 1 },
};

/** Classes by the distance to their mean, with probabilities. `noise` moves the means with the seed. */
export const nearMean = {
  fit(x, y, { noise }, { classes, seed }) {
    let state = seed % 2147483646 + 1;
    const draw = () => (state = state * 16807 % 2147483647) / 2147483647;
    return classes.map((name) => Array.from({ length: x.cols }, (_, c) => {
      const rows = [...y.values.keys()].filter((row) => y.values[row] === name);
      return rows.reduce((sum, row) => sum + x.values[row * x.cols + c], 0) / rows.length + noise * draw();
    }));
  },
  predict_proba: (means, x) => Array.from({ length: x.rows }, (_, row) => {
    const found = means.map((center) => Math.exp(-center.reduce((sum, value, c) => sum + (x.values[row * x.cols + c] - value) ** 2, 0)));
    return found.map((value) => value / found.reduce((a, b) => a + b, 0));
  }),
  task: 'classification', params: { noise: 0 },
};

/** Columns between 0 and 1 on the training rows. */
export const unitRange = {
  fit: (x) => Array.from({ length: x.cols }, (_, c) => {
    const values = Array.from({ length: x.rows }, (_, row) => x.values[row * x.cols + c]);
    return [Math.min(...values), Math.max(...values)];
  }),
  transform: (state, x) => Array.from({ length: x.rows }, (_, row) => state.map(([low, high], c) => (x.values[row * x.cols + c] - low) / (high - low))),
};

/** A stateless step, which a recipe can also place before the folds. */
export const half = { transform: (_, x) => Array.from({ length: x.rows }, (_, row) => Array.from(x.values.slice(row * x.cols, (row + 1) * x.cols), (value) => value / 2)) };

/** The first `count` columns, whose number `pipeline_columns` knows. */
export const firstColumns = {
  transform: ({ count }, x) => Array.from({ length: x.rows }, (_, row) => x.values.slice(row * x.cols, row * x.cols + count)),
  params: { count: 2 }, columns: ({ count }) => ({ form: 'exact', columns: count }),
};

export const makeLine = () => line;
export function makeCount() {
  let count = 0;
  return { fit(x) { count += x.rows; return { count }; }, predict: (state, x) => Array(x.rows).fill(state.count) };
}
export const halve = (x) => half.transform(null, x);

export const halves = {
  split(x, y, params, { groups }) {
    const rows = [...groups.keys()];
    return [0, 1].map((k) => ({ train: rows.filter((i) => groups[i] % 2 !== k), validation: rows.filter((i) => groups[i] % 2 === k) }));
  },
};
export const dry = { metadata_only: true, keep: (_, x, y, { metadata }) => metadata.dry };
export const aboveMean = {
  fit: (x, y) => y.values.reduce((sum, value) => sum + value, 0) / x.rows,
  keep: (mean, x, y) => Array.from(y.values, (value) => value > mean),
};
export const offset = {
  fit(x, y, params, { metadata, groups, axis }) {
    if (axis[0] !== 'nm' || new Set(groups).size * 2 !== x.rows) throw new Error('wrong axis or groups');
    return y.values.reduce((sum, value, i) => sum + value - metadata.offset[i], 0) / x.rows + axis[1][0];
  },
  predict: (state, x, { metadata }) => metadata.offset.map((value) => Number(value) + state),
};

export const column = {
  params: { index: 0 }, fit: (x, y, params) => params.index,
  predict: (index, x) => Array.from({ length: x.rows }, (_, i) => x.values[i * x.cols + index]),
};

export function spectra(chart) {
  return `<svg><text>${chart.panels[0].series[0].y.length} spectra</text></svg>`;
}

// An asynchronous controller with state that needs the serializer of Node.js.
export const first = {
  async fit(x, y) { return new Map([['first', y.values[0]]]); },
  async predict(state, x) { return Array(x.rows).fill(state.get('first')); },
};

/** The columns as the targets, and the mean of a target. */
export const same = { multi_output: true, fit: () => 0, predict: (_, x) => Array.from({ length: x.rows }, (_, i) => Array.from(x.values.slice(i * x.cols, (i + 1) * x.cols))) };
export const level = { fit: (x, y) => y.values.reduce((sum, value) => sum + value, 0) / y.rows, predict: (mean, x) => Array(x.rows).fill(mean) };
