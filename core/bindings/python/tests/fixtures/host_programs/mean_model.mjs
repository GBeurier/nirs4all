// The mean of the targets plus `shift`, for the tests of the Node.js program.
export const mean = {
  fit(x, y, { shift }, { seed }) {
    console.log('printed by a library');
    return { value: y.values.reduce((sum, value) => sum + value, 0) / y.rows + shift, seed };
  },
  predict: (state, x) => Array(x.rows).fill(state.value),
};
