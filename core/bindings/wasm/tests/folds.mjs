/** The folds of a run, each one as `[learned, predicted]`, the names of its rows. */
export async function foldsOf(run) {
  const { columns: { fold, role, sample_ids, scan_ids = sample_ids } } = await run.fold_samples;
  const rowsOf = (name, word) => scan_ids.filter((_, row) => fold[row] === name && role[row] === word);
  return [...new Set(fold)].map((name) => [rowsOf(name, 'learned'), rowsOf(name, 'predicted')]);
}
