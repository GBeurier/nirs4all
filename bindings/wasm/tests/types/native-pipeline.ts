import { runPipeline, type NativePipelineRecipe, type NativeStackRecipe } from 'nirs4all';

export async function fitNativeStack(data: unknown, stack: NativeStackRecipe) {
  const fitted = await runPipeline(data, { stack });
  // @ts-expect-error A stack and a linear pipeline are mutually exclusive.
  void runPipeline(data, { stack, steps: [], candidates: [] });
  return fitted;
}

export function fitListedFolds(data: unknown, recipe: NativePipelineRecipe) {
  const fold = { fold_id: 'a', train_sample_ids: ['s1'], validation_sample_ids: ['s2'] };
  // @ts-expect-error A fold names its training rows.
  void runPipeline(data, recipe, { folds: [{ fold_id: 'a', validation_sample_ids: ['s2'] }] });
  return runPipeline(data, recipe, { folds: [fold, { ...fold, fold_id: 'b' }] });
}
