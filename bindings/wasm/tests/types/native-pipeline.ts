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

import { calibratePipeline, loadModel, pipelineModel, pipelineResults, pipelineRobustness, runPipelines, transfer } from 'nirs4all';

export async function functions(data: unknown): Promise<number> {
  const runs = await runPipelines([{ dataset: data }], [{ schema: 'dag-ml.pipeline-dsl.v1', dsl: {} }], { nJobs: 2 });
  const [row] = await pipelineResults(runs, 'top', { n: 1 });
  const model = await pipelineModel(runs, row);
  const calibration = await calibratePipeline(model, data, { coverages: 0.8, groupBy: 'site' });
  await pipelineRobustness(model, data, [{ kind: 'spectral_noise', severity: 0.1 }], { calibration });
  await transfer(model, data, { newModel: { model: { class: 'n4m:models.regularized.ridge' } } });
  // @ts-expect-error An unknown change of the spectra.
  await pipelineRobustness(model, data, [{ kind: 'noise', severity: 0.1 }]);
  return (await loadModel('model.n4a')) === null ? 0 : runs.failed.length;
}
