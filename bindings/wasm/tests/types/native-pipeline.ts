import { runPipeline, type NativeStackRecipe } from 'nirs4all';

export async function fitNativeStack(data: unknown, stack: NativeStackRecipe) {
  const fitted = await runPipeline(data, { stack });
  // @ts-expect-error A stack and a linear pipeline are mutually exclusive.
  void runPipeline(data, { stack, steps: [], candidates: [] });
  return fitted;
}
