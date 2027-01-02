// The types of the package, as a program that uses it sees them.
import * as nirs4all from 'nirs4all';
import {
  load_data_io_wasm, load_pipeline_definition, open_n4a_container, upstreams, write_n4a_stream,
  type Model, type Models, type N4aChunkStream, type N4aContainer, type N4aRandomAccessSource, type N4aSink, type PipelineDefinition, type Predictions,
  type Results, type Table, type Upstream, type Workspace,
} from 'nirs4all';
import { controller, serve } from 'nirs4all/host';

async function common(): Promise<void> {
  const data = { X: [Float64Array.of(1, 2), [3, null]], y: [1, 2], metadata: { site: ['n', 's'] } };
  const recipe = [nirs4all.operator('n4m:preprocessing.scatter.snv'), { model: nirs4all.operator('./models.mjs#line', { alpha: 1 }) }];
  const bias = (measured: Float64Array, predicted: Float64Array): number => predicted[0]! - measured[0]!;
  const result: Results = await nirs4all.run(recipe, data, {
    random_state: 1, keep_models: 'all', selection: { metric: bias, direction: 'minimize' }, progress: (task) => console.log(task) });
  const best: Model = result.best, few: Models = result.models.filter({ preprocessings: 'SNV*', params: { n_components: { max: 10 } } }).top(5, { each: 'dataset' });
  const table: Table = await few.table(['name', 'test.rmse']), count: number = await few.length;
  for (const row of table) console.log(row.name, table.columns['test.rmse']);
  for await (const model of few) console.log(model.id, model.params.n_components, await model.score({ score: bias }, 'test'));
  await few.compare({ test: 'wilcoxon' });
  const picture: string = await few.chart('measured_predicted', { format: 'svg' }), file: string = await best.chart('residuals', 'residuals.svg');
  const found: Predictions = await best.predict({ data: Float32Array.of(1, 2), rows: 1, cols: 2 }, { sample_ids: [1n], predictor: 'average' });
  const measured: Predictions = await found.with_measured({ 1: 2.5 }), rmse: number = await measured.score('rmse');
  const bytes: Uint8Array = await nirs4all.export(result), path: string = await best.export('model.n4a', 'results');
  const again: Results = await best.retrain(data), moved: Model = await best.retrain(data, { mode: 'transfer' });
  const alone: Results = await best.retrain(data, { mode: 'model' }), { scores, partitions } = await best.report();
  const made = await nirs4all.dataset(data, undefined, { folds: [{ fold_id: 'a', train_sample_ids: ['s0'], validation_sample_ids: ['s1'], metadata: { repetition: 1 } }] });
  await nirs4all.chart('exclusion_chart', { dataset: made, results: alone });
  const calibration = await nirs4all.calibrate(bytes, data, { coverages: [0.8, 0.9] });
  const intervals: Table = await (await nirs4all.predict_calibrated(calibration, found)).intervals;
  const mine: Predictions = await nirs4all.predictions([1, 2], { sample_ids: ['a', 'b'], measured: [1, 3], name: 'network' });
  const both: Results = await result.add(mine, 'network', { partition: 'test' });
  const session = nirs4all.session(recipe, { refit: false });
  await session.run(data);
  const files: Record<string, Uint8Array> = await both.save(), folder: string = await both.save('folder');
  await (await nirs4all.open_results(files)).join([both, again]);
  const space: Workspace = await nirs4all.open_workspace('space');
  const runs: string[] = await space.add(result, 'wheat');
  await space.save_predictions(found, 'monday', { metadata: { site: 'north' } });
  await (await space.results({ project: 'wheat', started: { min: '2026-01-01' } })).models.table();
  nirs4all.use_wasm({ operators: { mean: controller({ fit: () => 1, predict: (state, x) => Array(x.rows).fill(state) }) } });
  await nirs4all.load_model(bytes);
  // @ts-expect-error The option is random_state.
  await nirs4all.run(recipe, data, { randomState: 1 });
  // @ts-expect-error The first argument of `top` is a number.
  result.models.top('test.rmse');
  void [path, count, picture, file, rmse, moved, intervals, folder, runs, scores, partitions];
}
const model = controller({ fit: (x, y, params, { seed, weights }) => [x.cols, seed, weights?.length], predict: (state, x) => Array(x.rows).fill(0), params: { alpha: 1 } });
controller({ split: (x, y, params, info) => [{ train: [0], validation: [info.sample_ids.length - 1] }] });
controller({ metadata_only: true, keep: (_, x, y, { metadata }) => metadata.dry.map(Boolean) });
// @ts-expect-error A task is regression or classification.
controller({ task: 'ranking' });
void [common, model, serve];

const definition: PipelineDefinition = await load_pipeline_definition({ name: 'typed-consumer', pipeline: ['n4m:preprocessing.scatter.snv'] }, { methods: { methodClass: () => class {} } });
const peers: readonly Upstream[] = upstreams;
const io: Promise<{ formats: unknown; io: unknown }> = load_data_io_wasm();
void [definition, peers, io];

// Streaming `.n4a` storage: external random-access source, verified chunks, sink and budget.
async function streamingStorage(): Promise<void> {
  const source: N4aRandomAccessSource = {
    size: 16n,
    read: async (offset: bigint, length: bigint) => new Uint8Array(Number(length)).fill(Number(offset)),
  };
  const container: N4aContainer = await open_n4a_container(source, { memory_budget_bytes: '1048576' });
  const kind: 'bytes' | 'external' = container.kind;
  const size: bigint = container.size;
  const stream: N4aChunkStream | undefined = container.member_stream('host/model.bin');
  if (stream !== undefined) {
    const length: bigint = stream.byteLength;
    for await (const chunk of stream) { const bytes: Uint8Array = chunk; void bytes; }
    void length;
  }
  const whole: Uint8Array | undefined = await container.read_member('host/model.bin');
  const sink: N4aSink = { write: (chunk: Uint8Array) => { void chunk; }, abort: (error: unknown) => { void error; } };
  const { receipt } = await write_n4a_stream('{}', [{ path: 'host/model.bin', source: new Blob([new Uint8Array(1)]) }], sink,
    { base: container, memory_budget_bytes: 4096n });
  const total: number = receipt.byte_length;
  void kind; void size; void whole; void total;
  container.close();
}
void streamingStorage;
