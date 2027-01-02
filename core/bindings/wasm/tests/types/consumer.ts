// The types of the package, as a program that uses it sees them.
import * as nirs4all from 'nirs4all';
import {
  load_data_io_wasm, load_pipeline_definition, open_n4a_container, portable_class_names, upstreams, write_n4a_stream,
  type Model, type N4aChunkStream, type N4aContainer, type N4aRandomAccessSource, type N4aSink, type PipelineDefinition, type Prediction, type Upstream,
} from 'nirs4all';
import { controller, serve } from 'nirs4all/host';

async function common(): Promise<void> {
  const data = { X: [Float64Array.of(1, 2), [3, null]], y: [1, 2], metadata: { site: ['n', 's'] } };
  const recipe = [nirs4all.operator('n4m:preprocessing.scatter.snv'), { model: nirs4all.operator('./models.mjs#line', { alpha: 1 }) }];
  const model: Model = await nirs4all.run(recipe, data, { random_state: 1, progress: (task) => console.log(task) });
  const found: Prediction = await nirs4all.predict(model, { data: Float32Array.of(1, 2), rows: 1, cols: 2 }, { sample_ids: [1n] });
  const bytes: Uint8Array = await nirs4all.export(model), path: string = await nirs4all.export(model, 'model.n4a');
  const calibration = await nirs4all.calibrate(bytes, data, { coverages: [0.8, 0.9] });
  const { intervals } = await nirs4all.predict_calibrated(calibration, found);
  const lower: number[] = intervals[0]!.lower;
  const session = nirs4all.session(recipe, { refit: false });
  await session.run(data);
  await nirs4all.save_experiment(session, 'folder');
  nirs4all.use_wasm({ operators: { mean: controller({ fit: () => 1, predict: (state, x) => Array(x.rows).fill(state) }) } });
  await nirs4all.load_model(bytes);
  // @ts-expect-error The option is random_state.
  await nirs4all.run(recipe, data, { randomState: 1 });
  void [path, lower];
}
const model = controller({ fit: (x, y, params, { seed, weights }) => [x.cols, seed, weights?.length], predict: (state, x) => Array(x.rows).fill(0), params: { alpha: 1 } });
controller({ split: (x, y, params, info) => [{ train: [0], validation: [info.sample_ids.length - 1] }] });
controller({ metadata_only: true, keep: (_, x, y, { metadata }) => metadata.dry.map(Boolean) });
// @ts-expect-error A task is regression or classification.
controller({ task: 'ranking' });
void [common, model, serve];

const definition: PipelineDefinition = await load_pipeline_definition({ name: 'typed-consumer', pipeline: ['n4m:preprocessing.scatter.snv'] }, { methods: { methodClass: () => class {} } });
const classes: string[] = await portable_class_names(definition), peers: readonly Upstream[] = upstreams;
const io: Promise<{ formats: unknown; io: unknown }> = load_data_io_wasm();
void [classes, peers, io];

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
