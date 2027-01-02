import { readFile, writeFile } from 'node:fs/promises';
import * as ort from 'onnxruntime-web';
import { inspect_onnx_neural, predict } from 'nirs4all';

ort.env.wasm.numThreads = 1;
const rows = JSON.parse(await readFile('data.json', 'utf8'));
const archive = await readFile('pipeline.n4a'), result = await predict(archive, rows, { ort });
const columns = Object.values(await result.predicted), sample_ids = await result.sample_ids;
await writeFile('node.json', JSON.stringify({ ...await inspect_onnx_neural(archive), sample_ids, target_names: (await result.targets).map(({ name }) => name),
  values: sample_ids.map((_, row) => columns.map((cells) => cells[row])) }));
