import { readFile, writeFile } from 'node:fs/promises';
import * as ort from 'onnxruntime-web';
import { predict } from '../../src/index.js';

ort.env.wasm.numThreads = 1;
const rows = JSON.parse(await readFile('data.json', 'utf8'));
const result = await predict(await readFile('pipeline.n4a'), rows, { ort });
await writeFile('node.json', JSON.stringify({ ...result, values: result.y_pred }));
