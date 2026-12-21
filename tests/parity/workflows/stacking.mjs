import { readFile, writeFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';

const { NativePipeline, runPipeline } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href);
const read = async name => readFile(name, 'utf8');
const dataset = JSON.parse(await read('data.json'));
const stack = JSON.parse(await read('stack.json'));
const query = JSON.parse(await read('query.json'));
const fitted = await runPipeline(dataset, { stack });
await fitted.export('node-model.json');
const loaded = await NativePipeline.load(await read('node-model.json'));
const replay = await loaded.predict(query.x, { sampleIds: query.sample_ids });
await writeFile('node-replay.json', JSON.stringify(replay));
