import { readFile, writeFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';

const { NativePipeline, runPipeline } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href);
const read = async name => readFile(`${name}.json`, 'utf8');
const dataset = JSON.parse(await read('data'));
const recipe = JSON.parse(await read('recipe'));
const operands = JSON.parse(await read('operands'));
const query = JSON.parse(await read('query'));
const fitted = await runPipeline(dataset, recipe, { operands });
await fitted.export('node-model.json');
const loaded = await NativePipeline.load(await read('node-model'));
const replay = await loaded.predict(query.x, { sampleIds: query.sample_ids });
await writeFile('node-replay.json', JSON.stringify(replay));

for (const name of ['missing', 'negative']) {
  const operands = JSON.parse(await read(name));
  const refusal = await runPipeline(dataset, recipe, { operands }).then(
    () => { throw new Error(`Node accepted the ${name} weight case`); },
    error => error.message,
  );
  await writeFile(`node-${name}-refusal.txt`, refusal);
}
