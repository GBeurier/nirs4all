import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const core = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href), read = (name) => JSON.parse(readFileSync(`${name}.json`, 'utf8'));
const query = read('query'), train = async (name) => core.run(read('recipe'), await core.dataset(read('data'), null, { operands: read(name) }), { save_artifacts: false });
for (const name of ['operands', 'zero-role', 'origin-fallback']) {
  const stem = name === 'operands' ? 'node' : `node-${name}`;
  await core.export(await train(name), `${stem}-model.json`);
  const replay = await core.predict(await core.load_model(`${stem}-model.json`), query.x, { sample_ids: query.sample_ids });
  writeFileSync(`${stem}-replay.json`, core.native_json(replay));
}
for (const name of ['missing', 'negative']) {
  const refusal = await train(name).then(() => { throw new Error(`Node accepted the ${name} weight case`); }, (error) => error.message);
  writeFileSync(`node-${name}-refusal.txt`, refusal);
}
