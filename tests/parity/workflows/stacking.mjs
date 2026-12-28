import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const core = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href), read = (name) => JSON.parse(readFileSync(name, 'utf8'));
await core.export(await core.run(read('stack.json'), read('data.json'), { save_artifacts: false }), 'node-model.json');
const query = read('query.json'), replay = await core.predict(await core.load_model('node-model.json'), query.x, { sample_ids: query.sample_ids });
writeFileSync('node-replay.json', core.native_json(replay));
