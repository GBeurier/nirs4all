import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const core = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href), read = (name) => JSON.parse(readFileSync(name, 'utf8'));
await core.export(await core.run(read('stack.json'), read('data.json'), { saveArtifacts: false }), 'node-model.json');
const query = read('query.json'), replay = await core.predict(await core.loadModel('node-model.json'), query.x, { sampleIds: query.sample_ids });
writeFileSync('node-replay.json', core.nativeJSON(replay));
