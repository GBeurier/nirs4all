import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const { nativeWorkspace } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href);
const { prediction_id } = JSON.parse(readFileSync('fixture.json', 'utf8'));

for (const name of ['list', 'read_prediction', 'verify_objects']) {
  const operation = name === 'read_prediction' ? { name, prediction_id } : { name };
  const view = await nativeWorkspace('backup', operation, { readOnly: true });
  writeFileSync(`node-${name}.json`, view.toNativeJSON());
}
