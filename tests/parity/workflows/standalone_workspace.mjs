import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const { nativeWorkspace } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href);
const { prediction_id } = JSON.parse(readFileSync('fixture.json', 'utf8'));

for (const name of ['list', 'read_prediction', 'verify_objects']) {
  const operation = name === 'read_prediction' ? { name, prediction_id } : { name };
  const view = await nativeWorkspace('backup', operation, { readOnly: true });
  writeFileSync(`node-${name}.json`, view.toNativeJSON());
}
const { record, lookups } = JSON.parse(readFileSync('record.json', 'utf8'));
for (const [label, key] of Object.entries(lookups)) {
  const view = await nativeWorkspace('record-backup', { name: 'read_record', ...key }, { readOnly: true });
  assert.deepEqual(view.result, label === 'record' ? record : null);
  writeFileSync(`node-${label}.json`, view.toNativeJSON());
}
