import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const { command, native_json } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href);
/** The exact text of one operation. */
const receipt = async (workspace, name, { expected_revision, expected_workspace_id, ...fields } = {}) => native_json(await command('workspace', { workspace },
  { schema: 'nirs4all.native-workspace.v1', read_only: true, expected_revision, expected_workspace_id, operation: { name, ...fields } }));

const { prediction_id } = JSON.parse(readFileSync('fixture.json', 'utf8'));
for (const [name, fields] of [['list'], ['read_prediction', { prediction_id }], ['verify_objects']]) writeFileSync(`node-${name}.json`, await receipt('backup', name, fields));
const { record, lookups } = JSON.parse(readFileSync('record.json', 'utf8'));
for (const [label, key] of Object.entries(lookups)) {
  const text = await receipt('record-backup', 'read_record', key);
  assert.deepEqual(JSON.parse(text).result, label === 'record' ? record : null);
  writeFileSync(`node-${label}.json`, text);
}
