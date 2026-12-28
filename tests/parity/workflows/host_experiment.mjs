import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const { command, native_json } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href);
/** The exact text of one operation. */
const receipt = async (workspace, name, { expected_revision, expected_workspace_id, ...fields } = {}) => native_json(await command('workspace', { workspace },
  { schema: 'nirs4all.native-workspace.v1', read_only: true, expected_revision, expected_workspace_id, operation: { name, ...fields } }));

const request = JSON.parse(readFileSync('retirement.json')), pin = { expected_workspace_id: request.workspace_id, expected_revision: request.revision };
writeFileSync('node-retirement-list.json', await receipt('restored', 'list', pin));
writeFileSync('node-retirement-verify.json', await receipt('restored', 'verify_objects', pin));
for (const [i, { profile, record_id }] of request.keys.entries()) writeFileSync(`node-retirement-${i}.json`, await receipt('restored', 'read_record', { ...pin, profile, record_id }));
