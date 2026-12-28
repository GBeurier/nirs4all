import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const { command, native_json } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href);
/** The exact text of one operation. */
const receipt = async (workspace, name, { expected_revision, expected_workspace_id, ...fields } = {}) => native_json(await command('workspace', { workspace },
  { schema: 'nirs4all.native-workspace.v1', read_only: true, expected_revision, expected_workspace_id, operation: { name, ...fields } }));

for (const { key, fields } of JSON.parse(readFileSync('requests.json', 'utf8'))) {
  const raw = await receipt('backup', 'query_observations', fields).catch((error) => {
    if (!error.message.includes('revision_conflict')) throw error;
    return '"revision_conflict"';
  });
  writeFileSync(`node-${key}.json`, raw);
}
