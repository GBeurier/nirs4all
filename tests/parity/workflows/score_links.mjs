import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { pathToFileURL } from 'node:url';

const { command, native_json, open_experiment, use_wasm } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href);
if (process.argv[2] === '--projection-target') {
  // A page opens the files of an experiment.
  use_wasm();
  const [original, changed] = process.argv.slice(3), open = (folder) => open_experiment(Object.fromEntries(
    readdirSync(folder, { recursive: true, withFileTypes: true }).filter((item) => item.isFile()).map((item) => join(item.parentPath, item.name))
      .map((file) => [relative(folder, file), new Uint8Array(readFileSync(file))])));
  const row = (await open(original)).predictions.find(({ partition, fold_id: fold }) => partition === 'test' && fold === 'final');
  assert.deepEqual(row.target_names, ['y']);
  let message;
  await assert.rejects(open(changed), (error) => { message = error.message; return true; });
  process.stdout.write(JSON.stringify({ message }));
} else {
  const [workspace, run_id, revision] = process.argv.slice(2);
  process.stdout.write(native_json(await command('workspace', { workspace }, { schema: 'nirs4all.native-workspace.v1', read_only: true,
    expected_revision: Number(revision), operation: { name: 'query', run_id } })));
}
