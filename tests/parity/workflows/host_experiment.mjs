import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const { openWorkspace } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE));
const request = JSON.parse(readFileSync('retirement.json'));
const indexBytes = readFileSync('workspace.json');
const index = JSON.parse(indexBytes);
const members = Object.fromEntries(
  Object.keys(index.files).map(name => [name, readFileSync(`snapshot/${name}`)]),
);
const workspace = await openWorkspace(indexBytes, members);
try {
  assert.equal(workspace.workspaceId, request.workspace_id);
  assert.equal(workspace.revision, request.revision);
  assert.deepEqual(workspace.catalog, request.catalog);
  assert.deepEqual(workspace.runs(), []);
  request.keys.forEach(({profile, record_id}, i) => {
    assert.deepEqual(workspace.record(profile, record_id), request.records[i]);
  });
  for (const receipt of workspace.catalog.removed_runs) {
    assert.throws(() => workspace.predictions(receipt.run_id), /Unknown run/);
  }
} finally {
  workspace.close();
}
