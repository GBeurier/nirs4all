// Read a local project from Node without importing any SDK or worker.
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const [project, run_id, flag, ...extra] = process.argv.slice(2);
if (!project || extra.length || (flag !== undefined && flag !== '--plan')) {
  throw new Error('Usage: node read-workspace.mjs PROJECT [RUN_ID [--plan]]');
}
const cli = process.env.NIRS4ALL_CORE_CLI || 'nirs4all-core-archive';
const schema = 'nirs4all.native-workspace.v1';
const name = flag === '--plan' ? 'plan_installations' : 'query';
const operation = run_id === undefined ? { name: 'list' } : { name, run_id: run_id };
const tmp = mkdtempSync(join(tmpdir(), 'nirs4all-'));
try {
  const request = join(tmp, 'request.json');
  const response = join(tmp, 'response.json');
  writeFileSync(request, JSON.stringify({ schema, read_only: true, operation }));
  execFileSync(cli, ['workspace', '--workspace', project, '--input', request, '--output', response],
    { stdio: 'inherit' });
  const bytes = readFileSync(response);
  const view = JSON.parse(bytes);
  if (view.schema !== schema) throw new Error('Unsupported workspace contract');
  // Preserve the original numbers and array dimensions for other readers.
  process.stdout.write(bytes);
} finally {
  rmSync(tmp, { recursive: true, force: true });
}
