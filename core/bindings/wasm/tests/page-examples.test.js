// Runs the JavaScript examples that a user can copy: README.md of this package and the pages of docs/.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const root = new URL('../../../', import.meta.url), read = (file) => fs.readFileSync(new URL(file, root), 'utf8');
const pages = ['bindings/wasm/README.md', 'docs/getting_started.md', 'docs/datasets_and_folds.md', 'docs/native_workspace.md', 'docs/WORKSPACE_BROWSER_TRANSPORT.md', 'docs/browser-native-pipeline.md'];
const { NIRS4ALL_CORE_CLI: cli, N4M_LIBRARY_PATH: library } = process.env;
const found = await Promise.all(['@nirs4all/methods', '@nirs4all/formats-wasm'].map((name) => import(name).then(() => null, () => name)));
const missing = [!cli && 'NIRS4ALL_CORE_CLI', !library && 'N4M_LIBRARY_PATH', ...found].filter(Boolean);

const X = Array.from({ length: 25 }, (_, i) => Array.from({ length: 7 }, (_, j) => Math.sin(i + j * 0.4) + i * 0.03 + j * 0.2));
const y = X.map((row) => row[0] * 2 - row[2] + 0.7);

/** The files that the pages take as known: the tables, and the workspace `fruit` with a run. */
async function files() {
  const { create_workspace, operator, run, save_experiment } = await import('nirs4all');
  const table = (rows, name) => rows.map((row, i) => [`${name}${i}`, ...row.map((value) => value.toFixed(6).replace('.', ','))].join(';'));
  const head = ['sample_id', ...X[0].map((_, j) => 1100 + 20 * j)].join(';');
  fs.writeFileSync('spectra.csv', [`${head};protein`, ...table(X.map((row, i) => [...row, y[i]]), 's')].join('\n'));
  fs.writeFileSync('new.csv', [head, ...table(X.slice(0, 3), 'n')].join('\n'));
  fs.writeFileSync('wheat.csv', [`plot,${X[0].map((_, j) => 1100 + 20 * j)},protein`, ...X.map((row, i) => `p${i % 6},${row},${y[i]}`)].join('\n'));
  await create_workspace('fruit', 'fruit');
  const recipe = [{ split: 'n4m:splitters.spxy_fold', params: { n_splits: 3 } }, { model: operator('n4m:models.regularized.ridge') }];
  await save_experiment(await run(recipe, { X, y }, { workspace_path: 'fruit' }), 'experiment');
}

/** What docs/WORKSPACE_BROWSER_TRANSPORT.md gives to `open_experiment`. */
const experiment = () => ({ X: X.slice(0, 2), files: Object.fromEntries(fs.readdirSync('experiment', { recursive: true, withFileTypes: true })
  .filter((item) => item.isFile()).map((item) => path.join(item.parentPath, item.name))
  .map((file) => [path.relative('experiment', file), new Uint8Array(fs.readFileSync(file))])) });

async function hostContainer() {
  const hostModelBytes = Uint8Array.of(0, 255, 13, 10), member = 'payloads/model.bin', chunks = [];
  const manifest_json = JSON.stringify({ schema: 'nirs4all.n4a.container.v1', schema_version: 1, minimum_reader_version: 1,
    container_id: 'container:example', required_features: [], physical_profile: 'zip-stored.v1',
    members: [{ path: member, byte_length: 0, sha256: '0'.repeat(64) }],
    artifacts: [{ id: 'artifact:model', kind: 'model', owner: 'host.example', content_type: { id: 'host.example.model', version: 1 },
      identity: { owner: 'host.example', schema: 'host.example.model', schema_version: 1, fingerprint_profile: 'sha256.raw.v1',
        fingerprint: createHash('sha256').update(hostModelBytes).digest('hex') },
      storage: { kind: 'embedded', root_member: member, member_paths: [member] }, requirements: null }], links: [], entrypoints: [] });
  const { write_n4a_container } = await import('nirs4all'), { archive_bytes } = await write_n4a_container(manifest_json, [{ path: member, bytes: hostModelBytes }]);
  return { manifest_json, hostModelBytes, file: new Blob([archive_bytes]), modelFile: new Blob([hostModelBytes]), consume: (chunk) => chunks.push(...chunk), sink: { write() {} }, chunks };
}

const receipts = [];
// `has` is a text of the block, `inputs` what the page takes as known, and `check` what the page says about the result.
const examples = [
  { has: 'write_n4a_stream(', inputs: hostContainer, check: ({ same }, { chunks, hostModelBytes }) => { assert.deepEqual(chunks, [...hostModelBytes]); assert.deepEqual([...same], chunks); } },
  { has: 'open_experiment(files)', page: true, inputs: experiment, check: ({ rows, prediction }) => { assert.ok(rows.length); assert.equal(prediction.y_pred.length, 2); } },
  { has: 'const bytes = await save(model); // a .n4a', page: true, inputs: () => ({ X, y }), check: ({ prediction }) => assert.equal(prediction.y_pred.length, 2) },
  { has: 'on_training_augmentation', page: true, inputs: () => ({ X, y, keep: (receipt) => receipts.push(receipt) }), check: () => assert.ok(receipts.length) },
  { has: 'const data = await dataset(wheat', check: ({ data }) => assert.equal(data.toJSON().dataset.groups.values[6], 'p0') },
  { has: "group_by: 'plot'", inputs: async () => ({ data: { X, y, metadata: { plot: X.map((_, i) => `p${i % 6}`) }, groups: 'plot' } }),
    check: ({ result }) => assert.equal(result.outcome.effective_plan.fold_set.folds.length, 5) },
  { has: 'native_json(view)', check: ({ exact, view }) => assert.deepEqual(Object.keys(JSON.parse(exact)), Object.keys(view)) },
];

function blocks(page) {
  return [...read(page).matchAll(/^```(?:js|javascript)(?: file=(\S+))?\n([\s\S]*?)^```/gm)].map(({ 1: file, 2: code, index }) => ({
    place: `${page}:${read(page).slice(0, index).split('\n').length}`, file, code }));
}

/** Run a block as the body of an async function: `load` replaces its imports, and its top-level constants are returned. */
async function runBlock(code, inputs) {
  const names = (list) => list.replace(/(\w+) as (\w+)/g, '$1: $2');
  const body = code.replace(/^import \{([^}]*)\} from ('[^']+');/gm, (_, list, name) => `const {${names(list)}} = await load(${name});`)
    .replace(/^import (\w+) from ('[^']+');/gm, 'const { default: $1 } = await load($2);')
    .replace(/^import \* as (\w+) from ('[^']+');/gm, 'const $1 = await load($2);');
  const made = [...body.matchAll(/^const (?:(\w+)|\{([^}]*)\}) =/gm)].flatMap(([, name, list]) => name ?? list.split(',').map((item) => item.split(':').at(-1).trim())).filter(Boolean);
  const AsyncFunction = (async () => {}).constructor;
  return new AsyncFunction('load', ...Object.keys(inputs), `${body}\nreturn { ${made.filter((name) => /^\w+$/.test(name)).join(', ')} };`)((name) => import(name), ...Object.values(inputs));
}

const snippets = pages.flatMap(blocks);
const neural = snippets.filter(({ code }) => code.includes('write_onnx_neural(') || code.includes("profile: 'onnx-neural-regression@1'"));

test('the ONNX examples share an archive between the typed and row APIs', async (t) => {
  t.mock.method(console, 'log', () => {});
  assert.equal(neural.length, 2);
  const graph = fs.readFileSync(new URL('bindings/rust/nirs4all/tests/fixtures/onnx-neural-regression.onnx', root));
  const { archive, info, result, ort } = await runBlock(neural[0].code, { graph });
  assert.deepEqual(result.shape, [1, 2]);
  assert.deepEqual(result.target_names, ['y1', 'y2']);
  assert.ok(result.values.every(Number.isFinite));
  assert.equal(result.container_sha256, info.container_sha256);
  const { rows } = await runBlock(neural[1].code, { archive, ort });
  assert.deepEqual(rows.sample_ids, ['s9']);
  assert.equal(rows.container_sha256, info.container_sha256);
  assert.deepEqual(rows.y_pred, [[...result.values]]);
  assert.deepEqual(rows.raw_values, rows.y_pred);
});

test('the JavaScript examples of the pages run', { skip: missing.length > 0 && `not available: ${missing.join(', ')}` }, async (t) => {
  const directory = fs.mkdtempSync(path.join(tmpdir(), 'page examples ')), previous = process.cwd(), { use_wasm } = await import('nirs4all');
  process.chdir(directory);
  fs.mkdirSync('node_modules'); fs.symlinkSync(fileURLToPath(new URL('..', import.meta.url)), 'node_modules/nirs4all');
  t.after(() => { process.chdir(previous); fs.rmSync(directory, { recursive: true }); });
  t.mock.method(console, 'log', () => {});
  await files();
  const unused = new Set(examples);
  for (const { place, file, code } of snippets.filter((block) => !neural.includes(block))) {
    await t.test(place, async (subtest) => {
      if (file) { fs.writeFileSync(file, code); return; }
      const example = examples.find(({ has }) => code.includes(has));
      if (!example) return subtest.skip('No inputs or assertions registered for this snippet');
      unused.delete(example);
      if (example.page) use_wasm();
      try {
        const inputs = await example.inputs?.() ?? {};
        example.check(await runBlock(code, inputs), inputs);
      } finally { use_wasm(false); }
    });
  }
  assert.deepEqual([...unused].map(({ has }) => has), [], 'every entry has its block');
});
