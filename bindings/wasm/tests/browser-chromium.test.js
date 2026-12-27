import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, extname, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import test from 'node:test';
import * as nirs4all from '../src/index.js';
import { recipes } from './browser-recipes.mjs';
import * as searches from './browser-search.mjs';

// Runs the package in an installed Chromium. NIRS4ALL_PLAYWRIGHT names a local playwright-core/index.mjs.
const { NIRS4ALL_CHROMIUM, NIRS4ALL_PLAYWRIGHT, NIRS4ALL_METHODS_JS, NIRS4ALL_DAG_JS, NIRS4ALL_IO_JS } = process.env;
const skip = ![NIRS4ALL_CHROMIUM, NIRS4ALL_PLAYWRIGHT, NIRS4ALL_METHODS_JS, NIRS4ALL_DAG_JS, NIRS4ALL_IO_JS].every(Boolean);
const origin = 'https://recipes.test', core = fileURLToPath(new URL('..', import.meta.url));

/** Serve the package, its peers and nothing else. */
function server() {
  const roots = { core: resolve(core), methods: dirname(NIRS4ALL_METHODS_JS), dag: dirname(NIRS4ALL_DAG_JS), io: dirname(NIRS4ALL_IO_JS),
    yaml: dirname(fileURLToPath(import.meta.resolve('yaml/package.json'))) };
  const imports = { yaml: '/yaml/browser/index.js', nirs4all: '/core/src/index.js', '@nirs4all/methods': '/methods/index.js',
    'dag-ml-wasm': '/dag/dag_ml_wasm.js', '@nirs4all/io-wasm/public-dataset': '/io/public-dataset.mjs' };
  return (route) => {
    const { origin: from, pathname } = new URL(route.request().url());
    if (from !== origin) return route.abort();
    if (pathname === '/') return route.fulfill({ contentType: 'text/html', body: `<script type="importmap">${JSON.stringify({ imports })}</script>` });
    const [, key, ...parts] = pathname.split('/'), path = Object.hasOwn(roots, key) && resolve(roots[key], ...parts);
    if (!path || !path.startsWith(roots[key] + sep)) return route.abort();
    return route.fulfill({ path, contentType: extname(path) === '.wasm' ? 'application/wasm' : 'text/javascript' });
  };
}

// Both functions run in the page. The saved model goes through IndexedDB.
const trainInPage = async (name) => {
  const { recipes } = await import('/core/tests/browser-recipes.mjs'), nirs4all = await import('nirs4all');
  const [methods, dagMl, io] = await Promise.all([nirs4all.loadMethodsWasm(), nirs4all.loadDagMlWasm(), import('@nirs4all/io-wasm/public-dataset')]);
  const { predictions, saved } = await recipes[name].train({ methods, dagMl, io }, nirs4all);
  await new Promise((done, fail) => {
    const open = indexedDB.open('models', 1);
    open.onupgradeneeded = () => open.result.createObjectStore('models');
    open.onerror = () => fail(open.error);
    open.onsuccess = () => { const change = open.result.transaction('models', 'readwrite');
      change.objectStore('models').put(saved, name); change.oncomplete = () => { open.result.close(); done(); }; change.onerror = () => fail(change.error); };
  });
  return predictions;
};
const reloadInPage = async (name) => {
  const { recipes } = await import('/core/tests/browser-recipes.mjs'), nirs4all = await import('nirs4all');
  const [methods, dagMl, io] = await Promise.all([nirs4all.loadMethodsWasm(), nirs4all.loadDagMlWasm(), import('@nirs4all/io-wasm/public-dataset')]);
  const saved = await new Promise((done, fail) => { const open = indexedDB.open('models', 1); open.onerror = () => fail(open.error);
    open.onsuccess = () => { const get = open.result.transaction('models').objectStore('models').get(name); get.onsuccess = () => done(get.result); get.onerror = () => fail(get.error); }; });
  return recipes[name].reload(saved, { methods, dagMl, io }, nirs4all);
};

/** Load the packages in this Node.js, as in a page, and start Chromium. */
async function start(t) {
  const [methods, dagMl, io] = await Promise.all([NIRS4ALL_METHODS_JS, NIRS4ALL_DAG_JS, NIRS4ALL_IO_JS].map((path) => import(pathToFileURL(path))));
  dagMl.initSync({ module: readFileSync(resolve(dirname(NIRS4ALL_DAG_JS), 'dag_ml_wasm_bg.wasm')) });
  await methods.loadModule();
  nirs4all.useWasm({ methods });
  const { chromium } = await import(pathToFileURL(NIRS4ALL_PLAYWRIGHT)), browser = await chromium.launch({ executablePath: NIRS4ALL_CHROMIUM, args: ['--disable-gpu'] });
  t.after(() => browser.close());
  const context = await browser.newContext();
  await context.route('**/*', server());
  return { context, packages: { methods, dagMl, io } };
}

test('Chromium searches, explains and draws with the values of Node', { skip }, async (t) => {
  const { context } = await start(t), page = await context.newPage();
  await page.goto(origin);
  for (const name of ['finetuned', 'tuned', 'explained']) {
    const found = await page.evaluate(async (name) => {
      const [searches, nirs4all] = await Promise.all([import('/core/tests/browser-search.mjs'), import('nirs4all')]);
      return searches[name](nirs4all);
    }, name);
    searches.same(found, await searches[name](nirs4all), 1e-12);
  }
});

test('Chromium trains, saves and reloads five recipes with the values of Node', { skip }, async (t) => {
  const { context, packages: { methods, dagMl, io } } = await start(t);
  for (const name of Object.keys(recipes)) await t.test(name, async () => {
    const node = await recipes[name].train({ methods, dagMl, io }, nirs4all);
    assert.equal(node.predictions.values.length, 6);
    let page = await context.newPage();
    await page.goto(origin);
    const trained = await page.evaluate(trainInPage, name);
    await page.close();
    page = await context.newPage();
    await page.goto(origin);
    const reloaded = await page.evaluate(reloadInPage, name);
    await page.close();
    for (const block of [trained, reloaded, await recipes[name].reload(node.saved, { methods, dagMl, io }, nirs4all)]) {
      assert.deepEqual(block.sample_ids, node.predictions.sample_ids);
      assert.deepEqual(block.values, node.predictions.values);
      assert.deepEqual(block.probabilities, node.predictions.probabilities);
    }
  });
});
