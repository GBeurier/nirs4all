// A fresh browser per Rust job. Only the installed modules and the shared
// qualification cases are served, with no network or workspace file access.
import fs from 'node:fs';
import { basename, dirname, extname, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';

const origin = 'https://exchange.test';
const core = process.cwd();
const roots = {
  core,
  methods: dirname(process.env.NIRS4ALL_METHODS_JS),
  dag: dirname(process.env.NIRS4ALL_DAG_JS),
};
const imports = {
  '@nirs4all/methods': '/methods/' + basename(process.env.NIRS4ALL_METHODS_JS),
  'dag-ml-wasm': '/dag/' + basename(process.env.NIRS4ALL_DAG_JS),
};

function serve(route) {
  const url = new URL(route.request().url());
  if (url.origin !== origin) return route.abort();
  if (url.pathname === '/') {
    const body = '<script type="importmap">' + JSON.stringify({ imports }) + '</script>';
    return route.fulfill({ content_type: 'text/html', body });
  }
  if (url.pathname === '/cases.mjs') {
    const body = fs.readFileSync(new URL('./n4a-exchange-cases.mjs', import.meta.url));
    return route.fulfill({ content_type: 'text/javascript', body });
  }
  const [, key, ...parts] = url.pathname.split('/');
  if (!Object.hasOwn(roots, key)) return route.abort();
  const path = resolve(roots[key], ...parts);
  if (!path.startsWith(roots[key] + sep)) return route.abort();
  const content_type = extname(path) === '.wasm' ? 'application/wasm' : 'text/javascript';
  return route.fulfill({ path, content_type });
}

export async function inChromium(job) {
  const { chromium } = await import(pathToFileURL(process.env.NIRS4ALL_PLAYWRIGHT));
  const inputs = new Set([job.archive, job.recipe, job.record, job.trainRecord, job.externalRecord]);
  for (const item of job.cases ?? []) inputs.add(item.record);
  const bytes = {};
  for (const path of inputs) if (path) bytes[path] = fs.readFileSync(path).toString('base64');

  const browser = await chromium.launch({ executablePath: process.env.NIRS4ALL_CHROMIUM });
  try {
    const page = await browser.newPage();
    await page.route('**/*', serve);
    await page.goto(origin);
    const { archive, result } = await page.evaluate(async ({ job, bytes }) => {
      const { exchange } = await import('/cases.mjs');
      const actions = await import('/core/src/index.js');
      const { load_archive_v2_native } = await import('/core/src/archive-v2.js');
      const methods = await actions.load_methods_wasm();
      let archive;
      const result = await exchange(job, {
        methods, actions, load_archive_v2_native,
        read: path => Uint8Array.fromBase64(bytes[path]),
        writeArchive: data => { archive = data.toBase64(); },
      });
      return { result, archive };
    }, { job, bytes });
    if (job.archiveOut) fs.writeFileSync(job.archiveOut, Buffer.from(archive, 'base64'));
    return result;
  } finally {
    await browser.close();
  }
}
