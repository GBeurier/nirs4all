// The portable recipe on Core compiled to WebAssembly.
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const { command, native_json, use_wasm } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href);
const definition = await command('recipe-read', { input: process.argv[2] ?? 'recipe.json' });
const dataset = JSON.parse(fs.readFileSync(fs.existsSync('record.json') ? 'record.json' : 'dataset.json', 'utf8'));
use_wasm({ methods: await import(pathToFileURL(process.env.NIRS4ALL_METHODS_JS).href) });
const { profile } = await command('portable-pipeline-plan', {}, { schema_version: 1, definition });
fs.writeFileSync('js.json', native_json(await command('portable-pipeline-run', {}, { schema_version: 1, definition, profile, dataset })));
