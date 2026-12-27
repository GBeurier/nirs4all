// The ragged multimodal workflow in Node.js: fit, or read the models of each language and train them again.
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const { command, nativeJSON } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href);
const text = (name) => readFileSync(name, 'utf8'), read = (name) => JSON.parse(text(name)), action = process.env.NIRS4ALL_RAGGED_ACTION;
const ask = async (name, runId, members) => nativeJSON(await command(name, { methodsLibrary: process.env.N4M_LIBRARY_PATH, runId },
  `{${Object.entries(members).map(([key, value]) => `"${key}":${value}`).join(',')}}`));
const write = (name, value) => writeFileSync(name, value, { flag: 'wx' });
const fit = (data, pipeline, runId) => ask('native-multimodal-run', runId, { dataset: text(data), pipeline: text(pipeline), source_policies: text('policies.json') });
const predict = (model, data, runId) => ask('native-multimodal-predict', runId, { model: text(model), dataset: text(data) });

if (action === 'fit') write('node.json', await fit('train.json', 'pipeline.json', 'run:node'));
else if (action === 'reopen') {
  for (const producer of ['python', 'r', 'octave', 'node']) {
    const model = `selected-${producer}.json`;
    write(`node-from-${producer}-original.json`, await predict(model, 'predict.json', `run:node:${producer}:original`));
    write(`node-from-${producer}-fresh.json`, await predict(model, 'predict-fresh.json', `run:node:${producer}:fresh`));
    write(`retrained-node-from-${producer}.json`, await ask('native-multimodal-retrain', `run:retrain:node:from:${producer}`, { model: text(model), dataset: text('train.json') }));
  }
  for (const name of read('scope-cases.json')) {
    write(`scope-node-${name}.json`, await fit(`scope-${name}.json`, 'scope-pipeline.json', `run:scope:node:${name}`));
    if (name === 'target_refit') write('refit-node.json', await predict('scope-node-target_refit.json', 'predict-fresh.json', 'run:node:refit:fresh'));
  }
  for (const name of read('scope-refusals.json')) {
    const refusal = await fit(`scope-${name}.json`, 'scope-pipeline.json', `run:scope:node:${name}`).then(() => assert.fail(`Accepted invalid origin for ${name}`), (error) => error.message);
    write(`scope-node-${name}.txt`, refusal);
  }
} else throw new Error(`Unknown NIRS4ALL_RAGGED_ACTION: ${JSON.stringify(action)} (expected "fit" or "reopen")`);
