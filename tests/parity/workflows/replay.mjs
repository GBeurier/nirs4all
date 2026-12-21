// Node parity adapter for the ragged multimodal workflow: fit, or cold reopen with explicit retraining.
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const specifier = process.env.NIRS4ALL_RAGGED_NODE;
const modulePath = specifier
  ? pathToFileURL(specifier).href
  : '../../../bindings/wasm/src/native-multimodal.js';
const { NativeMultimodal, runMultimodal } = await import(modulePath);

if (!process.env.NIRS4ALL_IO_JS) throw new Error('NIRS4ALL_IO_JS is required');
const io = await import(process.env.NIRS4ALL_IO_JS);

const readJson = name => JSON.parse(readFileSync(name, 'utf8'));
const action = process.env.NIRS4ALL_RAGGED_ACTION;

if (action === 'fit') {
  const data = readJson('train.json');
  const policies = readJson('policies.json');
  const fit = pipeline => runMultimodal(data, pipeline, policies, { io, runId: 'run:node' });
  await assert.rejects(fit('[]'), /pipeline JSON object/);
  await assert.rejects(fit('{},"dataset":{}'), SyntaxError);
  const model = await fit(readFileSync('pipeline.json', 'utf8'));
  await model.export(resolve('node.json'));
} else if (action === 'reopen') {
  const datasets = [['original', readJson('predict.json')], ['fresh', readJson('predict-fresh.json')]];
  const models = new Map();
  for (const producer of ['python', 'r', 'octave', 'node']) {
    const model = await NativeMultimodal.load(readFileSync(`selected-${producer}.json`, 'utf8'));
    models.set(producer, model);
    for (const [label, data] of datasets) {
      const result = await model.predict(data, { io, runId: `run:node:${producer}:${label}` });
      writeFileSync(`node-from-${producer}-${label}.json`, JSON.stringify(result), { flag: 'wx' });
    }
  }
  const training = readJson('train.json');
  for (const [producer, model] of models) {
    const retrained = await model.retrain(training, { io, runId: `run:retrain:node:from:${producer}` });
    await retrained.export(resolve(`retrained-node-from-${producer}.json`));
  }
  for (const name of readJson('scope-cases.json')) {
    const model = await runMultimodal(readJson(`scope-${name}.json`),
      readFileSync('scope-pipeline.json', 'utf8'), readJson('policies.json'),
      { io, runId: `run:scope:node:${name}` });
    await model.export(resolve(`scope-node-${name}.json`));
    if (name === 'target_refit') {
      const restored = await NativeMultimodal.load(readFileSync('scope-node-target_refit.json', 'utf8'));
      const result = await restored.predict(readJson('predict-fresh.json'), { io, runId: 'run:node:refit:fresh' });
      writeFileSync('refit-node.json', JSON.stringify(result), { flag: 'wx' });
    }
  }
  for (const name of readJson('scope-refusals.json')) {
    try {
      await runMultimodal(readJson(`scope-${name}.json`),
        readFileSync('scope-pipeline.json', 'utf8'), readJson('policies.json'),
        { io, runId: `run:scope:node:${name}` });
    } catch (error) {
      writeFileSync(`scope-node-${name}.txt`, error.message, { flag: 'wx' });
      continue;
    }
    assert.fail(`Accepted invalid origin for ${name}`);
  }
} else {
  throw new Error(`Unknown NIRS4ALL_RAGGED_ACTION: ${JSON.stringify(action)} (expected "fit" or "reopen")`);
}
