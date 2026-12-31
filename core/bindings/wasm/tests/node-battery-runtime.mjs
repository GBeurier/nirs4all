// The installed Methods, IO and DAG-ML WASM peers, loaded once.
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const peer = (variable, name) => import(process.env[variable] ? pathToFileURL(process.env[variable]).href : name);

export async function batteryRuntime() {
  const [methods, io, dag_ml] = await Promise.all([peer('NIRS4ALL_METHODS_JS', '@nirs4all/methods'),
    peer('NIRS4ALL_IO_JS', '@nirs4all/io-wasm/public-dataset'), import('dag-ml-wasm')]);
  dag_ml.initSync({ module: readFileSync(new URL(import.meta.resolve('dag-ml-wasm/dag_ml_wasm_bg.wasm'))) });
  await methods.loadModule();
  return { methods, io, dag_ml };
}
