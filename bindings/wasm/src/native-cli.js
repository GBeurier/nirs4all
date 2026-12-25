import { exactJson } from './methods/browser-operations.mjs';

// Local CLI transport. Import Node modules only when a host invokes a command.
export async function invoke(operation, record, options, flags = {}) {
  if (typeof process === 'undefined' || !process.versions?.node) {
    throw new Error('Catalog-native CPU pipelines require a Node native CLI host');
  }
  const [{ mkdtemp, writeFile, readFile, rm }, { tmpdir }, path, { promisify }, { execFile }] = await Promise.all([
    import('node:fs/promises'), import('node:os'), import('node:path'), import('node:util'), import('node:child_process'),
  ]);
  const directory = await mkdtemp(path.join(tmpdir(), 'nirs4all-pipeline-'));
  try {
    const input = path.join(directory, 'input.json'), output = path.join(directory, 'output.json');
    const args = [operation, '--output', output];
    if (record !== undefined) {
      await writeFile(input, typeof record === 'string' ? record : exactJson(record), { flag: 'wx' });
      args.push('--input', input);
    }
    for (const [key, value] of Object.entries(flags)) if (value !== undefined) args.push('--' + key.replaceAll('_', '-'), String(value));
    const { stderr } = await promisify(execFile)(options.cli ?? process.env.NIRS4ALL_CORE_CLI ?? 'nirs4all-core-archive', args, { maxBuffer: 4 * 1024 * 1024 });
    if (stderr) console.warn(stderr.trim());
    return await readFile(output, 'utf8');
  } finally { await rm(directory, { recursive: true, force: true }); }
}
export function library(options) {
  const value = options.methodsLibrary ?? globalThis.process?.env?.N4M_LIBRARY_PATH ?? globalThis.process?.env?.N4M_LIB_PATH;
  if (!value) throw new TypeError('methodsLibrary or N4M_LIBRARY_PATH is required');
  return value;
}
