// The metrics that a program gives as functions stay in this program. Core runs the operators of
// JavaScript in another Node.js, which asks here. A message is a JSON line, then the numbers of the
// predicted and of the measured values.
import { call_metric, yours } from './host.js';

/** The variable that gives the address of this program to the one that Core starts. */
export const ADDRESS = 'NIRS4ALL_JAVASCRIPT_CALLER';

async function everything(socket) {
  const parts = [];
  // The end of a loop closes the socket on Node.js 22, before the answer leaves.
  for await (const part of socket.iterator({ destroyOnReturn: false })) parts.push(part);
  return Buffer.concat(parts);
}

async function answered(bytes) {
  const line = bytes.indexOf('\n'), call = JSON.parse(bytes.subarray(0, line));
  const values = new Float64Array(new Uint8Array(bytes.subarray(line + 1)).buffer), half = values.length / 2;
  return call_metric(call, yours[call.operator], values.subarray(0, half), values.subarray(half));
}

/** Answer the calls until `close()`. `folder` is the temporary folder of this command. */
export async function answerCalls(folder) {
  const [{ createServer }, { join, basename }] = await Promise.all([import('node:net'), import('node:path')]);
  const address = process.platform === 'win32' ? `\\\\.\\pipe\\${basename(folder)}` : join(folder, 'caller');
  const server = createServer({ allowHalfOpen: true }, async (socket) => {
    socket.on('error', () => {}); // The run ended meanwhile.
    const answer = await everything(socket).then(answered).then((fields) => ({ fields }), (error) => ({ error: String(error?.message ?? error) }));
    socket.end(JSON.stringify(answer));
  });
  await new Promise((resolve, reject) => { server.once('error', reject).listen(address, resolve); });
  return { address, close: () => server.close() };
}

/** Ask the program at `address` about one of its metrics. */
export async function askCaller(address, call, predicted, measured) {
  const { connect } = await import('node:net');
  const socket = connect({ path: address, allowHalfOpen: true }), found = everything(socket);
  socket.end(Buffer.concat([Buffer.from(`${JSON.stringify(call)}\n`), ...[predicted, measured].filter(Boolean)]));
  const { fields, error } = JSON.parse(await found);
  if (error !== undefined) throw new Error(error);
  return fields;
}
