import { write, inspect, predict } from './onnx.js';

export const write_onnx_neural = (graph, axes) => write('write_onnx_neural', graph, axes);
export const inspect_onnx_neural = archive => inspect('inspect_onnx_neural', archive);
export const predict_onnx_neural = (archive, input, options = {}) => predict('prepare_onnx_neural', archive, input, options);
