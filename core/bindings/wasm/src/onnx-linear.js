import { write, inspect, predict } from './onnx.js';

export const write_onnx_linear = (graph, axes) => write('write_onnx_linear', graph, axes);
export const inspect_onnx_linear = archive => inspect('inspect_onnx_linear', archive);
export const predict_onnx_linear = (archive, input, options = {}) => predict('prepare_onnx_linear', archive, input, options);
