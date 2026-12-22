function [result, nativeJson] = conformalMetrics(model, prediction, y, sampleIds, varargin)
%CONFORMALMETRICS Evaluate identity-aligned truth using the native policy.
p = inputParser(); addParameter(p, 'cli', ''); parse(p, varargin{:});
cli = p.Results.cli;
if isempty(cli) && isfield(model,'cli'), cli = model.cli; end
record = ['{"calibration_json":' jsonencode(model.native_json) ',"prediction_json":' jsonencode(prediction.native_json) ...
    ',"truth":{"sample_ids":' nirs4all.sampleIdsJSON(sampleIds) ',"values":' nirs4all.truthJSON(y, sampleIds) '}}'];
[result, nativeJson] = nirs4all.workflowCli(cli, 'conformal-metrics', record, struct());
end
