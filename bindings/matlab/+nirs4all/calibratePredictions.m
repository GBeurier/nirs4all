function calibration = calibratePredictions(rows, options, varargin)
%CALIBRATEPREDICTIONS Intervals or class sets from held-out predictions of any model.
%   ROWS holds sample_ids, predictions, truth and, when needed, unit_ids, groups,
%   origin_ids and augmented. Repeated scans of one sample repeat its name. OPTIONS holds
%   coverages, multi_target_policy, small_sample_policy, unit, group_by, classes,
%   training_ids and training_unit_ids. Both are JSON text or values.
p = inputParser(); addParameter(p, 'cli', ''); parse(p, varargin{:});
record = ['{"rows":' nirs4all.datasetJSON(rows) ',"options":' nirs4all.datasetJSON(options) '}'];
[calibration, nativeJson] = nirs4all.workflowCli(p.Results.cli, 'conformal-predictions', record, struct());
messages = cellstr(calibration.warnings);
for k = 1:numel(messages)
    if ~isempty(messages{k}), warning('nirs4all:Calibration', '%s', messages{k}); end
end
calibration.native_json = nativeJson;
end
