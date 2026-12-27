function metrics = conformalMetrics(prediction, yTrue, varargin)
%CONFORMALMETRICS Coverage and width of the intervals of nirs4all.predictCalibrated on rows with known targets.
%   Options: sampleIds, the names of the rows of YTRUE when they are not in PREDICTION; unitIds and groups.
o = nirs4all.internal.options(struct('sampleIds', {{}}, 'unitIds', {{}}, 'groups', []), varargin);
if ~isfield(prediction, 'calibration'), error('nirs4all:Argument', 'This prediction has no calibration: use the result of nirs4all.predictCalibrated'); end
applied = nirs4all.applyCalibration(prediction.calibration, prediction.y_pred, nirs4all.internal.namesOf(prediction, o.sampleIds), ...
    'yTrue', yTrue, 'unitIds', o.unitIds, 'groups', o.groups, 'rowIdentity', prediction.row_identity);
metrics = cellfun(@(result) rmfield(result, 'cells'), nirs4all.internal.cells(applied.results), 'UniformOutput', false);
end
