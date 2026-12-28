function metrics = conformal_metrics(prediction, y_true, varargin)
%CONFORMAL_METRICS Coverage and width of the intervals of nirs4all.predict_calibrated on rows with known targets.
%   Options: sample_ids, the names of the rows of YTRUE when they are not in PREDICTION; unit_ids and groups.
o = nirs4all.internal.options(struct('sample_ids', {{}}, 'unit_ids', {{}}, 'groups', []), varargin);
if ~isfield(prediction, 'calibration'), error('nirs4all:Argument', 'This prediction has no calibration: use the result of nirs4all.predict_calibrated'); end
applied = nirs4all.apply_calibration(prediction.calibration, prediction.y_pred, prediction.sample_ids, 'given_ids', o.sample_ids, ...
    'y_true', y_true, 'unit_ids', o.unit_ids, 'groups', o.groups, 'row_identity', prediction.row_identity);
metrics = cellfun(@(result) rmfield(result, 'cells'), nirs4all.internal.cells(applied.results), 'UniformOutput', false);
end
