function metrics = conformal_metrics(prediction, y_true, varargin)
%CONFORMAL_METRICS Coverage and width of the intervals of nirs4all.predict_calibrated on rows with known targets.
%   Options: sample_ids, the names of the rows of YTRUE when they are not in PREDICTION; unit_ids and groups.
o = nirs4all.internal.options(struct('sample_ids', {{}}, 'unit_ids', {{}}, 'groups', []), varargin);
if ~isfield(prediction, 'calibration'), error('nirs4all:Argument', 'This prediction has no calibration: use the result of nirs4all.predict_calibrated'); end
o.given_ids = o.sample_ids; o.origin_ids = {}; o.y_true = y_true; o.row_identity = prediction.row_identity;
o.calibration_columns = prediction.calibration_columns;
if isfield(prediction, 'target_names') && ~prediction.unnamed_targets, o.target_names = prediction.target_names; end
applied = nirs4all.internal.applyCalibration(prediction.calibration, prediction.y_pred, prediction.sample_ids, o, 'metrics');
metrics = nirs4all.internal.cells(applied.results);
end
