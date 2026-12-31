function found = predict_calibrated(calibration, prediction, varargin)
%PREDICT_CALIBRATED Predictions with their intervals.
%   PREDICTION is the result of nirs4all.predict, or a matrix with the option sample_ids. Options: unit_ids and
%   groups. FOUND.intervals has one struct for each coverage and target: coverage, target (from 1), lower and upper.
o = nirs4all.internal.options(struct('sample_ids', {{}}, 'unit_ids', {{}}, 'groups', []), varargin);
if isstruct(prediction) && isfield(prediction, 'y_pred'), found = prediction; else, found = struct('y_pred', prediction, 'sample_ids', {{}}); end
if ~isfield(found, 'row_identity'), found.row_identity = ''; end
o.given_ids = o.sample_ids; o.origin_ids = {}; o.y_true = []; o.row_identity = found.row_identity;
if isfield(found, 'target_names') && ~found.unnamed_targets, o.target_names = found.target_names; end
applied = nirs4all.internal.applyCalibration(calibration, found.y_pred, found.sample_ids, o, 'intervals');
found.sample_ids = nirs4all.internal.cells(applied.sample_ids).';
found.row_identity = nirs4all.internal.member(applied.native_json, 'row_identity');
found.calibration_columns = nirs4all.internal.member(applied.native_json, 'calibration_columns');
found.calibration = nirs4all.internal.fromJSON(applied.calibration_json);
found.calibration.native_json = applied.calibration_json;
found.intervals = applied.intervals;
for i = 1:numel(found.intervals)
    found.intervals(i).target = found.intervals(i).target + 1;
    found.intervals(i).lower = numbers(found.intervals(i).lower);
    found.intervals(i).upper = numbers(found.intervals(i).upper);
end
end

function values = numbers(values)
if iscell(values), values = cellfun(@number, values); end
values = values(:);
end

function value = number(value)
if ischar(value), value = str2double(strrep(value, 'Infinity', 'Inf')); end
end
