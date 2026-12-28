function found = predict_calibrated(calibration, prediction, varargin)
%PREDICT_CALIBRATED Predictions with their intervals.
%   PREDICTION is the result of nirs4all.predict, or a matrix with the option sample_ids. Options: unit_ids and
%   groups. FOUND.intervals has one struct for each coverage and target: coverage, target (from 1), lower and upper.
o = nirs4all.internal.options(struct('sample_ids', {{}}, 'unit_ids', {{}}, 'groups', []), varargin);
if isstruct(prediction), found = prediction; else, found = struct('y_pred', prediction, 'sample_ids', {{}}); end
if ~isfield(found, 'row_identity'), found.row_identity = ''; end
applied = nirs4all.apply_calibration(calibration, found.y_pred, found.sample_ids, 'given_ids', o.sample_ids, 'unit_ids', o.unit_ids, 'groups', o.groups, 'row_identity', found.row_identity);
if isfield(applied, 'classes') && ~isempty(applied.classes)
    error('nirs4all:Argument', 'This calibration gives sets of classes: use nirs4all.apply_calibration');
end
found.sample_ids = nirs4all.internal.cells(applied.sample_ids).';
found.row_identity = nirs4all.internal.member(applied.native_json, 'row_identity');
found.intervals = struct('coverage', {}, 'target', {}, 'lower', {}, 'upper', {});
for result = nirs4all.internal.cells(applied.results)
    places = result{1}.columns; table = result{1}.cells; if iscell(table), table = cellfun(@(row) nirs4all.internal.cells(row), table(:), 'UniformOutput', false); end
    for k = 1:numel(places)
        if iscell(table), row = cellfun(@(one) one{k}, table, 'UniformOutput', false); else, row = num2cell(table(:, k)); end
        found.intervals(end+1) = struct('coverage', result{1}.coverage, 'target', places(k) + 1, ...
            'lower', cellfun(@(one) bound(one.lower, -Inf), row(:)), 'upper', cellfun(@(one) bound(one.upper, Inf), row(:)));
    end
end
found.calibration = calibration;
end

function value = bound(value, missing)
if isempty(value) || isnan(value), value = missing; end
end
