function applied = apply_calibration(calibration, y_pred, sample_ids, varargin)
%APPLY_CALIBRATION The intervals or the class sets of new predictions.
%   CALIBRATION is the untouched result of nirs4all.calibrate or nirs4all.calibrate_predictions, or the path of a
%   .n4a file that holds one. Options: y_true, to measure the coverage; unit_ids, groups and origin_ids as in
%   nirs4all.calibrate_predictions; row_identity, the row_identity of a prediction, which tells rows without
%   names from the calibration rows; given_ids, names supplied after the prediction. APPLIED.results has one entry for each coverage, with a cell for each row
%   and target.
o = nirs4all.internal.options(struct('y_true', [], 'unit_ids', {{}}, 'groups', [], 'origin_ids', {{}}, 'row_identity', '', 'given_ids', {{}}), varargin);
stored = nirs4all.internal.isPath(calibration); archive = ''; text = ''; classes = ~isnumeric(o.y_true);
if stored, archive = nirs4all.internal.fullPath(calibration); else
    text = nirs4all.internal.untouched(calibration);
    if isfield(calibration, 'options') && isfield(calibration.options, 'classes'), classes = ~isempty(calibration.options.classes); end
end
given = '';
if isempty(sample_ids)
    if isempty(o.given_ids), error('nirs4all:Argument', 'Give sample_ids, the names of the new samples'); end
    sample_ids = o.given_ids;
elseif ~isempty(o.given_ids)
    given = nirs4all.internal.nameList(o.given_ids, 'sample_ids');
end
rows = nirs4all.internal.predictedRows(y_pred, sample_ids, o.y_true, classes, o);
applied = nirs4all.internal.call('apply_calibration', struct('archive', archive), nirs4all.internal.object('rows', rows, 'given_ids', given, 'calibration', text));
end
