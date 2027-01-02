function metrics = conformal_metrics(prediction, measured)
%CONFORMAL_METRICS Coverage and width of the intervals of nirs4all.predict_calibrated against measured values.
%   MEASURED is as in Predictions.with_measured. Without it, PREDICTION has its own. METRICS is a cell array with
%   one struct for each coverage: coverage, columns, unit_coverage, row_metrics and groups.
%
%   Example:
%     metrics = nirs4all.conformal_metrics(nirs4all.predict_calibrated(calibration, found), y);
%     metrics{1}.unit_coverage
if nargin < 2, measured = []; end
if ~isa(prediction, 'nirs4all.internal.Predictions') || isempty(prediction.calibration)
    error('nirs4all:Argument', 'These predictions have no calibration: use the result of nirs4all.predict_calibrated');
end
if ~isempty(measured), prediction = prediction.with_measured(measured); end
text = prediction.calibration; known = struct('unit', '', 'group_by', {{}}, 'classes', {{}}); metadata = prediction.metadata;
if text(1) == '{'
    calibration = struct('native_json', text); options = nirs4all.internal.decode(nirs4all.internal.member(text, 'options'));
    for name = {'group_by', 'classes'}, known.(name{1}) = nirs4all.internal.cells(options.(name{1})); end
    if ~isfield(options, 'unit_is_sample') || ~options.unit_is_sample, known.unit = options.unit; end
else, calibration = jsondecode(text); end
ids = prediction.sample_ids; o = struct('unit_ids', {{}}, 'origin_ids', {{}}, 'given_ids', {{}}, 'groups', []);
if ~isempty(known.unit), o.unit_ids = metadata.(known.unit); end
for name = known.group_by, o.groups.(name{1}) = metadata.(name{1}); end
% nirs4all.predict_calibrated compared these names with those of the calibration already.
o.row_identity = nirs4all.internal.object('numbered_rows', nirs4all.internal.list(unique(ids)));
values = prediction.predicted; o.y_true = prediction.measured;
if ~isempty(known.classes), values = prediction.probabilities; o.target_names = prediction.classes;
elseif numel(prediction.targets) > 1, o.target_names = cellfun(@(one) one.name, prediction.targets, 'UniformOutput', false); end
applied = nirs4all.internal.applyCalibration(calibration, values, ids, o, 'metrics');
metrics = nirs4all.internal.cells(applied.results);
end
