function calibration = calibrate_predictions(y_true, y_pred, sample_ids, varargin)
%CALIBRATE_PREDICTIONS Intervals or class sets from the predictions of any model on held-out rows.
%   Options: those of nirs4all.calibrate (coverages, unit, group_by, multi_target_policy, small_sample_policy,
%   training_unit_ids); classes, all the classes of the model, when YPRED has their probabilities; unit_ids,
%   the unit of each row; groups, a struct with a column for each name of group_by; origin_ids and augmented,
%   for rows that are copies; training_ids, the rows that trained the model; and model and archive, a .n4a
%   file and a new one that also gets the calibration. An empty cell for training_ids or training_unit_ids says that
%   none of these rows trained the model; without them, a warning says that nobody checked.
o = nirs4all.internal.options(struct('coverages', 0.9, 'multi_target_policy', 'marginal', 'small_sample_policy', 'error', 'unit', '', ...
    'unit_ids', {{}}, 'group_by', {{}}, 'groups', [], 'classes', {{}}, 'origin_ids', {{}}, 'augmented', [], ...
    'training_ids', [], 'training_unit_ids', [], 'model', '', 'archive', ''), varargin);
if isempty(o.group_by) && ~isempty(o.groups), [~, o.group_by] = nirs4all.internal.metadataText(o.groups); end
text = nirs4all.internal.calibrationOptions('coverages', o.coverages, 'multi_target_policy', o.multi_target_policy, 'small_sample_policy', ...
    o.small_sample_policy, 'unit', o.unit, 'group_by', o.group_by, 'training_unit_ids', o.training_unit_ids, ...
    'training_ids', o.training_ids, 'classes', o.classes);
rows = nirs4all.internal.predictedRows(y_pred, sample_ids, y_true, ~isempty(o.classes), o);
calibration = nirs4all.internal.warn(nirs4all.internal.call('calibrate_predictions', struct('archive', nirs4all.internal.fullPath(o.model), 'destination', nirs4all.internal.fullPath(o.archive)), ...
    nirs4all.internal.object('rows', rows, 'options', text)));
end
