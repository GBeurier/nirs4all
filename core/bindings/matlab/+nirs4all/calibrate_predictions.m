function calibration = calibrate_predictions(y_true, y_pred, sample_ids, varargin)
%CALIBRATE_PREDICTIONS Intervals or class sets from the predictions of any model on held-out rows.
%   Options: those of nirs4all.calibrate (coverages, unit, group_by, multi_target_policy, small_sample_policy,
%   training_unit_ids); classes, all the classes of the model, when YPRED has their probabilities; unit_ids,
%   the unit of each row; row_identity, as in apply_calibration; groups, a struct with a column for each name of group_by; origin_ids and augmented,
%   for rows that are copies; training_ids, the rows that trained the model; and model and archive, a .n4a
%   file and a new one that also gets the calibration. An empty cell for training_ids or training_unit_ids says that
%   none of these rows trained the model; without them, a warning says that nobody checked.
extra = struct('classes', {{}}, 'unit_ids', {{}}, 'groups', [], 'origin_ids', {{}}, 'augmented', [], 'row_identity', '', 'model', '', 'archive', '');
[text, o] = nirs4all.internal.calibrationOptions(extra, varargin);
rows = nirs4all.internal.predictedRows(y_pred, sample_ids, y_true, o);
calibration = nirs4all.internal.warn(nirs4all.internal.call('calibrate_predictions', struct('archive', nirs4all.internal.fullPath(o.model), 'destination', nirs4all.internal.fullPath(o.archive)), ...
    nirs4all.internal.object('rows', rows, 'options', text)));
end
