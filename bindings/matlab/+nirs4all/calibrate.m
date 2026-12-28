function calibration = calibrate(model, data, varargin)
%CALIBRATE Intervals or class sets for the predictions of a model.
%   MODEL is a run, a session, a transfer, a .n4a file or a function handle.
%   Core selects the partition before calling the function. Rows without names have numbers
%   within this dataset. Scans of the same sample contribute one calibration score.
%   The function takes X and optionally info (sample_ids, numbered_rows, groups and metadata).
%   It gives a column per target or a struct with values (probabilities) and classes. DATA has targets, and the model never saw it.
%   Options: coverages (0.9), unit (the metadata column of the independent units, by default
%   the repetition of DATA), group_by (columns with their own
%   calibration), multi_target_policy ('marginal' or 'joint_max'), small_sample_policy ('error' or 'unbounded'),
%   training_ids (names of training samples), training_unit_ids, partition (one partition of DATA), and archive, a new .n4a file with the model and its
%   calibration, when MODEL is a file.
%   nirs4all.predict_calibrated and nirs4all.apply_calibration use the result.
o = nirs4all.internal.options(struct('coverages', 0.9, 'unit', '', 'group_by', {{}}, 'multi_target_policy', 'marginal', 'small_sample_policy', ...
    'error', 'training_ids', [], 'training_unit_ids', [], 'partition', '', 'archive', ''), varargin);
text = nirs4all.internal.calibrationOptions('coverages', o.coverages, 'unit', o.unit, 'group_by', o.group_by, 'multi_target_policy', ...
    o.multi_target_policy, 'small_sample_policy', o.small_sample_policy, 'training_ids', o.training_ids, 'training_unit_ids', o.training_unit_ids);
if isempty(o.archive) && ~isa(model, 'function_handle'), model = nirs4all.internal.asModel(model); end
data = nirs4all.internal.asDataset(data);
calibration = nirs4all.internal.onDataset('calibrate', model, data, o.partition, {'options', text, 'repetition', data.beside.repetition}, o.archive);
end
