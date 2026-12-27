function calibration = calibrate(model, data, varargin)
%CALIBRATE Intervals or class sets for the predictions of a model.
%   MODEL is a run, a session, a transfer, a .n4a file or a function handle.
%   Core selects the partition before calling the function. Rows without names have numbers
%   within this dataset. Scans of the same sample contribute one calibration score.
%   The function takes X and optionally info (sampleIds, numberedRows, groups and metadata).
%   It gives a column per target or a struct with values (probabilities) and classes. DATA has targets, and the model never saw it.
%   Options: coverages (0.9), unit (the metadata column of the independent units, by default
%   the repetition of DATA), groupBy (columns with their own
%   calibration), multiTargetPolicy ('marginal' or 'joint_max'), smallSamplePolicy ('error' or 'unbounded'),
%   trainingIds (names of training samples), trainingUnitIds, partition (one partition of DATA), and archive, a new .n4a file with the model and its
%   calibration, when MODEL is a file.
%   nirs4all.predictCalibrated and nirs4all.applyCalibration use the result.
o = nirs4all.internal.options(struct('coverages', 0.9, 'unit', '', 'groupBy', {{}}, 'multiTargetPolicy', 'marginal', 'smallSamplePolicy', ...
    'error', 'trainingIds', [], 'trainingUnitIds', [], 'partition', '', 'archive', ''), varargin);
text = nirs4all.internal.calibrationOptions('coverages', o.coverages, 'unit', o.unit, 'groupBy', o.groupBy, 'multiTargetPolicy', ...
    o.multiTargetPolicy, 'smallSamplePolicy', o.smallSamplePolicy, 'trainingIds', o.trainingIds, 'trainingUnitIds', o.trainingUnitIds);
if isempty(o.archive) && ~isa(model, 'function_handle'), model = nirs4all.internal.asModel(model); end
data = nirs4all.internal.asDataset(data);
calibration = nirs4all.internal.onDataset('conformal-pipeline', model, data, o.partition, {'options', text, 'repetition', data.beside.repetition}, o.archive);
end
