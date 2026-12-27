function calibration = calibrate(model, data, varargin)
%CALIBRATE Intervals or class sets for the predictions of a model.
%   MODEL is the result of nirs4all.run or the path of its .n4a file. DATA has targets, and the model never saw it.
%   Options: coverages (0.9), unit (the metadata column of the independent units, by default
%   the repetition of DATA), groupBy (columns with their own
%   calibration), multiTargetPolicy ('marginal' or 'joint_max'), smallSamplePolicy ('error' or 'unbounded'),
%   trainingUnitIds, partition (one partition of DATA), and archive, a new .n4a file with the model and its
%   calibration, when MODEL is a file.
%   nirs4all.predictCalibrated and nirs4all.applyCalibration use the result.
o = nirs4all.internal.options(struct('coverages', 0.9, 'unit', '', 'groupBy', {{}}, 'multiTargetPolicy', 'marginal', 'smallSamplePolicy', ...
    'error', 'trainingUnitIds', [], 'partition', '', 'archive', ''), varargin);
text = nirs4all.internal.calibrationOptions('coverages', o.coverages, 'unit', o.unit, 'groupBy', o.groupBy, 'multiTargetPolicy', ...
    o.multiTargetPolicy, 'smallSamplePolicy', o.smallSamplePolicy, 'trainingUnitIds', o.trainingUnitIds);
if isempty(o.archive), model = nirs4all.internal.asModel(model); end
data = nirs4all.internal.asDataset(data);
calibration = nirs4all.internal.onDataset('conformal-pipeline', model, data, o.partition, {'options', text, 'repetition', data.beside.repetition}, o.archive);
end
