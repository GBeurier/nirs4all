function calibration = calibratePredictions(yTrue, yPred, sampleIds, varargin)
%CALIBRATEPREDICTIONS Intervals or class sets from the predictions of any model on held-out rows.
%   Options: those of nirs4all.calibrate (coverages, unit, groupBy, multiTargetPolicy, smallSamplePolicy,
%   trainingUnitIds); classes, all the classes of the model, when YPRED has their probabilities; unitIds,
%   the unit of each row; groups, a struct with a column for each name of groupBy; originIds and augmented,
%   for rows that are copies; trainingIds, the rows that trained the model; and model and archive, a .n4a
%   file and a new one that also gets the calibration. An empty cell for trainingIds or trainingUnitIds says that
%   none of these rows trained the model; without them, a warning says that nobody checked.
o = nirs4all.internal.options(struct('coverages', 0.9, 'multiTargetPolicy', 'marginal', 'smallSamplePolicy', 'error', 'unit', '', ...
    'unitIds', {{}}, 'groupBy', {{}}, 'groups', [], 'classes', {{}}, 'originIds', {{}}, 'augmented', [], ...
    'trainingIds', [], 'trainingUnitIds', [], 'model', '', 'archive', ''), varargin);
if isempty(o.groupBy) && ~isempty(o.groups), [~, o.groupBy] = nirs4all.internal.metadataText(o.groups); end
text = nirs4all.internal.calibrationOptions('coverages', o.coverages, 'multiTargetPolicy', o.multiTargetPolicy, 'smallSamplePolicy', ...
    o.smallSamplePolicy, 'unit', o.unit, 'groupBy', o.groupBy, 'trainingUnitIds', o.trainingUnitIds, ...
    'trainingIds', o.trainingIds, 'classes', o.classes);
rows = nirs4all.internal.predictedRows(yPred, sampleIds, yTrue, ~isempty(o.classes), o);
calibration = nirs4all.internal.warn(nirs4all.internal.call('conformal-predictions', struct('archive', nirs4all.internal.fullPath(o.model), 'destination', nirs4all.internal.fullPath(o.archive)), ...
    nirs4all.internal.object('rows', rows, 'options', text)));
end
