function applied = applyCalibration(calibration, yPred, sampleIds, varargin)
%APPLYCALIBRATION The intervals or the class sets of new predictions.
%   CALIBRATION is the untouched result of nirs4all.calibrate or nirs4all.calibratePredictions, or the path of a
%   .n4a file that holds one. Options: yTrue, to measure the coverage; unitIds, groups and originIds as in
%   nirs4all.calibratePredictions; rowIdentity, the row_identity of a prediction, which tells rows without
%   names from the calibration rows; givenIds, names supplied after the prediction. APPLIED.results has one entry for each coverage, with a cell for each row
%   and target.
o = nirs4all.internal.options(struct('yTrue', [], 'unitIds', {{}}, 'groups', [], 'originIds', {{}}, 'rowIdentity', '', 'givenIds', {{}}), varargin);
stored = nirs4all.internal.isPath(calibration); archive = ''; text = ''; classes = ~isnumeric(o.yTrue);
if stored, archive = nirs4all.internal.fullPath(calibration); else
    text = nirs4all.internal.untouched(calibration);
    if isfield(calibration, 'options') && isfield(calibration.options, 'classes'), classes = ~isempty(calibration.options.classes); end
end
given = '';
if isempty(sampleIds)
    if isempty(o.givenIds), error('nirs4all:Argument', 'Give sampleIds, the names of the new samples'); end
    sampleIds = o.givenIds;
elseif ~isempty(o.givenIds)
    given = nirs4all.internal.nameList(o.givenIds, 'sampleIds');
end
rows = nirs4all.internal.predictedRows(yPred, sampleIds, o.yTrue, classes, o);
applied = nirs4all.internal.call('conformal-predictions', struct('archive', archive), nirs4all.internal.object('rows', rows, 'given_ids', given, 'calibration', text));
end
