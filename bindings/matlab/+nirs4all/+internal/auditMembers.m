function pairs = auditMembers(calibration, sliceBy, trainingIds)
%AUDITMEMBERS The members of a robustness request that say how the errors are read.
plan = ''; calibrated = ''; seen = '';
if isstruct(calibration) && isfield(calibration, 'data')
    partition = ''; rest = rmfield(calibration, 'data');
    if isfield(rest, 'partition'), partition = jsonencode(rest.partition); rest = rmfield(rest, 'partition'); end
    given = [fieldnames(rest) struct2cell(rest)].';
    data = nirs4all.internal.asDataset(calibration.data);
    plan = nirs4all.internal.object('dataset', data.record, 'repetition', data.beside.repetition, 'partition', partition, 'options', nirs4all.internal.calibrationOptions(given{:}));
elseif ~isempty(calibration)
    calibrated = nirs4all.internal.untouched(calibration);
end
if ~isnumeric(trainingIds) || ~isempty(trainingIds), seen = nirs4all.internal.list(trainingIds); end
pairs = {'slice_by', nirs4all.internal.list(sliceBy), 'training_ids', seen, 'calibration', plan, 'calibrated', calibrated};
end
