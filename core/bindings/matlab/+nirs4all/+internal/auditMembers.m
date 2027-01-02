function [pairs, flags] = auditMembers(calibration, slice_by, training_ids, flags)
%AUDITMEMBERS The members of a robustness request that say how the errors are read. FLAGS are the options of the command.
plan = ''; calibrated = ''; seen = '';
if isstruct(calibration) && isfield(calibration, 'data')
    selector = ''; rest = rmfield(calibration, 'data');
    if isfield(rest, 'selector'), selector = nirs4all.internal.toJSON(rest.selector); rest = rmfield(rest, 'selector'); end
    given = [fieldnames(rest) struct2cell(rest)].';
    [data, flags] = nirs4all.internal.sent(calibration.data, flags);
    plan = nirs4all.internal.object('dataset', data, 'selector', selector, 'options', nirs4all.internal.calibrationOptions(struct('classes', {{}}), given));
elseif ~isempty(calibration)
    calibrated = nirs4all.internal.untouched(calibration);
end
if ~isnumeric(training_ids) || ~isempty(training_ids), seen = nirs4all.internal.list(training_ids); end
pairs = {'slice_by', nirs4all.internal.list(slice_by), 'training_ids', seen, 'calibration', plan, 'calibrated', calibrated};
end
