function scoring = scoring_targets(prediction, values, validity_mask)
%SCORING_TARGETS The classes of new measured values, for a score of a prediction whose model cuts its target.
%   PREDICTION is the answer of nirs4all.predict and VALUES has one row for each predicted row, with NaN for a
%   missing value. false in VALIDITYMASK leaves a value out. SCORING has values, with NaN for a value left out,
%   validity_mask and task_type. It is empty when no step of the model cuts the target.
[values, names] = columns(values);
flags = ''; masks = '';
if nargin >= 3
    [mask, masks] = columns(validity_mask);
    flags = nirs4all.internal.matrixJSON(double(mask));
end
answer = nirs4all.internal.call('scoring_targets', struct(), nirs4all.internal.object('prediction', prediction.native_json, ...
    'values', nirs4all.internal.matrixJSON(values), 'target_names', names, 'validity_mask', flags, 'mask_names', masks));
scoring = answer.scoring; if isempty(scoring), scoring = []; return; end
scoring.values = reshape(scoring.values, size(values)); scoring.validity_mask = logical(reshape(scoring.validity_mask, size(values)));
end

function [values, names] = columns(values)
names = '';
if isa(values, 'table'), values = table2struct(values, 'ToScalar', true); end
if isstruct(values)
    names = nirs4all.internal.list(fieldnames(values));
    values = cell2mat(struct2cell(values).');
end
end
