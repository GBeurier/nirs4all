function [text, o] = calibrationOptions(extra, given)
%CALIBRATIONOPTIONS JSON text of the options of a calibration.
known = struct('coverages', 0.9, 'multi_target_policy', 'marginal', 'small_sample_policy', 'error', 'unit', '', ...
    'group_by', {{}}, 'training_unit_ids', [], 'training_ids', []);
for name = fieldnames(extra).', known.(name{1}) = extra.(name{1}); end
o = nirs4all.internal.options(known, given);
classes = ''; if isfield(o, 'classes'), classes = nirs4all.internal.optional(o.classes, @nirs4all.internal.list); end
text = nirs4all.internal.object('coverages', nirs4all.internal.list(o.coverages), 'multi_target_policy', jsonencode(o.multi_target_policy), ...
    'small_sample_policy', jsonencode(o.small_sample_policy), 'unit', nirs4all.internal.optional(o.unit, @jsonencode), 'group_by', nirs4all.internal.list(o.group_by), ...
    'training_unit_ids', trained(o.training_unit_ids), 'training_ids', trained(o.training_ids), 'classes', classes);
end

% [] says nothing, and an empty cell says that no row trained the model.
function text = trained(names)
text = ''; if ~isnumeric(names) || ~isempty(names), text = nirs4all.internal.list(names); end
end
