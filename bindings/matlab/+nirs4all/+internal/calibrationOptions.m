function text = calibrationOptions(varargin)
%CALIBRATIONOPTIONS JSON text of the options of a calibration.
o = nirs4all.internal.options(struct('coverages', 0.9, 'multiTargetPolicy', 'marginal', 'smallSamplePolicy', 'error', 'unit', '', ...
    'groupBy', {{}}, 'trainingUnitIds', [], 'trainingIds', [], 'classes', {{}}), varargin);
text = nirs4all.internal.object('coverages', nirs4all.internal.list(o.coverages), 'multi_target_policy', jsonencode(o.multiTargetPolicy), ...
    'small_sample_policy', jsonencode(o.smallSamplePolicy), 'unit', nirs4all.internal.optional(o.unit, @jsonencode), 'group_by', nirs4all.internal.list(o.groupBy), ...
    'training_unit_ids', trained(o.trainingUnitIds), 'training_ids', trained(o.trainingIds), 'classes', nirs4all.internal.optional(o.classes, @nirs4all.internal.list));
end

% [] says nothing, and an empty cell says that no row trained the model.
function text = trained(names)
text = ''; if ~isnumeric(names) || ~isempty(names), text = nirs4all.internal.list(names); end
end
