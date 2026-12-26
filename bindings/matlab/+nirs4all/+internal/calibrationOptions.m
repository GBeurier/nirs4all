function text = calibrationOptions(varargin)
%CALIBRATIONOPTIONS JSON text of the options of a calibration.
o = nirs4all.internal.options(struct('coverages', 0.9, 'multiTargetPolicy', 'marginal', 'smallSamplePolicy', 'error', 'unit', '', ...
    'groupBy', {{}}, 'trainingUnitIds', {{}}, 'trainingIds', [], 'classes', {{}}), varargin);
names = {}; if ~isempty(o.trainingUnitIds), names = nirs4all.internal.list(o.trainingUnitIds); end
seen = ''; if ~isnumeric(o.trainingIds) || ~isempty(o.trainingIds), seen = nirs4all.internal.list(o.trainingIds); end
text = nirs4all.internal.object('coverages', nirs4all.internal.list(o.coverages), 'multi_target_policy', jsonencode(o.multiTargetPolicy), ...
    'small_sample_policy', jsonencode(o.smallSamplePolicy), 'unit', nirs4all.internal.optional(o.unit, @jsonencode), 'group_by', nirs4all.internal.list(o.groupBy), ...
    'training_unit_ids', char(names), 'training_ids', seen, 'classes', nirs4all.internal.optional(o.classes, @nirs4all.internal.list));
end
