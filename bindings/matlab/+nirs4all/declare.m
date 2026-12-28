function data = declare(data, settings)
%DECLARE Set repetition, aggregate, groups, independent_unit_ids, identity, task_type, signal_type or header_unit.
%   data = nirs4all.declare(data, struct('repetition', 'leaf', 'signal_type', 'absorbance', 'src', 1))
options = settings;
if isfield(options, 'src'), options.src = options.src - 1; end
data = nirs4all.internal.datasetEdit(data, 'declare', options);
end
