function data = declare(data, settings)
%DECLARE Set repetition, aggregate, groups, independent_unit_ids, identity, task_type, signal_type or header_unit.
%   data = nirs4all.declare(data, struct('repetition', 'leaf', 'signal_type', 'absorbance', 'src', 1))
fields = {}; lists = {}; [names, values] = nirs4all.internal.named(settings, 'settings');
for i = 1:numel(names)
    value = values{i}; if strcmp(names{i}, 'src'), value = value - 1; end
    if strcmp(names{i}, 'groups') && ~isempty(value) && ~nirs4all.internal.isPath(value), lists = {'groups', value};
    elseif isempty(value), fields = [fields {names{i}, 'null'}]; %#ok<AGROW>
    else, fields = [fields {names{i}, nirs4all.internal.toJSON(value, true)}]; end %#ok<AGROW>
end
data = nirs4all.internal.asDataset(data); data = data.edit('declare', fields, lists);
end
