function data = add_targets(data, values)
%ADD_TARGETS Append one row per sample, with a column for each target.
[text, names] = nirs4all.internal.datasetTargets(values, size(values, 1), struct('target_names', [], 'task_type', ''));
if ~isempty(names), options.target_names = jsondecode(names); end
options.columns = cellfun(@(s) nirs4all.internal.cells(nirs4all.internal.fromJSON(s)), nirs4all.internal.parts(text), 'UniformOutput', false);
data = nirs4all.internal.datasetEdit(data, 'add_targets', options);
end
