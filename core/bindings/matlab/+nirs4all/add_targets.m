function data = add_targets(data, values)
%ADD_TARGETS Append one row per sample, with a column for each target.
[names, lists] = nirs4all.internal.datasetTargets(values, size(values, 1), []);
data = nirs4all.internal.asDataset(data); data = data.edit('add_targets', {'target_names', names}, lists);
end
