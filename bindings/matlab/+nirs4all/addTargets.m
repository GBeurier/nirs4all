function data = addTargets(data, y)
%ADDTARGETS Append one row per sample, with a column for each target.
text = nirs4all.internal.datasetTargets(y, size(y, 1), struct('targetNames', [], 'taskType', ''));
options.columns = cellfun(@(s) nirs4all.internal.cells(nirs4all.internal.fromJSON(s)), nirs4all.internal.parts(text), 'UniformOutput', false);
data = nirs4all.internal.datasetEdit(data, 'add_targets', options);
end
