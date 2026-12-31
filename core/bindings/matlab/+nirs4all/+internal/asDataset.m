function data = asDataset(value)
%ASDATASET What a user gives as one dataset: a result of dataset(), its arguments in a struct, or its first argument.
if isstruct(value) && isscalar(value) && isfield(value, 'kind') && strcmp(value.kind, 'dataset'), data = value;
    if isempty(data.record)
        rows = nirs4all.internal.datasetAsk(data, 'dataset_declared', struct());
        data.beside.operands = data.inputs;
        data = nirs4all.internal.readDataset(rows, data.matrices, data.beside, '', '');
    end
    return
end
if isstruct(value) && isscalar(value) && isfield(value, 'X')
    X = value.X; y = []; if isfield(value, 'y'), y = value.y; end
    rest = rmfield(value, intersect(fieldnames(value), {'X', 'y'}));
    pairs = [fieldnames(rest) struct2cell(rest)].';
    data = nirs4all.dataset(X, y, pairs{:});
else
    data = nirs4all.dataset(value);
end
end
