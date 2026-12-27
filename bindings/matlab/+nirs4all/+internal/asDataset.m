function data = asDataset(value)
%ASDATASET What a user gives as one dataset: a result of dataset(), its arguments in a struct, or its first argument.
if isstruct(value) && isscalar(value) && isfield(value, 'kind') && strcmp(value.kind, 'dataset'), data = value; return; end
if isstruct(value) && isscalar(value) && isfield(value, 'X')
    X = value.X; y = []; if isfield(value, 'y'), y = value.y; end
    rest = rmfield(value, intersect(fieldnames(value), {'X', 'y'}));
    pairs = [fieldnames(rest) struct2cell(rest)].';
    data = nirs4all.dataset(X, y, pairs{:});
else
    data = nirs4all.dataset(value);
end
end
