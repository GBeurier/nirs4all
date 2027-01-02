function data = asDataset(value)
%ASDATASET What a user gives as one dataset: a result of dataset(), its arguments in a struct, or its first argument.
if isa(value, 'nirs4all.internal.Dataset'), data = value; return; end
if ~(isstruct(value) && isscalar(value) && isfield(value, 'X')), data = nirs4all.dataset(value); return; end
y = []; if isfield(value, 'y'), y = value.y; end
rest = rmfield(value, intersect(fieldnames(value), {'X', 'y'})); pairs = [fieldnames(rest) struct2cell(rest)].';
data = nirs4all.dataset(value.X, y, pairs{:});
end
