function pairs = newRows(data, names)
%NEWROWS New rows in a request: a matrix with the names of its rows, or a dataset.
if isnumeric(data), data = struct('X', data); end
if nargin > 1 && ~isempty(names)
    if ~isstruct(data) || ~isfield(data, 'X') || isfield(data, 'sample_ids')
        pairs = {'dataset', nirs4all.internal.datasetText(data), 'sample_ids', nirs4all.internal.nameList(names, 'sample_ids')};
        return
    end
    data.sample_ids = names;
end
if ~(isstruct(data) && isscalar(data) && isfield(data, 'X') && isnumeric(data.X) && all(ismember(fieldnames(data), {'X', 'sample_ids', 'metadata'})))
    pairs = {'dataset', nirs4all.internal.datasetText(data)};
    return
end
X = nirs4all.internal.matrix(data.X, 'X'); extra = ''; ids = '';
if isfield(data, 'sample_ids') && ~isempty(data.sample_ids), ids = nirs4all.internal.nameList(data.sample_ids, 'sample_ids', size(X, 1)); end
if isfield(data, 'metadata') && ~isempty(data.metadata), extra = nirs4all.internal.metadataText(data.metadata); end
pairs = {'x', nirs4all.internal.matrixJSON(X), 'sample_ids', ids, 'metadata', extra};
end
