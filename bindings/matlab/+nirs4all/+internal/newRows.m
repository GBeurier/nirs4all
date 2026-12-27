function pairs = newRows(data)
%NEWROWS New rows in a request: a matrix with the names of its rows, or a dataset.
if isnumeric(data), data = struct('X', data); end
if ~(isstruct(data) && isscalar(data) && isfield(data, 'X') && isnumeric(data.X) && all(ismember(fieldnames(data), {'X', 'sampleIds', 'metadata'})))
    pairs = {'dataset', nirs4all.internal.datasetText(data)};
    return
end
X = nirs4all.internal.matrix(data.X, 'X'); extra = '';
ids = nirs4all.internal.list(arrayfun(@(i) sprintf('predict:%d', i), 1:size(X, 1), 'UniformOutput', false));
if isfield(data, 'sampleIds') && ~isempty(data.sampleIds), ids = nirs4all.internal.nameList(data.sampleIds, 'sampleIds', size(X, 1)); end
if isfield(data, 'metadata') && ~isempty(data.metadata), extra = nirs4all.internal.metadataText(data.metadata); end
pairs = {'x', nirs4all.internal.matrixJSON(X), 'sample_ids', ids, 'metadata', extra};
end
