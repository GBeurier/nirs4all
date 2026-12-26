function pairs = newRows(data)
%NEWROWS New rows in a request: a matrix with the names of its rows, or a dataset.
if isnumeric(data), data = struct('X', data); end
if ~(isstruct(data) && isscalar(data) && isfield(data, 'X') && isnumeric(data.X) && all(ismember(fieldnames(data), {'X', 'sampleIds', 'metadata'})))
    pairs = {'dataset', nirs4all.internal.datasetText(data)};
    return
end
X = nirs4all.internal.matrix(data.X, 'X'); n = size(X, 1); extra = '';
ids = arrayfun(@(i) sprintf('predict:%d', i), 1:n, 'UniformOutput', false);
if isfield(data, 'sampleIds') && ~isempty(data.sampleIds), ids = nirs4all.internal.sampleNames(data.sampleIds, n, 'sampleIds'); end
if isfield(data, 'metadata') && ~isempty(data.metadata)
    [names, values] = nirs4all.internal.metadataColumns(data.metadata, n); cells_ = [names; cellfun(@nirs4all.internal.list, values, 'UniformOutput', false)];
    extra = nirs4all.internal.object(cells_{:});
end
pairs = {'x', nirs4all.internal.matrixJSON(X), 'sample_ids', nirs4all.internal.list(ids), 'metadata', extra};
end
