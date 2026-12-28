function matrices = datasetMatrices(data, positions)
%DATASETMATRICES Matrices supplied by the caller or read from a file by IO.
matrices = data.matrices;
if isempty(matrices)
    record = nirs4all.internal.fromJSON(data.record);
    sources = nirs4all.internal.cells(record.dataset.sources);
    matrices = cellfun(@(s) reshape(s.array.values, s.array.shape(:).'), sources, 'UniformOutput', false);
end
if nargin > 1, matrices = cellfun(@(m) m(positions, :), matrices, 'UniformOutput', false); end
end
