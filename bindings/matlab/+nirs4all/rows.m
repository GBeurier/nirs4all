function table = rows(data, varargin)
%ROWS Positions from one, sample ids, partitions, origins and augmentations.
%   nirs4all.rows(data, 'partition', 'train', 'site', 'A', 'score', '>=2')
%   Give several values in a cell array. Use 'includeAugmented', false to omit copies.
table = nirs4all.internal.datasetAsk(data, 'rows', nirs4all.internal.selection(varargin));
table.position = table.position + 1;
end
