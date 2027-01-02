function [described, matrices] = datasetSources(X)
%DATASETSOURCES The matrices, and what the user says of the columns of each one, as pairs of a name and its JSON.
if isa(X, 'containers.Map') || isstruct(X) && isscalar(X), [names, sources] = nirs4all.internal.named(X, 'X'); else, names = {''}; sources = {X}; end
if isstruct(X) && all(cellfun(@iscolumn, sources))
    matrices = {nirs4all.internal.matrix(cell2mat(sources), 'X')}; described = {{'columns', nirs4all.internal.list(names)}}; return
end
matrices = cell(size(names)); described = cell(size(names));
for i = 1:numel(names)
    block = sources{i}; described{i} = {'name', nirs4all.internal.optional(names{i}, @jsonencode)};
    if isa(block, 'table')
        columns = block.Properties.VariableNames; described{i} = [described{i} {'columns', nirs4all.internal.list(columns)}];
        for key = columns
            if ~isnumeric(block.(key{1})), error('nirs4all:Argument', 'X needs numbers in column %s', key{1}); end
        end
        block = block{:,:};
    end
    matrices{i} = nirs4all.internal.matrix(block, 'X');
end
end
